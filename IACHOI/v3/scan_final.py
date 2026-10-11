"""P6: train the final lag-scan GBDT on usable labels and predict the test set.

Usage:
  python -m v3.scan_final train --data-dir ./data --work-dir runs_final \\
      --seeds 42 52 62
  python -m v3.scan_final predict --data-dir ./data --work-dir runs_final
  python -m v3.scan_final pack    --work-dir runs_final

The model uses the validated scan protocol: causal V2 features (optional) plus
bidirectional lag profiles and event features; the decision rule is the
threshold+regression rule selected on the calibration window by
``v3.scan --engine xgb`` (stored in the companion backtest work dir).

No labels from the test period exist and none are used.
"""
from __future__ import annotations
import argparse
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import read_dataset, attach_history, build_all_signals
from scoring import threshold_actions, threshold_decision
from v3.data import SignalStore
from v3.scan import (build_features, feature_matrix, fit_xgb_heads,
                     predict_xgb_heads, fit_xgb_multiclass)


def _raw_store(ds, cutoff):
    data = {**ds}
    for k in ("inj", "prod"):
        data[k] = ds[k][ds[k].PROD_DATE <= pd.Timestamp(cutoff)].copy()
    return SignalStore(data)


def _design(store, signals, norm, q, *, horizon, allow_future, labels,
            with_v2):
    """One shared feature-matrix builder for training, self-training and test."""
    x = build_features(q, store, norm, horizon=horizon,
                       allow_future=allow_future)
    if with_v2:
        b = feature_matrix(q, signals, labels)
        x = pd.concat([b.reset_index(drop=True), x.reset_index(drop=True)],
                      axis=1)
    h = attach_history(q, labels)
    for col in ("hist_last", "hist_mean", "hist_recent_mean",
                "hist_short_fraction", "hist_recent_short_fraction",
                "forecast_day"):
        x[col] = h[col].to_numpy()
    return x


def train(args):
    from run import training_queries  # only needed for training, not inference
    selftrain = bool(getattr(args, "selftrain_alpha", 0.0))
    ds = read_dataset(args.data_dir, need_test=selftrain)
    labels = ds["labels"]
    origin = labels.PROD_DATE.max()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    signals = build_all_signals(ds) if args.with_v2_features else None
    qtrain = training_queries(labels, origin, args.horizon, args.max_rows)
    raw_train = _raw_store(ds, origin)
    norm = raw_train.normalizer(origin)
    xt = _design(raw_train, signals, norm, qtrain, horizon=args.horizon,
                 allow_future=args.bidirectional, labels=labels,
                 with_v2=args.with_v2_features)
    if getattr(args, "r2_features", False):
        from v3.extra_features import add_r2_features
        xt = add_r2_features(xt, qtrain, labels, ds)
    y = qtrain.OPTIMAL_LAG_DAYS.to_numpy(int)
    print(f"[final] training rows={len(xt)} features={xt.shape[1]}", flush=True)

    def refit(x_tr, y_tr, weight, tag):
        bundles = []
        for seed in args.seeds:
            bundle = fit_xgb_heads(x_tr, y_tr, trees=args.trees,
                                   threads=args.threads, seed=seed,
                                   device=args.device, depth=args.depth,
                                   sample_weight=weight,
                                   max_bin=getattr(args, "max_bin", None))
            bundles.append(bundle)
            print(f"[final] {tag} seed {seed}", flush=True)
        return bundles

    bundles = refit(xt, y, None, "trained")

    alpha = float(getattr(args, "selftrain_alpha", 0.0) or 0.0)
    rounds = int(getattr(args, "selftrain_rounds", 1) or 1)
    if alpha > 0:
        # transductive self-training on the official test rows: raw features
        # only, pseudo-labels from the current ensemble decisions; no labels
        # from the test period exist or are used.
        template = ds["target_raw"].copy()
        q_test = template.copy()
        q_test["PROD_DATE"] = pd.to_datetime(q_test.PROD_DATE).dt.normalize()
        q_test["origin"] = origin
        raw_test = _raw_store(ds, origin + pd.Timedelta(days=args.horizon))
        xv = _design(raw_test, signals, norm, q_test, horizon=args.horizon,
                     allow_future=args.bidirectional, labels=labels,
                     with_v2=args.with_v2_features)
        if getattr(args, "r2_features", False):
            from v3.extra_features import add_r2_features
            xv = add_r2_features(xv, q_test, labels, ds)
        thr = float(getattr(args, "pseudo_thr", 0.40) or 0.40)
        x_all = pd.concat([xt, xv], ignore_index=True)
        w = np.concatenate([np.ones(len(xt)), np.full(len(xv), alpha)])
        print(f"[final] self-training rows={len(xv)} alpha={alpha} "
              f"rounds={rounds}", flush=True)
        for rnd in range(max(1, rounds)):
            ps, ss = [], []
            for bundle in bundles:
                p, s, _ = predict_xgb_heads(bundle, xv)
                ps.append(p)
                ss.append(s)
            p_mean = np.mean(ps, axis=0)
            s_mean = np.mean(ss, axis=0)
            pseudo = np.where(p_mean >= thr,
                              np.rint(s_mean).clip(0, 3), 4).astype(int)
            y_all = np.concatenate([y, pseudo])
            bundles = refit(x_all, y_all, w, f"selftrained-r{rnd+1}")
        xt = x_all

    for bundle, seed in zip(bundles, args.seeds):
        for tag in ("clf", "short", "long"):
            path = work / "models" / f"{tag}_{seed}.ubj"
            path.parent.mkdir(parents=True, exist_ok=True)
            bundle[tag].get_booster().save_model(str(path))
    if args.multiclass:
        mc = fit_xgb_multiclass(xt, y, trees=max(150, args.trees // 2),
                                threads=args.threads, seed=args.seeds[0],
                                device=args.device)
        mc.get_booster().save_model(str(work / "models" / "multiclass.ubj"))
    fusion_weight = float(getattr(args, "state_fusion_weight", 0.0) or 0.0)
    if fusion_weight > 0:
        from v3.state_transition import HazardModel, build_raw_store
        raw = build_raw_store(ds, origin)
        hazard = HazardModel()
        info = hazard.fit(labels, raw, origin, device="cpu",
                          trees=int(getattr(args, "hazard_trees", 200)),
                          seed=args.seeds[0])
        hazard.save(work / "models")
        print(f"[final] hazard rows={info['rows']} "
              f"pos_rate={info['positive_rate']:.4f}", flush=True)
    meta = dict(origin=str(origin.date()), horizon=args.horizon,
                bidirectional=bool(args.bidirectional),
                with_v2_features=bool(args.with_v2_features),
                r2_features=bool(getattr(args, "r2_features", False)),
                self_train_alpha=alpha,
                self_train_rounds=int(rounds),
                seeds=list(args.seeds), trees=int(args.trees),
                depth=int(getattr(args, "depth", 5)),
                max_bin=int(getattr(args, "max_bin", 0) or 0),
                features=list(map(str, xt.columns)),
                norm_mu=norm[0].tolist(), norm_scale=norm[1].tolist(),
                multiclass=bool(args.multiclass),
                state_fusion=dict(
                    weight=fusion_weight,
                    scale=float(getattr(args, "hazard_scale", 1.0)),
                    floor=float(getattr(args, "hazard_floor", 0.0)),
                    trees=int(getattr(args, "hazard_trees", 200)))
                if fusion_weight > 0 else None,
                decision=json.loads(Path(args.decision_json).read_text(
                    encoding="utf8")) if args.decision_json else None)
    (work / "model_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    print("[final] saved models and metadata to", work, flush=True)


def _load_booster(path):
    import xgboost as xgb
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def _booster_predict(booster, x):
    """Native-booster prediction (avoids the sklearn wrapper's load_model
    incompatibility with sklearn>=1.6 while giving identical outputs)."""
    import xgboost as xgb
    x = np.asarray(x, dtype=np.float32)
    dmat = xgb.DMatrix(x)
    if booster.feature_names:
        dmat.feature_names = booster.feature_names
    return booster.predict(dmat)


def _load_heads(work, seeds):
    bundles = []
    for seed in seeds:
        clf = _load_booster(work / "models" / f"clf_{seed}.ubj")
        sh = _load_booster(work / "models" / f"short_{seed}.ubj")
        lo = _load_booster(work / "models" / f"long_{seed}.ubj")
        bundles.append((clf, sh, lo))
    return bundles


def _average_ranks(values):
    """Average ranks (scipy.stats.rankdata-compatible), numpy-only."""
    a = np.asarray(values, dtype=np.float64)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)
    sorted_a = a[order]
    obs = np.ones(n, dtype=bool)
    obs[1:] = sorted_a[1:] != sorted_a[:-1]
    dense = obs.cumsum()[inv]
    # count includes the leading 0 so count[dense-1] works for dense==0
    count = np.r_[0, np.nonzero(obs)[0], n]
    return 0.5 * (count[dense + 1] + count[dense] + 1)


def rank_blend(p_a, p_b, weight):
    """Rank-space convex blend within one prediction window."""
    w = float(weight)
    a = _average_ranks(p_a) / len(np.asarray(p_a))
    b = _average_ranks(p_b) / len(np.asarray(p_b))
    return np.clip((1.0 - w) * a + w * b, 0.001, 0.999)


def rank_blend_multi(probs, weights):
    """Rank-space blend of several probability vectors (weights normalized)."""
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    p = None
    for arr, w in zip(probs, weights):
        r = _average_ranks(arr) / len(np.asarray(arr))
        term = (float(w) / total) * r
        p = term if p is None else p + term
    return np.clip(p, 0.001, 0.999)


def infer_test(data_dir, work):
    """Shared inference core; returns (template, values, extras)."""
    ds = read_dataset(data_dir, need_test=True)
    labels = ds["labels"]
    origin = labels.PROD_DATE.max()
    work = Path(work)
    meta = json.loads((work / "model_meta.json").read_text(encoding="utf8"))
    if pd.Timestamp(meta["origin"]) != origin:
        raise ValueError("Model origin does not match this dataset")
    template = ds["target_raw"].copy()
    q = template.copy()
    q["PROD_DATE"] = pd.to_datetime(q.PROD_DATE).dt.normalize()
    q["origin"] = origin
    if (q.PROD_DATE <= origin).any():
        raise ValueError("Test targets must be after the training cutoff")
    signals = build_all_signals(ds) if meta["with_v2_features"] else None
    norm = (np.asarray(meta["norm_mu"], np.float32),
            np.asarray(meta["norm_scale"], np.float32))
    raw_test = _raw_store(ds, origin + pd.Timedelta(days=meta["horizon"]))
    xv = _design(raw_test, signals, norm, q, horizon=meta["horizon"],
                 allow_future=meta["bidirectional"], labels=labels,
                 with_v2=meta["with_v2_features"])
    if meta.get("r2_features"):
        from v3.extra_features import add_r2_features
        xv = add_r2_features(xv, q, labels, ds)
    xv = xv.reindex(columns=meta["features"])
    bundles = _load_heads(work, meta["seeds"])
    ps, ss, ls = [], [], []
    for clf, sh, lo in bundles:
        ps.append(_booster_predict(clf, xv))
        ss.append(_booster_predict(sh, xv))
        ls.append(_booster_predict(lo, xv))
    p = np.clip(np.mean(ps, axis=0), 0.001, 0.999)
    s = np.clip(np.mean(ss, axis=0), 0, 3)
    long_pred = np.clip(np.mean(ls, axis=0), 4, 45)
    fusion = meta.get("state_fusion") or {}
    p_state = None
    if fusion.get("weight"):
        from v3.state_transition import HazardModel, build_raw_store
        hazard = HazardModel.load(work / "models")
        raw_state = build_raw_store(ds, origin + pd.Timedelta(days=meta["horizon"]))
        p_state = hazard.predict_rows(labels, raw_state, origin, q,
                                      horizon=meta["horizon"],
                                      hazard_scale=float(fusion.get("scale", 1.0)),
                                      hazard_floor=float(fusion.get("floor", 0.0)))
        p = np.clip((1.0 - float(fusion["weight"])) * p +
                    float(fusion["weight"]) * p_state, 0.001, 0.999)
        print(f"[final] state fusion w={fusion['weight']} "
              f"scale={fusion.get('scale')} floor={fusion.get('floor')}",
              flush=True)
    tm = meta.get("tm_blend") or {}
    p_tm = None
    components = tm.get("components")
    if components:
        probs = [p]
        weights = [float(tm.get("weight", 0.5))]
        p_tm = {}
        for comp in components:
            proj = np.load(work / comp["projection_file"], allow_pickle=False)
            z = np.asarray(proj["z"], dtype=np.float32)
            xv_tm = pd.concat(
                [xv.reset_index(drop=True),
                 pd.DataFrame(z, columns=[f"tm{i}"
                                          for i in range(z.shape[1])])],
                axis=1)
            prefix = comp.get("booster_prefix", "tm")
            ps_tm = []
            for seed in comp.get("seeds", tm["seeds"]):
                booster = _load_booster(
                    work / "models" / f"{prefix}_clf_{seed}.ubj")
                ps_tm.append(_booster_predict(booster, xv_tm))
            pc = np.clip(np.mean(ps_tm, axis=0), 0.001, 0.999)
            p_tm[comp["name"]] = pc
            probs.append(pc)
            weights.append(float(comp["weight"]))
        p = rank_blend_multi(probs, weights)
        print(f"[final] multi rank blend {weights} "
              f"components={[c['name'] for c in components]} rows={len(p)}",
              flush=True)
    elif tm.get("weight"):
        proj = np.load(work / tm["projection_file"], allow_pickle=False)
        z = np.asarray(proj["z"], dtype=np.float32)
        xv_tm = pd.concat(
            [xv.reset_index(drop=True),
             pd.DataFrame(z, columns=[f"tm{i}" for i in range(z.shape[1])])],
            axis=1)
        ps_tm = []
        for seed in tm["seeds"]:
            booster = _load_booster(work / "models" / f"tm_clf_{seed}.ubj")
            ps_tm.append(_booster_predict(booster, xv_tm))
        p_tm = np.clip(np.mean(ps_tm, axis=0), 0.001, 0.999)
        p = rank_blend(p, p_tm, float(tm["weight"]))
        print(f"[final] tm rank blend w={tm['weight']} "
              f"projection={tm['projection_file']} rows={len(p)}", flush=True)
    dec = meta["decision"] if meta["decision"] else None
    if isinstance(dec, dict) and "scan3" in dec:
        dec = dec["scan3"]
    elif isinstance(dec, dict) and "decision" in dec:
        dec = dec["decision"]
    if dec and dec.get("use_long_head"):
        values = threshold_actions(p, s, long_pred, dec)
    elif dec:
        values = threshold_decision(p, s, dec["threshold"], dec["long_value"])
    else:
        raise ValueError("No calibration decision stored; refuse to guess")
    if len(values) != 11020:
        raise ValueError(f"Expected 11020 predictions, got {len(values)}")
    extras = dict(p_short=p, pred_short=s, pred_long=long_pred, p_state=p_state,
                  p_tm=p_tm,
                  groups=q.WELL_GROUP_NAME.to_numpy(),
                  dates=q.PROD_DATE.to_numpy(dtype=str),
                  indicators=q.PROD_INDICATOR.to_numpy())
    return template, values, extras


def predict_to_file(data_dir, work, output):
    template, values, extras = infer_test(data_dir, work)
    result = template.copy()
    result["OPTIMAL_LAG_DAYS"] = values.astype(int)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig",
                  lineterminator="\r\n")
    print(f"[final] wrote {len(result)} predictions to {output}", flush=True)
    return output, extras


def predict(args):
    work = Path(args.work_dir)
    out = work / "submission"
    out.mkdir(parents=True, exist_ok=True)
    _, extras = predict_to_file(args.data_dir, work,
                                out / "test_optimal_lag_days.csv")
    joblib.dump(extras, out / "test_predictions.joblib", compress=3)
    with zipfile.ZipFile(out / "result.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "test_optimal_lag_days.csv",
                arcname="test_optimal_lag_days.csv")


def pack(args):
    work = Path(args.work_dir)
    out = work / "submission"
    root = Path(__file__).resolve().parents[1]
    required = [out / "test_optimal_lag_days.csv", work / "model_meta.json",
                work / "models"]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run train and predict first")
    meta = json.loads((work / "model_meta.json").read_text(encoding="utf8"))
    verification_path = out / "verification.json"
    nested_path = getattr(args, "nested_results", None)
    from v3.gen_docs import render_readme
    readme = render_readme(
        meta,
        json.loads(verification_path.read_text(encoding="utf8"))
        if verification_path.exists() else None,
        json.loads(Path(nested_path).read_text(encoding="utf8"))
        if nested_path and Path(nested_path).exists() else None)
    with zipfile.ZipFile(out / "submission_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.md", readme)
        z.write(root / "v3" / "entrypoint_scan.py", arcname="predict.py")
        for name in ("features.py", "scoring.py"):
            z.write(root / name, arcname=name)
        z.write(root / "v3" / "requirements-scan.txt", arcname="requirements.txt")
        names = ["__init__.py", "data.py", "scan.py", "scan_final.py"]
        if (meta.get("state_fusion") or {}).get("weight"):
            names.append("state_transition.py")
        for name in names:
            z.write(root / "v3" / name, arcname="v3/" + name)
        z.write(work / "model_meta.json", arcname="model_meta.json")
        model_files = sorted((work / "models").glob("*.ubj"))
        if (meta.get("state_fusion") or {}).get("weight"):
            model_files += sorted((work / "models").glob("hazard_meta.json"))
        for f in model_files:
            z.write(f, arcname="models/" + f.name)
        if ((meta.get("tm_blend") or {}).get("weight")
                or (meta.get("tm_blend") or {}).get("components")):
            for pattern in ("tm_projection_*.npz", "tm_proj_*.npz",
                            "mv_proj_*.npz"):
                for f in sorted((work / "models").glob(pattern)):
                    z.write(f, arcname="models/" + f.name)
            for name in ("tm_meta.json", "tm_pca.json"):
                extra = work / name
                if extra.exists():
                    z.write(extra, arcname=name)
            z.write(root / "v3" / "tm_final.py", arcname="v3/tm_final.py")
    print("[final] packed", out / "submission_code.zip", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "predict", "pack"])
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="./runs_final_scan")
    ap.add_argument("--decision-json", default=None,
                    help="decision.json from the matching v3.scan backtest run")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--max-bin", type=int, default=256,
                    help="XGBoost max_bin (128/256 keeps 8GB GPUs comfortable)")
    ap.add_argument("--selftrain-alpha", type=float, default=0.0,
                    help="Weight of raw-feature test rows with round-1 "
                         "pseudo-labels during a second training round")
    ap.add_argument("--selftrain-rounds", type=int, default=1,
                    help="Number of pseudo-label refit rounds (each round "
                         "re-labels from the current ensemble)")
    ap.add_argument("--pseudo-thr", type=float, default=0.40,
                    help="Probability cut for pseudo short-segment labels "
                         "(frozen 0.40 rule; independent of the decision "
                         "threshold used at inference)")
    ap.add_argument("--state-fusion-weight", type=float, default=0.0,
                    help="Weight of the hazard/HSMM P(short) fused with the GBDT "
                         "probability (selected on inner windows only)")
    ap.add_argument("--hazard-scale", type=float, default=1.0)
    ap.add_argument("--hazard-floor", type=float, default=0.0)
    ap.add_argument("--hazard-trees", type=int, default=200)
    ap.add_argument("--nested-results", default=None,
                    help="nested_results.json used to render README.md in pack")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--with-v2-features", action="store_true")
    ap.add_argument("--r2-features", action="store_true")
    ap.add_argument("--multiclass", action="store_true")
    args = ap.parse_args()
    if args.action == "train":
        train(args)
    elif args.action == "predict":
        predict(args)
    else:
        pack(args)


if __name__ == "__main__":
    main()
