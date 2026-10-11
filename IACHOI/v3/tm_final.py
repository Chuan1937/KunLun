"""Final-origin Time-MoE frozen-feature head for the rank-blend package.

Pipeline (all at the maximum-label origin, no test labels anywhere):
    extract  Time-MoE-50M mean-pooled hidden states for the final training
             scenes and the official test rows -> StandardScaler -> PCA(256)
             -> ``models/tm_projection_{train,test}.npz`` (float16)
    head     train the tm-v2-st style three-head XGBoost (alpha=0.3, rounds=2
             pseudo-label refits on test features only) on [v2 tabular +
             projection] -> ``models/tm_{clf,short,long}_{seed}.ubj``
    augment  merge ``tm_blend`` and the rank-space decision into the package
             ``model_meta.json`` (which must already contain the copied
             GBDT-stage metadata)

Usage:
    python -m v3.tm_final extract --data-dir ./data \\
        --work-dir runs_v3_nested/final_tmrank \\
        --model-dir runs_v3_nested/models/TimeMoE-50M
    python -m v3.tm_final head --data-dir ./data \\
        --work-dir runs_v3_nested/final_tmrank
    python -m v3.tm_final augment --work-dir runs_v3_nested/final_tmrank
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run import training_queries
from v3 import pipeline
from v3.data import LagDataset, SequenceCache
from v3.scan_final import _design, _raw_store


def _queries(ds, origin, horizon, max_rows):
    labels = ds["labels"]
    qtrain = training_queries(labels, origin, horizon, max_rows)
    qtest = ds["target_raw"].copy()
    qtest["PROD_DATE"] = pd.to_datetime(qtest.PROD_DATE).dt.normalize()
    qtest["origin"] = origin
    return qtrain, qtest


def extract(args):
    from features import read_dataset
    ds = read_dataset(args.data_dir, need_test=True)
    labels = ds["labels"]
    origin = labels.PROD_DATE.max()
    work = Path(args.work_dir)
    (work / "models").mkdir(parents=True, exist_ok=True)
    qtrain, qtest = _queries(ds, origin, args.horizon, args.max_rows)
    historical = labels[labels.PROD_DATE <= origin].copy()
    raw_train = _raw_store(ds, origin)
    raw_test = _raw_store(ds, origin + pd.Timedelta(days=args.horizon))
    t0 = time.time()
    train_ds = LagDataset(raw_train, historical, qtrain, horizon=args.horizon,
                          lookahead=0, norm_cutoff=origin,
                          compute_profiles=False)
    test_ds = LagDataset(raw_test, historical, qtest, horizon=args.horizon,
                         lookahead=0, norm_cutoff=origin,
                         compute_profiles=False)
    train_cache = SequenceCache(train_ds)
    test_cache = SequenceCache(test_ds)
    print(f"[tm-final] sequences: {train_cache.n} train + {test_cache.n} test "
          f"({time.time() - t0:.0f}s)", flush=True)
    if args.source == "mantis":
        from v3.mantis_features import build_model
        from v3.mantis_features import extract_series as mx
        model = build_model(args.model_dir, args.device)
        ftrain = mx(train_cache.seq, model, args.device, 64, "final/train")
        ftest = mx(test_cache.seq, model, args.device, 64, "final/test")
        peak = 0.0
        del model
    else:
        import torch
        from transformers import AutoModelForCausalLM
        from v3.timemoe_features import extract_series as tx
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, trust_remote_code=True,
            torch_dtype=torch.bfloat16).to(args.device).eval()
        ftrain = tx(train_cache.seq, model.model, args.device,
                    args.batch_series, "final/train")
        ftest = tx(test_cache.seq, model.model, args.device,
                   args.batch_series, "final/test")
        peak = (torch.cuda.max_memory_allocated() / 2 ** 20
                if args.device == "cuda" else 0.0)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    del train_cache, test_cache
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(ftrain)
    ztr = scaler.transform(ftrain)
    zte = scaler.transform(ftest)
    pca = PCA(n_components=min(args.pca, ztr.shape[1]), random_state=0)
    ztr = pca.fit_transform(ztr).astype(np.float16)
    zte = pca.transform(zte).astype(np.float16)
    np.savez_compressed(work / "models" / "tm_projection_train.npz", z=ztr)
    np.savez_compressed(work / "models" / "tm_projection_test.npz", z=zte)
    from v3.projection_audit import stamp_projection
    stamp_projection(work / "models" / "tm_projection_train.npz", qtrain,
                     args.data_dir)
    stamp_projection(work / "models" / "tm_projection_test.npz", qtest,
                     args.data_dir)
    (work / "tm_pca.json").write_text(json.dumps(dict(
        origin=str(origin.date()), pca=int(ztr.shape[1]),
        feature_dim=int(ftrain.shape[1]),
        explained=float(pca.explained_variance_ratio_.sum()),
        n_train=int(ftrain.shape[0]), n_test=int(ftest.shape[0]),
        pooling=args.source, amp="bfloat16",
        gpu_peak_torch_mib=round(peak, 1),
        runtime_s=round(time.time() - t0, 1)), indent=2, ensure_ascii=False),
        encoding="utf8")
    print(f"[tm-final] projections saved: train {ztr.shape} test {zte.shape} "
          f"({time.time() - t0:.0f}s, torch peak {peak:.0f} MiB)", flush=True)


def head(args):
    from features import build_all_signals, read_dataset
    from v3.model import multitask_loss  # noqa: F401  (import path check)
    ds = read_dataset(args.data_dir, need_test=True)
    labels = ds["labels"]
    origin = labels.PROD_DATE.max()
    work = Path(args.work_dir)
    qtrain, qtest = _queries(ds, origin, args.horizon, args.max_rows)
    signals = build_all_signals(ds)
    raw_train = _raw_store(ds, origin)
    norm = raw_train.normalizer(origin)
    raw_test = _raw_store(ds, origin + pd.Timedelta(days=args.horizon))
    t0 = time.time()
    xt = _design(raw_train, signals, norm, qtrain, horizon=args.horizon,
                 allow_future=False, labels=labels, with_v2=True)
    xv = _design(raw_test, signals, norm, qtest, horizon=args.horizon,
                 allow_future=False, labels=labels, with_v2=True)
    xv = xv.reindex(columns=list(xt.columns))
    from v3.projection_audit import verify_projection
    ztr = verify_projection(work / "models" / "tm_projection_train.npz",
                            qtrain, args.data_dir)
    zte = verify_projection(work / "models" / "tm_projection_test.npz",
                            qtest, args.data_dir)
    cols = [f"tm{i}" for i in range(ztr.shape[1])]
    xtd = pd.concat([xt.reset_index(drop=True),
                     pd.DataFrame(ztr.astype(np.float32), columns=cols)],
                    axis=1)
    xvd = pd.concat([xv.reset_index(drop=True),
                     pd.DataFrame(zte.astype(np.float32), columns=cols)],
                    axis=1)
    y = qtrain.OPTIMAL_LAG_DAYS.to_numpy(int)
    print(f"[tm-final] head design: train {xtd.shape} test {xvd.shape} "
          f"({time.time() - t0:.0f}s)", flush=True)
    fit = pipeline.fit_predict_window(
        xtd, y, xvd,
        dict(alpha=args.alpha, rounds=args.rounds, pseudo_thr=args.pseudo_thr),
        seeds=tuple(args.seeds), trees=args.trees, depth=args.depth,
        device=args.device, max_bin=args.max_bin, threads=args.threads)
    for i, seed in enumerate(args.seeds):
        for tag in ("clf", "short", "long"):
            path = work / "models" / f"tm_{tag}_{seed}.ubj"
            fit["bundles"][i][tag].get_booster().save_model(str(path))
    meta = dict(weight=args.weight, threshold=args.threshold,
                long_value=args.long_value, seeds=list(args.seeds),
                trees=args.trees, depth=args.depth, max_bin=args.max_bin,
                alpha=args.alpha, rounds=args.rounds,
                pseudo_thr=args.pseudo_thr,
                projection_file="models/tm_projection_test.npz",
                origin=str(origin.date()), n_train=int(len(y)),
                n_test=int(len(xvd)),
                pca=json.loads((work / "tm_pca.json").read_text(
                    encoding="utf8")),
                runtime_s=round(time.time() - t0, 1))
    (work / "tm_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=float),
        encoding="utf8")
    print(f"[tm-final] head trained and saved ({time.time() - t0:.0f}s)",
          flush=True)


def augment(args):
    work = Path(args.work_dir)
    meta_path = work / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    tm = json.loads((work / "tm_meta.json").read_text(encoding="utf8"))
    tm["protocol"] = (
        "rank-space blend of GBDT p_short and the Time-MoE head p_short; the "
        "blend weight is the neutral 0.5 and the rank threshold was selected "
        "on the nested inner windows (F1,F2 before the F3 window); test-window "
        "Time-MoE projections are precomputed build artifacts (deterministic "
        "from data/, hashed) because CPU-only hosts cannot run the FM")
    evidence = {}
    ev_path = Path(args.evidence)
    if ev_path.exists():
        ev = json.loads(ev_path.read_text(encoding="utf8"))
        want = args.evidence_candidate
        for r in ev.get("rows", []):
            if r.get("candidate") == want:
                evidence[r["fold"]] = dict(
                    candidate=want, score=r["score"],
                    segment_accuracy=r["segment_accuracy"],
                    threshold=r["threshold"], inner=r.get("inner", ""))
    if evidence:
        tm["nested_evidence"] = evidence
    meta["tm_blend"] = tm
    meta["gbdt_decision"] = meta.get("decision")
    meta["decision"] = dict(threshold=float(tm["threshold"]),
                            long_value=int(tm["long_value"]),
                            use_long_head=False)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                         encoding="utf8")
    print("[tm-final] model_meta.json augmented with tm_blend;",
          "decision", meta["decision"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["extract", "head", "augment"])
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/final_tmrank")
    ap.add_argument("--model-dir",
                    default="runs_v3_nested/models/TimeMoE-50M")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--batch-series", type=int, default=1728)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--max-bin", type=int, default=128)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--pseudo-thr", type=float, default=0.40)
    ap.add_argument("--weight", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.40)
    ap.add_argument("--long-value", type=int, default=4)
    ap.add_argument("--source", choices=["timemoe", "mantis"],
                    default="timemoe")
    ap.add_argument("--evidence", default="runs_v3_nested/timemoe/"
                                          "timemoe_eval.json")
    ap.add_argument("--evidence-candidate",
                    default="rank(gbdt-a0.3_r2_p0.4,tm-v2-st)@0.5")
    args = ap.parse_args()
    if args.action == "extract":
        extract(args)
    elif args.action == "head":
        head(args)
    else:
        augment(args)


if __name__ == "__main__":
    main()
