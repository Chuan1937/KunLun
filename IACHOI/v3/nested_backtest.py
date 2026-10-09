"""Nested rolling-origin backtest for the lag-scan GBDT family (RTX 4060 8GB).

Outer folds are mutually disjoint 92-day windows over the official training
history:

    F1 = (2025-05-28, 2025-08-28]
    F2 = (2025-08-28, 2025-11-28]
    F3 = (2025-11-28, 2026-02-28]      <- the previous "audit" window

Every hyper-parameter (self-training alpha / rounds / pseudo threshold, the
short-probability threshold and long constant, and the optional
state-transition fusion weight) is selected **only on inner folds**, i.e. the
strictly earlier outer windows. Outer labels are read exactly once, for
scoring, and never enter feature building, fitting, pruning or selection.

This is stricter than the R4 protocol, where alpha/rounds were chosen by the
audit score. Old audit-selected numbers must be treated as exploratory.

Usage (inside IACHOI/, venv with CUDA XGBoost):

    .venv/bin/python -m v3.nested_backtest --data-dir ./data \
        --work-dir ./runs_v3_nested --state-fusion
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import (official_score, select_threshold_decision,
                     threshold_actions, threshold_decision)
from v3 import pipeline

DEFAULT_FOLDS = [("F1", "2025-05-28"), ("F2", "2025-08-28"),
                 ("F3", "2025-11-28")]
HORIZON = 92

CONFIGS = [
    dict(alpha=0.0, rounds=0, pseudo_thr=0.0),
    dict(alpha=0.1, rounds=1, pseudo_thr=0.40),
    dict(alpha=0.1, rounds=2, pseudo_thr=0.40),
    dict(alpha=0.3, rounds=1, pseudo_thr=0.40),
    dict(alpha=0.3, rounds=2, pseudo_thr=0.40),
]
FUSION_WEIGHTS = (0.0, 0.25, 0.5)
# (hazard_scale, hazard_floor): calibration grid for the state model, selected
# on inner folds only. (1,0) is the raw model.
STATE_VARIANTS = ((1.0, 0.0), (3.0, 0.0), (10.0, 0.0),
                  (1.0, 0.03), (3.0, 0.03), (10.0, 0.03))
DEFAULT_DECISION = dict(threshold=0.40, long_value=4, use_long_head=False)
SELECTION_TIE = 0.05


def config_key(cfg):
    if cfg["alpha"] <= 0 or cfg["rounds"] <= 0:
        return "a0_r0"
    return f"a{cfg['alpha']}_r{cfg['rounds']}_p{cfg['pseudo_thr']}"


def config_rank(cfg):
    return (cfg["alpha"], cfg["rounds"], cfg["pseudo_thr"])


class GpuMonitor:
    """Background peak-memory sampler for the shared 8GB GPU."""

    def __init__(self, interval=0.5):
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._interval = interval

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout.strip()
                self.peak = max(self.peak, int(out.splitlines()[0]))
            except Exception:
                pass
            self._stop.wait(self._interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def baseline(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5).stdout.strip()
            return int(out.splitlines()[0])
        except Exception:
            return -1


def parse_folds(spec):
    if spec is None:
        return list(DEFAULT_FOLDS)
    folds = []
    for part in spec.split(","):
        name, _, origin = part.partition(":")
        folds.append((name.strip(), origin.strip()))
    return folds


def persistence_predictions(fold):
    """Last observed value <= origin per (group, indicator), as baseline."""
    labels = fold.labels
    lookup = {}
    for (g, ind), grp in labels.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"],
                                        sort=False):
        grp = grp.sort_values("PROD_DATE")
        lookup[(str(g), str(ind))] = (
            grp.PROD_DATE.to_numpy(dtype="datetime64[D]"),
            grp.OPTIMAL_LAG_DAYS.to_numpy(float))
    preds = np.full(len(fold.qwindow), 4, dtype=int)
    for i, row in enumerate(fold.qwindow.itertuples(index=False)):
        times, vals = lookup.get((str(row.WELL_GROUP_NAME),
                                  str(row.PROD_INDICATOR)),
                                 (None, None))
        if times is None or len(times) == 0:
            continue
        cut = int(np.searchsorted(times, np.datetime64(fold.origin, "D"),
                                  side="right"))
        if cut:
            preds[i] = int(np.clip(round(vals[cut - 1]), 0, 45))
    return preds


def apply_decision(p, s, long_pred, dec):
    if dec.get("use_long_head"):
        return threshold_actions(p, s, long_pred, dec)
    return threshold_decision(p, s, dec["threshold"], dec["long_value"])


def fit_configs_for_fold(fold, args, monitor, log):
    """Prediction dict per config key, with shared self-training refits."""
    t0 = time.time()
    device = args.device
    preds = {}
    # round 1 (shared)
    bundles = [pipeline.fit_xgb_heads(fold.xt, fold.yt, trees=args.trees,
                                      threads=args.threads, seed=s,
                                      device=device, depth=args.depth,
                                      max_bin=args.max_bin)
               for s in args.seeds]

    def predict_bundles(bundles_):
        ps, ss, ls = [], [], []
        for b in bundles_:
            p, s, long_pred = pipeline.predict_xgb_heads(b, fold.xw)
            ps.append(p)
            ss.append(s)
            ls.append(long_pred)
        return dict(p=np.mean(ps, axis=0), s=np.mean(ss, axis=0),
                    l=np.mean(ls, axis=0))

    preds["a0_r0"] = predict_bundles(bundles)
    x_all = pd.concat([fold.xt, fold.xw], ignore_index=True)
    for alpha in sorted({c["alpha"] for c in CONFIGS if c["alpha"] > 0}):
        weights = np.concatenate([np.ones(len(fold.xt)),
                                  np.full(len(fold.xw), alpha)])
        for pthr in sorted({c["pseudo_thr"] for c in CONFIGS
                            if c["alpha"] > 0}):
            prev = bundles
            for rnd in range(1, 3):
                ps, ss = [], []
                for b in prev:
                    p, s, _ = pipeline.predict_xgb_heads(b, fold.xw)
                    ps.append(p)
                    ss.append(s)
                p_mean = np.mean(ps, axis=0)
                s_mean = np.mean(ss, axis=0)
                pseudo = np.where(p_mean >= pthr,
                                  np.rint(s_mean).clip(0, 3), 4).astype(int)
                y_all = np.concatenate([fold.yt, pseudo])
                prev = [pipeline.fit_xgb_heads(
                    x_all, y_all, trees=args.trees, threads=args.threads,
                    seed=s, device=device, depth=args.depth,
                    max_bin=args.max_bin, sample_weight=weights)
                    for s in args.seeds]
                key = config_key(dict(alpha=alpha, rounds=rnd,
                                      pseudo_thr=pthr))
                preds[key] = predict_bundles(prev)
                log(f"[{fold.name}] fitted {key} "
                    f"({time.time() - t0:.0f}s elapsed)")
    fold.runtime_s = time.time() - t0
    fold.gpu_peak_mib = monitor.peak
    return preds


def build_state_probabilities(fold, args, log):
    from v3.state_transition import HazardModel, build_raw_store
    cutoff = fold.origin + pd.Timedelta(days=args.horizon)
    raw = build_raw_store(fold.ds, cutoff)
    model = HazardModel()
    info = model.fit(fold.labels, raw, fold.origin, device="cpu",
                     trees=args.state_trees, seed=args.seed)
    probs = {}
    for scale, floor in STATE_VARIANTS:
        probs[(scale, floor)] = model.predict_rows(
            fold.labels, raw, fold.origin, fold.qwindow,
            horizon=args.horizon, hazard_scale=scale, hazard_floor=floor)
    base = probs[(1.0, 0.0)]
    standalone = official_score(
        fold.yw, threshold_decision(base, np.full(len(base), 1.0), 0.5, 4))
    log(f"[{fold.name}] hazard rows={info['rows']} "
        f"pos_rate={info['positive_rate']:.3f} "
        f"state-only score={standalone['score']:.2f} "
        f"acc={standalone['segment_accuracy']:.4f}")
    return model, probs, info


def select_on_inner(inner_names, fold_preds, state_probs, configs,
                    fusion_weights, log):
    """Leave-one-inner-out selection table: (config, w, variant) -> scores."""
    rows = []
    for cfg in configs:
        ckey = config_key(cfg)
        for w in fusion_weights:
            variants = (None,) if w == 0 else STATE_VARIANTS
            for variant in variants:
                scores = []
                for j in inner_names:
                    others = [k for k in inner_names if k != j] or [j]
                    y_sel, p_sel, s_sel, l_sel = [], [], [], []
                    for k in others:
                        pred = fold_preds[k][ckey]
                        y_sel.append(fold_preds[k]["y"])
                        p_sel.append(pipeline.fuse_short_probability(
                            pred["p"], state_prob(state_probs, k, variant), w))
                        s_sel.append(pred["s"])
                        l_sel.append(pred["l"])
                    dec = select_threshold_decision(
                        np.concatenate(y_sel), np.concatenate(p_sel),
                        np.concatenate(s_sel), np.concatenate(l_sel))
                    pred_j = fold_preds[j][ckey]
                    p_j = pipeline.fuse_short_probability(
                        pred_j["p"], state_prob(state_probs, j, variant), w)
                    values = apply_decision(p_j, pred_j["s"], pred_j["l"], dec)
                    met = official_score(fold_preds[j]["y"], values)
                    scores.append(met["score"])
                rows.append(dict(config=ckey, alpha=cfg["alpha"],
                                 rounds=cfg["rounds"],
                                 pseudo_thr=cfg["pseudo_thr"], fusion_w=w,
                                 state_variant=str(variant),
                                 mean_inner=float(np.mean(scores)),
                                 worst_inner=float(np.min(scores)),
                                 per_inner={j: round(s, 4) for j, s in
                                            zip(inner_names, scores)}))
    table = pd.DataFrame(rows)
    best = max(rows, key=lambda r: (round(r["mean_inner"], 3),
                                    round(r["worst_inner"], 3),
                                    -r["alpha"], -r["rounds"],
                                    -r["pseudo_thr"], -r["fusion_w"],
                                    -variant_rank(r["state_variant"])))
    log(f"selected config={best['config']} w={best['fusion_w']} "
        f"variant={best['state_variant']} "
        f"mean_inner={best['mean_inner']:.3f} "
        f"worst_inner={best['worst_inner']:.3f}")
    best["variant"] = parse_variant(best["state_variant"])
    return best, table


def state_prob(state_probs, fold_name, variant):
    if variant is None:
        return None
    probs = state_probs.get(fold_name)
    if probs is None:
        return None
    return probs.get(variant)


def parse_variant(text):
    if text in ("None", None):
        return None
    scale, floor = text.strip("()").split(",")
    return (float(scale), float(floor))


def variant_rank(text):
    v = parse_variant(text)
    return 0.0 if v is None else v[0] + 100 * v[1]


def evaluate_outer(name, fold, fold_preds, state_probs, config, fusion_w,
                   variant, inner_names, log):
    ckey = config_key(config)
    pred = fold_preds[name][ckey]
    if inner_names:
        y_sel, p_sel, s_sel, l_sel = [], [], [], []
        for k in inner_names:
            kp = fold_preds[k][ckey]
            y_sel.append(fold_preds[k]["y"])
            p_sel.append(pipeline.fuse_short_probability(
                kp["p"], state_prob(state_probs, k, variant), fusion_w))
            s_sel.append(kp["s"])
            l_sel.append(kp["l"])
        dec = select_threshold_decision(
            np.concatenate(y_sel), np.concatenate(p_sel),
            np.concatenate(s_sel), np.concatenate(l_sel))
    else:
        dec = dict(DEFAULT_DECISION)
    p_eval = pipeline.fuse_short_probability(
        pred["p"], state_prob(state_probs, name, variant), fusion_w)
    values = apply_decision(p_eval, pred["s"], pred["l"], dec)
    met = official_score(fold_preds[name]["y"], values)
    persist = official_score(fold_preds[name]["y"],
                             fold_preds[name]["persistence"])
    strata = stratified_metrics(fold_preds[name], values, p_eval, dec)
    out = dict(fold=name, origin=str(fold.origin.date()), n=int(len(values)),
               config=ckey, fusion_w=fusion_w,
               state_variant=str(variant), decision=dec,
               score=met["score"], segment_accuracy=met["segment_accuracy"],
               short_mae=met["short_mae"], long_mae=met["long_mae"],
               short_n=met["short_n"], long_n=met["long_n"],
               persistence_score=persist["score"],
               persistence_acc=persist["segment_accuracy"],
               runtime_s=fold.runtime_s, gpu_peak_mib=fold.gpu_peak_mib,
               strata=strata)
    return out, p_eval
    log(f"[{name}] score={met['score']:.2f} acc={met['segment_accuracy']:.4f} "
        f"mae=({met['short_mae']:.2f},{met['long_mae']:.2f}) "
        f"persist={persist['score']:.2f}")
    return out, p_eval


def stratified_metrics(fold_preds, values, p_eval, dec):
    meta = fold_preds["meta"]
    y = fold_preds["y"]
    out = {}
    for key_name, key_arr in (("indicator", meta["indicator"]),
                              ("group", meta["group"])):
        bucket = {}
        for key in pd.unique(key_arr):
            mask = key_arr == key
            met = official_score(y[mask], values[mask])
            bucket[str(key)] = dict(n=int(mask.sum()),
                                    score=round(met["score"], 3),
                                    acc=round(met["segment_accuracy"], 4),
                                    short_mae=round(met["short_mae"], 3)
                                    if np.isfinite(met["short_mae"]) else None,
                                    long_mae=round(met["long_mae"], 3)
                                    if np.isfinite(met["long_mae"]) else None)
        out[key_name] = bucket
    return out


def checkpoint_paths(work, name):
    base = Path(work) / f"ckpt_{name}"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def save_checkpoint(path, meta_path, fold, preds, state_probs, info, args):
    arrays = {"y": preds["y"], "persistence": preds["persistence"],
              "meta_group": preds["meta"]["group"],
              "meta_indicator": preds["meta"]["indicator"],
              "meta_date": preds["meta"]["date"]}
    for cfg in CONFIGS:
        ckey = config_key(cfg)
        for tag in ("p", "s", "l"):
            arrays[f"cfg|{ckey}|{tag}"] = preds[ckey][tag]
    if args.state_fusion:
        for scale, floor in STATE_VARIANTS:
            arrays[f"st|{scale}|{floor}"] = state_probs[(scale, floor)]
    np.savez_compressed(path, **arrays)
    meta_path.write_text(json.dumps(dict(
        name=fold.name, origin=str(fold.origin.date()),
        seeds=list(args.seeds), trees=int(args.trees), depth=int(args.depth),
        max_bin=int(args.max_bin), with_v2=bool(args.with_v2),
        horizon=int(args.horizon), state_fusion=bool(args.state_fusion),
        n_train=int(len(fold.xt)), n_window=int(len(fold.xw)),
        runtime_s=float(getattr(fold, "runtime_s", 0.0)),
        gpu_peak_mib=int(getattr(fold, "gpu_peak_mib", 0)),
        state_info=info or {}), indent=2, ensure_ascii=False), encoding="utf8")


def load_checkpoint(path, meta_path, fold, args):
    if not (path.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    expected = dict(name=fold.name, origin=str(fold.origin.date()),
                    seeds=list(args.seeds), trees=int(args.trees),
                    depth=int(args.depth), max_bin=int(args.max_bin),
                    with_v2=bool(args.with_v2), horizon=int(args.horizon),
                    state_fusion=bool(args.state_fusion))
    if any(meta.get(k) != v for k, v in expected.items()):
        return None
    if meta.get("n_train") != len(fold.xt):
        return None
    data = np.load(path, allow_pickle=False)
    preds = {}
    for cfg in CONFIGS:
        ckey = config_key(cfg)
        preds[ckey] = {tag: data[f"cfg|{ckey}|{tag}"] for tag in ("p", "s", "l")}
    preds["y"] = data["y"]
    preds["persistence"] = data["persistence"]
    preds["meta"] = dict(group=data["meta_group"],
                         indicator=data["meta_indicator"],
                         date=data["meta_date"])
    probs = {}
    if args.state_fusion:
        for scale, floor in STATE_VARIANTS:
            key = f"st|{scale}|{floor}"
            if key in data:
                probs[(scale, floor)] = data[key]
    fold.runtime_s = meta.get("runtime_s", 0.0)
    fold.gpu_peak_mib = meta.get("gpu_peak_mib", 0)
    return preds, probs, meta.get("state_info", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="./runs_v3_nested")
    ap.add_argument("--folds", default=None,
                    help="comma list name:origin, default F1/F2/F3")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--seed", type=int, default=42,
                    help="seed for the hazard model")
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--max-bin", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-v2-features", action="store_true")
    ap.add_argument("--state-fusion", action="store_true",
                    help="also evaluate hazard/HSMM P(short) fusion weights")
    ap.add_argument("--state-trees", type=int, default=200)
    ap.add_argument("--reference-no-selftrain", action="store_true",
                    help="also store alpha=0.3 rounds=2 for the old-R4 reference")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.with_v2 = not args.no_v2_features

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "nested_backtest.log"
    log_file = log_path.open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    monitor = GpuMonitor()
    baseline_gpu = monitor.baseline()
    monitor.start()
    t_start = time.time()
    folds = parse_folds(args.folds)
    log(f"nested backtest folds={folds} state_fusion={args.state_fusion} "
        f"device={args.device}")

    fold_data = {}
    fold_preds = {}
    state_probs = {}
    state_info = {}
    for name, origin in folds:
        fold = pipeline.build_fold(args.data_dir, name, origin,
                                   horizon=args.horizon,
                                   with_v2=args.with_v2,
                                   max_rows=args.max_rows)
        log(f"[{name}] origin={fold.origin.date()} "
            f"train={fold.xt.shape} window={fold.xw.shape} "
            f"scenes={fold.scene_check['scenes']} "
            f"gap=({fold.scene_check['min_gap']},{fold.scene_check['max_gap']}) "
            f"max_target={fold.scene_check['max_target']}")
        preds = None
        probs = {}
        info = {}
        ckpt_npz, ckpt_json = checkpoint_paths(work, name)
        loaded = load_checkpoint(ckpt_npz, ckpt_json, fold, args)
        if loaded is not None:
            preds, probs, info = loaded
            log(f"[{name}] loaded checkpoint "
                f"(runtime {fold.runtime_s:.0f}s, gpu_peak {fold.gpu_peak_mib})")
        else:
            preds = fit_configs_for_fold(fold, args, monitor, log)
            if args.state_fusion:
                model, probs, info = build_state_probabilities(fold, args, log)
            # window labels are attached only for scoring/checkpointing; they
            # never enter features, fitting or selection.
            preds["y"] = fold.yw
            preds["persistence"] = persistence_predictions(fold)
            preds["meta"] = fold.window_meta()
            save_checkpoint(ckpt_npz, ckpt_json, fold, preds, probs, info,
                            args)
            log(f"[{name}] checkpoint saved")
        fold_data[name] = fold
        fold_preds[name] = preds
        state_probs[name] = probs
        state_info[name] = info

    fusion_weights = FUSION_WEIGHTS if args.state_fusion else (0.0,)
    results = []
    selection_tables = []
    ablation_rows = []
    for i, (name, _origin) in enumerate(folds):
        inner = [f[0] for f in folds[:i]]
        if inner:
            best, table = select_on_inner(
                inner, fold_preds, state_probs, CONFIGS,
                fusion_weights, log)
            table.insert(0, "outer", name)
            selection_tables.append(table)
        else:
            # no historical fold exists: report a fixed, pre-registered
            # default; nothing is selected on this window.
            best = dict(config="a0_r0", alpha=0.0, rounds=0,
                        pseudo_thr=0.0, fusion_w=0.0, variant=None,
                        state_variant="None",
                        mean_inner=float("nan"), worst_inner=float("nan"))
            log(f"[{name}] no inner folds; fixed default config a0_r0 "
                f"with decision {DEFAULT_DECISION}")
        out, p_eval = evaluate_outer(name, fold_data[name], fold_preds,
                                     state_probs, best, best["fusion_w"],
                                     best.get("variant"), inner, log)
        out["selection_scope"] = ("inner:" + ",".join(inner)) if inner \
            else "unselected_default_decision"
        results.append(out)
        # Persist the inner-selected decision (config + fusion) for reuse by
        # the final pipeline; never selected on this outer window's labels.
        dec_dir = work / "decisions"
        dec_dir.mkdir(exist_ok=True)
        best_record = dict(
            fold=name, origin=str(fold_data[name].origin.date()),
            config=best.get("config", "a0_r0"),
            alpha=best.get("alpha", 0.0), rounds=best.get("rounds", 0),
            pseudo_thr=best.get("pseudo_thr", 0.0),
            fusion_w=best.get("fusion_w", 0.0),
            state_variant=best.get("state_variant", "None"),
            decision=out["decision"], selection_scope=out["selection_scope"],
            inner=inner)
        (dec_dir / f"outer_{name}.json").write_text(json.dumps(
            best_record, indent=2, ensure_ascii=False), encoding="utf8")
        (dec_dir / "final_decision.json").write_text(json.dumps(
            best_record, indent=2, ensure_ascii=False), encoding="utf8")
        # per-config outer diagnostic: decision chosen on inner folds only,
        # for every self-training candidate (control-variable ablation table).
        for cfg in CONFIGS:
            ckey = config_key(cfg)
            if inner:
                y_sel, p_sel, s_sel, l_sel = [], [], [], []
                for k in inner:
                    kp = fold_preds[k][ckey]
                    y_sel.append(fold_preds[k]["y"])
                    p_sel.append(kp["p"])
                    s_sel.append(kp["s"])
                    l_sel.append(kp["l"])
                dec = select_threshold_decision(
                    np.concatenate(y_sel), np.concatenate(p_sel),
                    np.concatenate(s_sel), np.concatenate(l_sel))
            else:
                dec = dict(DEFAULT_DECISION)
            values = apply_decision(fold_preds[name][ckey]["p"],
                                    fold_preds[name][ckey]["s"],
                                    fold_preds[name][ckey]["l"], dec)
            met = official_score(fold_preds[name]["y"], values)
            ablation_rows.append(dict(
                fold=name, config=ckey, alpha=cfg["alpha"],
                rounds=cfg["rounds"], pseudo_thr=cfg["pseudo_thr"],
                decision_thr=dec["threshold"], decision_long=dec["long_value"],
                score=met["score"], segment_accuracy=met["segment_accuracy"],
                short_mae=met["short_mae"], long_mae=met["long_mae"],
                selection_scope=("inner:" + ",".join(inner)) if inner
                else "default_decision"))
        # keep per-row diagnostics for post-hoc error analysis
        ckey = config_key(best)
        base_state = state_probs.get(name, {}).get((1.0, 0.0))
        np.savez_compressed(
            work / f"outer_{name}_preds.npz",
            y=fold_preds[name]["y"], p=fold_preds[name][ckey]["p"],
            s=fold_preds[name][ckey]["s"], l=fold_preds[name][ckey]["l"],
            p_state=base_state if base_state is not None else np.zeros(0),
            p_eval=p_eval,
            group=fold_preds[name]["meta"]["group"],
            indicator=fold_preds[name]["meta"]["indicator"],
            date=fold_preds[name]["meta"]["date"])

    monitor.stop()
    summary = pd.DataFrame([{k: v for k, v in r.items()
                             if k not in ("strata", "decision")}
                            for r in results])
    summary.to_csv(work / "nested_summary.csv", index=False)
    pd.concat(selection_tables).to_csv(work / "selection_table.csv",
                                       index=False)
    ablation = pd.DataFrame(ablation_rows)
    ablation.to_csv(work / "ablation_table.csv", index=False)
    report = dict(
        protocol=dict(
            folds=[dict(name=n, origin=str(fold_data[n].origin.date()),
                        n_train=int(len(fold_data[n].xt)),
                        n_window=int(len(fold_data[n].xw)),
                        inner=[f[0] for f in folds[:i]])
                   for i, (n, _o) in enumerate(folds)],
            configs=[config_key(c) for c in CONFIGS],
            fusion_weights=list(fusion_weights),
            state_variants=[str(v) for v in STATE_VARIANTS],
            selection="leave-one-inner-out threshold; mean then worst; "
                      "tie prefers lower alpha/rounds/pseudo_thr/w",
        ),
        results=results,
        ablation=ablation_rows,
        state_info=state_info,
        environment=dict(
            python=platform.python_version(),
            xgboost=_xgboost_version(), at=time.strftime("%F %T"),
            gpu_baseline_mib=baseline_gpu,
            gpu_peak_mib=monitor.peak,
            total_runtime_s=round(time.time() - t_start, 1),
        ),
    )
    out = Path(args.out) if args.out else work / "nested_results.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=float), encoding="utf8")
    log(f"wrote {out} in {report['environment']['total_runtime_s']}s; "
        f"GPU peak {monitor.peak} MiB (baseline {baseline_gpu})")
    print(summary[["fold", "config", "fusion_w", "score",
                   "segment_accuracy", "short_mae", "long_mae"]].to_string())


def _xgboost_version():
    try:
        import xgboost as xgb
        return f"{xgb.__version__} cuda={xgb.build_info().get('USE_CUDA')}"
    except Exception as exc:  # pragma: no cover
        return f"unavailable: {exc}"


if __name__ == "__main__":
    main()
