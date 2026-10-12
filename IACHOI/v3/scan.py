"""E1b: bidirectional lag-scan GBDT with visual 46-lag profiles.

For every (group, target day, indicator, forecast origin) query we build the
full correlation profile corr(x[j-lag], y[j]) over several windows around the
target day, using provided raw observations up to origin+H when
``--bidirectional`` is set (never any label after origin). The profiles plus
event/history features are fed to the same three-head LightGBM protocol as V2
plus a 46-class posterior head.

python -m v3.scan --data-dir ./data --work-dir runs_scan_causal
python -m v3.scan --data-dir ./data --work-dir runs_scan_bi --bidirectional
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import (read_dataset, attach_history, build_all_signals,
                      assemble, add_cross_label_features)
from scoring import official_score, threshold_decision, select_threshold_decision
from v3.data import (SignalStore, Window, lag_profile_over, INDICATORS,
                     group_hash)

PROFILES = {
    "past": (64, 95),     # t-31 .. t
    "fwd": (96, 140),     # t+1 .. t+45 (visible only in bidirectional mode)
    "sym": (50, 140),     # t-45 .. t+45
    "wide": (45, 140),    # full 46-lag-valid window t-50 .. t+45
    "prev": (45, 62),     # t-50 .. t-33 (one cycle back)
}
LAG_SUMMARY = (0, 1, 2, 3, 4, 7, 14, 21, 28, 35, 44)


def feature_matrix(queries, signals, labels, feature_names=None):
    """Local copy of the V2 feature assembly so the GBDT inference package
    does not depend on run.py (and therefore on LightGBM)."""
    x = assemble(queries, signals, labels)
    if "group_code" in x.columns:
        x["group_code"] = [
            int.from_bytes(hashlib.blake2s(str(g).encode("utf8"),
                           digest_size=4).digest(), "little") % 100000
            for g in queries.WELL_GROUP_NAME
        ]
    x = add_cross_label_features(x, queries, labels)
    if feature_names is not None:
        x = x.reindex(columns=feature_names)
    return x.replace([np.inf, -np.inf], np.nan).fillna(-999.0)


def profile_summary(prof, tag):
    out = {}
    a = np.asarray(prof, np.float64)
    absmax = int(np.argmax(np.abs(a)))
    out[f"{tag}_argmax"] = int(np.argmax(a))
    out[f"{tag}_argmax_abs"] = absmax
    out[f"{tag}_max"] = float(a.max())
    out[f"{tag}_min"] = float(a.min())
    out[f"{tag}_absmax"] = float(np.abs(a).max())
    top = np.sort(np.abs(a))[-3:]
    out[f"{tag}_top3_mean"] = float(top.mean())
    p = np.exp(6.0 * np.abs(a))
    p /= p.sum()
    out[f"{tag}_entropy"] = float(-(p * np.log(p + 1e-12)).sum())
    out[f"{tag}_short_mass"] = float(a[:4].mean() - a[4:].mean())
    for lag in LAG_SUMMARY:
        out[f"{tag}_c{lag}"] = float(a[lag])
    # correlation between long segment profile shape and a decaying pattern
    out[f"{tag}_long_energy"] = float((a[4:] ** 2).mean())
    out[f"{tag}_short_energy"] = float((a[:4] ** 2).mean())
    return out


def event_features(seq):
    """Mask-aware event features from the visible part of the sequence."""
    out = {}
    inj_mask, inj_val = seq[:, 9], seq[:, 0]
    active = (inj_mask > 0) & (inj_val > 0)
    past = active[:96]
    future = active[96:]
    idx = np.flatnonzero(past)
    out["ev_days_since_inj"] = float(95 - idx[-1]) if len(idx) else -1.0
    fidx = np.flatnonzero(future)
    out["ev_days_to_inj"] = float(fidx[0] + 1) if len(fidx) else -1.0
    run = 0
    for k in range(95, -1, -1):
        if past[k]:
            run += 1
        else:
            break
    out["ev_run_len"] = float(run)
    out["ev_active_30"] = float(past[66:].mean())
    out["ev_active_90"] = float(past.mean())
    out["ev_future_active"] = float(future.mean()) if len(future) else 0.0
    out["ev_vol_sum_past30"] = float(np.abs(seq[66:96, 0]).sum())
    out["ev_vol_sum_future45"] = float(np.abs(seq[96:, 0]).sum())
    n_fut = max(int((seq[96:, 9] > 0).sum()), 1)
    out["ev_vol_mean_future45"] = float(np.abs(seq[96:, 0]).sum() / n_fut
                                        if (seq[96:, 9] > 0).any() else 0.0)
    prod_val = seq[:, 4]
    prod_mask = seq[:, 13]
    fut = np.where(prod_mask[96:] > 0, prod_val[96:], -np.inf)
    if np.isfinite(fut).any():
        pos = int(np.argmax(fut))
        out["ev_prod_peak_days"] = float(pos + 1)
        out["ev_prod_peak_val"] = float(fut[pos])
    else:
        out["ev_prod_peak_days"] = -1.0
        out["ev_prod_peak_val"] = 0.0
    pastv = np.where(prod_mask[:96] > 0, prod_val[:96], np.nan)
    with np.errstate(invalid="ignore"):
        out["ev_prod_mean_past30"] = float(np.nanmean(pastv[66:96])) if np.isfinite(pastv[66:96]).any() else 0.0
        out["ev_prod_last"] = float(pastv[95]) if np.isfinite(pastv[95]) else 0.0
    return out


def build_features(queries, store, norm, *, horizon, allow_future,
                   features_spec=("vol", "pres")):
    q = queries.reset_index(drop=True)
    rows = []
    for r in q.itertuples(index=False):
        snap = Window(origin=getattr(r, "origin"), horizon_days=horizon,
                      lookahead=45, allow_future_raw=allow_future)
        indicator = INDICATORS.index(str(r.PROD_INDICATOR))
        seq = store.window(r.WELL_GROUP_NAME, r.PROD_DATE, snap, norm)
        f = event_features(seq)
        for name, (j0, j1) in PROFILES.items():
            for tag, x_col in (("x0", 0), ("x2", 2)) if name in ("past", "sym", "wide") else (("x0", 0),):
                prof = lag_profile_over(seq, indicator, j0, j1, x_col=x_col)
                f.update(profile_summary(prof, f"{name}_{tag}"))
                if name == "sym" and x_col == 0:
                    # short/long routing margin at the peak
                    f["sym_peak_minus_alt"] = float(
                        prof[:4].max() - prof[4:].max()) if np.isfinite(prof).all() else 0.0
        f["indicator_code"] = indicator
        f["group_code"] = group_hash(r.WELL_GROUP_NAME)
        rows.append(f)
    return pd.DataFrame(rows).reset_index(drop=True)


def fit_multiclass(x, y, *, trees, threads, seed):
    from lightgbm import LGBMClassifier
    model = LGBMClassifier(objective="multiclass", num_class=46,
                           n_estimators=trees, learning_rate=0.05,
                           num_leaves=23, min_child_samples=30,
                           colsample_bytree=0.8, subsample=0.85,
                           subsample_freq=1, reg_lambda=8.0, verbosity=-1,
                           n_jobs=threads, random_state=seed)
    model.fit(x, np.asarray(y, int))
    return model


def fit_xgb_heads(x, y, *, trees, threads, seed, device="cuda", depth=5,
                  sample_weight=None, max_bin=None):
    """Same three heads as the V2 protocol, trained on GPU with XGBoost."""
    import xgboost as xgb
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=int)
    cls = (y <= 3).astype(int)
    common = dict(n_estimators=trees, learning_rate=0.05, max_depth=depth,
                  min_child_weight=10, subsample=0.85, colsample_bytree=0.8,
                  reg_lambda=8.0, tree_method="hist", device=device,
                  n_jobs=threads, random_state=int(seed))
    if max_bin is not None:
        common["max_bin"] = int(max_bin)
    clf = xgb.XGBClassifier(objective="binary:logistic", **common)
    sh = xgb.XGBRegressor(objective="reg:absoluteerror", **common)
    lo = xgb.XGBRegressor(objective="reg:absoluteerror", **common)
    clf.fit(x, cls, sample_weight=sample_weight)
    m = cls == 1
    sh.fit(x[m], y[m], sample_weight=None if sample_weight is None
           else sample_weight[m])
    mlo = ~m
    lo.fit(x[mlo], y[mlo], sample_weight=None if sample_weight is None
           else sample_weight[mlo])
    return dict(clf=clf, short=sh, long=lo, features=list(range(x.shape[1])))


def predict_xgb_heads(bundle, x):
    x = np.asarray(x, dtype=np.float32)
    p = bundle["clf"].predict_proba(x)[:, 1]
    s = bundle["short"].predict(x)
    long_pred = bundle["long"].predict(x)
    return (np.clip(p, 0.001, 0.999), np.clip(s, 0, 3),
            np.clip(long_pred, 4, 45))


def fit_xgb_multiclass(x, y, *, trees, threads, seed, device="cuda"):
    import xgboost as xgb
    model = xgb.XGBClassifier(objective="multi:softprob", num_class=46,
                              n_estimators=trees, learning_rate=0.05,
                              max_depth=5, min_child_weight=10,
                              subsample=0.85, colsample_bytree=0.8,
                              reg_lambda=8.0, tree_method="hist",
                              device=device, n_jobs=threads,
                              random_state=int(seed))
    model.fit(np.asarray(x, np.float32), np.asarray(y, int))
    return model


def ablate(args):
    if not getattr(args, "seeds", None):
        args.seeds = [args.seed]
    from run import training_queries, fit_models, predict_heads
    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    results = []
    decisions = {}
    wd = Path(args.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    signals = build_all_signals(ds) if args.with_v2_features else None
    for name, origin in (("calibration", end - pd.Timedelta(days=2*args.horizon)),
                         ("audit", end - pd.Timedelta(days=args.horizon))):
        historical = labels[labels.PROD_DATE <= origin].copy()
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=args.horizon))].copy()
        qtrain = training_queries(historical, origin, args.horizon, args.max_rows)
        qval = hold.copy()
        qval["origin"] = origin
        raw_train = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin],
                                 "prod": ds["prod"][ds["prod"].PROD_DATE <= origin]})
        raw_val = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin + pd.Timedelta(days=args.horizon)],
                               "prod": ds["prod"][ds["prod"].PROD_DATE <= origin + pd.Timedelta(days=args.horizon)]})
        norm = raw_train.normalizer(origin)
        xt = build_features(qtrain, raw_train, norm, horizon=args.horizon,
                            allow_future=args.bidirectional)
        xv = build_features(qval, raw_val, norm, horizon=args.horizon,
                            allow_future=args.bidirectional)
        if args.with_v2_features:
            btr = feature_matrix(qtrain, signals, historical)
            bva = feature_matrix(qval, signals, historical,
                                 feature_names=list(btr.columns))
            xt = pd.concat([btr.reset_index(drop=True),
                            xt.reset_index(drop=True)], axis=1)
            xv = pd.concat([bva.reset_index(drop=True),
                            xv.reset_index(drop=True)], axis=1)
            print(f"[scan] merged V2 feature matrix: {btr.shape[1]} columns",
                  flush=True)
        if getattr(args, "r2_features", False):
            from v3.extra_features import add_r2_features
            xt = add_r2_features(xt, qtrain, historical, ds)
            xv = add_r2_features(xv, qval, historical, ds)
            print(f"[scan] added R2 calendar/dynamics/graph features: "
                  f"{xt.shape[1]} columns", flush=True)
        if getattr(args, "graph2_features", False):
            from v3.extra_features import add_graph2_features
            xt = add_graph2_features(xt, qtrain, historical, ds)
            xv = add_graph2_features(xv, qval, historical, ds)
            print(f"[scan] added graph change-sync features: "
                  f"{xt.shape[1]} columns", flush=True)
        ht = attach_history(qtrain, historical)
        hv = attach_history(qval, historical)
        for src, dst in (("hist_last", "hist_last"), ("hist_mean", "hist_mean"),
                         ("hist_recent_mean", "hist_recent_mean"),
                         ("hist_short_fraction", "hist_short_fraction"),
                         ("hist_recent_short_fraction", "hist_recent_short_fraction"),
                         ("forecast_day", "forecast_day")):
            xt[src] = ht[dst].to_numpy()
            xv[src] = hv[dst].to_numpy()
        y_train = qtrain.OPTIMAL_LAG_DAYS.to_numpy(int)
        y_val = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
        print(f"[scan] {name}: train={len(xt)} val={len(xv)} bidir={args.bidirectional}",
              flush=True)

        # strategy 1: V2-style three heads (GPU XGBoost by default)
        weight = None
        hl = float(getattr(args, "recency_halflife", 0.0) or 0.0)
        if hl > 0:
            age = (origin - pd.to_datetime(qtrain.PROD_DATE)).dt.days.to_numpy(float)
            weight = 0.5 ** (age / hl)
            print(f"[scan] recency weighting halflife={hl} "
                  f"weight range [{weight.min():.2f},{weight.max():.2f}]",
                  flush=True)
        if args.engine == "xgb":
            bundles = [fit_xgb_heads(xt, y_train, trees=args.trees,
                                     threads=args.threads, seed=s,
                                     device=args.device, depth=args.depth,
                                     sample_weight=weight)
                       for s in args.seeds]
            heads = [predict_xgb_heads(b, xv) for b in bundles]
        else:
            bundles = [fit_models(xt, y_train, n_estimators=args.trees,
                                  threads=args.threads, seeds=(s,))
                       for s in args.seeds]
            heads = [predict_heads(b, xv) for b in bundles]
        p = np.mean([h[0] for h in heads], axis=0)
        s = np.mean([h[1] for h in heads], axis=0)
        long_pred = np.mean([h[2] for h in heads], axis=0)
        if name == "calibration":
            decisions["scan3"] = select_threshold_decision(y_val, p, s)
        dec = decisions["scan3"]
        pred = threshold_decision(p, s, dec["threshold"], dec["long_value"])
        results.append(dict(window=name, strategy=f"scan3heads_{args.engine}",
                            origin=str(origin.date()), n=len(y_val),
                            bidirectional=args.bidirectional,
                            **official_score(y_val, pred)))

        # strategy 2: 46-class posterior + expected-utility decision
        if args.engine == "xgb":
            mc = fit_xgb_multiclass(xt, y_train, trees=max(150, args.trees // 2),
                                    threads=args.threads, seed=args.seed,
                                    device=args.device)
        else:
            mc = fit_multiclass(xt, y_train, trees=max(150, args.trees // 2),
                                threads=args.threads, seed=args.seed)
        post = mc.predict_proba(xv)
        from v3.decoder import decide, select_bias
        prior = float((historical.OPTIMAL_LAG_DAYS <= 3).mean())
        if name == "calibration":
            decisions["scan46"] = select_bias(y_val, post, prior, official_score)
        bias = decisions.get("scan46", {}).get("bias", 0.0)
        pred46 = decide(post, prior_short=prior, bias=bias)
        results.append(dict(window=name, strategy="scan46",
                            origin=str(origin.date()), n=len(y_val),
                            bidirectional=args.bidirectional,
                            **official_score(y_val, pred46)))
        for r in results[-2:]:
            print(f"[scan] {r['window']:12s} {r['strategy']:10s} "
                  f"score={r['score']:.3f} acc={r['segment_accuracy']:.3f} "
                  f"mae=({r['short_mae']:.2f},{r['long_mae']:.2f})", flush=True)
        np.savez_compressed(
            wd / f"scan_preds_{name}.npz",
            y=y_val, p_short=p, pred_short=s, pred_long=long_pred,
            posterior=post,
            threshold=dec["threshold"], long_value=dec["long_value"],
            bias=bias, prior=prior,
            group=hold.WELL_GROUP_NAME.to_numpy(),
            date=hold.PROD_DATE.dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
            indicator=hold.PROD_INDICATOR.to_numpy())
    wd = Path(args.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(wd / "scan_ablation.csv", index=False)
    (wd / "scan_decisions.json").write_text(
        json.dumps(decisions, indent=2, default=float), encoding="utf8")
    print("[scan] audit is read-only; thresholds chosen on calibration only",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="./runs_scan")
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--trees", type=int, default=350)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="Multi-seed averaging for the three-head strategy (default: --seed only)")
    ap.add_argument("--engine", choices=["xgb", "lgbm"], default="xgb",
                    help="xgb = XGBoost on GPU; lgbm = the CPU V2 protocol")
    ap.add_argument("--device", default="cuda", help="XGBoost device")
    ap.add_argument("--with-v2-features", action="store_true",
                    help="merge the full causal V2 feature matrix with the scan profiles")
    ap.add_argument("--r2-features", action="store_true",
                    help="add calendar, label-dynamics and graph-neighbour features")
    ap.add_argument("--graph2-features", action="store_true",
                    help="add weighted cross-group label-change synchronisation features")
    ap.add_argument("--recency-halflife", type=float, default=0.0,
                    help="Exponential recency weighting half-life in days for scene targets (0 = off)")
    ablate(ap.parse_args())


if __name__ == "__main__":
    main()
