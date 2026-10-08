"""E1: decision-layer study on the two chronological windows.

Fits the 3-head baseline model (+4-class short head) once per window, then
evaluates many decision strategies. Decision parameters are selected on the
calibration window only; the audit window is report-only (honesty rule).

Run:  python experiments/exp1_decision.py [--threads 16] [--trees 450]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from scoring import official_score, select_decision  # noqa: E402

CACHE = lib.CACHE_DIR


def signals_cached(ds, use_extra=True):
    tag = "signals_extra" if use_extra else "signals_base"
    path = CACHE / f"{tag}.parquet"
    if path.exists():
        lib.log(f"loading cached {path.name}")
        return pd.read_parquet(path)
    t0 = time.time()
    base = lib.build_signals(ds)
    lib.log(f"base signals built in {time.time()-t0:.0f}s, shape={base.shape}")
    if use_extra:
        t0 = time.time()
        sig = lib.build_extra_signals(ds, base=base)
        lib.log(f"extra signals built in {time.time()-t0:.0f}s, shape={sig.shape}")
    else:
        sig = base
    sig.to_parquet(path)
    return sig


def fit_full(x, y, trees, threads, seeds, sample_weight=None, params=None):
    """3-head model + 4-class short classifier + long median head."""
    from lightgbm import LGBMClassifier, LGBMRegressor
    y = np.asarray(y, int)
    cls = (y <= 3).astype(int)
    common = dict(n_estimators=trees, learning_rate=0.035, num_leaves=23,
                  min_child_samples=30, colsample_bytree=0.85, subsample=0.85,
                  subsample_freq=1, reg_lambda=8.0, verbosity=-1, n_jobs=threads)
    if params:
        common.update(params)
    members = []
    for seed in seeds:
        options = dict(common, random_state=int(seed))
        clf = LGBMClassifier(objective="binary", **options)
        c4 = LGBMClassifier(objective="multiclass", num_class=4, **options)
        sh = LGBMRegressor(objective="regression_l1", **options)
        lo = LGBMRegressor(objective="regression_l1", **options)
        w = sample_weight
        clf.fit(x, cls, sample_weight=w)
        s_idx = np.flatnonzero(cls == 1)
        l_idx = np.flatnonzero(cls == 0)
        c4.fit(x.iloc[s_idx], y[s_idx], sample_weight=None if w is None else w[s_idx])
        sh.fit(x.iloc[s_idx], y[s_idx], sample_weight=None if w is None else w[s_idx])
        lo.fit(x.iloc[l_idx], y[l_idx], sample_weight=None if w is None else w[l_idx])
        members.append(dict(clf=clf, c4=c4, short=sh, long=lo))
    return dict(members=members, features=list(x.columns))


def predict_full(bundle, x):
    x = x.reindex(columns=bundle["features"], fill_value=-999)
    P, S4, S, L = [], [], [], []
    for m in bundle["members"]:
        P.append(m["clf"].predict_proba(x)[:, 1])
        S4.append(m["c4"].predict_proba(x))
        S.append(m["short"].predict(x))
        L.append(m["long"].predict(x))
    return (np.clip(np.mean(P, 0), 1e-4, 1 - 1e-4),
            np.mean(S4, 0),
            np.clip(np.mean(S, 0), 0, 3),
            np.clip(np.mean(L, 0), 4, 45))


def strategies(y, p, s4, s, l, short_prior):
    """Return dict name -> predictions array."""
    out = {}
    out["all_1"] = np.ones(len(y), dtype=int)
    # current pipeline decision with calibration-selected params done by caller
    # simple threshold families
    mode_short = int(np.argmax(short_prior))
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        pred = np.where(p >= thr, np.rint(s).astype(int), np.rint(l).astype(int))
        out[f"thr{thr:.1f}_round"] = np.clip(pred, 0, 45)
        pred2 = np.where(p >= thr, mode_short, np.rint(l).astype(int))
        out[f"thr{thr:.1f}_mode{mode_short}"] = np.clip(pred2, 0, 45)
    # exact-utility decision
    pred = lib.exact_expected_utility(p, s4, l)
    out["exact_utility"] = pred
    # exact-utility with mode-hedged long (replace mu_long by fixed median)
    return out


def evaluate(y, pred):
    m = official_score(y, pred)
    return {k: round(float(v), 4) for k, v in m.items() if k in
            ("score", "segment_accuracy", "short_mae", "long_mae", "short_points", "long_points")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--trees", type=int, default=450)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52])
    ap.add_argument("--max-rows", type=int, default=170000)
    ap.add_argument("--stride", type=int, default=21)
    ap.add_argument("--extra", action="store_true", default=True)
    ap.add_argument("--no-extra", dest="extra", action="store_false")
    ap.add_argument("--tag", default="e1")
    args = ap.parse_args()

    ds = lib.load_dataset()
    signals = signals_cached(ds, use_extra=args.extra)
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    windows = [("calibration", end - pd.Timedelta(days=2 * 92)),
               ("audit", end - pd.Timedelta(days=92))]
    rows = []
    for label, origin in windows:
        t0 = time.time()
        historic = labels[labels.PROD_DATE <= origin].copy()
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=92))].copy()
        qtrain = lib.training_queries(historic, origin, 92, args.max_rows, stride=args.stride)
        xt = lib.feature_matrix(qtrain, signals, historic)
        bundle = fit_full(xt, qtrain.OPTIMAL_LAG_DAYS.values, args.trees,
                          args.threads, tuple(args.seeds))
        qv = hold.copy()
        qv["origin"] = origin
        xv = lib.feature_matrix(qv, signals, historic, bundle["features"])
        y = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
        p, s4, s, l = predict_full(bundle, xv)
        lib.log(f"{label}: fit+eval in {time.time()-t0:.0f}s, n={len(y)}")
        prior = lib.short_distribution(historic.OPTIMAL_LAG_DAYS.values)
        results = strategies(y, p, s4, s, l, prior)
        # pipeline decision params only selected on calibration
        for name, pred in results.items():
            rows.append(dict(tag=args.tag, window=label, n=len(y), strategy=name,
                             **evaluate(y, pred)))
        # save raw heads for later analysis
        np.savez(CACHE / f"{args.tag}_{label}_heads.npz", y=y, p=p, s4=s4, s=s, l=l,
                 dates=hold.PROD_DATE.values.astype("datetime64[D]"),
                 groups=hold.WELL_GROUP_NAME.values, inds=hold.PROD_INDICATOR.values)
    df = pd.DataFrame(rows)
    out = CACHE / f"exp_{args.tag}.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    lib.log(f"saved {out}")


if __name__ == "__main__":
    main()
