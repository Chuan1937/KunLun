"""E4: training-set strategy study.

Compares on three chronological windows:
  W1 cal      origin 2025-08-28, horizon 92
  W2 audit    origin 2025-11-28, horizon 92
  W3 recent46 origin 2026-01-13, horizon 46 (A-board-like length)

Strategies (--policy):
  uniform   : all origins, uniform weights (current pipeline)
  recent    : same scenes, exponential recency weight on target date
  dense     : drop targets before 2025-07-01
  dense_rec : dense + recency weights
Feature options (--features): base | extra (default) | extra_group

Decision eval: threshold sweep, constant long value 6; short value = rounded
short-head regression (clipped 0..3). Reports full curve per window.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from scoring import official_score  # noqa: E402


def scene_weights(target_dates, until, halflife):
    age = (pd.Timestamp(until) - pd.to_datetime(target_dates)).dt.days.to_numpy(float)
    return np.exp(-age / halflife)


def load_signals(ds, features):
    """Load or build the requested signal cache."""
    if features == "extra_v2":
        path = lib.CACHE_DIR / "signals_extra_v2.parquet"
        if path.exists():
            return pd.read_parquet(path)
        base = lib.build_signals(ds)
        v1 = lib.build_extra_signals(ds, base=base)
        lib.log("building v2 signals from v1 extras...")
        v2 = lib.build_extra_signals_v2(ds, base, v1)
        v2.to_parquet(path)
        return v2
    name = "signals_base.parquet" if features == "base" else "signals_extra.parquet"
    path = lib.CACHE_DIR / name
    if path.exists():
        return pd.read_parquet(path)
    base = lib.build_signals(ds)
    if features == "base":
        base.to_parquet(path)
        return base
    sig = lib.build_extra_signals(ds, base=base)
    sig.to_parquet(path)
    return sig


def build_scenes(historic, origin, args):
    q = lib.training_queries(historic, origin, 92, args.max_rows, stride=args.stride)
    if args.policy in ("dense", "dense_rec") and args.dense_start:
        q = q.loc[q.PROD_DATE >= pd.Timestamp(args.dense_start)].copy()
    w = None
    if args.policy in ("recent", "dense_rec"):
        w = scene_weights(q.PROD_DATE, origin, args.halflife)
        w = w / w.max()
    return q, w


def matrix_for(queries, labels, sig, group_code=False, names=None):
    """Feature matrix with optional stable group encoding (no leakage)."""
    x = lib.feature_matrix(queries, sig, labels, names)
    if group_code:
        codes = [int.from_bytes(hashlib.blake2s(str(g).encode(), digest_size=4).digest(),
                                "little") % 100000 for g in queries.WELL_GROUP_NAME]
        x["group_code"] = codes
        if names is not None:
            x = x[names]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="uniform",
                    choices=["uniform", "recent", "dense", "dense_rec"])
    ap.add_argument("--features", default="extra", choices=["base", "extra", "extra_v2"])
    ap.add_argument("--group-code", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--max-rows", type=int, default=150000)
    ap.add_argument("--stride", type=int, default=21)
    ap.add_argument("--halflife", type=float, default=60.0)
    ap.add_argument("--dense-start", default="2025-07-01")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"e4_{args.policy}_{args.features}"

    ds = lib.load_dataset()
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    windows = [("cal", end - pd.Timedelta(days=2 * 92), 92),
               ("audit", end - pd.Timedelta(days=92), 92),
               ("recent46", end - pd.Timedelta(days=46), 46)]

    base_sig = load_signals(ds, args.features)

    def matrix(qq, hist, names=None):
        return matrix_for(qq, hist, base_sig, group_code=args.group_code, names=names)

    rows = []
    for name, origin, horizon in windows:
        t0 = time.time()
        historic = labels[labels.PROD_DATE <= origin].copy()
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=horizon))].copy()
        q, w = build_scenes(historic, origin, args)
        xt = matrix(q, historic)
        from exp1_decision import fit_full, predict_full
        bundle = fit_full(xt, q.OPTIMAL_LAG_DAYS.values, args.trees, args.threads,
                          tuple(args.seeds), sample_weight=w)
        qv = hold.copy()
        qv["origin"] = origin
        xv = matrix(qv, historic, bundle["features"])
        y = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
        p, s4, s, l = predict_full(bundle, xv)
        lib.log(f"{name}: n_train={len(q)} n_hold={len(y)} fit+eval {time.time()-t0:.0f}s")
        np.savez(lib.CACHE_DIR / f"{tag}_{name}_heads.npz", y=y, p=p, s4=s4, s=s, l=l,
                 dates=hold.PROD_DATE.values.astype("datetime64[D]"),
                 groups=hold.WELL_GROUP_NAME.values, inds=hold.PROD_INDICATOR.values)
        for thr in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
            pred = np.where(p >= thr, np.rint(s).clip(0, 3), 6).astype(int)
            m = official_score(y, pred)
            rows.append(dict(tag=tag, window=name, thr=thr, score=round(m["score"], 3),
                             acc=round(m["segment_accuracy"], 4),
                             short_mae=round(float(m["short_mae"]), 3),
                             long_mae=round(float(m["long_mae"]), 3),
                             n=len(y)))
    df = pd.DataFrame(rows)
    df.to_csv(lib.CACHE_DIR / f"exp_{tag}.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
