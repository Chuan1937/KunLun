"""Well-pair lag structure probe (R7 follow-up: group aggregation vs pairs).

The label is named "injection-production connectivity lag"; group-level
aggregation (summing injector volumes and producer metrics per group) may
destroy the well-pair structure the mechanism actually uses. This probe
computes, for every injector x producer well pair inside a group, the
trailing rolling cross-correlation argmax lag (lags 0..45) per date, then
aggregates pairs back to the group x metric x date level in several ways
(median / mode / strength-weighted median / strongest pair) and scores each
aggregation against the dense-period labels.

All computations are causal (trailing windows only); the group-level
aggregation baseline uses the same estimator family.

Usage:
    python -m v3.well_pair_probe --data-dir ./data \\
        --out runs_v3_nested/well_pairs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import _group_daily, read_dataset
from v3.lag_definition_search import (DENSE_START, lag_predictions,
                                      rolling_corr_lags, score_predictions)

MAX_LAG = 45
PROD_METRICS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
                "MAX_TUBING_PRES")


def _well_daily(ds, group, well, column, side):
    sub = ds["inj"] if side == "inj" else ds["prod"]
    s = sub[(sub.WELL_GROUP_NAME == group) & (sub.WELL_NAME == well)]
    if s.empty:
        return None
    return s.groupby("PROD_DATE")[column].mean().sort_index()


def pair_argmax(ds, group, iw, pw, metric, window, transform):
    """Per-date argmax lag and strength for one injector-producer pair."""
    v = _well_daily(ds, group, iw, "INJ_VOL_DAILY", "inj")
    p = _well_daily(ds, group, pw, metric, "prod")
    if v is None or p is None:
        return None
    grid = pd.date_range(min(v.index.min(), p.index.min()),
                         max(v.index.max(), p.index.max()), freq="D")
    v = v.reindex(grid).astype(float)
    p = p.reindex(grid).astype(float)
    if transform == "diff":
        v = v.diff()
        p = p.diff()
    if p.notna().sum() < 40 or v.notna().sum() < 20:
        return None
    corr = rolling_corr_lags(v, p, window, center=False)
    vals = corr.to_numpy(dtype=float)
    valid = np.isfinite(vals).any(axis=1)
    safe = np.where(np.isfinite(vals), vals, -np.inf)
    lag = np.full(len(vals), -1, dtype=int)
    strength = np.full(len(vals), np.nan)
    if valid.any():
        lag[valid] = np.argmax(safe[valid], axis=1)
        strength[valid] = np.max(safe[valid], axis=1)
    return pd.DataFrame(dict(lag=lag, strength=strength), index=grid)


def _weighted_median(values, weights):
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.median(values))
    return float(v[np.searchsorted(cw, cw[-1] / 2.0)])


def aggregate_pairs(mats, dates):
    """Group x date aggregations from the pair lag matrices."""
    out = {k: np.full(len(dates), -1, dtype=int)
           for k in ("median", "mode", "wmedian", "best")}
    iqr = np.full(len(dates), np.nan)
    for i, d in enumerate(dates):
        lags, strg = [], []
        for m in mats:
            if d in m.index:
                lag = int(m.lag.loc[d])
                if lag >= 0:
                    lags.append(lag)
                    strg.append(float(m.strength.loc[d]))
        if not lags:
            continue
        lags = np.asarray(lags, dtype=float)
        strg = np.asarray(strg, dtype=float)
        out["median"][i] = int(np.median(lags))
        vals, counts = np.unique(lags, return_counts=True)
        out["mode"][i] = int(vals[np.argmax(counts)])
        w = np.clip(strg, 0, None) + 1e-6
        out["wmedian"][i] = int(_weighted_median(lags, w))
        out["best"][i] = int(lags[int(np.argmax(strg))])
        iqr[i] = float(np.percentile(lags, 75) - np.percentile(lags, 25))
    return out, iqr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="runs_v3_nested/well_pairs")
    ap.add_argument("--window", type=int, default=90)
    ap.add_argument("--transform", default="levels",
                    choices=["levels", "diff"])
    args = ap.parse_args()
    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"]
    dense = labels[labels.PROD_DATE >= DENSE_START].copy().reset_index(
        drop=True)
    dense["PROD_DATE"] = pd.to_datetime(dense.PROD_DATE).dt.normalize()
    inj, prod = ds["inj"], ds["prod"]
    report = dict(date=pd.Timestamp.now().strftime("%F %T"), args=vars(args),
                  per_metric={}, group_baseline=None, pair_stats={})
    all_pred = {k: np.full(len(dense), -1, dtype=int)
                for k in ("median", "mode", "wmedian", "best")}
    all_iqr = np.full(len(dense), np.nan)
    n_pairs_total = 0
    for g, grp in dense.groupby("WELL_GROUP_NAME"):
        iws = sorted(inj[inj.WELL_GROUP_NAME == g].WELL_NAME.unique())
        pws = sorted(prod[prod.WELL_GROUP_NAME == g].WELL_NAME.unique())
        if not iws or not pws:
            continue
        for metric in PROD_METRICS:
            sub = grp[grp.PROD_INDICATOR == metric]
            if sub.empty:
                continue
            dates = pd.DatetimeIndex(sorted(sub.PROD_DATE.unique()))
            row_pos = {d: sub.index[sub.PROD_DATE == d].to_numpy()
                       for d in dates}
            mats = []
            for iw in iws:
                for pw in pws:
                    m = pair_argmax(ds, g, iw, pw, metric, args.window,
                                    args.transform)
                    if m is not None and (m.lag >= 0).any():
                        mats.append(m)
            if not mats:
                continue
            n_pairs_total += len(mats)
            agg, iqr = aggregate_pairs(mats, dates)
            for k in all_pred:
                for i, d in enumerate(dates):
                    idx = row_pos[d]
                    if len(idx):
                        all_pred[k][idx] = agg[k][i]
            for i, d in enumerate(dates):
                idx = row_pos[d]
                if len(idx):
                    all_iqr[idx] = iqr[i]
            print(f"[pairs] {g} {metric}: pairs={len(mats)} "
                  f"dates={len(dates)}", flush=True)
    y = dense.OPTIMAL_LAG_DAYS.to_numpy(int)
    for k in all_pred:
        report["per_metric"][k] = score_predictions(y, all_pred[k])
    report["pair_stats"] = dict(
        pairs_used=int(n_pairs_total),
        mean_iqr=round(float(np.nanmean(all_iqr)), 3),
        median_iqr=round(float(np.nanmedian(all_iqr)), 3))
    # group-level aggregation baseline on the same rows
    ia, pa = _group_daily(ds)
    combo = dict(inj="INJ_VOL_DAILY", transform=args.transform,
                 window=args.window, center=False)
    base_pred = lag_predictions(
        ds, dense[["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE",
                   "OPTIMAL_LAG_DAYS"]], combo, ia, pa)
    report["group_baseline"] = score_predictions(y, base_pred)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "well_pairs.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float),
        encoding="utf8")
    lines = ["# 井对滞后结构分析（密集期 2026-01/02）", "",
             f"参数：window={args.window}d transform={args.transform}；"
             f"井对使用 {report['pair_stats']['pairs_used']} 个；"
             f"对间 lag IQR 均值 {report['pair_stats']['mean_iqr']}。", "",
             "| 聚合方式 | 分段准确率 | ±3 | 精确 | 短段(真/估) |",
             "|----------|-----------|-----|------|-------------|"]
    for k, v in report["per_metric"].items():
        lines.append(f"| 井对 {k} | {v.get('segment_accuracy')} | "
                     f"{v.get('within3')} | {v.get('exact')} | "
                     f"{v.get('short_rate_true')}/{v.get('short_rate_hat')} |")
    b = report["group_baseline"]
    lines.append(f"| 组级聚合（基线） | {b.get('segment_accuracy')} | "
                 f"{b.get('within3')} | {b.get('exact')} | "
                 f"{b.get('short_rate_true')}/{b.get('short_rate_hat')} |")
    (out / "well_pairs.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
