"""Label-mechanism replication search (R7-B follow-up).

The A-leaderboard screenshot shows other teams reach 74-76 on the same
window, so the discriminative information exists in the data; the open
question is how ``OPTIMAL_LAG_DAYS`` is generated. This probe searches a
grid of canonical "optimal lag" definitions computed from the raw series:

    injection channel   INJ_VOL_DAILY, STEAM_INJ_PRES
    production channel  the row's PROD_INDICATOR (all five)
    transform           levels, first differences
    window              45 / 90 / 180 days
    alignment           trailing (causal) and centered (diagnostic only)
    lag                 0..45, Pearson correlation argmax

Each definition is scored against the dense-period labels (2026-01/02) by
segment accuracy / within-3 hit / exact match, plus the same metrics on the
F1/F2/F3 windows for the best causal definitions. Centered windows use
future observations and are labelled diagnostic-only: they answer whether
the label definition itself looks "post-hoc" rather than causal.

Usage:
    python -m v3.lag_definition_search --data-dir ./data \\
        --out runs_v3_nested/lag_search
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import _group_daily, read_dataset

FOLDS = ("F1", "F2", "F3")
ORIGINS = {"F1": "2025-05-28", "F2": "2025-08-28", "F3": "2025-11-28"}
DENSE_START = "2026-01-01"
MAX_LAG = 45
GRID = [
    dict(inj="INJ_VOL_DAILY", transform="levels", window=45, center=False),
    dict(inj="INJ_VOL_DAILY", transform="levels", window=90, center=False),
    dict(inj="INJ_VOL_DAILY", transform="levels", window=180, center=False),
    dict(inj="INJ_VOL_DAILY", transform="diff", window=45, center=False),
    dict(inj="INJ_VOL_DAILY", transform="diff", window=90, center=False),
    dict(inj="INJ_VOL_DAILY", transform="diff", window=180, center=False),
    dict(inj="STEAM_INJ_PRES", transform="levels", window=90, center=False),
    dict(inj="STEAM_INJ_PRES", transform="diff", window=90, center=False),
    dict(inj="INJ_VOL_DAILY", transform="levels", window=90, center=True),
    dict(inj="INJ_VOL_DAILY", transform="diff", window=90, center=True),
    dict(inj="INJ_VOL_DAILY", transform="levels", window=180, center=True),
    dict(inj="STEAM_INJ_PRES", transform="levels", window=90, center=True),
]


def rolling_corr_lags(v, p, window, center):
    """DataFrame (dates x lags) of rolling Pearson correlations."""
    lags = list(range(MAX_LAG + 1))
    v = v.astype(float)
    p = p.astype(float)
    v_lag = pd.DataFrame({lag: v.shift(lag) for lag in lags})
    min_periods = max(20, window // 3)

    def roll(df):
        return df.rolling(window, min_periods=min_periods, center=center)

    mv = roll(v_lag).mean()
    mp = roll(p).mean()
    mvp = roll(v_lag.mul(p, axis=0)).mean()
    mv2 = roll(v_lag.pow(2)).mean()
    mp2 = roll(p.pow(2)).mean()
    cov = mvp.sub(mv.mul(mp, axis=0))
    den = np.sqrt(mv2.sub(mv.pow(2)).mul(mp2.sub(mp.pow(2)), axis=0))
    return cov.div(den)


def lag_predictions(ds, rows, combo, ia, pa):
    """argmax-lag predictions for the given rows under one grid combo."""
    pred = np.full(len(rows), -1, dtype=int)
    rows = rows.copy()
    rows["PROD_DATE"] = pd.to_datetime(rows.PROD_DATE).dt.normalize()
    idx_by_key = {}
    for i, (g, m) in enumerate(zip(rows.WELL_GROUP_NAME, rows.PROD_INDICATOR)):
        idx_by_key.setdefault((g, m), []).append(i)
    for (g, m), idxs in idx_by_key.items():
        try:
            v = ia.loc[g, combo["inj"]]
        except KeyError:
            continue
        try:
            p = pa.loc[g, m]
        except KeyError:
            continue
        grid = pd.date_range(min(v.index.min(), p.index.min()),
                             max(v.index.max(), p.index.max()), freq="D")
        v = v.reindex(grid)
        p = p.reindex(grid)
        if combo["transform"] == "diff":
            v = v.diff()
            p = p.diff()
        corr = rolling_corr_lags(v, p, combo["window"], combo["center"])
        sel = corr.reindex(pd.DatetimeIndex(rows.PROD_DATE.to_numpy()[idxs]))
        vals = sel.to_numpy(dtype=float)
        valid = np.isfinite(vals).any(axis=1)
        safe = np.where(np.isfinite(vals), vals, -np.inf)
        for k, i in enumerate(idxs):
            if valid[k]:
                pred[i] = int(np.argmax(safe[k]))
    return pred


def score_predictions(y, pred):
    valid = pred >= 0
    if not valid.any():
        return dict(rows=0)
    yv = y[valid]
    pv = pred[valid]
    return dict(
        rows=int(valid.sum()),
        segment_accuracy=round(float(np.mean((pv <= 3) == (yv <= 3))), 4),
        within3=round(float(np.mean(np.abs(pv - yv) <= 3)), 4),
        exact=round(float(np.mean(pv == yv)), 4),
        short_rate_true=round(float(np.mean(yv <= 3)), 4),
        short_rate_hat=round(float(np.mean(pv <= 3)), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="runs_v3_nested/lag_search")
    args = ap.parse_args()
    ds = read_dataset(args.data_dir, need_test=True)
    labels = ds["labels"]
    ia, pa = _group_daily(ds)
    dense = labels[labels.PROD_DATE >= DENSE_START].copy()
    dense = dense[["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE",
                   "OPTIMAL_LAG_DAYS"]]
    y_dense = dense.OPTIMAL_LAG_DAYS.to_numpy(int)
    results = []
    for combo in GRID:
        pred = lag_predictions(ds, dense, combo, ia, pa)
        metrics = score_predictions(y_dense, pred)
        results.append(dict(combo=combo, **metrics))
        print(f"[search] {combo} -> acc={metrics.get('segment_accuracy')} "
              f"w3={metrics.get('within3')} exact={metrics.get('exact')}",
              flush=True)
    results.sort(key=lambda r: -r.get("segment_accuracy", 0))
    windows = {}
    best_causal = [r for r in results if not r["combo"]["center"]][:3]
    for fold, origin in ORIGINS.items():
        o = pd.Timestamp(origin)
        w = labels[(labels.PROD_DATE > o)
                   & (labels.PROD_DATE <= o + pd.Timedelta(days=92))].copy()
        w = w[["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE",
               "OPTIMAL_LAG_DAYS"]].reset_index(drop=True)
        y_w = w.OPTIMAL_LAG_DAYS.to_numpy(int)
        windows[fold] = {}
        for r in best_causal:
            pred = lag_predictions(ds, w, r["combo"], ia, pa)
            windows[fold][str(r["combo"])] = score_predictions(y_w, pred)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(date=pd.Timestamp.now().strftime("%F %T"),
                  dense_start=DENSE_START, results=results,
                  windows=windows)
    (out / "lag_search.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float),
        encoding="utf8")
    lines = ["# 标签生成机制复现搜索（密集期 2026-01/02）", "",
             "| 定义（注入通道/变换/窗口/对齐） | 分段准确率 | ±3 | 精确 | "
             "短段占比(真/估) |", "|---|---|---|---|---|"]
    for r in results:
        c = r["combo"]
        label = (f"{c['inj']}/{c['transform']}/{c['window']}d/"
                 f"{'centered' if c['center'] else 'trailing'}")
        lines.append(f"| {label} | {r.get('segment_accuracy')} | "
                     f"{r.get('within3')} | {r.get('exact')} | "
                     f"{r.get('short_rate_true')}/{r.get('short_rate_hat')} |")
    lines += ["", "（centered=对称窗，使用未来观测，仅诊断标签定义是否事后"
              "性质；trailing=因果可用。）", "",
              "## 最佳因果定义在 F1/F2/F3 窗口", ""]
    for fold, res in windows.items():
        for name, m in res.items():
            lines.append(f"- {fold} {name}: acc={m.get('segment_accuracy')} "
                         f"±3={m.get('within3')}")
    (out / "lag_search.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines[:18]), flush=True)


if __name__ == "__main__":
    main()
