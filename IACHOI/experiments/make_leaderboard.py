"""Aggregate every experiment result into experiments/leaderboard_local.csv.

Sources:
  experiments/cache/exp_*.csv   (E1/E4/E5/E6/E7/E8 threshold sweeps)
  runs*/backtest.csv            (full pipeline chronological backtests)
Only aggregate metrics are stored; no competition rows or labels.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
rows = []

for path in sorted(glob.glob(str(HERE / "cache" / "exp_*.csv"))):
    try:
        df = pd.read_csv(path)
    except Exception:
        continue
    if not {"tag", "window"}.issubset(df.columns):
        continue
    for (tag, window), g in df.groupby(["tag", "window"]):
        if "acc" in g.columns:
            acc = g["acc"]
        elif "segment_accuracy" in g.columns:
            acc = g["segment_accuracy"]
        else:
            acc = pd.Series([float("nan")] * len(g))
        g = g.assign(_acc=acc)
        best = g.loc[g.score.idxmax()]
        rows.append(dict(
            source=Path(path).name, experiment=tag, window=window,
            strategy=f"threshold+const_long (thr={best.get('thr')})",
            score=round(float(best["score"]), 3),
            segment_accuracy=round(float(best["_acc"]), 4),
            short_mae=round(float(best.get("short_mae", float("nan"))), 3),
            long_mae=round(float(best.get("long_mae", float("nan"))), 3),
            n=int(best.get("n", 0)),
            note="best threshold per window (diagnostic upper bound)",
        ))

# full-pipeline backtests
for bt in sorted(glob.glob(str(ROOT / "runs*" / "backtest.csv"))):
    df = pd.read_csv(bt)
    for _, r in df.iterrows():
        rows.append(dict(
            source=Path(bt).parent.name + "/backtest.csv", experiment="pipeline",
            window=r.get("window"), strategy=r.get("strategy"),
            score=round(float(r["score"]), 3),
            segment_accuracy=round(float(r["segment_accuracy"]), 4),
            short_mae=round(float(r["short_mae"]), 3),
            long_mae=round(float(r["long_mae"]), 3),
            n=int(r["n"]), note="chronological forward backtest (report/audit protocol)",
        ))

out = pd.DataFrame(rows)
out = out.sort_values(["window", "score"], ascending=[True, False])
dest = HERE / "leaderboard_local.csv"
out.to_csv(dest, index=False)
print(out.to_string(index=False))
print(f"\nsaved {dest} ({len(out)} rows)")
