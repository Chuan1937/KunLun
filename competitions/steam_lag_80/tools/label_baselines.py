"""Offline future-window baselines on official training labels.

These baselines are diagnostic only, NEVER a substitute for the LightGBM model.
Uses nothing newer than the chosen forecast origin as feature labels.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import read_csv
from scoring import official_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--origin", default="2025-11-28")
    ap.add_argument("--days", type=int, default=92)
    args = ap.parse_args()
    df = read_csv(Path(args.data_dir) / "train" / "optimal_lag_days.csv")
    df["PROD_DATE"] = pd.to_datetime(df["PROD_DATE"]).dt.normalize()
    origin = pd.Timestamp(args.origin)
    train = df[df.PROD_DATE <= origin].sort_values("PROD_DATE")
    hold = df[(df.PROD_DATE > origin) &
              (df.PROD_DATE <= origin + pd.Timedelta(days=args.days))].copy()
    if train.empty or hold.empty:
        raise ValueError("Insufficient examples in the chosen window")
    keys = ["WELL_GROUP_NAME", "INJ_INDICATOR", "PROD_INDICATOR"]
    y = hold["OPTIMAL_LAG_DAYS"].to_numpy(dtype=int)
    known = train.groupby(keys)["OPTIMAL_LAG_DAYS"]
    aggregates = {
        "last_seen": known.last(),
        "historical_median": known.median(),
        "historical_mode": known.agg(lambda s: s.mode().iloc[0]),
    }
    signals = {"always_1": np.ones(len(hold), dtype=int)}
    for label, agg in aggregates.items():
        vals = hold.set_index(keys).index.map(agg)
        signals[label] = np.clip(np.rint(pd.Series(vals).fillna(1)), 0, 45).astype(int)
    print(f"origin={origin.date()}, n_train={len(train)}, "
          f"n_hold={len(hold)}, groups_hold={hold.WELL_GROUP_NAME.nunique()}")
    for name, preds in signals.items():
        scores = official_score(y, np.asarray(preds, int))
        print(f"{name:20s}", {k: round(float(v), 4)
                                 for k, v in scores.items()
                                 if k in ("score", "segment_accuracy",
                                          "short_mae", "long_mae")})


if __name__ == "__main__":
    main()
