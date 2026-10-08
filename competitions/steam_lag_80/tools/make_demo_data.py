"""Synthetic IO smoke-test fixture (NOT real competition observations)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./demo_data")
    args = ap.parse_args()
    root = Path(args.dest)
    for split in ("train", "test"):
        (root / split).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261008)
    groups = [f"DEMO_GROUP_{i:02d}" for i in range(5)]
    dates = pd.date_range("2025-03-01", periods=420, freq="D")
    cutoff = pd.Timestamp("2026-02-28")
    injection, production, labels, template, info = [], [], [], [], []
    indicators = ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT",
                  "WH_TEMP", "MAX_TUBING_PRES"]
    for gi, g in enumerate(groups):
        info.extend([
            dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}_I", WELL_PURPOSE="注汽井"),
            dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}_P", WELL_PURPOSE="生产井"),
        ])
        steam = 70 + rng.normal(0, 5, size=len(dates)).cumsum() * .1
        steam = np.maximum(steam, 0)
        for k, day in enumerate(dates):
            injection.append(dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}_I",
                PROD_DATE=day, INJ_VOL_DAILY=steam[k],
                INJ_LIQ_DAILY=steam[k] * .05, WH_TEMP=220 + gi,
                STEAM_INJ_PRES=3.2 + gi * .1))
            prev = steam[max(0, k - 8)]
            response = 2 + prev * .04 + rng.normal(0, .6)
            production.append(dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}_P",
                PROD_DATE=day, LIQ_PROD_DAILY=response * 1.3,
                OIL_PROD_DAILY=response, WATER_CUT=30 + gi,
                WH_TEMP=48 + gi, MAX_TUBING_PRES=2 + gi / 10))
            for indicator in indicators:
                key = dict(WELL_GROUP_NAME=g, PROD_DATE=day,
                           INJ_INDICATOR="INJ_VOL_DAILY",
                           PROD_INDICATOR=indicator)
                if day <= cutoff:
                    lag = [1, 2, 7, 12, 30][gi]
                    lag = int(np.clip(lag + rng.choice([-1, 0, 1]), 0, 45))
                    labels.append(dict(key, OPTIMAL_LAG_DAYS=lag))
                else:
                    template.append(dict(key, OPTIMAL_LAG_DAYS=np.nan))
    df_info = pd.DataFrame(info)
    df_info.to_csv(root / "train" / "well_group_info.csv", index=False)
    for name, rows in [("well_inj_data", injection), ("well_prod_data", production)]:
        df = pd.DataFrame(rows)
        df[df.PROD_DATE <= cutoff].to_csv(root / "train" / (name + ".csv"), index=False)
        df[df.PROD_DATE > cutoff].to_csv(root / "test" / (name + ".csv"), index=False)
    pd.DataFrame(labels).to_csv(root / "train" / "optimal_lag_days.csv", index=False)
    pd.DataFrame(template).to_csv(root / "test" / "test_optimal_lag_days.csv", index=False)
    print("Synthetic demo only:", root)


if __name__ == "__main__":
    main()
