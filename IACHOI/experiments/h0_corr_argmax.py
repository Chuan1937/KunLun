"""H0: can OPTIMAL_LAG_DAYS be recovered as argmax of causal cross-correlation?

For each label row (group, date, prod_indicator) we build the daily group-level
series of injection volume and the production indicator, then for trailing
windows ending at the label date compute the lag in 0..45 maximizing Pearson
correlation between inj[t-lag] and y[t]. We report agreement with the label.
Diagnostic only; does not train anything.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import read_csv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

INDICATORS = ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT",
              "WH_TEMP", "MAX_TUBING_PRES"]
LAGS = np.arange(0, 46)


def build_series():
    inj = read_csv(DATA / "train" / "well_inj_data.csv")
    prod = read_csv(DATA / "train" / "well_prod_data.csv")
    te_inj = read_csv(DATA / "test" / "well_inj_data.csv")
    te_prod = read_csv(DATA / "test" / "well_prod_data.csv")
    inj = pd.concat([inj, te_inj], ignore_index=True)
    prod = pd.concat([prod, te_prod], ignore_index=True)
    for f in (inj, prod):
        f["PROD_DATE"] = pd.to_datetime(f["PROD_DATE"], errors="coerce").dt.normalize()
    ia = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"])["INJ_VOL_DAILY"].sum()
    pa = prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[INDICATORS].mean()
    return ia, pa


def argmax_lag(x, y, window):
    """Lag maximizing corr(x[t-lag], y[t]) over trailing window, lags 0..45."""
    if len(y) < 60:
        return -1
    best_lag, best_r = -1, -np.inf
    yw = y[-window:]
    for lag in LAGS:
        xs = np.roll(x, lag)
        xw = xs[-window:]
        m = np.isfinite(xw) & np.isfinite(yw)
        if m.sum() < 30 or np.nanstd(xw[m]) == 0 or np.nanstd(yw[m]) == 0:
            continue
        r = np.corrcoef(xw[m], yw[m])[0, 1]
        if r > best_r:
            best_r, best_lag = r, lag
    return best_lag


def main():
    labels = read_csv(DATA / "train" / "optimal_lag_days.csv")
    labels["PROD_DATE"] = pd.to_datetime(labels["PROD_DATE"]).dt.normalize()
    labels = labels.sort_values("PROD_DATE")
    inj, prod = build_series()
    dates = pd.date_range(min(inj.index.get_level_values(1).min(),
                              prod.index.get_level_values(1).min()),
                          max(inj.index.get_level_values(1).max(),
                              prod.index.get_level_values(1).max()), freq="D")

    # Sample every 5th label row for speed.
    sample = labels.iloc[::5].copy()
    print(f"evaluating {len(sample)} label rows...")
    for window in (30, 60, 90, 120):
        hits = 0
        valid = 0
        rows = []
        for (g, ind), grp in sample.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
            try:
                xi = inj.loc[g].reindex(dates).astype(float)
                yj = prod.loc[g, ind].reindex(dates).astype(float)
            except KeyError:
                continue
            xv = xi.to_numpy()
            for d, lab in zip(grp.PROD_DATE, grp.OPTIMAL_LAG_DAYS):
                pos = dates.get_loc(d)
                xw = xv[: pos + 1]
                yw = yj.to_numpy()[: pos + 1]
                p = argmax_lag(xw, yw, window)
                if p < 0:
                    continue
                valid += 1
                rows.append((lab, p))
        arr = np.array(rows)
        agree = (arr[:, 0] == arr[:, 1]).mean() if len(arr) else np.nan
        within1 = (np.abs(arr[:, 0] - arr[:, 1]) <= 1).mean() if len(arr) else np.nan
        print(f"window={window:3d}  valid={valid:5d}  argmax==label: {agree:.4f}  "
              f"|delta|<=1: {within1:.4f}")


if __name__ == "__main__":
    main()
