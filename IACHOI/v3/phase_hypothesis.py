"""Hypothesis: OPTIMAL_LAG_DAYS tracks an injection-cycle phase.

The labels persist with mostly +1/day drift and reset to small values, which
is exactly how "days since the current steam injection cycle started" behaves.
This script compares several causal phase candidates against the official
training labels:

  days_since_active      days since the last day with any steam injection
  days_since_run_start   days since the start of the current active run
  days_since_pulse_start days since the last run start separated by >= gap
  cycle_length           distance between the two most recent run starts
  run_length             duration of the current/previous active run
  days_since_pres_rise   days since steam pressure rose above its 30d median

All candidates are computable from raw observations at or before the label
date (causal) and also in a "visible future" variant for diagnosis only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import read_dataset


def group_series(ds, column, how):
    inj = ds["inj"]
    agg = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[column].agg(how)
    return agg


def candidates(xvol, t, gap=7, thresh=0.0):
    """All values use days <= t only."""
    x = xvol[:t + 1]
    active = np.isfinite(x) & (x > thresh)
    idx = np.flatnonzero(active)
    out = {}
    if len(idx) == 0:
        return out
    last = idx[-1]
    out["days_since_active"] = t - last
    # current run containing the last active day
    start = last
    while start - 1 >= 0 and active[start - 1]:
        start -= 1
    out["days_since_run_start"] = t - start
    out["run_length"] = last - start + 1
    # pulse starts: run starts separated by >= gap inactive days
    starts = [start]
    s = start
    while s > 0:
        j = s - 1
        while j >= 0 and not active[j]:
            j -= 1
        if j < 0:
            break
        e = j
        while e - 1 >= 0 and active[e - 1]:
            e -= 1
        if (s - j - 1) >= gap:
            starts.append(e)
        s = e
    if len(starts) >= 2:
        out["cycle_length"] = starts[0] - starts[1]
        out["days_since_pulse_start"] = t - starts[0]
    else:
        out["cycle_length"] = np.nan
        out["days_since_pulse_start"] = t - starts[0]
    # pressure-based: days since pressure crossed its rolling median upward
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="./runs_v3_agent/reports/phase_hypothesis.csv")
    ap.add_argument("--per-month", type=int, default=250)
    ap.add_argument("--gap", type=int, default=7)
    args = ap.parse_args()

    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["month"] = labels.PROD_DATE.dt.to_period("M").astype(str)
    sample = labels.groupby("month", group_keys=False).apply(
        lambda d: d.sample(min(args.per_month, len(d)), random_state=5))

    vol = group_series(ds, "INJ_VOL_DAILY", "sum")
    dates = pd.date_range(ds["inj"].PROD_DATE.min(), ds["inj"].PROD_DATE.max(),
                          freq="D")
    pos = {d: i for i, d in enumerate(dates)}
    series = {}
    for g in sorted(sample.WELL_GROUP_NAME.unique()):
        try:
            series[g] = vol.loc[g].reindex(dates).to_numpy(float)
        except KeyError:
            series[g] = np.full(len(dates), np.nan)

    rows = []
    for r in sample.itertuples(index=False):
        t = pos[pd.Timestamp(r.PROD_DATE)]
        cand = candidates(series[r.WELL_GROUP_NAME], t, gap=args.gap)
        if not cand:
            continue
        cand["y"] = int(r.OPTIMAL_LAG_DAYS)
        cand["month"] = r.month
        rows.append(cand)
    df = pd.DataFrame(rows)
    summary = {}
    for col in ("days_since_active", "days_since_run_start",
                "days_since_pulse_start", "cycle_length", "run_length"):
        v = df[col]
        ok = v.notna()
        if not ok.any():
            continue
        exact = float((np.rint(v[ok]) == df.y[ok]).mean())
        pm1 = float((np.rint(v[ok]) - df.y[ok]).abs().le(1).mean())
        corr = float(np.corrcoef(np.rint(v[ok]), df.y[ok])[0, 1]) \
            if v[ok].std() > 0 else float("nan")
        summary[col] = dict(exact=exact, pm1=pm1, corr=corr,
                            coverage=float(ok.mean()))
    print(json.dumps(summary, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    Path(str(out).replace(".csv", ".json")).write_text(
        json.dumps(summary, indent=2), encoding="utf8")
    print("saved", out)


if __name__ == "__main__":
    main()
