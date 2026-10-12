"""Is OPTIMAL_LAG_DAYS a bidirectional function of raw observations?

h1_reverse.py tested purely *causal* correlation rules and topped out at 17.3%.
If the organizers computed the label with a window around the production date
(including future raw observations), the correct scan must also use them.

This script measures exact-match rates of correlation-profile rules on the
official training labels for many (inj metric, prod indicator, preparation,
window, direction) configurations. Analysis only: no model training, no test
labels (test labels are empty).
"""
from __future__ import annotations
import argparse
import itertools
import time

import numpy as np
import pandas as pd

from features import read_dataset

LAGS = np.arange(46)
IND = ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
       "MAX_TUBING_PRES"]


def prep(a, kind):
    a = np.asarray(a, float)
    if kind == "raw":
        return a
    if kind == "smooth7":
        return pd.Series(a).rolling(7, min_periods=1).mean().to_numpy()
    if kind == "diff":
        out = np.full_like(a, np.nan)
        out[1:] = a[1:] - a[:-1]
        return out
    raise ValueError(kind)


def profile(x, y, start, stop, prep_kind):
    """corr(x[j-lag], y[j]) over j in [start, stop] for lag 0..45.

    y at day j, injection at day j-lag. Bidirectional when stop > label index.
    """
    n = len(x)
    seg = slice(max(start, 0), min(stop, n - 1) + 1)
    xs = prep(x, prep_kind)
    ys = prep(y, prep_kind)
    yv = ys[seg]
    out = np.full(46, np.nan)
    m_y = np.isfinite(yv)
    if m_y.sum() < 10:
        return out
    yc = yv - np.nanmean(yv[m_y])
    for lag in LAGS:
        idx = np.arange(seg.start, seg.stop) - lag
        valid = (idx >= 0) & (idx < n)
        xv = np.full(seg.stop - seg.start, np.nan)
        xv[valid] = xs[idx[valid]]
        m = np.isfinite(xv) & m_y
        if m.sum() < 8:
            continue
        xd = xv - xv[m].mean()
        yd = yv - yv[m].mean()
        den = np.sqrt((xd[m] ** 2).sum() * (yd[m] ** 2).sum())
        if den > 1e-12:
            out[lag] = float((xd[m] * yd[m]).sum() / den)
    return out


def rules_from(prof):
    out = {}
    if np.all(np.isnan(prof)):
        return out
    c = np.nan_to_num(prof, nan=-9)
    out["argmax"] = int(np.argmax(c))
    out["argmax_abs"] = int(np.argmax(np.abs(c)))
    pos = np.clip(c, 0, None)
    if pos.sum() > 0:
        out["centroid+"] = int(np.rint((LAGS * pos).sum() / pos.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="./runs_v3_agent/reports/reverse_bidirectional.csv")
    ap.add_argument("--per-month", type=int, default=120)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    ds = read_dataset(args.data_dir, need_test=False)
    labels, inj, prod = ds["labels"], ds["inj"], ds["prod"]
    dates = pd.date_range(inj.PROD_DATE.min(), prod.PROD_DATE.max(), freq="D")
    pos = {d: i for i, d in enumerate(dates)}

    iagg = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).agg(
        vol=("INJ_VOL_DAILY", "sum"), liq=("INJ_LIQ_DAILY", "sum"),
        pres=("STEAM_INJ_PRES", "mean"))
    pagg = {c: prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[c].agg(
        "sum" if c in ("LIQ_PROD_DAILY", "OIL_PROD_DAILY") else "mean")
        for c in IND}
    groups = sorted(labels.WELL_GROUP_NAME.unique())
    xa = {}
    ya = {}
    for g in groups:
        try:
            ix = iagg.loc[g].reindex(dates)
        except KeyError:
            ix = pd.DataFrame(index=dates)
        xa[g] = {k: ix.get(k, pd.Series(np.nan, index=dates)).to_numpy(float)
                 for k in ("vol", "liq", "pres")}
        ya[g] = {}
        for c in IND:
            try:
                s = pagg[c].loc[g].reindex(dates)
            except KeyError:
                s = pd.Series(np.nan, index=dates)
            ya[g][c] = s.to_numpy(float)

    labels = labels.copy()
    labels["month"] = labels.PROD_DATE.dt.to_period("M").astype(str)
    sample = labels.groupby("month", group_keys=False).apply(
        lambda d: d.sample(min(args.per_month, len(d)), random_state=7))
    print(f"sample={len(sample)} labels over {sample.month.nunique()} months")

    configs = list(itertools.product(
        ["vol", "liq", "pres"], IND, ["raw", "smooth7"],
        [(-45, 45), (-60, 60), (-92, 92), (-45, 0)], ["argmax", "argmax_abs",
                                                       "centroid+"]))
    results = []
    t0 = time.time()
    rows = list(sample.itertuples())
    for (xk, yk, pk, (w0, w1), rule) in configs:
        hit = hit1 = n = 0
        for r in rows:
            p = pos.get(pd.Timestamp(r.PROD_DATE))
            if p is None:
                continue
            prof = profile(xa[r.WELL_GROUP_NAME][xk], ya[r.WELL_GROUP_NAME][yk],
                           p + w0, p + w1, pk)
            rr = rules_from(prof)
            if rule not in rr:
                continue
            n += 1
            if rr[rule] == int(r.OPTIMAL_LAG_DAYS):
                hit += 1
            if abs(rr[rule] - int(r.OPTIMAL_LAG_DAYS)) <= 1:
                hit1 += 1
        if n:
            results.append(dict(x=xk, y=yk, prep=pk,
                                window=f"{w0}..{w1}", rule=rule, n=n,
                                match=hit / n, match_pm1=hit1 / n))
    df = pd.DataFrame(results).sort_values("match", ascending=False)
    df.to_csv(args.out, index=False)
    print(df.head(25).to_string(index=False))
    print("elapsed %.0fs" % (time.time() - t0))
    print("saved", args.out)


if __name__ == "__main__":
    main()
