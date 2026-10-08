"""H1: systematic reverse-engineering battery for OPTIMAL_LAG_DAYS.

Tries many plausible label-generating rules on a sample of training labels:
  x: injection metric series (group sum; per-injector means)
  y: production indicator series (group sum/mean)
  prep: raw | diff | zscore-90 | smooth7
  window: 60 | 90 | 180 | expanding
  rule: argmax corr, centroid of positive corr, first crossing 0.9*max
Reports exact-match rate for each combination (sample of 2000 rows).
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

SAMPLE = 2000
LAGS = np.arange(0, 46)


def prep_series(a, kind):
    a = np.asarray(a, dtype=float)
    if kind == "diff":
        out = np.full_like(a, np.nan)
        out[1:] = a[1:] - a[:-1]
        return out
    digits = "".join(ch for ch in kind if ch.isdigit())
    if kind.startswith("zscore"):
        w = int(digits) if digits else 90
        sr = pd.Series(a)
        r = sr.rolling(w, min_periods=max(10, w // 3))
        z = (sr - r.mean()) / (r.std() + 1e-9)
        return z.to_numpy()
    if kind.startswith("smooth"):
        w = int(digits) if digits else 7
        return pd.Series(a).rolling(w, min_periods=1).mean().to_numpy()
    return a


def rule_scores(xw, yw):
    """Return dict rule -> lag for one row (46 lags, aligned by np.roll)."""
    n = len(yw)
    out = {}
    cors = np.full(46, np.nan)
    # vectorized correlation for each lag
    yv = yw - np.nanmean(yw)
    sy = np.sqrt(np.nansum(yv ** 2))
    if sy == 0 or not np.isfinite(sy):
        return out
    for lag in LAGS:
        xs = np.roll(xw, lag)
        xv = xs - np.nanmean(xs)
        sx = np.sqrt(np.nansum(xv ** 2))
        m = np.isfinite(xv) & np.isfinite(yv)
        if sx == 0 or m.sum() < 20:
            continue
        cors[lag] = float(np.sum((xv[m] * yv[m])) / (np.sqrt(np.sum(xv[m] ** 2)) * np.sqrt(np.sum(yv[m] ** 2)) + 1e-12))
    if np.all(np.isnan(cors)):
        return out
    c = np.nan_to_num(cors, nan=-9)
    out["argmax"] = int(np.argmax(c))
    pos = np.clip(c, 0, None)
    if pos.sum() > 0:
        out["centroid+"] = int(np.rint(np.sum(LAGS * pos) / pos.sum()))
        out["centroid_abs"] = int(np.rint(np.sum(LAGS * np.abs(c)) / np.abs(c).sum()))
    mx = np.nanmax(cors)
    if np.isfinite(mx):
        above = np.flatnonzero(np.nan_to_num(cors, nan=-9) >= 0.9 * mx)
        if len(above):
            out["first0.9max"] = int(above[0])
    return out


def main():
    ds = lib.load_dataset()
    labels = ds["labels"]
    inj, prod = ds["inj"], ds["prod"]
    groups = sorted(labels.WELL_GROUP_NAME.unique())
    dates = pd.date_range("2025-03-01", "2026-02-28", freq="D")

    # aggregated series caches
    inj_sum = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).INJ_VOL_DAILY.sum()
    inj_liq = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).INJ_LIQ_DAILY.sum()
    inj_pres = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).STEAM_INJ_PRES.mean()
    prod_agg = {c: prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[c].agg("sum" if c in ("LIQ_PROD_DAILY", "OIL_PROD_DAILY") else "mean")
                for c in lib.INDICATORS}

    def series_from(idx_series, g):
        try:
            return idx_series.loc[g].reindex(dates).to_numpy(float)
        except KeyError:
            return np.full(len(dates), np.nan)

    rng = np.random.default_rng(123)
    sample = labels.sample(min(SAMPLE, len(labels)), random_state=123).copy()
    sample["pos"] = sample.PROD_DATE.map(lambda d: dates.get_loc(pd.Timestamp(d)))
    print(f"sample={len(sample)}")

    # cache per group arrays
    xa = {g: {"vol": series_from(inj_sum, g), "liq": series_from(inj_liq, g),
              "pres": series_from(inj_pres, g)} for g in groups}
    ya = {g: {c: series_from(prod_agg[c], g) for c in lib.INDICATORS} for g in groups}

    combos = list(itertools.product(["vol", "liq", "pres"], lib.INDICATORS,
                                    ["raw", "diff", "smooth7", "zscore_90"],
                                    [60, 90, 180, 10**9]))
    results = []
    t0 = time.time()
    for (xkind, ykind, prep, window) in combos:
        hit = 0
        hit_c = {}
        n = 0
        for _, row in sample.iterrows():
            g = row.WELL_GROUP_NAME
            pos = row.pos
            x = xa[g][xkind][: pos + 1]
            y = ya[g][ykind][: pos + 1]
            if window < 10**9:
                x = x[-window:]
                y = y[-window:]
            x = prep_series(x, prep)
            y = prep_series(y, prep)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 40:
                continue
            rules = rule_scores(x, y)
            if not rules:
                continue
            n += 1
            lab = int(row.OPTIMAL_LAG_DAYS)
            for k, v in rules.items():
                hit_c.setdefault(k, 0)
                if v == lab:
                    hit_c[k] += 1
        if n:
            for k, v in hit_c.items():
                results.append(dict(x=xkind, y=ykind, prep=prep, window=("all" if window > 10**8 else window),
                                    rule=k, n=n, match=v / n))
    df = pd.DataFrame(results).sort_values("match", ascending=False)
    df.to_csv(lib.CACHE_DIR / "h1_reverse.csv", index=False)
    print(df.head(30).to_string(index=False))
    print(f"best overall: {df.iloc[0].to_dict()}")
    print(f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
