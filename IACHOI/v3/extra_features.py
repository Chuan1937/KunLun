"""R2 feature block: calendar structure, label dynamics, graph neighbourhood.

Motivated by the V3 label-mechanism audit:
- label updates cluster on month starts (change rate on day 1 = 0.429 vs
  0.199 baseline in the dense period);
- changes cluster after recent changes (hazard 0.067 at dwell<5 days vs
  ~0.035 later);
- 153 of 384 wells occur in several groups, so neighbours carry information.

All features are causal: label-derived values only use labels with
PROD_DATE <= origin; raw-derived values only use observations <= the query day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.data import INDICATORS, day


def _series_cache(labels):
    cache = {}
    for (g, ind), grp in labels.sort_values("PROD_DATE").groupby(
            ["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        cache[(str(g), str(ind))] = (
            grp.PROD_DATE.to_numpy(dtype="datetime64[D]"),
            grp.OPTIMAL_LAG_DAYS.to_numpy(dtype=float))
    return cache


def _label_dynamics(dates, values, origin, target):
    """Causal label-dynamics summary for one (group, indicator) at origin."""
    out = {}
    cutoff = np.searchsorted(dates, day(origin), side="right")
    if cutoff == 0:
        for k in ("r2_last_change_age", "r2_seg_change_age", "r2_changes30",
                  "r2_changes60", "r2_changes90", "r2_dwell_mean",
                  "r2_last5_mean", "r2_last5_std", "r2_last5_last",
                  "r2_slope10", "r2_nlabel30", "r2_label_density30"):
            out[k] = np.nan
        return out
    d = dates[:cutoff]
    y = values[:cutoff]
    od = day(origin)
    age_days = (od - d) / np.timedelta64(1, "D")
    diff = np.diff(y)
    change_idx = np.flatnonzero(diff != 0) + 1
    out["r2_last_change_age"] = (float(age_days[change_idx[-1]])
                                 if len(change_idx) else 999.0)
    seg = y <= 3
    seg_change = np.flatnonzero(np.diff(seg.astype(int)) != 0) + 1
    out["r2_seg_change_age"] = (float(age_days[seg_change[-1]])
                                if len(seg_change) else 999.0)
    for w in (30, 60, 90):
        within = change_idx[
            age_days[change_idx] <= w] if len(change_idx) else np.array([], int)
        out[f"r2_changes{w}"] = float(len(within))
        out[f"r2_nlabel{w}"] = float((age_days <= w).sum())
    if len(change_idx) >= 2:
        gaps = age_days[change_idx[:-1]] - age_days[change_idx[1:]]
        out["r2_dwell_mean"] = float(np.mean(gaps))
    else:
        out["r2_dwell_mean"] = np.nan
    last5 = y[-5:]
    out["r2_last5_mean"] = float(last5.mean())
    out["r2_last5_std"] = float(last5.std())
    out["r2_last5_last"] = float(y[-1])
    recent10 = y[-10:]
    if len(recent10) >= 2:
        t = np.arange(len(recent10), dtype=float)
        out["r2_slope10"] = float(np.polyfit(t, recent10, 1)[0])
    else:
        out["r2_slope10"] = np.nan
    out["r2_nlabel30"] = float((age_days <= 30).sum())
    out["r2_label_density30"] = float((age_days <= 30).mean())
    return out


def add_graph2_features(x, queries, labels, ds, *, hops=2):
    """Compact cross-group label-change features (P3 ablation).

    Only origin-gated label information is used: neighbour change counts and
    recency in the window <= origin, weighted by shared-well counts; optional
    second-hop consensus. Raw activity stays causal via the query day.
    """
    q = queries.reset_index(drop=True)
    pairs = ds["info"][["WELL_GROUP_NAME", "WELL_NAME"]].drop_duplicates()
    shared = pairs.groupby("WELL_NAME").WELL_GROUP_NAME.apply(
        lambda s: sorted(set(s)))
    weights = {}
    neighbours = {}
    for g, sub in pairs.groupby("WELL_GROUP_NAME"):
        cnt = {}
        for well in sub.WELL_NAME:
            for ng in shared[well]:
                if ng != g:
                    cnt[ng] = cnt.get(ng, 0) + 1
        neighbours[str(g)] = sorted(cnt)
        weights[str(g)] = {str(k): float(v) for k, v in cnt.items()}

    cache = _series_cache(labels)
    change_cache = {}

    def change_days(g, ind):
        key = (str(g), str(ind))
        if key in change_cache:
            return change_cache[key]
        dates, values = cache.get(key, (None, None))
        if dates is None or len(values) < 2:
            change_cache[key] = np.empty(0, dtype="datetime64[D]")
            return change_cache[key]
        seg = values <= 3
        idx = np.flatnonzero(np.diff(seg.astype(int)) != 0) + 1
        change_cache[key] = dates[idx]
        return change_cache[key]

    out = []
    for r in q.itertuples(index=False):
        g = str(r.WELL_GROUP_NAME)
        ind = str(r.PROD_INDICATOR)
        od = day(r.origin)
        nb = neighbours.get(g, [])
        wmap = weights.get(g, {})
        tot_w = sum(wmap.values()) or 1.0
        c14 = c30 = 0.0
        last_age = np.nan
        short_mass = 0.0
        wsum = 0.0
        g2_short, g2_w = 0.0, 0.0
        for ng in nb:
            w = wmap[ng]
            cd = change_days(ng, ind)
            cut = np.searchsorted(cd, od, side="right")
            within30 = cd[:cut][cd[:cut] >= od - np.timedelta64(30, "D")]
            within14 = within30[within30 >= od - np.timedelta64(14, "D")]
            c30 += w * len(within30)
            c14 += w * len(within14)
            if cut:
                age = (od - cd[cut - 1]) / np.timedelta64(1, "D")
                last_age = age if np.isnan(last_age) else min(last_age, age)
            dates, values = cache.get((ng, ind), (None, None))
            if dates is not None:
                c2 = np.searchsorted(dates, od, side="right")
                if c2:
                    short_mass += w * float(values[c2 - 1] <= 3)
                    wsum += w
            if hops >= 2:
                for g2 in neighbours.get(ng, []):
                    if g2 == g:
                        continue
                    d2, v2 = cache.get((g2, ind), (None, None))
                    if d2 is None:
                        continue
                    c3 = np.searchsorted(d2, od, side="right")
                    if c3:
                        g2_short += w * float(v2[c3 - 1] <= 3)
                        g2_w += w
        out.append(dict(
            ga_nb_change14_w=c14 / tot_w,
            ga_nb_change30_w=c30 / tot_w,
            ga_nb_min_change_age=last_age if not np.isnan(last_age) else 999.0,
            ga_nb_short_mass=short_mass / max(wsum, 1e-9),
            ga_nb2_short_mass=g2_short / max(g2_w, 1e-9),
            ga_nb_count=float(len(nb))))
    add = pd.DataFrame(out)
    x = pd.concat([x.reset_index(drop=True), add], axis=1)
    return x


def neighbour_map(info):
    """group -> sorted neighbour group names sharing >=1 well."""
    pairs = info[["WELL_GROUP_NAME", "WELL_NAME"]].drop_duplicates()
    well_groups = pairs.groupby("WELL_NAME").WELL_GROUP_NAME.apply(
        lambda s: sorted(set(s)))
    neighbours = {}
    for g, sub in pairs.groupby("WELL_GROUP_NAME"):
        shared = set()
        for well in sub.WELL_NAME:
            shared.update(well_groups[well])
        shared.discard(g)
        neighbours[str(g)] = sorted(shared)
    return neighbours


def add_r2_features(x, queries, labels, ds, *, use_graph=True):
    q = queries.reset_index(drop=True)
    cache = _series_cache(labels)

    # calendar
    prod_dates = pd.to_datetime(q.PROD_DATE)
    origins = pd.to_datetime(q.origin)
    x["r2_dom"] = prod_dates.dt.day.astype(float)
    x["r2_dom_origin"] = origins.dt.day.astype(float)
    x["r2_month"] = prod_dates.dt.month.astype(float)
    x["r2_is_month_start"] = (prod_dates.dt.day == 1).astype(float)
    x["r2_days_since_month_start"] = (prod_dates.dt.day - 1).astype(float)
    last_day = prod_dates + pd.offsets.MonthEnd(0)
    x["r2_days_to_month_end"] = (last_day - prod_dates).dt.days.astype(float)
    x["r2_forecast_days"] = (prod_dates - origins).dt.days.astype(float)

    # per-row label dynamics
    rows = []
    for r in q.itertuples(index=False):
        dates, values = cache.get((str(r.WELL_GROUP_NAME), str(r.PROD_INDICATOR)),
                                  (np.empty(0, dtype="datetime64[D]"),
                                   np.empty(0)))
        rows.append(_label_dynamics(dates, values, r.origin, r.PROD_DATE))
    dyn = pd.DataFrame(rows)
    x = pd.concat([x.reset_index(drop=True), dyn], axis=1)

    # cross-indicator consensus at the same origin
    cons = []
    for r in q.itertuples(index=False):
        vals = []
        own_last = np.nan
        for ind in INDICATORS:
            dates, values = cache.get((str(r.WELL_GROUP_NAME), str(ind)),
                                      (None, None))
            if dates is None:
                continue
            cut = np.searchsorted(dates, day(r.origin), side="right")
            if cut == 0:
                continue
            v = float(values[cut - 1])
            vals.append(v)
            if ind == str(r.PROD_INDICATOR):
                own_last = v
        vals = np.asarray(vals, float)
        cons.append(dict(
            r2_consensus_mean=float(vals.mean()) if len(vals) else np.nan,
            r2_consensus_std=float(vals.std()) if len(vals) else np.nan,
            r2_consensus_short_frac=float((vals <= 3).mean()) if len(vals) else np.nan,
            r2_own_minus_consensus=(float(own_last - vals.mean())
                                    if len(vals) else np.nan),
            r2_own_is_short=(float(own_last <= 3) if not np.isnan(own_last)
                             else np.nan)))
    x = pd.concat([x, pd.DataFrame(cons)], axis=1)

    if not use_graph:
        return x

    # graph neighbourhood: labels and raw activity of groups sharing wells
    neighbours = neighbour_map(ds["info"])
    inj = ds["inj"]
    gvol = (inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).INJ_VOL_DAILY.sum()
            .rename("gvol").reset_index().sort_values(["WELL_GROUP_NAME",
                                                       "PROD_DATE"]))
    gvol["gvol30"] = (gvol.groupby("WELL_GROUP_NAME").gvol
                      .rolling(30, min_periods=1).sum()
                      .reset_index(level=0, drop=True))
    gvol["active"] = (gvol.gvol > 0).astype(float)
    gvol["active30"] = (gvol.groupby("WELL_GROUP_NAME").active
                        .rolling(30, min_periods=1).mean()
                        .reset_index(level=0, drop=True))
    gvol = gvol.set_index(["WELL_GROUP_NAME", "PROD_DATE"])

    # neighbour label state at origin
    n_rows = []
    for r in q.itertuples(index=False):
        ns = neighbours.get(str(r.WELL_GROUP_NAME), [])
        lastvals, shorts, gv, act = [], [], [], []
        for ng in ns:
            dates, values = cache.get((ng, str(r.PROD_INDICATOR)),
                                      (None, None))
            if dates is not None:
                cut = np.searchsorted(dates, day(r.origin), side="right")
                if cut:
                    lastvals.append(float(values[cut - 1]))
                    shorts.append(float(values[cut - 1] <= 3))
            try:
                row = gvol.loc[(ng, pd.Timestamp(r.PROD_DATE))]
                gv.append(float(row.gvol30))
                act.append(float(row.active30))
            except KeyError:
                pass
        n_rows.append(dict(
            r2_n_neighbours=float(len(ns)),
            r2_nb_last_mean=float(np.mean(lastvals)) if lastvals else np.nan,
            r2_nb_short_frac=float(np.mean(shorts)) if shorts else np.nan,
            r2_nb_gvol30_mean=float(np.mean(gv)) if gv else np.nan,
            r2_nb_active30_mean=float(np.mean(act)) if act else np.nan))
    x = pd.concat([x, pd.DataFrame(n_rows)], axis=1)
    return x
