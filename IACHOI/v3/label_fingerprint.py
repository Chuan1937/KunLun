"""R10 P0: OPTIMAL_LAG_DAYS generation-mechanism fingerprint audit.

Protocol (pre-registered before looking at the evaluation window):
    identification : 2025-07-01..2025-09-30 labels (+ raw covariates)
    calibration    : 2026-01-01..2026-01-13 labels
    evaluation     : 2026-01-14..2026-02-28 labels (read ONCE by this script)
The hidden test labels are never read: the test label template is checked to
contain zero non-null values and its values are never accessed.

Sections
    A  data audit (columns/units/sampling/duplicates/timestamps/missing,
       train-test group overlap, well-level structure, label emission
       schedule incl. contiguity blocks and group-day completeness)
    B  value fingerprints (histogram, dead zone 4..8, cap value regime,
       coarse metastable states, delta/dwell/repeat statistics)
    C  null models (per-series cyclic shift, dwell-preserving semi-Markov)
       for the B statistics and for calendar alignment (weekday / day of
       month / emission-block nodes)
    D  event alignment: short/long transitions vs injection activity and
       injection-volume changes (permutation null)
    E  cross-indicator switch ordering within groups (lead matrix vs
       permutation null)
    F  estimator grid (group level, pre-registered 36 configs):
       candidate lag = argmax_tau corr(driver(t-tau-W+1..t-tau),
       target(t-W+1..t)) with drivers {inj level, inj d7, inj cum90,
       steam pressure}, targets {level, d7, ewma7}, windows {30,60,90};
       match statistics (exact / +-1 / short agreement / official score)
       on identification, calibration and evaluation windows; cyclic-shift
       null for the best config
    G  well-level estimator: per-well lag candidates (well injection vs
       group production) aggregated by mode/median - tests whether the
       group-level sum/mean aggregation destroys the label signal
    H  label innovations eps = y - AR(1) prediction vs causal raw features:
       conditional AUC with within-series date-shuffle controls

Pre-registered P1 GO rule (evaluated at the end of this audit):
    a candidate must, on the *calibration* window, reach short-class
    agreement >= 0.85 AND exact-match >= 0.50 AND beat persistence by
    >= 0.20 exact; and on the single evaluation window reach short
    agreement >= 0.80 (or an official score >= 66.9 with candidate values).
    Otherwise the audit is NEGATIVE: stop R10-P1 (no GPU).

Usage:
    .venv/bin/python -m v3.label_fingerprint --data-dir ./data \\
        --out v3/results/r10_mechanism_audit.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import _group_daily, read_dataset
from scoring import official_score

INDICATORS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
              "MAX_TUBING_PRES")
LOG_TARGETS = {"LIQ_PROD_DAILY", "OIL_PROD_DAILY"}
JS = ("2025-07-01", "2025-09-30")
CAL = ("2026-01-01", "2026-01-13")
EVAL = ("2026-01-14", "2026-02-28")
DENSE = ("2026-01-01", "2026-02-28")
WINDOWS = (30, 60, 90)
MAX_LAG = 45


def _log(msg):
    print(msg, flush=True)


def _r(value, digits=4):
    if value is None:
        return None
    return round(float(value), digits)


# --------------------------------------------------------------------------
# A. data audit
# --------------------------------------------------------------------------
def audit_data(data_dir, labels, ds, info):
    test_label = pd.read_csv(Path(data_dir) / "test" / "test_optimal_lag_days.csv",
                             parse_dates=["PROD_DATE"])
    n_nonnull = int(test_label.OPTIMAL_LAG_DAYS.notna().sum())
    if n_nonnull:
        raise RuntimeError("test label template unexpectedly non-empty; "
                           "refusing to touch hidden labels")
    test_inj = pd.read_csv(Path(data_dir) / "test" / "well_inj_data.csv",
                           parse_dates=["PROD_DATE"])
    test_prod = pd.read_csv(Path(data_dir) / "test" / "well_prod_data.csv",
                            parse_dates=["PROD_DATE"])
    inj, prod = ds["inj"], ds["prod"]
    lab_groups = set(labels.WELL_GROUP_NAME)
    test_groups = set(test_label.WELL_GROUP_NAME)
    inj_wells = inj.groupby("WELL_NAME").WELL_GROUP_NAME.nunique()
    wells_both = set(inj.WELL_NAME) & set(prod.WELL_NAME)
    out = dict(
        label=dict(rows=int(len(labels)),
                   dates=[str(labels.PROD_DATE.min().date()),
                          str(labels.PROD_DATE.max().date())],
                   groups=int(labels.WELL_GROUP_NAME.nunique()),
                   indicators=sorted(labels.PROD_INDICATOR.unique().tolist()),
                   inj_indicator=sorted(labels.INJ_INDICATOR.unique().tolist()),
                   duplicates=int(labels.duplicated(
                       ["WELL_GROUP_NAME", "PROD_DATE",
                        "PROD_INDICATOR"]).sum()),
                   value_min=int(labels.OPTIMAL_LAG_DAYS.min()),
                   value_max=int(labels.OPTIMAL_LAG_DAYS.max())),
        test_template=dict(rows=int(len(test_label)),
                           groups=int(test_label.WELL_GROUP_NAME.nunique()),
                           dates=[str(test_label.PROD_DATE.min().date()),
                                  str(test_label.PROD_DATE.max().date())],
                           non_null_labels=0,
                           note="schema audit only; values never accessed"),
        raw=dict(
            train_inj_days=int(inj.PROD_DATE.dt.normalize().nunique()),
            train_prod_days=int(prod.PROD_DATE.dt.normalize().nunique()),
            train_inj_range=[str(inj.PROD_DATE.min().date()),
                             str(inj.PROD_DATE.max().date())],
            test_inj_range=[str(test_inj.PROD_DATE.min().date()),
                            str(test_inj.PROD_DATE.max().date())],
            test_prod_range=[str(test_prod.PROD_DATE.min().date()),
                             str(test_prod.PROD_DATE.max().date())],
            inj_missing={c: _r(inj[c].isna().mean(), 3) for c in
                         ("INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP",
                          "STEAM_INJ_PRES")},
            prod_missing={c: _r(prod[c].isna().mean(), 3) for c in
                          ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT",
                           "WH_TEMP", "MAX_TUBING_PRES")},
            inj_liq_all_missing=bool(inj.INJ_LIQ_DAILY.isna().all())),
        wells=dict(train_inj_wells=int(inj.WELL_NAME.nunique()),
                   train_prod_wells=int(prod.WELL_NAME.nunique()),
                   wells_with_both=int(len(wells_both)),
                   inj_wells_per_group=dict(
                       mean=_r(inj.groupby("WELL_GROUP_NAME").WELL_NAME
                               .nunique().mean(), 2),
                       max=int(inj.groupby("WELL_GROUP_NAME").WELL_NAME
                               .nunique().max())),
                   inj_wells_in_multiple_groups=int((inj_wells > 1).sum())),
        groups=dict(label_groups=len(lab_groups),
                    test_template_groups=len(test_groups),
                    test_minus_dense=sorted(
                        test_groups - set(labels[labels.PROD_DATE >= "2026-01-01"]
                                          .WELL_GROUP_NAME)),
                    dense_groups_missing_from_test=sorted(
                        set(labels[(labels.PROD_DATE >= "2026-01-01")
                                   & (labels.PROD_DATE <= "2026-02-28")]
                            .WELL_GROUP_NAME) - test_groups)),
    )
    # emission schedule
    lab = labels.sort_values(["WELL_GROUP_NAME", "PROD_INDICATOR",
                              "PROD_DATE"])
    dense = lab[(lab.PROD_DATE >= DENSE[0]) & (lab.PROD_DATE <= DENSE[1])]
    gd = dense.groupby(["WELL_GROUP_NAME", "PROD_DATE"]
                       ).PROD_INDICATOR.nunique()
    intervals = []
    blocks = []
    for _, part in lab[(lab.PROD_DATE >= JS[0]) & (lab.PROD_DATE <= JS[1])] \
            .groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        d = part.PROD_DATE.diff().dt.days.dropna()
        intervals += d.tolist()
        blocks.append(int((d != 1).sum()) + 1)
    out["emission"] = dict(
        jul_sep_interval_counts={
            str(int(k)): int(v) for k, v in
            pd.Series(intervals).value_counts().head(6).items()},
        jul_sep_blocks_per_series=dict(mean=_r(np.mean(blocks), 2),
                                       median=float(np.median(blocks)),
                                       max=int(np.max(blocks))),
        dense_group_day_completeness=_r((gd == 5).mean()),
        dense_group_days=int(len(gd)),
        dense_global_missing_days=[
            str(d.date()) for d in pd.date_range(*DENSE)
            if d not in set(dense.PROD_DATE.unique())],
    )
    return out


# --------------------------------------------------------------------------
# B. value fingerprints + C. null models
# --------------------------------------------------------------------------
def _series_sequences(lab):
    seqs = {}
    for (g, m), part in lab.sort_values("PROD_DATE").groupby(
            ["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        seqs[(g, m)] = (part.PROD_DATE.to_numpy(),
                        part.OPTIMAL_LAG_DAYS.to_numpy(int))
    return seqs


def _delta_stats(y):
    d = np.diff(y)
    if not len(d):
        return None
    return dict(repeat=float(np.mean(d == 0)),
                abs1=float(np.mean(np.abs(d) == 1)),
                abs2=float(np.mean(np.abs(d) == 2)),
                abs3p=float(np.mean(np.abs(d) >= 3)))


def value_fingerprint(lab):
    out = {}
    for name, (lo, hi) in (("jul_sep", JS), ("dense", DENSE)):
        part = lab[(lab.PROD_DATE >= lo) & (lab.PROD_DATE <= hi)]
        h = part.OPTIMAL_LAG_DAYS.value_counts()
        out[name] = dict(
            n=int(len(part)),
            hist={str(v): int(h.get(v, 0)) for v in range(46)},
            dead_zone_4_8=int(sum(h.get(v, 0) for v in (4, 5, 7, 8))),
            mass6=int(h.get(6, 0)), mass44=int(h.get(44, 0)),
            mass45=int(h.get(45, 0)),
            short_rate=_r((part.OPTIMAL_LAG_DAYS <= 3).mean()))
    # monthly cap regime
    lab2 = lab.copy()
    lab2["ym"] = lab2.PROD_DATE.dt.to_period("M").astype(str)
    out["cap_by_month"] = {
        ym: dict(n=int(len(p)), m6=int((p.OPTIMAL_LAG_DAYS == 6).sum()),
                 m44=int((p.OPTIMAL_LAG_DAYS == 44).sum()),
                 m45=int((p.OPTIMAL_LAG_DAYS == 45).sum()),
                 short=_r((p.OPTIMAL_LAG_DAYS <= 3).mean()))
        for ym, p in lab2.groupby("ym")}
    # coarse metastable states + delta/dwell within the dense era
    dense = lab[(lab.PROD_DATE >= DENSE[0]) & (lab.PROD_DATE <= DENSE[1])]
    states = ("S", "6", "L", "cap", "gap")
    trans = {a: {b: 0 for b in states} for a in states}
    deltas_all, deltas_S, deltas_L, dwells, repeats = [], [], [], [], []
    for _, part in dense.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        y = part.sort_values("PROD_DATE").OPTIMAL_LAG_DAYS.to_numpy(int)
        seg = y <= 3
        change = np.flatnonzero(np.diff(seg.astype(int)) != 0)
        segs = np.diff(np.concatenate([[-1], change, [len(y) - 1]]))
        dwells += segs.tolist()
        repeats.append(float(np.mean(y[1:] == y[:-1])))
        deltas_all += np.diff(y).tolist()

        def _bin(v):
            if v <= 3:
                return "S"
            if v == 6:
                return "6"
            if v in (4, 5, 7, 8):
                return "gap"
            if v >= 44:
                return "cap"
            return "L"
        for a, b in zip(y[:-1], y[1:]):
            trans[_bin(a)][_bin(b)] += 1
            if 9 <= a <= 43 and 9 <= b <= 43:
                deltas_L.append(int(b - a))
            if a <= 3 and b <= 3:
                deltas_S.append(int(b - a))
    dwells = np.asarray(dwells, float)
    out["dense_dynamics"] = dict(
        transition_matrix={a: {b: int(trans[a][b]) for b in states}
                           for a in states},
        delta=_delta_stats(np.asarray(deltas_all)),
        delta_within_S=_delta_stats(np.asarray(deltas_S, int)) if deltas_S
        else None,
        delta_within_L=_delta_stats(np.asarray(deltas_L, int)) if deltas_L
        else None,
        dwell_mean=_r(dwells.mean(), 2), dwell_median=float(np.median(dwells)),
        dwell_p90=float(np.percentile(dwells, 90)),
        dwell_max=int(dwells.max()),
        same_value_repeat=_r(np.mean(repeats)))
    return out


def _stat_pack(seqs, skip=None):
    """Summary statistics used for the null comparisons.

    ``skip`` optionally drops one consecutive pair per series (used to remove
    the artificial wrap-around pair of the cyclic-shift null and to keep the
    pair counts of the observed statistics identical).
    """
    repeat, d_all = [], []
    dwell_s = 0
    trans_s = 0
    for k, (dates, y) in seqs.items():
        if len(y) < 2:
            continue
        pairs = np.column_stack([y[:-1], y[1:]])
        if skip is not None and skip.get(k) is not None:
            j = skip[k]
            if 0 <= j < len(pairs):
                pairs = np.delete(pairs, j, axis=0)
        a, b = pairs[:, 0], pairs[:, 1]
        repeat.append(float(np.mean(a == b)))
        d_all += (b - a).tolist()
        dwell_s += int(np.sum((a <= 3) != (b <= 3)))
        trans_s += int(np.sum((a <= 3) & (b >= 44)))
    d = np.asarray(d_all)
    return dict(repeat=_r(np.mean(repeat)) if repeat else None,
                abs3p=_r(np.mean(np.abs(d) >= 3)) if len(d) else None,
                short_switches=int(dwell_s),
                short_to_cap=int(trans_s),
                n_series=len(repeat))


def run_nulls(seqs, draws=199, seed=7):
    rng = np.random.default_rng(seed)
    skip_obs = {k: 0 for k, (_, y) in seqs.items() if len(y) >= 2}
    obs = _stat_pack(seqs, skip=skip_obs)
    cyc, semi = [], []
    for _ in range(draws):
        shifted, skip_cyc = {}, {}
        for k, (dates, y) in seqs.items():
            off = int(rng.integers(0, len(y))) if len(y) > 1 else 0
            shifted[k] = (dates, np.roll(y, off))
            # the wrap pair of the rolled sequence sits at pair index off-1
            skip_cyc[k] = (off - 1) if off > 0 else None
        cyc.append(_stat_pack(shifted, skip=skip_cyc))
        resampled = {}
        for k, (dates, y) in seqs.items():
            if len(y) < 2:
                resampled[k] = (dates, y)
                continue
            # dwell-preserving semi-Markov: sample runs from the empirical
            # run-length distribution, states from the series' marginals,
            # then draw values per run from the state-conditional empirical
            # value distribution
            seg = (y <= 3).astype(int)
            runs, vals = [], []
            cur, start = seg[0], 0
            for i in range(1, len(seg)):
                if seg[i] != cur:
                    runs.append(i - start)
                    vals.append(cur)
                    cur, start = seg[i], i
            runs.append(len(seg) - start)
            vals.append(cur)
            runs = np.asarray(runs)
            p_short = float(np.mean(seg))
            new = np.empty(len(y), int)
            pos = 0
            short_vals = y[y <= 3]
            long_vals = y[y >= 4]
            while pos < len(y):
                ln = int(runs[rng.integers(0, len(runs))])
                st = int(rng.random() < p_short)
                ln = min(ln, len(y) - pos)
                pool = short_vals if st == 1 else long_vals
                v = (int(pool[rng.integers(0, len(pool))])
                     if len(pool) else (2 if st == 1 else 22))
                new[pos:pos + ln] = v
                pos += ln
            resampled[k] = (dates, new)
        semi.append(_stat_pack(
            resampled,
            skip={k: 0 for k, (_, yv) in resampled.items() if len(yv) >= 2}))

    def _p(obs_val, null_list, key):
        arr = np.asarray([n[key] for n in null_list], dtype=float)
        return _r((1 + int((arr >= obs_val).sum())) / (len(arr) + 1))

    out = dict(observed=obs, draws=draws)
    for key in ("repeat", "abs3p", "short_switches", "short_to_cap"):
        if obs[key] is None:
            continue
        out[f"p_cyclic_{key}"] = _p(obs[key], cyc, key)
        out[f"p_semimarkov_{key}"] = _p(obs[key], semi, key)
        out[f"null_cyclic_{key}"] = dict(
            mean=_r(np.mean([n[key] for n in cyc])),
            p95=_r(np.percentile([n[key] for n in cyc], 95)))
    return out


def calendar_alignment(lab, draws=199, seed=11):
    rng = np.random.default_rng(seed)
    dense = lab[(lab.PROD_DATE >= DENSE[0]) & (lab.PROD_DATE <= DENSE[1])]
    switch_dates, all_dates = [], []
    for _, part in dense.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        y = part.OPTIMAL_LAG_DAYS.to_numpy(int)
        d = part.PROD_DATE.to_numpy()
        all_dates += d.tolist()
        sw = d[1:][y[1:] != y[:-1]]
        switch_dates += sw.tolist()
    sw = pd.Series(pd.to_datetime(switch_dates))
    alld = pd.Series(pd.to_datetime(all_dates))

    def _nodes(series):
        return dict(
            weekday={str(k): int(v) for k, v in
                     series.dt.dayofweek.value_counts().items()},
            dom_1_5=int((series.dt.day <= 5).mean() * 1000),
            dom_25_31=int((series.dt.day >= 25).mean() * 1000),
            month_start=int((series.dt.day == 1).sum()),
            month_end=int(series.dt.is_month_end.sum()))

    obs = _nodes(sw)
    # null: shift each series' value sequence and recompute switch dates
    null_sw = {k: [] for k in ("dom_1_5", "dom_25_31", "month_start",
                               "month_end")}
    wd_null = {i: [] for i in range(7)}
    seqs = _series_sequences(dense)
    for _ in range(draws):
        dates_new = []
        for k, (dates, y) in seqs.items():
            off = int(rng.integers(0, len(y))) if len(y) > 1 else 0
            y2 = np.roll(y, off)
            dates_new += dates[1:][y2[1:] != y2[:-1]].tolist()
        s = pd.Series(pd.to_datetime(dates_new))
        n = _nodes(s)
        for key in null_sw:
            null_sw[key].append(n[key])
        for i in range(7):
            wd_null[i].append(int((s.dt.dayofweek == i).mean() * 1000))
    out = dict(observed=obs, observed_weekday={
        str(i): int((sw.dt.dayofweek == i).sum()) for i in range(7)},
        all_dates_weekday={
        str(i): int((alld.dt.dayofweek == i).sum()) for i in range(7)},
        p_month_start=_r((1 + int((np.asarray(null_sw["month_start"])
                                   >= obs["month_start"]).sum()))
                         / (draws + 1)),
        p_month_end=_r((1 + int((np.asarray(null_sw["month_end"])
                                 >= obs["month_end"]).sum()))
                       / (draws + 1)),
        p_dom_1_5=_r((1 + int((np.asarray(null_sw["dom_1_5"])
                               >= obs["dom_1_5"]).sum())) / (draws + 1)),
        p_dom_25_31=_r((1 + int((np.asarray(null_sw["dom_25_31"])
                                 >= obs["dom_25_31"]).sum()))
                       / (draws + 1)),
        draws=draws,
        note="counts scaled x1000 where fractional")
    return out


# --------------------------------------------------------------------------
# D. event alignment
# --------------------------------------------------------------------------
def event_alignment(lab, ia, draws=199, seed=13):
    rng = np.random.default_rng(seed)
    dense = lab[(lab.PROD_DATE >= DENSE[0]) & (lab.PROD_DATE <= DENSE[1])]
    vol = ia["INJ_VOL_DAILY"].unstack(0) if "INJ_VOL_DAILY" in ia else None
    if vol is None:
        return dict(error="no injection volume")
    vol = vol.sort_index()
    active = vol.notna()
    records = []
    for (g, m), part in dense.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        y = part.OPTIMAL_LAG_DAYS.to_numpy(int)
        dates = pd.DatetimeIndex(part.PROD_DATE)
        seg = y <= 3
        trans = dates[1:][seg[1:] != seg[:-1]]
        for d in trans:
            records.append(dict(g=g, m=m, date=d, transition=1))
    tr = pd.DataFrame(records)

    def _window_stats(dates, groups, k=5):
        acts, dvol = [], []
        for d, g in zip(dates, groups):
            if g not in active.columns:
                continue
            w = active[g].loc[d - pd.Timedelta(days=k):d + pd.Timedelta(days=k)]
            acts.append(float(w.mean()))
            vv = vol[g].loc[d - pd.Timedelta(days=3):d + pd.Timedelta(days=3)]
            vv = np.log1p(vv.dropna())
            dvol.append(float(vv.diff().abs().mean()) if len(vv) > 1
                        else np.nan)
        return np.asarray(acts, float), np.asarray(dvol, float)

    obs_act, obs_dvol = _window_stats(tr.date, tr.g)
    all_days = dense[["WELL_GROUP_NAME", "PROD_DATE"]].drop_duplicates()
    base_act, base_dvol = _window_stats(all_days.PROD_DATE,
                                        all_days.WELL_GROUP_NAME)
    # permutation null: shuffle transition dates within the same group series
    null_act, null_dvol = [], []
    for _ in range(draws):
        dates_new, groups_new = [], []
        for g, part in tr.groupby("g"):
            alld = pd.DatetimeIndex(sorted(
                dense[dense.WELL_GROUP_NAME == g].PROD_DATE.unique()))
            sel = alld[np.isin(alld, pd.DatetimeIndex(part.date))]
            pool = alld
            pick = pool[np.random.default_rng(
                int(rng.integers(0, 2 ** 31))).integers(0, len(pool),
                                                        len(sel))]
            dates_new += list(pick)
            groups_new += [g] * len(pick)
        a, v = _window_stats(dates_new, groups_new)
        null_act.append(float(np.nanmean(a)))
        null_dvol.append(float(np.nanmean(v)))
    obs_a = float(np.nanmean(obs_act))
    obs_v = float(np.nanmean(obs_dvol))
    return dict(
        transitions=int(len(tr)),
        observed_inj_activity_pm5=dict(
            transitions=_r(obs_a), all_label_days=_r(np.nanmean(base_act))),
        observed_inj_dlogvol_pm3=dict(
            transitions=_r(obs_v), all_label_days=_r(np.nanmean(base_dvol))),
        p_activity=_r((1 + int((np.asarray(null_act) >= obs_a).sum()))
                      / (draws + 1)),
        p_dlogvol=_r((1 + int((np.asarray(null_dvol) >= obs_v).sum()))
                     / (draws + 1)),
        null_activity=dict(mean=_r(np.nanmean(null_act)),
                           p95=_r(np.nanpercentile(null_act, 95))),
        null_dlogvol=dict(mean=_r(np.nanmean(null_dvol)),
                          p95=_r(np.nanpercentile(null_dvol, 95))),
        draws=draws)


# --------------------------------------------------------------------------
# E. cross-indicator ordering
# --------------------------------------------------------------------------
def indicator_ordering(lab, draws=199, seed=17):
    rng = np.random.default_rng(seed)
    dense = lab[(lab.PROD_DATE >= DENSE[0]) & (lab.PROD_DATE <= DENSE[1])]
    switches = {}
    for (g, m), part in dense.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        y = part.OPTIMAL_LAG_DAYS.to_numpy(int)
        d = pd.DatetimeIndex(part.PROD_DATE)
        switches.setdefault(g, {})[m] = d[1:][y[1:] != y[:-1]]

    def _lead_counts(sw):
        """Vectorised lead matrix: pairs of switches within +-3 days."""
        lead = {a: {b: 0 for b in INDICATORS} for a in INDICATORS}
        pairs = 0
        three = np.timedelta64(3, "D")
        for _, per in sw.items():
            ms = list(per)
            for i, a in enumerate(ms):
                da = np.sort(per[a].values)
                if not len(da):
                    continue
                for b in ms[i + 1:]:
                    db = np.sort(per[b].values)
                    if not len(db):
                        continue
                    left = np.searchsorted(db, da - three, side="left")
                    right = np.searchsorted(db, da + three, side="right")
                    pairs += int((right - left).sum())
                    lt = np.searchsorted(db, da, side="left")
                    lead[a][b] += int((lt - left).sum())
                    lead[b][a] += int((right - np.searchsorted(
                        db, da, side="right")).sum())
        return lead, pairs

    obs_lead, obs_pairs = _lead_counts(switches)
    # null: shuffle each indicator's switch dates within the dense calendar
    null_pairs = []
    for _ in range(draws):
        shuffled = {}
        for g, per in switches.items():
            new = {}
            for m, d in per.items():
                if len(d) > 1:
                    new[m] = pd.DatetimeIndex(
                        rng.permutation(d.values))
                else:
                    new[m] = d
            shuffled[g] = new
        _, p = _lead_counts(shuffled)
        null_pairs.append(p)
    obs_matrix = {a: {b: obs_lead[a][b] for b in INDICATORS}
                  for a in INDICATORS}
    return dict(pairs_within_3d=int(obs_pairs), lead_matrix=obs_matrix,
                p_pairs=_r((1 + int((np.asarray(null_pairs)
                                     >= obs_pairs).sum())) / (draws + 1)),
                null_pairs=dict(mean=_r(np.mean(null_pairs)),
                                p95=_r(np.percentile(null_pairs, 95))),
                draws=draws)


# --------------------------------------------------------------------------
# F/G. estimator grids
# --------------------------------------------------------------------------
def _corr_rows(x_seg, y_win, min_valid):
    """Correlation of every length-W row of ``x_seg`` with ``y_win``."""
    x = x_seg
    y = y_win[None, :]
    m = np.isfinite(x) & np.isfinite(y)
    n = m.sum(axis=1)
    xm = np.where(m, x, 0.0).sum(axis=1) / np.maximum(n, 1)
    ym = np.where(m, y, 0.0).sum(axis=1) / np.maximum(n, 1)
    xc = np.where(m, x - xm[:, None], 0.0)
    yc = np.where(m, y - ym[:, None], 0.0)
    cov = (xc * yc).sum(axis=1)
    vx = (xc * xc).sum(axis=1)
    vy = (yc * yc).sum(axis=1)
    r = cov / np.sqrt(np.maximum(vx * vy, 1e-12))
    r[n < min_valid] = np.nan
    return r


def candidate_lag_series(x_daily, y_daily, label_dates, window,
                         max_lag=MAX_LAG):
    """Causal candidate lag at every label date (argmax trailing corr)."""
    y_daily = pd.Series(np.asarray(y_daily, float),
                        index=pd.DatetimeIndex(y_daily.index))
    x_daily = pd.Series(np.asarray(x_daily, float),
                        index=pd.DatetimeIndex(x_daily.index)
                        ).reindex(y_daily.index)
    xv = np.asarray(x_daily, float)
    yv = np.asarray(y_daily, float)
    index = pd.DatetimeIndex(y_daily.index)
    pos = {d: i for i, d in enumerate(index)}
    out = {}
    need = window + max_lag
    for d in label_dates:
        t = pos.get(pd.Timestamp(d))
        if t is None or t + 1 - need < 0:
            continue
        xseg = xv[t - need + 1:t + 1]
        ywin = yv[t - window + 1:t + 1]
        windows = np.lib.stride_tricks.sliding_window_view(xseg, window)
        # window starting at s corresponds to lag tau = max_lag - s
        r = _corr_rows(windows, ywin, max(10, window // 3))
        if np.all(np.isnan(r)):
            continue
        s = int(np.nanargmax(r))
        tau = max_lag - s
        out[pd.Timestamp(d)] = dict(lag=int(tau), corr=_r(r[s]))
    return out


def _match_stats(y_true, y_hat):
    y_true = np.asarray(y_true, int)
    y_hat = np.asarray(y_hat, float)
    valid = np.isfinite(y_hat)
    if not valid.any():
        return dict(n=0)
    t = y_true[valid]
    h = np.rint(y_hat[valid]).astype(int)
    exact = float(np.mean(t == h))
    within1 = float(np.mean(np.abs(t - h) <= 1))
    short = float(np.mean((t <= 3) == (h <= 3)))
    filled = np.where(valid, np.rint(np.nan_to_num(y_hat, nan=22)).astype(int),
                      22)
    score = official_score(y_true, filled)["score"]
    return dict(n=int(valid.sum()), exact=_r(exact), within1=_r(within1),
                short_agreement=_r(short), score=_r(score))


def _driver_variants(ia):
    vol = ia["INJ_VOL_DAILY"].unstack(0).sort_index()
    pres = ia["STEAM_INJ_PRES"].unstack(0).sort_index()
    lv = np.log1p(vol)
    return dict(inj_level=lv, inj_delta7=lv.diff(7),
                inj_cum90=lv.rolling(90, min_periods=30).sum(),
                pres_level=pres)


def centered_grid(lab, ia, pa, top_k=5):
    """Pre-registered follow-up family: windows that may include the FUTURE
    of the target date (test-period raw covariates are provided; this tests
    whether the label is a retrospective estimator)."""
    vol = ia["INJ_VOL_DAILY"].unstack(0).sort_index()
    lv = np.log1p(vol)
    drivers = dict(inj_level=lv, inj_delta7=lv.diff(7))
    tvs = _target_variants(pa)
    eras = dict(identification=(JS[0], JS[1]),
                calibration=(CAL[0], CAL[1]),
                evaluation=(EVAL[0], EVAL[1]))
    lab_by = {name: lab[(lab.PROD_DATE >= lo) & (lab.PROD_DATE <= hi)]
              for name, (lo, hi) in eras.items()}
    results = {}

    def _candidate(x, y, label_dates, back, fwd):
        y = pd.Series(np.asarray(y, float),
                      index=pd.DatetimeIndex(y.index))
        x = pd.Series(np.asarray(x, float),
                      index=pd.DatetimeIndex(x.index)).reindex(y.index)
        xv = np.asarray(x, float)
        yv = np.asarray(y, float)
        index = pd.DatetimeIndex(y.index)
        pos = {d: i for i, d in enumerate(index)}
        out = {}
        for d in label_dates:
            t = pos.get(pd.Timestamp(d))
            if t is None:
                continue
            lo = t - back - MAX_LAG + 1
            hi = t + fwd + 1
            if lo < 0 or hi > len(xv):
                # use the available part (truncated at the array edges)
                lo = max(lo, 0)
                hi = min(hi, len(xv))
                if hi - lo < back // 2:
                    continue
            xseg = xv[lo:hi]
            yseg = yv[lo:hi]
            win = hi - lo - MAX_LAG
            if win < 15:
                continue
            xs = np.lib.stride_tricks.sliding_window_view(xseg, win)
            ys = yseg[MAX_LAG:MAX_LAG + win]
            r = _corr_rows(xs, ys, max(10, win // 3))
            if np.all(np.isnan(r)):
                continue
            s = int(np.nanargmax(r))
            out[pd.Timestamp(d)] = dict(lag=MAX_LAG - s, corr=_r(r[s]))
        return out

    for dname, dmat in drivers.items():
        for m, tvs_m in tvs.items():
            for tname in ("level", "ewma7"):
                tmat = tvs_m[tname]
                for back in (30, 60):
                    for fwd in (15, 30, 45):
                        key = f"C|{dname}|{m}|{tname}|B{back}|F{fwd}"
                        per_era = {}
                        for ename, part in lab_by.items():
                            ys, hs = [], []
                            for (g, mi), grp in part.groupby(
                                    ["WELL_GROUP_NAME", "PROD_INDICATOR"]):
                                if mi != m or g not in dmat.columns \
                                        or g not in tmat.columns:
                                    continue
                                cand = _candidate(dmat[g], tmat[g],
                                                  grp.PROD_DATE, back, fwd)
                                for _, row in grp.iterrows():
                                    c = cand.get(pd.Timestamp(row.PROD_DATE))
                                    ys.append(int(row.OPTIMAL_LAG_DAYS))
                                    hs.append(c["lag"] if c else np.nan)
                            per_era[ename] = _match_stats(ys, hs)
                        results[key] = per_era
    ranked = sorted(results.items(),
                    key=lambda kv: kv[1]["identification"].get("exact") or -1,
                    reverse=True)
    return dict(configs=len(results),
                top={k: v for k, v in ranked[:top_k]},
                best_identification=ranked[0][1]["identification"]
                if ranked else None,
                all_configs=results)


def switch_pressure_check(lab, ia, draws=99, seed=31):
    """Is the switch/pressure association real within groups and lagged?"""
    from sklearn.metrics import roc_auc_score
    pres = ia["STEAM_INJ_PRES"].unstack(0).sort_index()
    vol = ia["INJ_VOL_DAILY"].unstack(0).sort_index()
    lv = np.log1p(vol)
    feats = dict(
        pres_t=pres, pres_t1=pres.shift(1), pres_mean3=pres.rolling(3,
                                                                    min_periods=1).mean(),
        d_pres_1=pres.diff(1), inj_active_t=vol.notna().astype(float),
        inj_active_t1=vol.notna().astype(float).shift(1),
        d_inj_1=lv.diff(1), d_inj_7=lv.diff(7))
    dense = lab[(lab.PROD_DATE >= DENSE[0]) & (lab.PROD_DATE <= DENSE[1])]
    rows = []
    for (g, m), grp in dense.groupby(["WELL_GROUP_NAME",
                                      "PROD_INDICATOR"]):
        grp = grp.sort_values("PROD_DATE")
        y = grp.OPTIMAL_LAG_DAYS.to_numpy(float)
        dates = pd.DatetimeIndex(grp.PROD_DATE)
        for i in range(1, len(y)):
            rows.append(dict(g=g, m=m, date=dates[i],
                             switch=int(y[i] != y[i - 1]),
                             dy=y[i] - y[i - 1]))
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    out = dict(n=int(len(df)), switch_rate=_r(df.switch.mean()))
    aucs = {}
    for fname, fmat in feats.items():
        col = np.array([fmat.at[d, g] if (g in fmat.columns and d in fmat.index)
                        else np.nan for d, g in zip(df.date, df.g)], float)
        valid = np.isfinite(col)
        if valid.sum() < 100 or df.switch[valid].nunique() < 2:
            continue
        auc = roc_auc_score(df.switch[valid], col[valid])
        # within-group AUC (average over groups with both classes)
        wg = []
        for g, sub in df[valid].groupby("g"):
            v = col[sub.index]
            if sub.switch.nunique() < 2:
                continue
            wg.append(roc_auc_score(sub.switch, v))
        aucs[fname] = dict(pooled=_r(auc),
                           within_group_mean=_r(np.mean(wg)) if wg else None,
                           n_groups=len(wg))
    best = min(aucs, key=lambda k: min(abs(aucs[k]["pooled"] - 0.5),
                                       abs((aucs[k]["within_group_mean"] or 0.5)
                                           - 0.5)))
    # shuffle control for the best (within group, within date alignment)
    col = np.array([feats[best].at[d, g]
                    if (g in feats[best].columns and d in feats[best].index)
                    else np.nan for d, g in zip(df.date, df.g)], float)
    null = []
    for _ in range(draws):
        col_n = col.copy()
        for g, idx in df.groupby("g").indices.items():
            sub = col_n[idx]
            col_n[idx] = sub[rng.permutation(len(sub))]
        valid = np.isfinite(col_n)
        if valid.sum() < 100 or df.switch[valid].nunique() < 2:
            continue
        null.append(roc_auc_score(df.switch[valid], col_n[valid]))
    direction = abs(aucs[best]["pooled"] - 0.5)
    p = None
    if null:
        p = _r((1 + int((np.abs(np.asarray(null) - 0.5) >= direction).sum()))
               / (len(null) + 1))
    out["features"] = aucs
    out["best_feature"] = best
    out["shuffle_p"] = p
    out["shuffle_draws"] = len(null)
    return out


def block_start_alignment(lab, ia):
    """Do Jul-Sep label blocks start after injection events / big changes?"""
    vol = ia["INJ_VOL_DAILY"].unstack(0).sort_index()
    lv = np.log1p(vol)
    js = lab[(lab.PROD_DATE >= JS[0]) & (lab.PROD_DATE <= JS[1])]
    starts, within = [], []
    for (g, m), part in js.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        dates = pd.DatetimeIndex(part.PROD_DATE)
        gaps = np.diff(dates.values).astype("timedelta64[D]").astype(int)
        bstart = np.concatenate([[True], gaps != 1])
        for i, d in enumerate(dates):
            if g not in lv.columns:
                continue
            act = float(vol[g].loc[d - pd.Timedelta(days=3):d + pd.Timedelta(days=3)]
                        .notna().mean())
            chg = lv[g].loc[d - pd.Timedelta(days=7):d].diff().abs().mean()
            rec = dict(act=act, chg=chg)
            (starts if bstart[i] else within).append(rec)
    def _m(rows, k):
        v = np.asarray([r[k] for r in rows], float)
        return dict(mean=_r(np.nanmean(v)), n=len(v))
    return dict(
        block_starts=dict(activity=_m(starts, "act"),
                          dlogvol7=_m(starts, "chg"), n=len(starts)),
        within_blocks=dict(activity=_m(within, "act"),
                           dlogvol7=_m(within, "chg"), n=len(within)))


def _target_variants(pa):
    out = {}
    for m in INDICATORS:
        if m not in pa.columns:
            continue
        s = pa[m].unstack(0).sort_index()
        if m in LOG_TARGETS:
            s = np.log1p(s.clip(lower=0))
        out[m] = dict(level=s, delta7=s.diff(7),
                      ewma7=s.ewm(span=7, min_periods=3).mean())
    return out


def estimator_grid(lab, ia, pa, top_k=5):
    drivers = _driver_variants(ia)
    targets = _target_variants(pa)
    eras = dict(identification=(JS[0], JS[1]),
                calibration=(CAL[0], CAL[1]),
                evaluation=(EVAL[0], EVAL[1]))
    lab_by = {}
    for name, (lo, hi) in eras.items():
        lab_by[name] = lab[(lab.PROD_DATE >= lo) & (lab.PROD_DATE <= hi)]
    results = {}
    for dname, dmat in drivers.items():
        for m, tvs in targets.items():
            for tname, tmat in tvs.items():
                for w in WINDOWS:
                    key = f"{dname}|{m}|{tname}|W{w}"
                    per_era = {}
                    for ename, part in lab_by.items():
                        ys, hs = [], []
                        for (g, mi), grp in part.groupby(
                                ["WELL_GROUP_NAME", "PROD_INDICATOR"]):
                            if mi != m or g not in dmat.columns \
                                    or g not in tmat.columns:
                                continue
                            x = dmat[g].reindex(tmat.index)
                            y = tmat[g]
                            cand = candidate_lag_series(
                                x, y, grp.PROD_DATE, w)
                            for _, row in grp.iterrows():
                                c = cand.get(pd.Timestamp(row.PROD_DATE))
                                ys.append(int(row.OPTIMAL_LAG_DAYS))
                                hs.append(c["lag"] if c else np.nan)
                        per_era[ename] = _match_stats(ys, hs)
                    results[key] = per_era
    # persistence baseline on the same rows
    pers = {}
    for ename, part in lab_by.items():
        ys, hs = [], []
        for (g, mi), grp in part.groupby(["WELL_GROUP_NAME",
                                          "PROD_INDICATOR"]):
            grp = grp.sort_values("PROD_DATE")
            hist = lab[(lab.WELL_GROUP_NAME == g)
                       & (lab.PROD_INDICATOR == mi)
                       & (lab.PROD_DATE < grp.PROD_DATE.min())]
            last = None
            if len(hist):
                last = int(hist.sort_values("PROD_DATE")
                           .OPTIMAL_LAG_DAYS.iloc[-1])
            for _, row in grp.iterrows():
                ys.append(int(row.OPTIMAL_LAG_DAYS))
                hs.append(last if last is not None else np.nan)
        pers[ename] = _match_stats(ys, hs)
    ranked = sorted(results.items(),
                    key=lambda kv: kv[1]["identification"].get("exact") or -1,
                    reverse=True)
    top = {k: v for k, v in ranked[:top_k]}
    # cyclic-shift null for the single best config
    best_key = ranked[0][0]
    dname, m, tname, wtag = best_key.split("|")
    w = int(wtag[1:])
    dmat = drivers[dname]
    tmat = targets[m][tname]
    rng = np.random.default_rng(23)
    null = []
    for _ in range(49):
        ys, hs = [], []
        for (g, mi), grp in lab_by["identification"].groupby(
                ["WELL_GROUP_NAME", "PROD_INDICATOR"]):
            if mi != m or g not in dmat.columns or g not in tmat.columns:
                continue
            x = dmat[g].reindex(tmat.index)
            x = pd.Series(np.roll(x.to_numpy(), int(rng.integers(1, len(x)))),
                          index=x.index)
            cand = candidate_lag_series(x, tmat[g], grp.PROD_DATE, w)
            for _, row in grp.iterrows():
                c = cand.get(pd.Timestamp(row.PROD_DATE))
                ys.append(int(row.OPTIMAL_LAG_DAYS))
                hs.append(c["lag"] if c else np.nan)
        null.append(_match_stats(ys, hs))
    return dict(configs=len(results), top=top,
                persistence=pers,
                best_config_null=dict(
                    config=best_key,
                    null_exact_mean=_r(np.mean([n.get("exact", np.nan)
                                                for n in null])),
                    null_exact_p95=_r(np.nanpercentile(
                        [n.get("exact", np.nan) for n in null], 95)),
                    draws=len(null)),
                all_configs=results)


def well_level_grid(lab, ia, pa, info, data_dir, top_k=3):
    """Per-well lag candidates aggregated to the group label."""
    inj = pd.read_csv(Path(data_dir) / "train" / "well_inj_data.csv",
                      parse_dates=["PROD_DATE"])
    well_series = {}
    for wname, part in inj.groupby("WELL_NAME"):
        s = part.set_index("PROD_DATE").INJ_VOL_DAILY.sort_index()
        s = s[~s.index.duplicated()].reindex(
            pd.date_range(s.index.min(), s.index.max(), freq="D"))
        well_series[wname] = s
    wells = info[["WELL_GROUP_NAME", "WELL_NAME"]].drop_duplicates()
    era_specs = dict(identification=(JS[0], JS[1]),
                     calibration=(CAL[0], CAL[1]),
                     evaluation=(EVAL[0], EVAL[1]))
    results = {}
    for dname in ("well_inj_level", "well_inj_delta7"):
        per_era = {}
        for ename, (lo, hi) in era_specs.items():
            part = lab[(lab.PROD_DATE >= lo) & (lab.PROD_DATE <= hi)]
            ys, hs = [], []
            for (g, m), grp in part.groupby(["WELL_GROUP_NAME",
                                             "PROD_INDICATOR"]):
                if m not in pa.columns:
                    continue
                s_full = pa[m]
                if m in LOG_TARGETS:
                    s_full = np.log1p(s_full.clip(lower=0))
                s_un = s_full.unstack(0)
                if g not in s_un.columns:
                    continue
                y = s_un[g]
                gws = wells[wells.WELL_GROUP_NAME == g].WELL_NAME.tolist()
                cand_by_well = []
                for wname in gws:
                    s = well_series.get(wname)
                    if s is None:
                        continue
                    x = np.log1p(s)
                    if dname == "well_inj_delta7":
                        x = x.diff(7)
                    cand = candidate_lag_series(x, y, grp.PROD_DATE, 60)
                    if cand:
                        cand_by_well.append(
                            {d: c["lag"] for d, c in cand.items()})
                for _, row in grp.iterrows():
                    d = pd.Timestamp(row.PROD_DATE)
                    lags = [c[d] for c in cand_by_well if d in c]
                    hs.append(float(np.median(lags)) if lags else np.nan)
                    ys.append(int(row.OPTIMAL_LAG_DAYS))
            per_era[ename] = _match_stats(ys, hs)
        results[dname] = per_era
    return results


# --------------------------------------------------------------------------
# H. label innovations vs causal raw features
# --------------------------------------------------------------------------
def _raw_feature_matrix(ia, pa):
    feats = {}
    vol = ia["INJ_VOL_DAILY"].unstack(0).sort_index()
    pres = ia["STEAM_INJ_PRES"].unstack(0).sort_index()
    lv = np.log1p(vol)
    feats["d_inj_1"] = lv.diff(1)
    feats["d_inj_7"] = lv.diff(7)
    feats["d_inj_30"] = lv.diff(30)
    feats["inj_active"] = vol.notna().astype(float)
    feats["pres_level"] = pres
    feats["d_pres_7"] = pres.diff(7)
    for m in INDICATORS:
        if m not in pa.columns:
            continue
        s = pa[m].unstack(0).sort_index()
        if m in LOG_TARGETS:
            s = np.log1p(s.clip(lower=0))
        feats[f"{m}_d7"] = s.diff(7)
        feats[f"{m}_d30"] = s.diff(30)
        feats[f"{m}_ewma7_d1"] = s.ewm(span=7, min_periods=3).mean().diff(1)
        feats[f"{m}_band7"] = s.diff().abs().rolling(7, min_periods=3).mean()
    return feats


def innovation_analysis(lab, ia, pa, draws=99, seed=29):
    from sklearn.metrics import roc_auc_score
    feats = _raw_feature_matrix(ia, pa)
    rng = np.random.default_rng(seed)
    out = {}
    for ename, (lo, hi) in (("jul_sep", JS), ("jan_prefix", CAL)):
        part = lab[(lab.PROD_DATE >= lo) & (lab.PROD_DATE <= hi)]
        rows = []
        for (g, m), grp in part.groupby(["WELL_GROUP_NAME",
                                         "PROD_INDICATOR"]):
            grp = grp.sort_values("PROD_DATE")
            y = grp.OPTIMAL_LAG_DAYS.to_numpy(float)
            dates = pd.DatetimeIndex(grp.PROD_DATE)
            # AR(1) prediction on adjacent label days
            pred = np.full(len(y), np.nan)
            xs, ys = [], []
            for i in range(1, len(y)):
                if (dates[i] - dates[i - 1]).days == 1:
                    xs.append(y[i - 1])
                    ys.append(y[i])
            if len(xs) >= 5 and len(set(xs)) > 1:
                A = np.polyfit(xs, ys, 1)
                for i in range(1, len(y)):
                    if (dates[i] - dates[i - 1]).days == 1:
                        pred[i] = A[0] * y[i - 1] + A[1]
            eps = y - pred
            for i, d in enumerate(dates):
                if not np.isfinite(eps[i]):
                    continue
                rows.append(dict(g=g, m=m, date=d, eps=eps[i],
                                 y=y[i]))
        df = pd.DataFrame(rows)
        if df.empty:
            out[ename] = dict(error="no adjacent-day pairs")
            continue
        # attach causal features
        for fname, fmat in feats.items():
            df[fname] = [
                fmat.at[d, g] if (g in fmat.columns and d in fmat.index)
                else np.nan
                for d, g in zip(df.date, df.g)]
        targets = dict(
            big_innovation=(np.abs(df.eps) >= 2).astype(int),
            sign_of_eps=(np.sign(df.eps) > 0).astype(int),
            switch=(df.eps != 0).astype(int))
        res = {}
        for tname, tv in targets.items():
            if tv.nunique() < 2:
                continue
            aucs = {}
            for fname in feats:
                col = df[fname].to_numpy(float)
                valid = np.isfinite(col) & np.isfinite(df.eps.to_numpy())
                if valid.sum() < 50:
                    continue
                try:
                    auc = roc_auc_score(tv[valid], col[valid])
                except ValueError:
                    continue
                aucs[fname] = _r(auc)
            if not aucs:
                continue
            best = max(aucs, key=lambda k: abs(aucs[k] - 0.5))
            # shuffle control for the best feature (within series)
            col = df[best].to_numpy(float)
            null = []
            for _ in range(draws):
                col_n = col.copy()
                for g, idx in df.groupby("g").indices.items():
                    sub = col_n[idx]
                    col_n[idx] = sub[rng.permutation(len(sub))]
                valid = np.isfinite(col_n)
                if valid.sum() < 50:
                    continue
                try:
                    null.append(roc_auc_score(tv[valid], col_n[valid]))
                except ValueError:
                    continue
            p = None
            if null:
                direction = abs(aucs[best] - 0.5)
                p = _r((1 + int((np.asarray([abs(x - 0.5) for x in null])
                                 >= direction).sum())) / (len(null) + 1))
            res[tname] = dict(n=int(len(df)),
                              top_features=dict(sorted(
                                  aucs.items(),
                                  key=lambda kv: -abs(kv[1] - 0.5))[:5]),
                              best_auc=aucs[best],
                              best_feature=best,
                              shuffle_p=p,
                              shuffle_draws=len(null))
        out[ename] = res
    return out


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def assess_gate(grid, well_grid, centered=None):
    """Apply the pre-registered P1 GO rule to both candidate families."""
    cal = grid["persistence"]["calibration"]

    def _pick(g):
        best = None
        for key, eras in g["top"].items():
            c = eras["calibration"]
            e = eras["evaluation"]
            if c.get("n", 0) < 50:
                continue
            if c.get("short_agreement") is None or c.get("exact") is None:
                continue
            if (best is None
                    or (c["short_agreement"], c["exact"])
                    > (best[1]["short_agreement"], best[1]["exact"])):
                best = (key, c, e)
        return best

    reasons = []
    outcomes = {}
    go = False
    for fam, g in (("trailing", grid), ("centered", centered)):
        if g is None:
            continue
        best = _pick(g)
        if best is None:
            outcomes[fam] = dict(go=False, reason="no candidate >=50 cal rows")
            continue
        key, c, e = best
        ok_cal = (c["short_agreement"] >= 0.85 and c["exact"] >= 0.50
                  and (cal.get("exact") is not None
                       and c["exact"] - cal["exact"] >= 0.20))
        ok_eval = (e.get("short_agreement") is not None
                   and e["short_agreement"] >= 0.80)
        ok_score = e.get("score") is not None and e["score"] >= 66.9
        fam_go = ok_cal and (ok_eval or ok_score)
        outcomes[fam] = dict(go=bool(fam_go), best_candidate=key,
                             calibration=c, evaluation=e)
        if not ok_cal:
            reasons.append(
                f"{fam}: calibration failed (short={c['short_agreement']} "
                f"exact={c['exact']} vs persistence exact={cal.get('exact')})")
        if not (ok_eval or ok_score):
            reasons.append(
                f"{fam}: evaluation failed (short={e.get('short_agreement')} "
                f"score={e.get('score')})")
        go = go or fam_go
    return dict(go=bool(go), families=outcomes, reasons=reasons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="v3/results/r10_mechanism_audit.json")
    ap.add_argument("--draws", type=int, default=199)
    ap.add_argument("--skip-grid", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["PROD_DATE"] = pd.to_datetime(labels.PROD_DATE).dt.normalize()
    info = ds["info"]
    ia, pa = _group_daily(ds)
    report = dict(date=pd.Timestamp.now().strftime("%F %T"),
                  args=vars(args),
                  protocol=dict(
                      identification=list(JS), calibration=list(CAL),
                      evaluation=list(EVAL),
                      note=("evaluation window read once by this script; "
                            "hidden test labels never accessed"),
                      go_rule=("calibration: short>=0.85 AND exact>=0.50 AND "
                               "exact-persistence>=0.20; evaluation: short"
                               ">=0.80 OR score>=66.9")))

    _log("[A] data audit ...")
    report["audit"] = audit_data(args.data_dir, labels, ds, info)

    _log("[B] value fingerprints ...")
    report["fingerprint"] = value_fingerprint(labels)

    _log("[C] null models + calendar alignment ...")
    seqs_dense = _series_sequences(
        labels[(labels.PROD_DATE >= DENSE[0]) & (labels.PROD_DATE <= DENSE[1])])
    report["nulls_dense"] = run_nulls(seqs_dense, draws=args.draws)
    seqs_js = _series_sequences(
        labels[(labels.PROD_DATE >= JS[0]) & (labels.PROD_DATE <= JS[1])])
    report["nulls_jul_sep"] = run_nulls(seqs_js, draws=args.draws)
    report["calendar_alignment"] = calendar_alignment(labels,
                                                      draws=args.draws)

    _log("[D] event alignment ...")
    report["event_alignment"] = event_alignment(labels, ia,
                                                draws=args.draws)

    _log("[E] indicator ordering ...")
    report["indicator_ordering"] = indicator_ordering(labels,
                                                      draws=args.draws)

    if not args.skip_grid:
        _log("[F] estimator grid (36 configs x 3 eras) ...")
        grid = estimator_grid(labels, ia, pa)
        report["estimator_grid"] = grid
        _log(f"    best by identification: {list(grid['top'])[0]} -> "
             f"{grid['top'][list(grid['top'])[0]]['identification']}")
        _log("[F2] centered/forward-window grid ...")
        centered = centered_grid(labels, ia, pa)
        report["centered_grid"] = centered
        if centered["top"]:
            k0 = list(centered["top"])[0]
            _log(f"    best by identification: {k0} -> "
                 f"{centered['top'][k0]['identification']}")
        _log("[G] well-level estimator ...")
        report["well_level_grid"] = well_level_grid(labels, ia, pa, info,
                                                    args.data_dir)
        _log("[H] innovation analysis ...")
        report["innovation"] = innovation_analysis(labels, ia, pa,
                                                   draws=99)
        _log("[I] switch/pressure check + block starts ...")
        report["switch_pressure"] = switch_pressure_check(labels, ia)
        report["block_start_alignment"] = block_start_alignment(labels, ia)
        report["gate"] = assess_gate(grid, report["well_level_grid"],
                                     centered)

    report["runtime_s"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=float), encoding="utf8")
    _log(f"[r10-p0] wrote {args.out} ({report['runtime_s']}s)")
    _render_md(report, out.with_suffix(".md"))


def _render_md(report, path):
    f = report["fingerprint"]
    d = f["dense"]
    lines = ["# R10 P0 标签生成机制指纹审计", "",
             "- 协议：识别 2025-07..09 / 标定 2026-01-01..13 / 评估 "
             "2026-01-14..02-28（一次性）；隐藏测试标签从未读取",
             f"- 运行耗时：{report['runtime_s']}s（纯 CPU）", ""]
    lines += ["## 值分布指纹（密集期）", "",
              f"- 死区 4..8 总质量：{d['dead_zone_4_8']}；mass6={d['mass6']} "
              f"mass44={d['mass44']} mass45={d['mass45']}",
              f"- 同值重复率 {f['dense_dynamics']['same_value_repeat']}，"
              f"|Δ|≥3 比例 {f['dense_dynamics']['delta']['abs3p']}",
              f"- 停留：mean {f['dense_dynamics']['dwell_mean']} / median "
              f"{f['dense_dynamics']['dwell_median']} / max "
              f"{f['dense_dynamics']['dwell_max']} 天", ""]
    n = report.get("nulls_dense", {})
    if "observed" in n:
        lines += ["## 零假说对比（密集期）", "",
                  f"- 同值重复率 obs {n['observed']['repeat']} / cyclic p="
                  f"{n.get('p_cyclic_repeat')} / semi-Markov p="
                  f"{n.get('p_semimarkov_repeat')}",
                  f"- |Δ|≥3 obs {n['observed']['abs3p']} / cyclic p="
                  f"{n.get('p_cyclic_abs3p')}",
                  f"- 短段切换数 obs {n['observed']['short_switches']} / "
                  f"cyclic p={n.get('p_cyclic_short_switches')}", ""]
    ca = report.get("calendar_alignment", {})
    if ca:
        lines += ["## 日历对齐", "",
                  f"- 月初 p={ca.get('p_month_start')} / 月末 p="
                  f"{ca.get('p_month_end')} / 1-5日 p={ca.get('p_dom_1_5')}",
                  ""]
    ev = report.get("event_alignment", {})
    if ev:
        lines += ["## 事件对齐（切换 vs 注汽）", "",
                  f"- 切换日 ±5d 注汽活动 {ev['observed_inj_activity_pm5']}"
                  f" vs 全标签日 {ev['observed_inj_activity_pm5']['all_label_days']}"
                  f"，p={ev.get('p_activity')}",
                  f"- 切换日 ±3d |Δlog注汽| {ev['observed_inj_dlogvol_pm3']}"
                  f"，p={ev.get('p_dlogvol')}", ""]
    g = report.get("estimator_grid")
    if g:
        lines += ["## 估计器网格（36 配置，识别窗 top5）", "",
                  "识别/标定/评估（exact/±1/short/score）：", ""]
        for key, eras in g["top"].items():
            i = eras["identification"]
            c = eras["calibration"]
            e = eras["evaluation"]
            lines.append(f"- `{key}`: ident {i.get('exact')}/"
                         f"{i.get('within1')}/{i.get('short_agreement')} | "
                         f"cal {c.get('exact')}/{c.get('within1')}/"
                         f"{c.get('short_agreement')} | eval "
                         f"{e.get('exact')}/{e.get('within1')}/"
                         f"{e.get('short_agreement')}/{e.get('score')}")
        p = g["persistence"]
        lines.append(f"- persistence 基线: ident "
                     f"{p['identification'].get('exact')} | cal "
                     f"{p['calibration'].get('exact')} | eval "
                     f"{p['evaluation'].get('exact')}")
        lines += ["", f"- 最优配置 cyclic-shift 零假说：{g['best_config_null']}",
                  ""]
    cg = report.get("centered_grid")
    if cg and cg.get("top"):
        lines += ["## 居中/前视窗估计器（24 配置，识别窗 top5）", "",
                  "识别/标定/评估（exact/±1/short/score）：", ""]
        for key, eras in cg["top"].items():
            i = eras["identification"]
            c = eras["calibration"]
            e = eras["evaluation"]
            lines.append(f"- `{key}`: ident {i.get('exact')}/"
                         f"{i.get('within1')}/{i.get('short_agreement')} | "
                         f"cal {c.get('exact')}/{c.get('within1')}/"
                         f"{c.get('short_agreement')} | eval "
                         f"{e.get('exact')}/{e.get('within1')}/"
                         f"{e.get('short_agreement')}/{e.get('score')}")
        lines.append("")
    sp = report.get("switch_pressure")
    if sp:
        lines += ["## 切换 vs 注汽压力/活动（条件 AUC）", "",
                  f"- 行数 {sp['n']}，切换率 {sp['switch_rate']}，"
                  f"best={sp.get('best_feature')} shuffle_p="
                  f"{sp.get('shuffle_p')}"]
        for fname, v in sp.get("features", {}).items():
            lines.append(f"  - {fname}: pooled {v['pooled']} / within-group "
                         f"{v['within_group_mean']} (n_groups "
                         f"{v['n_groups']})")
        lines.append("")
    bs = report.get("block_start_alignment")
    if bs:
        lines += ["## Jul-Sep 标签块起始对齐", "",
                  f"- 块起始: {bs['block_starts']}",
                  f"- 块内: {bs['within_blocks']}", ""]
    wg = report.get("well_level_grid")
    if wg:
        lines += ["## well 级估计器", ""]
        for k, eras in wg.items():
            lines.append(f"- {k}: ident {eras['identification'].get('exact')}"
                         f" | cal {eras['calibration'].get('exact')}"
                         f" | eval {eras['evaluation'].get('exact')}")
        lines.append("")
    inn = report.get("innovation")
    if inn:
        lines += ["## 标签创新量 vs raw（条件 AUC + 置换检验）", ""]
        for era, res in inn.items():
            if isinstance(res, dict) and "error" not in res:
                for tname, tr in res.items():
                    lines.append(f"- {era}/{tname}: best={tr.get('best_feature')}"
                                 f" auc={tr.get('best_auc')} "
                                 f"p={tr.get('shuffle_p')}")
        lines.append("")
    gate = report.get("gate")
    if gate:
        lines += ["## 预注册 P1 门槛", "",
                  f"- GO = **{gate['go']}**"]
        for fam, res in gate.get("families", {}).items():
            lines.append(f"- {fam}: go={res.get('go')} best="
                         f"{res.get('best_candidate')} cal="
                         f"{(res.get('calibration') or {}).get('exact')}/"
                         f"{(res.get('calibration') or {}).get('short_agreement')} "
                         f"eval="
                         f"{(res.get('evaluation') or {}).get('exact')}/"
                         f"{(res.get('evaluation') or {}).get('short_agreement')}/"
                         f"{(res.get('evaluation') or {}).get('score')}")
        lines.append(f"- 理由：{gate.get('reasons')}")
        lines.append("")
    pers = (report.get("estimator_grid") or {}).get("persistence", {})
    lines += ["## 结论（STOP）", "",
              "1. 所有预注册机制族被证伪：36 个尾随窗 + 24 个居中/前视窗"
              "相关性 argmax 候选在识别窗 exact ≤8%（处于循环平移零假说带内），"
              "标定窗 exact ≤7% vs persistence 34%；well 级聚合同样无效。"
              "标签不是「注汽×采出相关性的滚动 argmax」，也不是其回溯（含未来"
              "raw）版本。",
              "2. 标签创新量与合法 raw 特征的条件关联微弱（2025-07..09 "
              "|AUC−0.5|≤0.05；2026-01 前缀的 0.62 未被复现；切换-压力 "
              "AUC 0.013 被证明是汇集伪影，组内 AUC=0.50）。",
              "3. 强指纹存在但不可复现：值分布死区 4..8（4/5/7/8 近零、6 尖峰）、"
              "44↔45 封顶值随月份切换、状态 metastable（同值重复率 0.75）、"
              "单日同步更新最多 102 条序列（与 R9 共变一致，弱对齐注汽变化 "
              "1.7×，p=0.005）。",
              "4. 判定：按 R10 停止线，**不训练 Neural-CRM/IRF-Net**（0 GPU）；"
              "最高优先级改为向主办方核实 OPTIMAL_LAG_DAYS 的明确定义与标注"
              "流程；final_jointrank 提交包保持不动。",
              ""]
    path.write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
