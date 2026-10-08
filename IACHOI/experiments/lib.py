"""Shared experiment library for the IACHOI steam-lag competition.

Reuses the causal signal builders from features.py, adds richer event/state
features, and provides reproducible fitting/evaluation that mirrors the
official forward-time protocol. Experiment scripts import from here.

Honesty rules enforced here:
- All features are causal: at date t only observations <= t are used.
- Label-history features only see labels with PROD_DATE <= origin.
- Validation is chronological; decision parameters are selected only on an
  earlier calibration window and merely reported on the audit window.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features import (read_dataset, build_signals, assemble, make_scenes, KEYS)  # noqa: E402

CACHE_DIR = ROOT / "experiments" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

INDICATORS = ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT",
              "WH_TEMP", "MAX_TUBING_PRES"]
INJ_METRICS = ["INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP", "STEAM_INJ_PRES"]


def log(msg):
    print(f"[exp] {msg}", flush=True)


def load_dataset(data_dir=None):
    data_dir = Path(data_dir) if data_dir else ROOT / "data"
    ds = read_dataset(data_dir, need_test=True)
    return ds


def _group_daily(ds):
    """Group-level daily series for injection and production metrics."""
    inj, prod = ds["inj"], ds["prod"]
    ia = pd.concat([
        inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["INJ_VOL_DAILY", "INJ_LIQ_DAILY"]].sum(),
        inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["WH_TEMP", "STEAM_INJ_PRES"]].mean(),
    ], axis=1)
    pa = pd.concat([
        prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["LIQ_PROD_DAILY", "OIL_PROD_DAILY"]].sum(),
        prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["WATER_CUT", "WH_TEMP", "MAX_TUBING_PRES"]].mean(),
    ], axis=1)
    return ia, pa


def build_extra_signals(ds, base=None):
    """Event/state features on top of features.build_signals output.

    Everything uses only observations at or before the row date. The result is
    merged onto the base signal frame on (group, indicator, date).
    """
    if base is None:
        base = build_signals(ds)
    dates_by_group = {}
    for g, f in base.groupby("WELL_GROUP_NAME"):
        dates_by_group[g] = f.PROD_DATE.to_numpy()
    ia, pa = _group_daily(ds)
    lo = base.PROD_DATE.min()
    hi = base.PROD_DATE.max()
    dates = pd.date_range(lo, hi, freq="D")

    extra_rows = []
    for g, f in base.groupby("WELL_GROUP_NAME", sort=True):
        try:
            ix = ia.loc[g].reindex(dates)
        except KeyError:
            ix = pd.DataFrame(index=dates)
        xvol = ix.get("INJ_VOL_DAILY", pd.Series(np.nan, index=dates)).astype(float)
        active = (xvol.fillna(0) > 0).astype(float)
        # days since last injection day, counting only from observed injections
        last_inj = pd.Series(np.where(active > 0, np.arange(len(dates)), np.nan), index=dates).ffill()
        days_since_inj = pd.Series(np.arange(len(dates)), index=dates) - last_inj
        # current injection run length (consecutive active days ending today)
        run = active.copy()
        run[run == 0] = np.nan
        run_id = (~active.astype(bool)).cumsum()
        runlen = run.groupby(run_id).cumsum()
        runlen = runlen.where(active > 0, 0.0).fillna(0.0)
        # days until next injection is unknowable causally; skip.
        inj_state = pd.DataFrame({
            "x_days_since_inj": days_since_inj,
            "x_inj_active": active,
            "x_inj_run_len": runlen,
            "x_inj_days_30": active.rolling(30, min_periods=1).sum(),
            "x_inj_days_90": active.rolling(90, min_periods=1).sum(),
            "x_inj_vol_sum_30": xvol.rolling(30, min_periods=1).sum(),
            "x_inj_vol_sum_90": xvol.rolling(90, min_periods=1).sum(),
            "x_inj_vol_max_30": xvol.rolling(30, min_periods=1).max(),
            "x_inj_vol_std_90": xvol.rolling(90, min_periods=6).std(),
        }, index=dates)
        # gap structure: previous inter-injection gap
        act_dates = dates[active > 0]
        if len(act_dates) > 1:
            gaps = pd.Series(np.diff(act_dates).astype("timedelta64[D]").astype(float),
                             index=act_dates[1:])
            prev_gap = gaps.reindex(dates).ffill()
        else:
            prev_gap = pd.Series(np.nan, index=dates)
        inj_state["x_prev_inj_gap"] = prev_gap
        # living signal of group-level pressure: injection pressure level/trend
        pres = ix.get("STEAM_INJ_PRES", pd.Series(np.nan, index=dates)).astype(float)
        inj_state["x_pres_mean_30"] = pres.rolling(30, min_periods=3).mean()
        inj_state["x_pres_mean_90"] = pres.rolling(90, min_periods=3).mean()
        pres_h = pres.rolling(15, min_periods=3).mean()
        inj_state["x_pres_trend_30"] = pres_h - pres_h.shift(15)

        for ind in INDICATORS:
            y = pa.loc[g, ind].reindex(dates).astype(float) if (g in pa.index.get_level_values(0)) else pd.Series(np.nan, index=dates)
            d = pd.DataFrame(index=dates)
            half = y.rolling(7, min_periods=3).mean()
            d["x_prod_trend_7"] = half - half.shift(7)
            half = y.rolling(15, min_periods=5).mean()
            d["x_prod_trend_30"] = half - half.shift(15)
            d["x_prod_level_ratio_30_90"] = (y.rolling(30, min_periods=5).mean() /
                                             y.rolling(90, min_periods=10).mean())
            d["x_prod_z_30"] = ((y - y.rolling(30, min_periods=5).mean()) /
                                y.rolling(30, min_periods=5).std())
            rmax = y.rolling(30, min_periods=5).max()
            is_max = (y.fillna(-np.inf) >= rmax).astype(float)
            is_max[rmax.isna()] = np.nan
            pos = pd.Series(np.arange(len(dates), dtype=float), index=dates)
            last_max = pos.where(is_max > 0).ffill()
            d["x_prod_days_since_max_30"] = pos - last_max
            # injection-production level ratio
            d["x_inj_prod_ratio_30"] = (xvol.rolling(30, min_periods=1).mean() /
                                        (y.rolling(30, min_periods=5).mean() + 1e-6))
            t = pd.concat([inj_state, d], axis=1)
            t["WELL_GROUP_NAME"] = g
            t["PROD_INDICATOR"] = ind
            t["PROD_DATE"] = dates
            extra_rows.append(t.reset_index(drop=True))
    extra = pd.concat(extra_rows, ignore_index=True)
    return base.merge(extra, on=KEYS, how="left")


def feature_matrix(queries, signals, labels, feature_names=None, fillna=None):
    x = assemble(queries, signals, labels)
    if "group_code" in x.columns:
        x = x.drop(columns=["group_code"])
    # cross-indicator label-history aggregates (still labels <= origin only)
    x = add_cross_label_features(x, queries, labels)
    if feature_names is not None:
        x = x.reindex(columns=feature_names)
    x = x.replace([np.inf, -np.inf], np.nan)
    if fillna is not None:
        x = x.fillna(fillna)
    return x


def add_cross_label_features(x, queries, labels):
    """Aggregate label-history state across the 5 indicators of the same group.

    Uses only labels with PROD_DATE <= origin (the row's forecast origin).
    """
    q = queries.reset_index(drop=True)
    lab = labels[["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE", "OPTIMAL_LAG_DAYS"]]
    # last-k stats per (group, indicator, origin): reuse simple cumulative view
    out_cols = ["xc_hist_last_mean", "xc_hist_last_std", "xc_hist_last_min",
                "xc_hist_last_max", "xc_hist_last_own_gap",
                "xc_hist_short_frac_mean", "xc_hist_recent_mean_mean"]
    agg = {}
    for (g, origin), qq in q.groupby(["WELL_GROUP_NAME", "origin"], sort=False):
        past = lab[(lab.WELL_GROUP_NAME == g) & (lab.PROD_DATE <= origin)]
        if past.empty:
            continue
        last = past.sort_values("PROD_DATE").groupby("PROD_INDICATOR").OPTIMAL_LAG_DAYS.last()
        recent = (past.sort_values("PROD_DATE").groupby("PROD_INDICATOR").OPTIMAL_LAG_DAYS
                  .apply(lambda s: s.tail(10).mean()))
        shortf = (past.groupby("PROD_INDICATOR").OPTIMAL_LAG_DAYS
                  .apply(lambda s: (s <= 3).mean()))
        record = {
            "xc_hist_last_mean": last.mean(),
            "xc_hist_last_std": last.std(ddof=0),
            "xc_hist_last_min": last.min(),
            "xc_hist_last_max": last.max(),
            "xc_hist_short_frac_mean": shortf.mean(),
            "xc_hist_recent_mean_mean": recent.mean(),
        }
        for idx in qq.index:
            ind = q.loc[idx, "PROD_INDICATOR"]
            last_own = last.get(ind, np.nan)
            row = dict(record)
            row["xc_hist_last_own_gap"] = last_own - record["xc_hist_last_mean"]
            agg[idx] = row
    if agg:
        add = pd.DataFrame.from_dict(agg, orient="index")
        for c in out_cols:
            x[c] = add[c].reindex(x.index).values if c in add else np.nan
    else:
        for c in out_cols:
            x[c] = np.nan
    return x


def build_extra_signals_v2(ds, base, v1):
    """Adds field-level activity and cross-indicator aggregates to v1 extras."""
    inj = ds["inj"].copy()
    inj["act"] = (inj.INJ_VOL_DAILY.fillna(0) > 0)
    day = inj.groupby("PROD_DATE").agg(field_act=("WELL_NAME", "nunique"),
                                       field_vol=("INJ_VOL_DAILY", "sum"))
    day["field_act_30"] = day.field_act.rolling(30, min_periods=1).mean()
    day["field_vol_30"] = day.field_vol.rolling(30, min_periods=1).sum()
    out = v1.merge(day.reset_index(), on="PROD_DATE", how="left")
    # group share of field injection (rolling 30d)
    gvol = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).INJ_VOL_DAILY.sum().rename("gvol").reset_index()
    gvol = gvol.sort_values(["WELL_GROUP_NAME", "PROD_DATE"])
    gvol["x_gvol_30"] = (gvol.groupby("WELL_GROUP_NAME").gvol
                         .rolling(30, min_periods=1).sum().reset_index(level=0, drop=True))
    out = out.merge(gvol[["WELL_GROUP_NAME", "PROD_DATE", "x_gvol_30"]],
                    on=["WELL_GROUP_NAME", "PROD_DATE"], how="left")
    out["x_field_share_30"] = out.x_gvol_30 / (out.field_vol_30 + 1e-6)
    # cross-indicator aggregates at the same (group, date)
    gcols = ["x_prod_trend_30", "x_prod_z_30", "x_prod_level_ratio_30_90",
             "x_inj_prod_ratio_30", "x_prod_days_since_max_30"]
    grp = out.groupby(["WELL_GROUP_NAME", "PROD_DATE"])
    for c in gcols:
        out[f"xc_{c}_mean"] = grp[c].transform("mean")
        out[f"xc_{c}_std"] = grp[c].transform("std")
    return out


def forecast_origins(labels, last_training_date, stride=21, horizon=92):
    first = labels.PROD_DATE.min() + pd.Timedelta(days=45)
    last = pd.Timestamp(last_training_date) - pd.Timedelta(days=21)
    if first > last:
        raise ValueError("Insufficient labeled history")
    return pd.date_range(first, last, freq=f"{stride}D")


def training_queries(labels, until, horizon=92, max_rows=170000, stride=21):
    past = labels.loc[labels.PROD_DATE <= pd.Timestamp(until)].copy()
    origins = forecast_origins(past, until, stride=stride, horizon=horizon)
    return make_scenes(past, origins, horizon=horizon, max_rows=max_rows)


def fit_models(x, y, trees=450, threads=16, seeds=(42,), params=None):
    """Three-head model: P(short) classifier, short conditional, long conditional."""
    from lightgbm import LGBMClassifier, LGBMRegressor
    names = list(x.columns)
    y = np.asarray(y, dtype=int)
    cls = (y <= 3).astype(int)
    common = dict(n_estimators=trees, learning_rate=0.035, num_leaves=23,
                  min_child_samples=30, colsample_bytree=0.85, subsample=0.85,
                  subsample_freq=1, reg_lambda=8.0, verbosity=-1, n_jobs=threads)
    if params:
        common.update(params)
    members = []
    for seed in seeds:
        options = dict(common, random_state=int(seed))
        clf = LGBMClassifier(objective="binary", **options)
        sh = LGBMRegressor(objective="regression_l1", **options)
        lo = LGBMRegressor(objective="regression_l1", **options)
        clf.fit(x, cls)
        sh.fit(x.iloc[np.flatnonzero(cls == 1)], y[cls == 1])
        lo.fit(x.iloc[np.flatnonzero(cls == 0)], y[cls == 0])
        members.append(dict(clf=clf, short=sh, long=lo))
    return dict(members=members, features=names)


def predict_heads(bundle, x):
    x = x.reindex(columns=bundle["features"], fill_value=-999)
    out = []
    for models in bundle["members"]:
        p = models["clf"].predict_proba(x)[:, 1]
        s = models["short"].predict(x)
        l = models["long"].predict(x)
        out.append((p, s, l))
    avg = [np.mean([t[k] for t in out], axis=0) for k in range(3)]
    return np.clip(avg[0], 1e-4, 1 - 1e-4), np.clip(avg[1], 0, 3), np.clip(avg[2], 4, 45)


def short_distribution(y):
    d = np.bincount(np.asarray(y, int)[np.asarray(y, int) <= 3], minlength=4).astype(float) + 1.0
    return d / d.sum()


def decision_values(p, s, l, short_prior, weights=(0.65, 0.35), long_sigma=12.0):
    """Same approximation as scoring.decision (kept for comparability)."""
    from scoring import decision
    return decision(p, s, l, short_prior, long_sigma=long_sigma)


# ---------------------------------------------------------------- evaluation
def exact_expected_utility(p_short, p_dist_short, mu_long, long_spread=None):
    """Vectorized exact-utility decision over v in 0..45.

    p_short: (n,) P(y<=3); p_dist_short: (n,4) conditional short distribution;
    mu_long: (n,) conditional mean of the long value; long_spread: (n,) std of a
    discretized long distribution centred on mu_long (default 12).
    Returns integer predictions.
    """
    n = len(p_short)
    ps = np.asarray(p_short, float).reshape(1, -1)
    ds = np.asarray(p_dist_short, float)
    ds = ds / np.maximum(ds.sum(axis=1, keepdims=True), 1e-9)
    v = np.arange(46)
    # short truth scenarios: (46,4) @ (4,n)
    d4 = np.abs(v[:, None] - np.arange(4)[None, :]).astype(float)
    e_sh = d4 @ ds.T                                    # (46,n): E|v-y| short
    a = 60.0 * (v <= 3).astype(float)[:, None] + 0.3 * np.maximum(0.0, 100.0 - 30.0 * e_sh)
    # long truth scenarios: discretized Gaussian around mu_long
    ml = np.asarray(mu_long, float).reshape(1, -1)
    if long_spread is None:
        spread = np.full((1, n), 12.0)
    else:
        spread = np.maximum(np.asarray(long_spread, float).reshape(1, -1), 0.5)
        spread[~np.isfinite(spread)] = 12.0
    lv = np.arange(4, 46).astype(float)
    W = np.exp(-0.5 * ((lv[None, :] - ml.T) / spread.T) ** 2)   # (n,42)
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    M = np.maximum(0.0, 100.0 - 2.0 * np.abs(v[:, None] - lv[None, :]))  # (46,42)
    sat_lo = M @ W.T                                    # (46,n)
    b = 60.0 * (v >= 4).astype(float)[:, None] + 0.1 * sat_lo
    u = ps * a + (1.0 - ps) * b
    return np.argmax(u, axis=0).astype(int)


def score_frame(y, pred):
    from scoring import official_score
    return official_score(np.asarray(y), np.asarray(pred))
