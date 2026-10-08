"""Leakage-aware raw-signal features and historical-label snapshots.

Every signal at date t uses observations at or before t. For an origin o,
historical-label features only use labels with label_date <= o, even when the
training target's date is later than o.
"""
from pathlib import Path
import numpy as np
import pandas as pd

INDICATORS = ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT",
              "WH_TEMP", "MAX_TUBING_PRES"]
AGG_PROD = {c: ("sum" if c in INDICATORS[:2] else "mean")
            for c in INDICATORS}
INJ = ["INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP", "STEAM_INJ_PRES"]
KEYS = ["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE"]


def read_csv(path):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("Cannot decode: " + str(path))


def _dated(frame, name):
    if "PROD_DATE" not in frame:
        raise ValueError(f"{name}: missing PROD_DATE")
    frame = frame.copy()
    frame["PROD_DATE"] = pd.to_datetime(frame["PROD_DATE"], errors="raise").dt.normalize()
    return frame


def read_dataset(data_dir, need_test=False):
    root = Path(data_dir)
    def load(split, name, required=True):
        path = root / split / (name + ".csv")
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Required input: {path}")
            return None
        return read_csv(path)
    labels = _dated(load("train", "optimal_lag_days"), "train labels")
    if not {"WELL_GROUP_NAME", "PROD_INDICATOR", "OPTIMAL_LAG_DAYS"}.issubset(labels):
        raise ValueError("Invalid training label columns")
    if labels[KEYS].isna().any().any() or labels[KEYS].duplicated().any():
        raise ValueError("Training labels have null or duplicated sample keys")
    y = pd.to_numeric(labels["OPTIMAL_LAG_DAYS"], errors="coerce")
    if y.isna().any() or ((y < 0) | (y > 45) | (y != y.round())).any():
        raise ValueError("Training labels must be integer 0..45")
    labels["OPTIMAL_LAG_DAYS"] = y.astype(int)
    inj = [_dated(load("train", "well_inj_data"), "train inj")]
    prod = [_dated(load("train", "well_prod_data"), "train prod")]
    static = [load("train", "well_group_info")]
    target = None
    if need_test:
        target = load("test", "test_optimal_lag_days")
        if not {"WELL_GROUP_NAME", "PROD_DATE", "INJ_INDICATOR", "PROD_INDICATOR"}.issubset(target):
            raise ValueError("Test template missing required columns")
        if "OPTIMAL_LAG_DAYS" in target and target["OPTIMAL_LAG_DAYS"].notna().any():
            raise ValueError("Test labels are not empty: refuse training on test targets")
        inj.append(_dated(load("test", "well_inj_data"), "test inj"))
        prod.append(_dated(load("test", "well_prod_data"), "test prod"))
        info = load("test", "well_group_info", required=False)
        if info is not None:
            static.append(info)
    raw = {}
    for name, frames in (("inj", inj), ("prod", prod)):
        f = pd.concat(frames, ignore_index=True)
        required = {"WELL_GROUP_NAME", "WELL_NAME", "PROD_DATE"}
        if not required.issubset(f):
            raise ValueError(f"{name} requires {sorted(required)}")
        if "WELL_NAME" not in f or f["WELL_NAME"].isna().any():
            raise ValueError(f"{name} has missing WELL_NAME")
        # Overlap of train/test files: prefer the later test row for the same well/date.
        f = f.drop_duplicates(["WELL_GROUP_NAME", "WELL_NAME", "PROD_DATE"], keep="last")
        raw[name] = f
    raw["info"] = pd.concat(static, ignore_index=True).drop_duplicates()
    raw["labels"] = labels.sort_values("PROD_DATE").reset_index(drop=True)
    raw["target_raw"] = target
    return raw


def build_signals(ds):
    """One row per group, production-indicator and day; all correlations causal."""
    inj, prod = ds["inj"], ds["prod"]
    lo = min(inj.PROD_DATE.min(), prod.PROD_DATE.min())
    hi = max(inj.PROD_DATE.max(), prod.PROD_DATE.max())
    dates = pd.date_range(lo, hi, freq="D")
    groups = sorted(set(ds["labels"].WELL_GROUP_NAME) |
                    set(inj.WELL_GROUP_NAME) | set(prod.WELL_GROUP_NAME))
    if ds["target_raw"] is not None:
        groups = sorted(set(groups) | set(ds["target_raw"].WELL_GROUP_NAME))
    ia = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).agg(
        {c: ("sum" if c in INJ[:2] else "mean")
         for c in INJ if c in inj.columns})
    pa = prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).agg(
        {c: method for c, method in AGG_PROD.items() if c in prod.columns})
    iw = inj.groupby("WELL_GROUP_NAME")["WELL_NAME"].nunique()
    pw = prod.groupby("WELL_GROUP_NAME")["WELL_NAME"].nunique()
    info = ds["info"]
    group_codes = {g: i for i, g in enumerate(groups)}
    rows = []
    for n, g in enumerate(groups, 1):
        if n % 25 == 0:
            print(f"[features] group {n}/{len(groups)}", flush=True)
        try:
            ix = ia.loc[g].reindex(dates)
        except KeyError:
            ix = pd.DataFrame(index=dates)
        try:
            py = pa.loc[g].reindex(dates)
        except KeyError:
            py = pd.DataFrame(index=dates)
        x = ix.get("INJ_VOL_DAILY", pd.Series(np.nan, index=dates)).astype(float)
        base = pd.DataFrame(index=dates)
        base["group_code"] = group_codes[g]
        base["n_injectors"] = int(iw.get(g, 0))
        base["n_producers"] = int(pw.get(g, 0))
        base["day_of_year_sin"] = np.sin(2 * np.pi * dates.dayofyear / 365.25)
        base["day_of_year_cos"] = np.cos(2 * np.pi * dates.dayofyear / 365.25)
        base["time_trend"] = np.arange(len(dates), dtype=float)
        for name, series in [
            ("inj_volume", x),
            ("inj_liquid", ix.get("INJ_LIQ_DAILY", pd.Series(np.nan, index=dates))),
            ("inj_pressure", ix.get("STEAM_INJ_PRES", pd.Series(np.nan, index=dates))),
            ("inj_temperature", ix.get("WH_TEMP", pd.Series(np.nan, index=dates))),
        ]:
            s = pd.to_numeric(series, errors="coerce").astype(float)
            base[name + "_today"] = s
            for w in (7, 30, 90):
                r = s.rolling(w, min_periods=max(3, w // 3))
                base[f"{name}_mean_{w}"] = r.mean()
                base[f"{name}_std_{w}"] = r.std()
            base[name + "_delta7"] = s.diff(7)
        for indicator_no, indicator in enumerate(INDICATORS):
            y = pd.to_numeric(py.get(indicator, pd.Series(np.nan, index=dates)),
                              errors="coerce").astype(float)
            t = base.copy()
            t["indicator_code"] = indicator_no
            t["prod_today"] = y
            for w in (7, 14, 30, 60, 90):
                r = y.rolling(w, min_periods=max(3, w // 3))
                t[f"prod_mean_{w}"] = r.mean()
                t[f"prod_std_{w}"] = r.std()
                t[f"prod_min_{w}"] = r.min()
                t[f"prod_max_{w}"] = r.max()
            for lag in (1, 7, 14, 30):
                t[f"prod_delta_{lag}"] = y.diff(lag)
            # For response delay tau, compare injected steam at t-tau with
            # production at t. Unlike y.shift(-tau), this never sees the future.
            for lag in (0, 3, 7, 14, 21, 30, 45):
                shifted = x.shift(lag)
                for window in (30, 90):
                    t[f"causal_corr_{window}_{lag}"] = shifted.rolling(
                        window, min_periods=max(12, window // 2)).corr(y)
            t["WELL_GROUP_NAME"] = g
            t["PROD_INDICATOR"] = indicator
            t["PROD_DATE"] = dates
            rows.append(t.reset_index(drop=True))
    output = pd.concat(rows, ignore_index=True)
    return output.replace([np.inf, -np.inf], np.nan)


def attach_history(queries, labels):
    """Historical label features for (group, indicator, date, origin) queries."""
    q = queries.reset_index(drop=True).copy()
    origins = pd.to_datetime(q["origin"]).dt.normalize()
    if (q.PROD_DATE <= origins).any():
        raise ValueError("Every forecast target must be after its origin")
    columns = ["hist_last", "hist_previous", "hist_mean", "hist_std",
               "hist_median", "hist_recent_mean", "hist_short_fraction",
               "hist_recent_short_fraction", "hist_last_change",
               "hist_n", "hist_age", "forecast_day"]
    values = {c: np.full(len(q), np.nan, dtype=float) for c in columns}
    label_map = {}
    for (g, p), f in labels.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        label_map[(g, p)] = (
            f.PROD_DATE.to_numpy(dtype="datetime64[ns]"),
            f.OPTIMAL_LAG_DAYS.to_numpy(dtype=float))
    grouped = q.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR", "origin"], sort=False).indices
    for (group, indicator, origin), idx in grouped.items():
        pos = np.asarray(idx, dtype=int)
        od = np.datetime64(pd.Timestamp(origin))
        qdates = q.iloc[pos].PROD_DATE.to_numpy(dtype="datetime64[ns]")
        values["forecast_day"][pos] = (qdates - od) / np.timedelta64(1, "D")
        times, vals = label_map.get((group, indicator),
                                    (np.array([], dtype="datetime64[ns]"),
                                     np.array([], dtype=float)))
        count = int(np.searchsorted(times, od, side="right"))
        if count == 0:
            continue
        known = vals[:count]
        recent = known[-10:]
        lasttime = times[count - 1]
        record = {
            "hist_last": known[-1],
            "hist_previous": known[-2] if count > 1 else known[-1],
            "hist_mean": known.mean(),
            "hist_std": known.std(),
            "hist_median": np.median(known),
            "hist_recent_mean": recent.mean(),
            "hist_short_fraction": np.mean(known <= 3),
            "hist_recent_short_fraction": np.mean(recent <= 3),
            "hist_last_change": known[-1] - known[-2] if count > 1 else 0,
            "hist_n": count,
        }
        for k, v in record.items():
            values[k][pos] = v
        values["hist_age"][pos] = (qdates - lasttime) / np.timedelta64(1, "D")
    for col in columns:
        q[col] = values[col]
    return q


def assemble(queries, signals, labels):
    q = attach_history(queries.copy(), labels)
    q["__row"] = np.arange(len(q))
    res = q.merge(signals, how="left", on=KEYS, sort=False,
                  validate="many_to_one").sort_values("__row")
    ignore = set(KEYS + ["origin", "OPTIMAL_LAG_DAYS", "__row",
                         "INJ_INDICATOR", "group", "prod", "date"])
    features = [c for c in res if c not in ignore and pd.api.types.is_numeric_dtype(res[c])]
    x = res[features].replace([np.inf, -np.inf], np.nan)
    return x.reset_index(drop=True)


def make_scenes(labels, origins, horizon=92, max_rows=200000):
    """Forecast-origin snapshots; future labels are used only as targets."""
    parts = []
    for origin in pd.to_datetime(origins):
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=horizon))]
        if len(hold):
            q = hold.copy()
            q["origin"] = origin
            parts.append(q)
    if not parts:
        raise ValueError("No forecast scenes; choose earlier origins or shorter horizon")
    out = pd.concat(parts, ignore_index=True)
    if len(out) > max_rows:
        out = out.sample(max_rows, random_state=42).sort_index().reset_index(drop=True)
    return out


# --------------------------------------------------------------------------
# Extended causal signals (validated in experiments/ on chronological windows).
# Every feature at date t only uses observations at or before t.
# --------------------------------------------------------------------------

INJ_METRICS = ["INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP", "STEAM_INJ_PRES"]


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


def add_event_signals(ds, base):
    """Injection-event / cycle-phase and production-trend features.

    Adds x_* columns per (group, indicator, date). Causal by construction:
    rolling/expanding windows ending at each date, no forward information.
    """
    ia, pa = _group_daily(ds)
    dates = pd.date_range(base.PROD_DATE.min(), base.PROD_DATE.max(), freq="D")
    prod_groups = set(pa.index.get_level_values(0))
    extra_rows = []
    for g, _ in base.groupby("WELL_GROUP_NAME", sort=True):
        try:
            ix = ia.loc[g].reindex(dates)
        except KeyError:
            ix = pd.DataFrame(index=dates)
        xvol = ix.get("INJ_VOL_DAILY", pd.Series(np.nan, index=dates)).astype(float)
        active = (xvol.fillna(0) > 0).astype(float)
        last_inj = pd.Series(np.where(active > 0, np.arange(len(dates)), np.nan),
                             index=dates).ffill()
        days_since_inj = pd.Series(np.arange(len(dates)), index=dates) - last_inj
        run = active.copy()
        run[run == 0] = np.nan
        run_id = (~active.astype(bool)).cumsum()
        runlen = run.groupby(run_id).cumsum().where(active > 0, 0.0).fillna(0.0)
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
        act_dates = dates[active > 0]
        if len(act_dates) > 1:
            gaps = pd.Series(np.diff(act_dates).astype("timedelta64[D]").astype(float),
                             index=act_dates[1:])
            inj_state["x_prev_inj_gap"] = gaps.reindex(dates).ffill()
        else:
            inj_state["x_prev_inj_gap"] = np.nan
        pres = ix.get("STEAM_INJ_PRES", pd.Series(np.nan, index=dates)).astype(float)
        inj_state["x_pres_mean_30"] = pres.rolling(30, min_periods=3).mean()
        inj_state["x_pres_mean_90"] = pres.rolling(90, min_periods=3).mean()
        pres_h = pres.rolling(15, min_periods=3).mean()
        inj_state["x_pres_trend_30"] = pres_h - pres_h.shift(15)
        for ind in INDICATORS:
            if g in prod_groups:
                y = pa.loc[g, ind].reindex(dates).astype(float)
            else:
                y = pd.Series(np.nan, index=dates)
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
            d["x_inj_prod_ratio_30"] = (xvol.rolling(30, min_periods=1).mean() /
                                        (y.rolling(30, min_periods=5).mean() + 1e-6))
            t = pd.concat([inj_state, d], axis=1)
            t["WELL_GROUP_NAME"] = g
            t["PROD_INDICATOR"] = ind
            t["PROD_DATE"] = dates
            extra_rows.append(t.reset_index(drop=True))
    extra = pd.concat(extra_rows, ignore_index=True)
    return base.merge(extra, on=KEYS, how="left")


def add_field_signals(ds, v1):
    """Field-wide activity and cross-indicator aggregates on top of v1 extras."""
    inj = ds["inj"].copy()
    inj["act"] = (inj.INJ_VOL_DAILY.fillna(0) > 0)
    day = inj.groupby("PROD_DATE").agg(field_act=("WELL_NAME", "nunique"),
                                       field_vol=("INJ_VOL_DAILY", "sum"))
    day["field_act_30"] = day.field_act.rolling(30, min_periods=1).mean()
    day["field_vol_30"] = day.field_vol.rolling(30, min_periods=1).sum()
    out = v1.merge(day.reset_index(), on="PROD_DATE", how="left")
    gvol = inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).INJ_VOL_DAILY.sum().rename("gvol").reset_index()
    gvol = gvol.sort_values(["WELL_GROUP_NAME", "PROD_DATE"])
    gvol["x_gvol_30"] = (gvol.groupby("WELL_GROUP_NAME").gvol
                         .rolling(30, min_periods=1).sum().reset_index(level=0, drop=True))
    out = out.merge(gvol[["WELL_GROUP_NAME", "PROD_DATE", "x_gvol_30"]],
                    on=["WELL_GROUP_NAME", "PROD_DATE"], how="left")
    out["x_field_share_30"] = out.x_gvol_30 / (out.field_vol_30 + 1e-6)
    gcols = ["x_prod_trend_30", "x_prod_z_30", "x_prod_level_ratio_30_90",
             "x_inj_prod_ratio_30", "x_prod_days_since_max_30"]
    grp = out.groupby(["WELL_GROUP_NAME", "PROD_DATE"])
    for c in gcols:
        out[f"xc_{c}_mean"] = grp[c].transform("mean")
        out[f"xc_{c}_std"] = grp[c].transform("std")
    return out


def add_cross_label_features(x, queries, labels):
    """Cross-indicator label-state aggregates for the same group and origin.

    Only labels with PROD_DATE <= origin (the row's forecast origin) enter.
    """
    q = queries.reset_index(drop=True)
    lab = labels[["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE", "OPTIMAL_LAG_DAYS"]]
    out_cols = ["xc_hist_last_mean", "xc_hist_last_std", "xc_hist_last_min",
                "xc_hist_last_max", "xc_hist_last_own_gap",
                "xc_hist_short_frac_mean", "xc_hist_recent_mean_mean"]
    agg = {}
    for (g, origin), qq in q.groupby(["WELL_GROUP_NAME", "origin"], sort=False):
        past = lab[(lab.WELL_GROUP_NAME == g) & (lab.PROD_DATE <= origin)]
        if past.empty:
            continue
        latest = past.sort_values("PROD_DATE")
        last = latest.groupby("PROD_INDICATOR").OPTIMAL_LAG_DAYS.last()
        recent = latest.groupby("PROD_INDICATOR").OPTIMAL_LAG_DAYS.apply(
            lambda s: s.tail(10).mean())
        shortf = past.groupby("PROD_INDICATOR").OPTIMAL_LAG_DAYS.apply(
            lambda s: (s <= 3).mean())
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
            if c in add:
                x[c] = add[c].reindex(x.index).values
            else:
                x[c] = np.nan
    else:
        for c in out_cols:
            x[c] = np.nan
    return x


def build_all_signals(ds):
    """Full causal signal set used by the final pipeline (base + event + field)."""
    signals = build_signals(ds)
    signals = add_event_signals(ds, signals)
    signals = add_field_signals(ds, signals)
    return signals
