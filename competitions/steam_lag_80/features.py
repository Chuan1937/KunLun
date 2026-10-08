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
