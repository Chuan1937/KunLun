"""Well-group x production-indicator segment state transition model.

A discrete-time hazard / semi-Markov rollout for the short/long segment of
``OPTIMAL_LAG_DAYS`` per (WELL_GROUP_NAME, PROD_INDICATOR):

- Training samples every day between consecutive *historical* label
  observations (labels <= frontier only). The target is the interval-censored
  event "segment changed by the next observation".
- Features: dwell time in the current segment, previous value, observation
  gap, change frequency in the last 30/90 days, calendar effects,
  steam-injection event state, production dynamics and the other indicators'
  last observed states.
- Inference starts from the last observed label <= origin, rolls the two-state
  distribution forward day by day across the horizon (daily change hazard x
  empirical change-direction matrix) and returns P(short) per target day.

No label after the frontier is used anywhere: rollout features that depend on
labels are frozen at the last observation, only raw signals advance with the
day being simulated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from v3.data import INDICATORS

STATE_FEATURES = [
    "last_val_n", "seg_short", "dwell_n", "gap_prev_n", "n_obs_log",
    "short_frac", "recent_short_frac", "changes_30", "changes_90",
    "obs_density_30", "mean_gap_90",
    "xc_last_mean_n", "xc_last_min_n", "xc_last_max_n", "xc_short_frac",
    "dow_sin", "dow_cos", "month_start", "inj_active", "days_since_inj_n",
    "inj_run_len_n", "vol_sum_30_n", "vol_mean_7_n", "pres_trend_n",
    "prod_z30", "prod_trend30_n", "prod_ratio", "indicator_code",
]


class RawFeatureStore:
    """Causal per-group daily raw features aligned to a SignalStore index."""

    def __init__(self, store):
        self.dates = store.dates.to_numpy(dtype="datetime64[D]")
        self.start = np.datetime64(store.dates[0], "D")
        self.by_group = {g: self._group_frame(x, m)
                         for g, (x, m) in store.groups.items()}

    def _group_frame(self, x, m):
        n = len(x)
        vol = np.where(m[:, 0] > 0, x[:, 0], np.nan)
        active = np.isfinite(vol) & (vol > 0)
        pos = np.arange(n)
        last_inj = pd.Series(np.where(active, pos, np.nan)).ffill().to_numpy()
        days_since_inj = pos - last_inj
        run = np.zeros(n)
        count = 0
        for i in range(n):
            count = count + 1 if active[i] else 0
            run[i] = count
        vol_f = np.where(np.isfinite(vol), vol, np.nan)
        vol30 = pd.Series(vol_f).rolling(30, min_periods=1).sum().to_numpy()
        vol7 = pd.Series(vol_f).rolling(7, min_periods=1).sum().to_numpy()
        pres = np.where(m[:, 2] > 0, x[:, 2], np.nan)
        pres15 = pd.Series(pres).rolling(15, min_periods=3).mean().to_numpy()
        pres_trend = pres15 - np.roll(pres15, 15)
        pres_trend[:15] = np.nan
        prod_z, prod_trend, prod_ratio = {}, {}, {}
        for j in range(len(INDICATORS)):
            y = np.where(m[:, 4 + j] > 0, x[:, 4 + j], np.nan)
            s = pd.Series(y)
            mean30 = s.rolling(30, min_periods=5).mean()
            std30 = s.rolling(30, min_periods=5).std()
            prod_z[j] = ((s - mean30) / (std30 + 1e-6)).to_numpy()
            h15 = s.rolling(15, min_periods=5).mean()
            prod_trend[j] = (h15 - h15.shift(15)).to_numpy()
            prod_ratio[j] = (s.rolling(30, min_periods=5).mean().to_numpy() /
                             (s.rolling(90, min_periods=10).mean().to_numpy()
                              + 1e-6))
        return dict(active=active.astype(float),
                    days_since_inj=days_since_inj, run=run,
                    vol30=np.nan_to_num(vol30), vol7=np.nan_to_num(vol7),
                    pres_trend=np.nan_to_num(pres_trend),
                    prod_z=prod_z, prod_trend=prod_trend,
                    prod_ratio=prod_ratio)

    def offset(self, day):
        return int((np.datetime64(day, "D") - self.start) /
                   np.timedelta64(1, "D"))

    def at(self, group, day, indicator):
        frame = self.by_group.get(str(group))
        if frame is None:
            return None
        off = self.offset(day)
        if off < 0 or off >= len(self.dates):
            return None
        j = INDICATORS.index(str(indicator))
        return dict(inj_active=frame["active"][off],
                    days_since_inj=frame["days_since_inj"][off],
                    inj_run_len=frame["run"][off],
                    vol_sum_30=frame["vol30"][off],
                    vol_mean_7=frame["vol7"][off] / 7.0,
                    pres_trend=frame["pres_trend"][off],
                    prod_z30=frame["prod_z"][j][off],
                    prod_trend30=frame["prod_trend"][j][off],
                    prod_ratio=frame["prod_ratio"][j][off])


@dataclass
class KeyState:
    times: np.ndarray      # datetime64[D], sorted, labels <= frontier
    values: np.ndarray
    segments: np.ndarray


def state_at(series: KeyState, origin):
    """Last observed state at ``origin`` and the start of its segment run."""
    cut = int(np.searchsorted(series.times, np.datetime64(origin, "D"),
                              side="right"))
    if cut == 0:
        return None
    k = cut - 1
    while k > 0 and series.segments[k - 1] == series.segments[cut - 1]:
        k -= 1
    return dict(last_day=series.times[cut - 1],
                last_val=float(series.values[cut - 1]),
                last_short=int(series.segments[cut - 1]),
                run_start=series.times[k], n_obs=cut)


def _calendar(day, feats):
    ts = pd.Timestamp(day)
    feats["dow_sin"] = np.sin(2 * np.pi * ts.dayofweek / 7.0)
    feats["dow_cos"] = np.cos(2 * np.pi * ts.dayofweek / 7.0)
    feats["month_start"] = 1.0 if ts.day <= 5 else 0.0


def _finalize(rows):
    return np.asarray([[float(r.get(name, 0.0)) for name in STATE_FEATURES]
                       for r in rows], dtype=np.float32)


def _time_features(day, run_start, change_days):
    dwell = int((day - run_start) / np.timedelta64(1, "D"))
    c30 = int(((change_days > day - np.timedelta64(30, "D")) &
               (change_days <= day)).sum())
    c90 = int(((change_days > day - np.timedelta64(90, "D")) &
               (change_days <= day)).sum())
    return min(dwell, 180) / 30.0, float(c30), float(c90)


class HazardModel:
    """Discrete-time daily change hazard with two-state rollout."""

    def __init__(self, model=None, short_median=None, primary_short=0.5):
        self.model = model
        self.short_median = short_median or {}
        self.primary_short = primary_short

    # -------------------------------------------------------------- training
    @staticmethod
    def _prefix_features(times, values, last_short, gap_prev, dwell_idx):
        known = np.asarray(values, dtype=float)
        recent = known[-10:]
        seg = known <= 3
        last_day = times[-1]
        density = int((times > last_day - np.timedelta64(30, "D")).sum()) / 30.0
        if len(times) >= 2:
            span = times[-1] - times[max(len(times) - 90, 0)]
            mean_gap = (span / np.timedelta64(1, "D")) / max(len(times) - 1, 1)
        else:
            mean_gap = 0.0
        return dict(last_val_n=known[-1] / 45.0,
                    seg_short=float(last_short),
                    gap_prev_n=min(gap_prev, 120) / 120.0,
                    n_obs_log=np.log1p(len(known)) / 10.0,
                    short_frac=float(seg.mean()),
                    recent_short_frac=float(recent.mean()),
                    obs_density_30=min(density, 1.0),
                    mean_gap_90=min(mean_gap, 120.0) / 120.0,
                    dwell_idx=dwell_idx)

    def _rows_for_key(self, group, indicator, series: KeyState, raw,
                      origin):
        times, values, segments = series.times, series.values, series.segments
        rows, ys = [], []
        if len(times) < 2:
            return rows, ys
        change_days = times[1:][segments[1:] != segments[:-1]]
        runs = np.zeros(len(times), dtype="datetime64[D]")
        for i in range(1, len(times)):
            runs[i] = times[i] if segments[i] != segments[i - 1] else runs[i - 1]
        runs[0] = times[0]
        for i in range(1, len(times)):
            t0, t1 = times[i - 1], times[i]
            gap = int((t1 - t0) / np.timedelta64(1, "D"))
            if gap <= 0 or gap > 400:
                continue
            changed = 1 if segments[i] != segments[i - 1] else 0
            gap_prev = int((t0 - times[i - 2]) / np.timedelta64(1, "D")) \
                if i >= 2 else 0
            base = self._prefix_features(times[:i], values[:i],
                                         int(segments[i - 1]), gap_prev,
                                         dwell_idx=i)
            for k in range(1, gap + 1):
                day = t0 + np.timedelta64(k, "D")
                raw_f = raw.at(group, day, indicator)
                if raw_f is None:
                    continue
                dwell_n, c30, c90 = _time_features(day, runs[i - 1],
                                                   change_days)
                feats = dict(base)
                feats.pop("dwell_idx")
                feats["dwell_n"] = dwell_n
                feats["changes_30"] = c30 / 5.0
                feats["changes_90"] = c90 / 10.0
                feats["indicator_code"] = float(INDICATORS.index(
                    str(indicator)))
                _calendar(day, feats)
                feats.update(raw_f)
                rows.append(feats)
                ys.append(1 if (k == gap and changed) else 0)
        return rows, ys

    def fit(self, labels_history, raw, origin, *, device="cpu", trees=200,
            seed=42):
        """Train on labels <= ``origin`` (rows after origin are dropped)."""
        labels_history = labels_history[
            pd.to_datetime(labels_history.PROD_DATE) <= pd.Timestamp(origin)]
        rows, ys = [], []
        grouped = labels_history.groupby(
            ["WELL_GROUP_NAME", "PROD_INDICATOR"], sort=False)
        for (group, indicator), grp in grouped:
            grp = grp.sort_values("PROD_DATE")
            series = KeyState(times=grp.PROD_DATE.to_numpy(dtype="datetime64[D]"),
                              values=grp.OPTIMAL_LAG_DAYS.to_numpy(float),
                              segments=(grp.OPTIMAL_LAG_DAYS.to_numpy() <= 3)
                              .astype(int))
            key_rows, key_ys = self._rows_for_key(group, indicator, series,
                                                  raw, origin)
            rows.extend(key_rows)
            ys.extend(key_ys)
        if not rows:
            raise ValueError("No hazard training rows")
        x = _finalize(rows)
        y = np.asarray(ys, dtype=int)
        short_vals, flips = {}, {}
        dense = labels_history.copy()
        for (group, indicator), grp in dense.groupby(
                ["WELL_GROUP_NAME", "PROD_INDICATOR"], sort=False):
            grp = grp.sort_values("PROD_DATE")
            vals = grp.OPTIMAL_LAG_DAYS.to_numpy(int)
            segs = (vals <= 3).astype(int)
            dates = grp.PROD_DATE.to_numpy(dtype="datetime64[D]")
            for i in range(1, len(segs)):
                gap = int((dates[i] - dates[i - 1]) / np.timedelta64(1, "D"))
                if gap <= 3:
                    key = (str(indicator), int(segs[i - 1]))
                    bucket = flips.setdefault(key, [0, 0])
                    bucket[0] += 1
                    bucket[1] += int(segs[i] != segs[i - 1])
            short_vals.setdefault(str(indicator), []).extend(
                vals[vals <= 3].tolist())
        self.flip_rates = {f"{k[0]}|old{k[1]}": round(v[1] / max(v[0], 1), 4)
                           for k, v in flips.items()}
        observed = [s for v in short_vals.values() for s in v]
        self.primary_short = float(np.mean(np.asarray(observed) <= 3)) \
            if observed else 0.5
        self.short_median = {k: float(np.median(v)) if v else 1.0
                             for k, v in short_vals.items()}
        import xgboost as xgb
        self.model = xgb.XGBClassifier(
            objective="binary:logistic", n_estimators=trees,
            learning_rate=0.08, max_depth=4, min_child_weight=20,
            subsample=0.85, colsample_bytree=0.8, reg_lambda=5.0,
            tree_method="hist", device=device, n_jobs=4,
            random_state=int(seed), eval_metric="logloss")
        self.model.fit(x, y)
        return dict(rows=int(len(x)), positives=int(y.sum()),
                    positive_rate=float(y.mean()),
                    flip_rates=self.flip_rates)

    # ------------------------------------------------------------- inference
    def _series_map(self, labels_history):
        series_map = {}
        grouped = labels_history.groupby(
            ["WELL_GROUP_NAME", "PROD_INDICATOR"], sort=False)
        for (group, indicator), grp in grouped:
            grp = grp.sort_values("PROD_DATE")
            series_map[(str(group), str(indicator))] = KeyState(
                times=grp.PROD_DATE.to_numpy(dtype="datetime64[D]"),
                values=grp.OPTIMAL_LAG_DAYS.to_numpy(float),
                segments=(grp.OPTIMAL_LAG_DAYS.to_numpy() <= 3).astype(int))
        return series_map

    def predict_rows(self, labels_history, raw, origin, queries, horizon=92,
                     hazard_scale=1.0, hazard_floor=0.0):
        """P(short) per query row; labels after ``origin`` are ignored.

        ``hazard_scale``/``hazard_floor`` calibrate the daily hazard
        (h -> scale*h + floor) before the rollout; both are selected on inner
        folds only. Labels after ``origin`` are dropped internally.
        """
        origin = pd.Timestamp(origin)
        labels_history = labels_history[
            pd.to_datetime(labels_history.PROD_DATE) <= origin]
        q = queries.copy()
        q["PROD_DATE"] = pd.to_datetime(q.PROD_DATE).dt.normalize()
        out = np.full(len(q), self.primary_short, dtype=float)
        series_map = self._series_map(labels_history)
        last_by_group = {}
        for (group, indicator), grp in labels_history.groupby(
                ["WELL_GROUP_NAME", "PROD_INDICATOR"], sort=False):
            cut = grp[grp.PROD_DATE <= origin]
            if len(cut):
                last_by_group.setdefault(str(group), {})[str(indicator)] = \
                    float(cut.sort_values("PROD_DATE").OPTIMAL_LAG_DAYS.iloc[-1])
        pending = []           # (key_pos, day_index, feature_row)
        key_info = []          # per key: (positions, targets, state, base, days)
        qgroups = q.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"],
                            sort=False).indices
        for (group, indicator), idx in qgroups.items():
            pos = np.asarray(idx, dtype=int)
            series = series_map.get((str(group), str(indicator)))
            if series is None or len(series.times) == 0:
                continue
            state = state_at(series, origin)
            if state is None:
                continue
            targets = q.iloc[pos].PROD_DATE.to_numpy(dtype="datetime64[D]")
            max_day = targets.max()
            n_obs = state["n_obs"]
            gap_prev = int((state["last_day"] - series.times[n_obs - 2]) /
                           np.timedelta64(1, "D")) if n_obs >= 2 else 0
            prefix = series.values[:n_obs]
            base = self._prefix_features(series.times[:n_obs], prefix,
                                         state["last_short"], gap_prev,
                                         dwell_idx=None)
            others = last_by_group.get(str(group), {})
            other_vals = [v for k2, v in others.items() if k2 != str(indicator)]
            base.update(
                xc_last_mean_n=np.mean(other_vals) / 45.0 if other_vals else 0.0,
                xc_last_min_n=np.min(other_vals) / 45.0 if other_vals else 0.0,
                xc_last_max_n=np.max(other_vals) / 45.0 if other_vals else 0.0,
                xc_short_frac=np.mean([v <= 3 for v in other_vals])
                if other_vals else 0.0)
            change_days = series.times[1:][series.segments[1:] !=
                                           series.segments[:-1]]
            n_days = int((max_day - state["last_day"]) /
                         np.timedelta64(1, "D"))
            key_pos = len(key_info)
            key_info.append((pos, targets, state, base, change_days))
            for k in range(1, n_days + 1):
                day = state["last_day"] + np.timedelta64(k, "D")
                raw_f = raw.at(group, day, indicator)
                if raw_f is None:
                    continue
                dwell_n, c30, c90 = _time_features(day, state["run_start"],
                                                   change_days)
                feats = dict(base)
                feats.pop("dwell_idx")
                feats["dwell_n"] = dwell_n
                feats["changes_30"] = c30 / 5.0
                feats["changes_90"] = c90 / 10.0
                feats["indicator_code"] = float(INDICATORS.index(
                    str(indicator)))
                _calendar(day, feats)
                feats.update(raw_f)
                pending.append((key_pos, day, feats))
        if pending:
            h_all = self.model.predict_proba(
                _finalize([p[2] for p in pending]))[:, 1]
        else:
            h_all = np.empty(0)
        # recursion per key
        by_key = {}
        for h, (key_pos, day, _) in zip(h_all, pending):
            by_key.setdefault(key_pos, []).append((day, float(h)))
        for key_pos, (pos, targets, state, _, _) in enumerate(key_info):
            p_short = float(state["last_short"])
            p_long = 1.0 - p_short
            probs_by_day = {}
            for day, h in by_key.get(key_pos, []):
                h = min(max(h * hazard_scale + hazard_floor, 0.0005), 0.5)
                # the segment is binary: a change event flips short <-> long
                flipped_short = p_long * h
                flipped_long = p_short * h
                p_short = p_short - flipped_long + flipped_short
                p_long = p_long - flipped_short + flipped_long
                probs_by_day[day] = p_short
            for row_pos, t in zip(pos, targets):
                if t in probs_by_day:
                    out[row_pos] = probs_by_day[t]
                elif len(probs_by_day):
                    out[row_pos] = p_short
        return out

    def short_value(self, indicator):
        return self.short_median.get(str(indicator), 1.0)

    # ----------------------------------------------------------- persistence
    def save(self, folder):
        """Persist the hazard booster and metadata (portable, no pickle)."""
        import json
        from pathlib import Path
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.get_booster().save_model(str(folder / "hazard.ubj"))
        meta = dict(features=list(STATE_FEATURES),
                    short_median=self.short_median,
                    primary_short=self.primary_short,
                    flip_rates=getattr(self, "flip_rates", {}),
                    xgboost="native-booster-v1")
        (folder / "hazard_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")

    @classmethod
    def load(cls, folder):
        import json
        import xgboost as xgb
        from pathlib import Path

        class _BoosterProba:
            def __init__(self, booster):
                self.booster = booster

            def predict_proba(self, x):
                dmat = xgb.DMatrix(np.asarray(x, dtype=np.float32))
                if self.booster.feature_names:
                    dmat.feature_names = self.booster.feature_names
                p = self.booster.predict(dmat)
                return np.vstack([1.0 - p, p]).T

        folder = Path(folder)
        meta = json.loads((folder / "hazard_meta.json").read_text(
            encoding="utf8"))
        booster = xgb.Booster()
        booster.load_model(str(folder / "hazard.ubj"))
        model = cls(model=_BoosterProba(booster),
                    short_median=meta.get("short_median", {}),
                    primary_short=meta.get("primary_short", 0.5))
        model.flip_rates = meta.get("flip_rates", {})
        return model


def build_raw_store(ds, cutoff):
    from v3.data import SignalStore
    data = {**ds}
    for k in ("inj", "prod"):
        data[k] = ds[k][ds[k].PROD_DATE <= pd.Timestamp(cutoff)].copy()
    return RawFeatureStore(SignalStore(data))
