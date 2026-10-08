"""Fold-aware multivariate injection / production sequence dataset.

Each sample is a query (group, target day, producer indicator, forecast origin).
Features can include *supplied raw observations* after target day ONLY if
explicitly enabled, and never later than origin + horizon. Labels as features
are strictly older than / equal to the forecast origin.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
try:  # torch is optional for GBDT-only deployments (submission packages)
    from torch.utils.data import Dataset as _Dataset
except Exception:  # pragma: no cover - torch absent in minimal environments
    class _Dataset:
        """Minimal stand-in so GBDT-only inference does not require torch."""
        pass

from features import read_dataset

INDICATORS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT",
              "WH_TEMP", "MAX_TUBING_PRES")
INPUT_COLUMNS = ("INJ_VOL_DAILY", "INJ_LIQ_DAILY", "STEAM_INJ_PRES",
                 "INJ_WH_TEMP", "LIQ_PROD_DAILY", "OIL_PROD_DAILY",
                 "WATER_CUT", "PROD_WH_TEMP", "MAX_TUBING_PRES")
FLOWS = {0, 1, 4, 5}


def day(value):
    return np.datetime64(pd.Timestamp(value).normalize(), "D")


def group_hash(name, modulus=2047):
    return int.from_bytes(hashlib.blake2s(str(name).encode("utf8"),
                          digest_size=4).digest(), "little") % modulus + 1


@dataclass
class Window:
    origin: np.datetime64
    horizon_days: int = 92
    lookback: int = 96
    lookahead: int = 32
    allow_future_raw: bool = False

    def __post_init__(self):
        self.origin = day(self.origin)
        if self.horizon_days < 1 or self.lookback < 80 or self.lookahead < 0:
            raise ValueError("Invalid horizon/sequence length")

    @property
    def end(self):
        return self.origin + np.timedelta64(self.horizon_days, "D")

    def assert_target(self, target):
        t = day(target)
        if t <= self.origin or t > self.end:
            raise ValueError(f"Target {t} outside {self.origin}..{self.end}")
        return t


def _aggregate_one(frame, columns, sum_cols, rename):
    agg = {c: ("sum" if c in sum_cols else "mean")
           for c in columns if c in frame.columns}
    if not agg:
        raise ValueError("No numeric input channels")
    grouping = frame.groupby(["WELL_GROUP_NAME", "PROD_DATE"])
    parts = {}
    for col in agg:
        # pandas GroupBy.sum defaults to 0 for all-missing groups, which
        # destroys the distinction between no measurement and true zero steam.
        if col in sum_cols:
            parts[col] = grouping[col].sum(min_count=1)
        else:
            parts[col] = grouping[col].mean()
    a = pd.concat(parts, axis=1).rename(columns=rename)
    return a


class SignalStore:
    """Dense observations and their availability; no target labels stored here."""

    def __init__(self, ds):
        inj = ds["inj"].copy()
        prod = ds["prod"].copy()
        ia = _aggregate_one(inj,
             ("INJ_VOL_DAILY", "INJ_LIQ_DAILY", "STEAM_INJ_PRES", "WH_TEMP"),
             {"INJ_VOL_DAILY", "INJ_LIQ_DAILY"}, {"WH_TEMP": "INJ_WH_TEMP"})
        pa = _aggregate_one(prod,
             ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP", "MAX_TUBING_PRES"),
             {"LIQ_PROD_DAILY", "OIL_PROD_DAILY"}, {"WH_TEMP": "PROD_WH_TEMP"})
        self.dates = pd.date_range(
            min(inj.PROD_DATE.min(), prod.PROD_DATE.min()),
            max(inj.PROD_DATE.max(), prod.PROD_DATE.max()), freq="D")
        self.start = day(self.dates[0])
        self.groups = {}
        names = set(inj.WELL_GROUP_NAME.dropna()) | set(prod.WELL_GROUP_NAME.dropna())
        for g in sorted(names):
            a = pd.DataFrame(index=self.dates)
            for tbl in (ia, pa):
                try:
                    p = tbl.loc[g]
                    a = a.join(p.reindex(self.dates))
                except KeyError:
                    pass
            a = a.reindex(columns=INPUT_COLUMNS)
            x = a.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
            m = np.isfinite(x).astype(np.float32)
            for col in FLOWS:
                x[:, col] = np.sign(x[:, col]) * np.log1p(np.abs(x[:, col]))
            self.groups[str(g)] = (np.nan_to_num(x, nan=0.0, posinf=0.0,
                                                 neginf=0.0), m)
        self._normalizers = {}

    def normalizer(self, cutoff):
        """Fit normalization on observed data <= fold's origin only."""
        cut = day(cutoff)
        key = str(cut)
        if key not in self._normalizers:
            upto = int((cut - self.start) / np.timedelta64(1, "D")) + 1
            if upto < 1:
                raise ValueError("Cutoff precedes raw signal data")
            # fit on measured entries; do not treat 0-imputation as observation
            values = []
            for x, m in self.groups.values():
                y = x[:upto].copy()
                y[m[:upto] == 0] = np.nan
                values.append(y)
            merged = np.concatenate(values)
            mu = np.nanmedian(merged, axis=0)
            q75 = np.nanpercentile(merged, 75, axis=0)
            q25 = np.nanpercentile(merged, 25, axis=0)
            mu = np.nan_to_num(mu, nan=0.0)
            scale = np.where((q75 - q25) > 1e-4, q75 - q25, 1.0)
            scale = np.nan_to_num(scale, nan=1.0, posinf=1.0)
            self._normalizers[key] = (mu.astype(np.float32), scale.astype(np.float32))
        return self._normalizers[key]

    def window(self, group, target_date, snapshot: Window, normalizer):
        t = snapshot.assert_target(target_date)
        times = t + np.arange(-snapshot.lookback + 1,
                              snapshot.lookahead + 1).astype("timedelta64[D]")
        # Future raw input up to scenario end, not to an arbitrary date after it.
        end = snapshot.end if snapshot.allow_future_raw else t
        offset = ((times - self.start) / np.timedelta64(1, "D")).astype(int)
        visible = ((times >= self.start) & (times <= end) &
                   (offset >= 0) & (offset < len(self.dates)))
        x = np.zeros((len(times), len(INPUT_COLUMNS)), dtype=np.float32)
        m = np.zeros_like(x)
        if str(group) in self.groups:
            src, masks = self.groups[str(group)]
            x[visible] = src[offset[visible]]
            m[visible] = masks[offset[visible]]
        mu, scale = normalizer
        x = np.where(m > 0, np.clip((x - mu) / scale, -20, 20), 0.0)
        return np.concatenate([x, m], axis=1).astype(np.float32)


class HistoricalLabels:
    def __init__(self, labels):
        self.lookup = {}
        cols = ("WELL_GROUP_NAME", "PROD_INDICATOR")
        for key, grp in labels.sort_values("PROD_DATE").groupby(list(cols)):
            self.lookup[(str(key[0]), str(key[1]))] = (
                grp.PROD_DATE.to_numpy(dtype="datetime64[D]"),
                grp.OPTIMAL_LAG_DAYS.to_numpy(dtype=np.float32))

    def features(self, group, indicator, origin, target):
        times, values = self.lookup.get((str(group), str(indicator)),
                                        (np.empty(0, dtype="datetime64[D]"),
                                         np.empty(0, dtype=np.float32)))
        cutoff = np.searchsorted(times, day(origin), side="right")
        if cutoff == 0:
            return np.array([-1, 0, 0, 0, 0, 120, 0], dtype=np.float32)
        x = values[:cutoff]
        recent = x[-10:]
        age = (day(target) - times[cutoff - 1]) / np.timedelta64(1, "D")
        gap = (day(target) - day(origin)) / np.timedelta64(1, "D")
        return np.array([x[-1]/45, np.mean(recent)/45, np.mean(recent<=3),
                         np.mean(x<=3), np.log1p(cutoff)/10, age/92, gap/92],
                        dtype=np.float32)


def _weighted_lag_corr(xa, ya, valid, min_mass=8):
    mass = valid.sum(axis=1)
    mx = (xa * valid).sum(axis=1) / np.maximum(mass, 1)
    my = (ya * valid).sum(axis=1) / np.maximum(mass, 1)
    x0 = (xa - mx[:, None]) * valid
    y0 = (ya - my[:, None]) * valid
    numerator = (x0 * y0).sum(axis=1)
    denominator = np.sqrt((x0 * x0).sum(axis=1) * (y0 * y0).sum(axis=1)) + 1e-6
    return np.where(mass >= min_mass, numerator / denominator, 0.0)


def lag_profile_over(window, indicator, j0, j1, min_mass=8, x_col=0):
    """Signed 46-lag correlations pairing y[j] with x[j-lag] for j in [j0,j1].

    Rows are zero/masked outside the visible boundary by ``SignalStore.window``
    so causal and bidirectional modes fall out of the same routine. ``x_col``
    selects the injection channel (0 vol, 1 liquid, 2 steam pressure).
    """
    j0, j1 = int(j0), int(j1)
    if j1 < j0:
        return np.zeros(46, dtype=np.float32)
    if x_col not in (0, 1, 2):
        raise ValueError("x_col must be 0, 1 or 2")
    y_idx = np.arange(j0, j1 + 1)
    lag = np.arange(46)
    inj_idx = y_idx[None, :] - lag[:, None]
    if inj_idx.min() < 0 or y_idx.max() >= len(window):
        raise ValueError("Window too short for profile")
    xa = window[inj_idx, x_col]
    ya = window[y_idx[None, :], 4 + indicator]
    valid = window[inj_idx, 9 + x_col] * window[y_idx[None, :], 13 + indicator]
    return _weighted_lag_corr(xa, ya, valid, min_mass=min_mass).astype(np.float32)


def lag_profile(window, indicator):
    """46 signed correlation features from *past* injection and producer signal.

    Production times t-31..t paired with injection times t-31-lag..t-lag.
    No label data, and no raw future needed for this part.
    """
    center = 95  # default lookback=96
    if center >= len(window):
        raise ValueError("Sequence needs >=96 days of lookback")
    return lag_profile_over(window, indicator, center - 31, center)


def lag_profile_forward(window, indicator, forward=32):
    """46 signed correlations between production at t..t+F-1 and injection at
    the same day minus lag. Rows beyond the causal boundary are masked to zero
    by ``SignalStore.window`` unless future raw observations were enabled, so
    this profile is automatically empty in causal mode.
    """
    center = 95
    forward = int(forward)
    if forward < 1:
        raise ValueError("forward must be >= 1")
    return lag_profile_over(window, indicator, center, center + forward - 1)


class LagDataset(_Dataset):
    """All samples must have a forecast origin. No label from query enters features."""
    def __init__(self, store, labels, queries, *, horizon=92,
                 allow_future_raw=False, norm_cutoff=None,
                 with_forward_profile=False, forward=32,
                 lookahead=32, compute_profiles=True):
        q = queries.reset_index(drop=True)
        if "origin" not in q or not len(q):
            raise ValueError("queries require origin and at least one row")
        self.q = q
        self.store = store
        self.history = HistoricalLabels(labels)
        self.horizon = int(horizon)
        self.future = bool(allow_future_raw)
        self.with_forward = bool(with_forward_profile)
        self.forward = int(forward)
        self.lookahead = int(lookahead)
        self.compute_profiles = bool(compute_profiles)
        cut = (day(norm_cutoff) if norm_cutoff is not None else
               min(day(x) for x in q.origin))
        self.normalizer = store.normalizer(cut)
        self.has_targets = ("OPTIMAL_LAG_DAYS" in q and
                            pd.to_numeric(q.OPTIMAL_LAG_DAYS, errors="coerce").notna().all())

    def __len__(self):
        return len(self.q)

    def sequence_only(self, i):
        """Window/history/key tuple without CPU profile computation."""
        r = self.q.iloc[i]
        snapshot = Window(origin=r.origin, horizon_days=self.horizon,
                          lookahead=self.lookahead,
                          allow_future_raw=self.future)
        indicator = INDICATORS.index(str(r.PROD_INDICATOR))
        series = self.store.window(r.WELL_GROUP_NAME, r.PROD_DATE,
                                   snapshot, self.normalizer)
        h = self.history.features(r.WELL_GROUP_NAME, r.PROD_INDICATOR,
                                  r.origin, r.PROD_DATE)
        target = int(r.OPTIMAL_LAG_DAYS) if self.has_targets else -1
        return (series, h, np.int64(indicator),
                np.int64(group_hash(r.WELL_GROUP_NAME)), np.int64(target))

    def __getitem__(self, i):
        series, h, indicator, group, target = self.sequence_only(i)
        if not self.compute_profiles:
            # the network computes the profiles from the sequence on its own
            # device; dummy zeros keep the collate shape stable.
            dummy = np.zeros(46, dtype=np.float32)
            if self.with_forward:
                return (series, dummy, dummy, h, indicator, group, target)
            return (series, dummy, h, indicator, group, target)
        past = lag_profile(series, int(indicator))
        if self.with_forward:
            fwd = lag_profile_forward(series, int(indicator), self.forward)
            return (series, past, fwd, h, indicator, group, target)
        return (series, past, h, indicator, group, target)


class SequenceCache:
    """Materialize every sample once so epochs run from dense arrays.

    The arrays are moved to the GPU by the trainer; per-epoch CPU work becomes
    a single shuffle and slice. No labels beyond ``origin`` are involved.
    """

    def __init__(self, dataset: LagDataset, verbose=False):
        n = len(dataset)
        s = 96 + dataset.lookahead
        self.seq = np.zeros((n, s, 18), dtype=np.float32)
        self.history = np.zeros((n, 7), dtype=np.float32)
        self.ind = np.zeros(n, dtype=np.int64)
        self.group = np.zeros(n, dtype=np.int64)
        self.target = np.full(n, -1, dtype=np.int64)
        self.has_targets = dataset.has_targets
        self.lookahead = dataset.lookahead
        for i in range(n):
            if verbose and i and i % 10000 == 0:
                print(f"[cache] {i}/{n}", flush=True)
            (self.seq[i], self.history[i], self.ind[i], self.group[i],
             self.target[i]) = dataset.sequence_only(i)
        self.n = n

    def __len__(self):
        return self.n


def chronological_scenes(labels, cutoff, *, horizon=92, stride=21,
                         limit=70000, seed=42):
    """All pseudo-forecast training targets are at/before model cutoff."""
    hist = labels[labels.PROD_DATE <= pd.Timestamp(cutoff)].copy()
    if hist.empty:
        raise ValueError("No labels before cutoff")
    origins = pd.date_range(hist.PROD_DATE.min() + pd.Timedelta(days=60),
                            pd.Timestamp(cutoff) - pd.Timedelta(days=21),
                            freq=f"{stride}D")
    scenes = []
    for origin in origins:
        part = hist[(hist.PROD_DATE > origin) &
                    (hist.PROD_DATE <= origin + pd.Timedelta(days=horizon))]
        if len(part):
            f = part.copy()
            f["origin"] = origin
            scenes.append(f)
    if not scenes:
        raise ValueError("No historical forecast scenes before cutoff")
    q = pd.concat(scenes, ignore_index=True)
    if len(q) > limit:
        # Same row can occur at several origins; retain enough per origin.
        q = q.sample(limit, random_state=seed).sort_index().reset_index(drop=True)
    return q
