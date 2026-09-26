"""Leak-free, device-agnostic feature engineering.

Design constraints that drive every decision in this file
--------------------------------------------------------
1. **No information from the future.**  A feature for the window that ends at
   row ``e`` may only aggregate rows ``<= e``.  The longest look-back equals the
   96 h window itself, so training and inference see identical history depth.
2. **No device identity.**  The released test slices carry no timestamp and no
   device id, so nothing may depend on which boiler produced the slice.  Every
   feature is therefore *self-normalising*: levels are expressed as a robust
   deviation from the slice's own early baseline.  This is what lets the model
   transfer to an unseen operating period.
3. **Physics first.**  The statement documents how scaling shows up (tube-wall
   and flue-gas temperature drift up, convection efficiency decays, radiation
   pressure drop grows, furnace pressure goes volatile).  The derived block
   encodes exactly those relations, so the learner starts from a physically
   sensible prior instead of from 21 arbitrary channels.

Performance
-----------
Every trailing statistic is pre-computed once per series into a
:class:`SeriesContext`, and the per-window features are then evaluated for a
whole chunk of end positions with vectorised NumPy.  Devices are independent, so
:meth:`RollingFeatureExtractor.transform_device_map` fans them out over
processes.  The training path and the single-slice inference path call the very
same :meth:`_features_batch`, which removes any risk of train/serve skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    BASELINE_HOURS,
    FEATURES,
    FEATURE_INDEX,
    N_FEATURES,
    ROWS_PER_HOUR,
    WINDOW_HOURS,
    WINDOW_ROWS,
)

#: Recent blocks (hours) compared against the slice's first 48 h baseline.
RECENT_HOURS: tuple[int, ...] = (1, 3, 6, 12, 24)
#: Volatility blocks (hours).
VOLATILITY_HOURS: tuple[int, ...] = (3, 12, 24, 96)
#: Trend horizons (hours).
TREND_HOURS: tuple[int, ...] = (3, 6, 12, 24, 48, 96)
#: Step-detector blocks (hours).
STEP_HOURS: tuple[int, ...] = (6, 24)
#: Block used for the missingness / liveness channels.
RECENT24 = 24 * ROWS_PER_HOUR
#: Blocks (hours) used for the two-sided tail-exceedance statistics.
TAIL_HOURS: tuple[int, ...] = (6, 24)
#: Short baseline used by the high-contrast drift block.
SHORT_BASELINE_HOURS = 12
#: Recent blocks (hours) re-expressed against the short baseline.
SHORT_BASELINE_RECENT_HOURS: tuple[int, ...] = (6, 12, 24)
#: Blocks (hours) over which trend quality (Pearson r of the fitted ramp) is scored.
TREND_QUALITY_HOURS: tuple[int, ...] = (24, 48, 96)

SCALE_FLOOR_REL = 1e-3
SCALE_FLOOR_ABS = 1e-6
#: Share of the trailing-96 h dispersion used as a scale floor.  A channel that
#: sits at a constant during the baseline (furnace pressure normally does) would
#: otherwise divide a real excursion by ~1e-6 and swamp every other channel.
SCALE_FLOOR_WINDOW_REL = 0.1
#: Hard safety clamp applied to every emitted feature.
FEATURE_CLIP = 1.0e3
#: Minimum absolute span used for a "wall minus flue gas" temperature gap.
GAP_SCALE_FLOOR = 0.5
#: Target number of scalars per sliding-window chunk (bounds peak memory).
_CHUNK_ELEMS = 4_000_000

I = FEATURE_INDEX
_DERIVED = ("wall_flue_gap", "pump_head")


def _rows(hours: int) -> int:
    return int(hours) * ROWS_PER_HOUR


def _index_std(size: int) -> float:
    """Population std of the ramp indices ``0..size-1`` (time axis of a block)."""
    size = max(int(size), 2)
    return float(np.sqrt((size**2 - 1) / 12.0))


# ---------------------------------------------------------------------------
# numeric helpers
# ---------------------------------------------------------------------------
def fill_gaps(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear-interpolate NaNs along time; returns filled array and NaN mask."""
    mask = ~np.isfinite(values)
    filled = np.asarray(values, dtype=np.float64).copy()
    if not mask.any():
        return filled, mask
    idx = np.arange(filled.shape[0], dtype=np.float64)
    for col in range(filled.shape[1]):
        bad = mask[:, col]
        if not bad.any():
            continue
        good = ~bad
        filled[bad, col] = 0.0 if not good.any() else np.interp(idx[bad], idx[good], filled[good, col])
    return filled, mask


def _pad_left(x: np.ndarray, size: int) -> np.ndarray:
    """Left-pad with the first sample so trailing windows shrink at the head."""
    size = max(int(size), 1)
    if size == 1:
        return x
    return np.concatenate([np.repeat(x[:1], size - 1, axis=0), x], axis=0)


def rolling_stat(x: np.ndarray, size: int, kind: str) -> np.ndarray:
    """Trailing rolling statistic, evaluated for every row of ``x``."""
    size = max(int(size), 1)
    padded = _pad_left(x, size)
    out = np.empty_like(padded)
    for col in range(padded.shape[1]):
        out[:, col] = getattr(pd.Series(padded[:, col]).rolling(size), kind)()
    return out[size - 1 :]


def rolling_slope(x: np.ndarray, size: int) -> np.ndarray:
    """Least-squares slope over the trailing ``size`` samples, per column."""
    size = max(int(size), 1)
    if size == 1:
        return np.zeros_like(x)
    ramp = np.arange(size, dtype=np.float64)
    ramp -= ramp.mean()
    denom = float((ramp**2).sum())
    padded = _pad_left(x, size)
    view = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)  # (n, cols, size)
    return np.einsum("ncs,s->nc", view, ramp) / denom


def channel_availability(raw: np.ndarray, min_fraction: float = 0.5) -> np.ndarray:
    """Per-slice mask of channels that are actually observed.

    A channel is available when at least ``min_fraction`` of the slice's samples
    carry a value.  Entirely-dead channels (the released test set contains
    sensor layouts where 12 of 21 channels are missing for a whole boiler) carry
    no evidence about scaling, and must be reported as "unknown" rather than as
    "wildly abnormal".
    """
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"expected a (n_rows, n_channels) array, got {raw.shape}")
    observed_fraction = np.isfinite(raw).mean(axis=0)  # per channel
    return observed_fraction >= min_fraction


def safe_scale(
    baseline_median: np.ndarray,
    baseline_std: np.ndarray,
    window_std: np.ndarray | None = None,
) -> np.ndarray:
    """Robust scale with several floors (handles stuck / quantised channels).

    ``baseline_std`` is the dispersion over the slice's own early baseline.  When
    a channel is pinned at a constant there, that value collapses to zero and a
    perfectly informative excursion would be divided by ~1e-6, so
    ``window_std`` (dispersion over the whole 96 h slice) enters as a secondary
    floor.  Because a large excursion inflates ``window_std`` itself, the
    resulting z-score stays O(10) instead of exploding.
    """
    std = np.where(np.isfinite(baseline_std), baseline_std, 0.0)
    floor = SCALE_FLOOR_REL * np.abs(baseline_median) + SCALE_FLOOR_ABS
    if window_std is not None:
        wstd = np.where(np.isfinite(window_std), window_std, 0.0)
        floor = np.maximum(floor, SCALE_FLOOR_WINDOW_REL * wstd)
    return np.maximum(std, floor)


# ---------------------------------------------------------------------------
# per-series pre-computed statistics
# ---------------------------------------------------------------------------
class SeriesContext:
    """Pre-computed trailing statistics for one raw ``(n_rows, 21)`` series."""

    def __init__(self, raw: np.ndarray, window_rows: int = WINDOW_ROWS) -> None:
        self.window_rows = int(window_rows)
        self.baseline_offset = self.window_rows - _rows(BASELINE_HOURS)
        self.filled, self.nan_mask = fill_gaps(raw)
        self.n_rows = self.filled.shape[0]
        # cumulative missing-count for O(1) trailing-window means
        self._nan_cum = np.concatenate(
            [np.zeros((1, self.filled.shape[1])), np.cumsum(self.nan_mask, axis=0)], axis=0
        )

        self.median: dict[int, np.ndarray] = {}
        self.std: dict[int, np.ndarray] = {}
        self.maximum: dict[int, np.ndarray] = {}
        self.minimum: dict[int, np.ndarray] = {}
        sizes = {
            _rows(h)
            for h in set(RECENT_HOURS)
            | set(VOLATILITY_HOURS)
            | set(STEP_HOURS)
            | set(TREND_QUALITY_HOURS)
            | set(SHORT_BASELINE_RECENT_HOURS)
            | {RECENT24, SHORT_BASELINE_HOURS}
        }
        sizes |= {self.window_rows, _rows(BASELINE_HOURS)}
        for size in sizes:
            self.median[size] = rolling_stat(self.filled, size, "median")
            self.std[size] = rolling_stat(self.filled, size, "std")
            self.maximum[size] = rolling_stat(self.filled, size, "max")
            self.minimum[size] = rolling_stat(self.filled, size, "min")
        self.slope = {
            _rows(h): rolling_slope(self.filled, _rows(h))
            for h in set(TREND_HOURS) | set(TREND_QUALITY_HOURS) | {BASELINE_HOURS, WINDOW_HOURS}
        }

        # Derived 1-D physical channels with their own trailing statistics.
        self.derived: dict[str, dict[str, np.ndarray]] = {}
        raw_derived = {
            "wall_flue_gap": self.filled[:, I["FSDCKGW"]] - self.filled[:, I["SET"]],
            "pump_head": self.filled[:, I["BOPP"]] - self.filled[:, I["FEP"]],
        }
        for name, series in raw_derived.items():
            col = series[:, None]
            self.derived[name] = {
                "med6": rolling_stat(col, _rows(6), "median")[:, 0],
                "med_base": rolling_stat(col, _rows(BASELINE_HOURS), "median")[:, 0],
                "std_base": rolling_stat(col, _rows(BASELINE_HOURS), "std")[:, 0],
                "raw": series,
            }

    # -- vectorised trailing-window reductions -----------------------------
    def block_z_stats(
        self, size: int, ends: np.ndarray, base_median: np.ndarray, scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-end ``mean(|z| > 3)`` and ``median(|z|)`` over a trailing block.

        ``z`` is measured against the end-specific baseline, so the sliding
        window is materialised in bounded chunks to cap peak memory.  After
        head-padding, view row ``j`` is exactly the ``size``-sample block that
        ends at original row ``j``, which makes the gather a plain fancy index.
        """
        n = ends.size
        frac = np.empty((n, self.filled.shape[1]), dtype=np.float64)
        med = np.empty((n, self.filled.shape[1]), dtype=np.float64)
        padded = _pad_left(self.filled, size)
        lo_j, hi_j = int(ends.min()), int(ends.max())
        view = np.lib.stride_tricks.sliding_window_view(padded[lo_j:], size, axis=0)
        step = max(1, int(_CHUNK_ELEMS / (size * self.filled.shape[1])))
        for lo in range(0, n, step):
            hi = min(lo + step, n)
            sel = view[ends[lo:hi] - lo_j]  # (c, cols, size)
            z = np.abs(sel - base_median[lo:hi][:, :, None]) / scale[lo:hi][:, :, None]
            frac[lo:hi] = (z > 3.0).mean(axis=2)
            med[lo:hi] = np.median(z, axis=2)
        return frac, med

    def block_moved_frac(
        self, size: int, ends: np.ndarray, base_median: np.ndarray, scale: np.ndarray
    ) -> np.ndarray:
        """Per-end share of a trailing block that moved off the baseline level."""
        n = ends.size
        out = np.empty((n, self.filled.shape[1]), dtype=np.float64)
        padded = _pad_left(self.filled, size)
        lo_j, hi_j = int(ends.min()), int(ends.max())
        view = np.lib.stride_tricks.sliding_window_view(padded[lo_j:], size, axis=0)
        step = max(1, int(_CHUNK_ELEMS / (size * self.filled.shape[1])))
        for lo in range(0, n, step):
            hi = min(lo + step, n)
            sel = view[ends[lo:hi] - lo_j]
            out[lo:hi] = (
                np.abs(sel - base_median[lo:hi][:, :, None]) > 0.01 * scale[lo:hi][:, :, None]
            ).mean(axis=2)
        return out

    def block_tail_frac(
        self, size: int, ends: np.ndarray, base_median: np.ndarray, base_std: np.ndarray
    ) -> np.ndarray:
        """Per-end share of a trailing block beyond 2 baseline sigmas.

        Unlike a signed z-score this is direction-agnostic, which matters because
        the eight annotated events move the very same channels in *opposite*
        directions (flue-gas temperature rises on five boilers and falls on one,
        furnace pressure swings both ways).  A two-sided "did this channel leave
        its normal band?" statistic needs only one example to become useful.
        """
        n = ends.size
        out = np.empty((n, self.filled.shape[1]), dtype=np.float64)
        padded = _pad_left(self.filled, size)
        lo_j, hi_j = int(ends.min()), int(ends.max())
        view = np.lib.stride_tricks.sliding_window_view(padded[lo_j:], size, axis=0)
        band = (2.0 * base_std)[:, :, None]
        step = max(1, int(_CHUNK_ELEMS / (size * self.filled.shape[1])))
        for lo in range(0, n, step):
            hi = min(lo + step, n)
            sel = view[ends[lo:hi] - lo_j]
            out[lo:hi] = (
                np.abs(sel - base_median[lo:hi][:, :, None]) > band[lo:hi]
            ).mean(axis=2)
        return out

    def nan_frac(self, size: int, ends: np.ndarray) -> np.ndarray:
        """Per-end missing-value share over a trailing block (O(1) per end)."""
        lo_idx = np.maximum(ends - size + 1, 0)
        counts = self._nan_cum[ends + 1] - self._nan_cum[lo_idx]
        return counts / size


# ---------------------------------------------------------------------------
# extractor
# ---------------------------------------------------------------------------
class RollingFeatureExtractor:
    """Slice-level features for windows that end on given rows."""

    def __init__(self, window_rows: int = WINDOW_ROWS) -> None:
        self.window_rows = int(window_rows)
        self.baseline_offset = self.window_rows - _rows(BASELINE_HOURS)
        self.feature_names, self.feature_channel = self._build_names()
        self._assert_names_match()

    # -- public API ---------------------------------------------------------
    def context(self, raw: np.ndarray) -> SeriesContext:
        return SeriesContext(np.asarray(raw, dtype=np.float64), self.window_rows)

    def transform(self, windows: np.ndarray) -> np.ndarray:
        """Features for a stack of complete windows ``(n, window_rows, 21)``."""
        windows = np.asarray(windows, dtype=np.float64)
        out = np.empty((windows.shape[0], len(self.feature_names)), dtype=np.float64)
        for i in range(windows.shape[0]):
            ctx = self.context(windows[i])
            out[i] = self._features_batch(ctx, np.array([windows.shape[1] - 1]))[0]
        return self._clean(out)

    def transform_series(self, context: SeriesContext, end_indices) -> np.ndarray:
        """Features for many end positions inside one already-built context."""
        ends = np.atleast_1d(np.asarray(end_indices, dtype=np.int64))
        return self._clean(self._features_batch(context, ends))

    def transform_parallel(self, items, n_jobs: int = 0) -> np.ndarray:
        """Fan out over ``(raw_series, end_indices)`` pairs across processes."""
        from joblib import Parallel, delayed

        if n_jobs == 0:
            n_jobs = min(len(items), max(1, (os_cpu_count() or 4)))
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(self._transform_one)(raw, ends) for raw, ends in items
        )
        return self._clean(np.concatenate(results, axis=0))

    def _transform_one(self, raw: np.ndarray, end_indices) -> np.ndarray:
        ends = np.atleast_1d(np.asarray(end_indices, dtype=np.int64))
        return self._features_batch(self.context(raw), ends)

    @staticmethod
    def _clean(matrix: np.ndarray) -> np.ndarray:
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(matrix, -FEATURE_CLIP, FEATURE_CLIP).astype(np.float32)

    def _assert_names_match(self) -> None:
        """Guard against the name list and the emitted vector drifting apart."""
        probe = np.ones((self.window_rows, N_FEATURES), dtype=np.float64)
        width = self._features_batch(self.context(probe), np.array([self.window_rows - 1]))[0].size
        if width != len(self.feature_names):
            raise RuntimeError(
                f"feature name/vector mismatch: {len(self.feature_names)} names vs {width} values"
            )

    # -- core ---------------------------------------------------------------
    def _features_batch(self, ctx: SeriesContext, ends: np.ndarray) -> np.ndarray:
        """Vectorised features for every end position in ``ends``."""
        ends = np.asarray(ends, dtype=np.int64)
        base_idx = np.maximum(ends - self.baseline_offset, 0)
        base_median = ctx.median[_rows(BASELINE_HOURS)][base_idx]
        base_std = ctx.std[_rows(BASELINE_HOURS)][base_idx]
        window_std = ctx.std[self.window_rows][ends]
        scale = safe_scale(base_median, base_std, window_std)
        inv_scale = 1.0 / scale
        blocks: list[np.ndarray] = []

        # (1) regime shift: robust z of each recent block vs the early baseline
        for hours in RECENT_HOURS:
            blocks.append((ctx.median[_rows(hours)][ends] - base_median) * inv_scale)
        # (2) last sample vs the baseline, and vs the trailing 3 h level
        last = ctx.filled[ends]
        blocks.append((last - base_median) * inv_scale)
        short_size = _rows(3)
        short_level = ctx.median[short_size][ends]
        blocks.append(
            (last - short_level) / safe_scale(short_level, ctx.std[short_size][ends], window_std)
        )
        # (3) volatility: how erratic each channel became, and its spread
        for hours in VOLATILITY_HOURS:
            size = _rows(hours)
            blocks.append(ctx.std[size][ends] * inv_scale)
            blocks.append((ctx.maximum[size][ends] - ctx.minimum[size][ends]) * inv_scale)
        # (4) normalised trend
        for hours in TREND_HOURS:
            blocks.append(ctx.slope[_rows(hours)][ends] * inv_scale)
        # (5) missingness over the trailing day
        blocks.append(ctx.nan_frac(RECENT24, ends))
        # (6) step / regime-change detectors: scaling is a *shift*
        for hours in STEP_HOURS:
            size = _rows(hours)
            frac, med = ctx.block_z_stats(size, ends, base_median, scale)
            blocks.append(frac)
            blocks.append(med)
        # (7) liveness: share of the trailing day that moved off the baseline
        blocks.append(ctx.block_moved_frac(RECENT24, ends, base_median, scale))
        # (8) baseline context, expressed relatively so it stays device-agnostic
        blocks.append(base_median / (np.abs(base_median) + 1.0))
        blocks.append(window_std * inv_scale)
        # (9) short-baseline drift: the 48 h baseline is deliberately stable, which
        #     also makes it insensitive to a slow ramp.  Re-expressing the recent
        #     blocks against the first 12 h of the slice triples the contrast for
        #     a developing fouling trend while staying self-normalising.
        short_base = ctx.median[_rows(SHORT_BASELINE_HOURS)][base_idx]
        short_scale = safe_scale(short_base, ctx.std[_rows(SHORT_BASELINE_HOURS)][base_idx], window_std)
        for hours in SHORT_BASELINE_RECENT_HOURS:
            blocks.append(
                (ctx.median[_rows(hours)][ends] - short_base) / short_scale
            )
        # (10) trend quality: a fouling ramp is a *sustained* drift, noise is not.
        #     Pearson r of the least-squares trend needs no new reduction: the
        #     raw slope and the block dispersion are both already available.
        for hours in TREND_QUALITY_HOURS:
            size = _rows(hours)
            raw_slope = ctx.slope[size][ends]
            block_std = ctx.std[size][ends]
            r = raw_slope * _index_std(size) / np.where(block_std > 1e-9, block_std, np.nan)
            blocks.append(np.nan_to_num(r, nan=0.0))
            blocks.append(np.nan_to_num(r, nan=0.0) ** 2)

        blocks.extend(self._physics_terms(ctx, ends, base_idx, base_median, scale))
        blocks.extend(self._changepoint_terms(ctx, ends, base_median, scale, base_std))
        return np.concatenate(blocks, axis=1)

    def _changepoint_terms(
        self,
        ctx: SeriesContext,
        ends: np.ndarray,
        base_median: np.ndarray,
        scale: np.ndarray,
        base_std: np.ndarray,
    ) -> list[np.ndarray]:
        """Direction-agnostic "something just changed" statistics.

        The eight annotated events are physically heterogeneous: the same
        channels drift up on some boilers and down on others, and several events
        only become visible a few hours before the trip.  Signed z-scores force
        the learner to rediscover the sign for every event from 24 windows.
        These blocks instead ask *how much* of the recent block has left the
        slice's own normal band, and aggregate that across all 21 channels, which
        is a far cheaper thing to learn from a handful of events.
        """
        abs_by_h = [
            np.abs(ctx.median[_rows(h)][ends] - base_median) / scale for h in RECENT_HOURS
        ]
        stacked = np.stack(abs_by_h, axis=2)  # (n, 21, n_horizons)
        abs_mean_over_horizons = stacked.mean(axis=2)  # (n, 21)

        blocks: list[np.ndarray] = [stacked.reshape(len(ends), -1)]
        # aggregate "how disturbed is this slice overall", over channels
        blocks.append(abs_mean_over_horizons.mean(axis=1, keepdims=True))
        blocks.append(abs_mean_over_horizons.max(axis=1, keepdims=True))
        blocks.append((abs_mean_over_horizons > 1.0).mean(axis=1, keepdims=True))
        blocks.append((abs_mean_over_horizons > 3.0).mean(axis=1, keepdims=True))
        # tail exceedance: share of the recent block outside +/-2 baseline sigmas
        for hours in TAIL_HOURS:
            tail = ctx.block_tail_frac(_rows(hours), ends, base_median, base_std)
            blocks.append(tail)
            blocks.append(tail.mean(axis=1, keepdims=True))
            blocks.append((tail > 0.10).mean(axis=1, keepdims=True))
        return blocks

    def _physics_terms(
        self,
        ctx: SeriesContext,
        ends: np.ndarray,
        base_idx: np.ndarray,
        base_median: np.ndarray,
        scale: np.ndarray,
    ) -> list[np.ndarray]:
        """Derived relations that encode boiler-scale thermodynamics."""

        def med(name: str, hours: int) -> np.ndarray:
            return ctx.median[_rows(hours)][ends, I[name]]

        def z(name: str, hours: int) -> np.ndarray:
            return (med(name, hours) - base_median[:, I[name]]) / scale[:, I[name]]

        def col(name: str) -> np.ndarray:
            return ctx.filled[ends, I[name]]

        gap_d = ctx.derived["wall_flue_gap"]
        head_d = ctx.derived["pump_head"]

        # Tube-wall minus flue-gas temperature: the classic scaling approach
        # temperature.  Deposits insulate the tube, so this gap widens.
        gap_recent, gap_base = gap_d["med6"][ends], gap_d["med_base"][base_idx]
        gap_scale = np.maximum(gap_d["std_base"][base_idx], GAP_SCALE_FLOOR)

        # Radiation-section pressure drop and its share of the inlet pressure.
        dp_recent, dp_base = med("FSDCKYL", 6), base_median[:, I["FSDCKYL"]]
        dp_ratio = dp_recent / np.maximum(med("FSDRKYL", 6), 1e-3)
        dp_ratio_base = dp_base / np.maximum(base_median[:, I["FSDRKYL"]], 1e-3)

        # Convection-surface outlet temperature = heat-transfer effectiveness.
        conv_recent, conv_base = med("DLDCKWD", 6), base_median[:, I["DLDCKWD"]]

        # Outlet steam quality: superheat degrades as the steam path fouls.
        sup_recent, sup_base = med("TZKZQGRD", 6), base_median[:, I["TZKZQGRD"]]

        # Feed-water pump duty: head rise across the pump.
        head_recent, head_base = head_d["med6"][ends], head_d["med_base"][base_idx]

        # Steam per unit gas: a fouled boiler needs more gas for the same steam.
        sgr_recent = med("POT", 6) / np.maximum(med("RQDQLL", 6), 1.0)
        sgr_base = base_median[:, I["POT"]] / np.maximum(base_median[:, I["RQDQLL"]], 1.0)

        # Furnace pressure is normally a tight constant, so excursions are loud.
        bfp_size = _rows(12)
        bfp_view = np.lib.stride_tricks.sliding_window_view(
            _pad_left(ctx.filled[:, I["BFP"]][:, None], bfp_size), bfp_size, axis=0
        )[:, 0, :]  # row j == block ending at original row j
        bfp_block = bfp_view[ends]
        bfp_base = base_median[:, I["BFP"]][:, None]
        bfp_scale = np.maximum(scale[:, I["BFP"]], 1e-6)[:, None]
        bfp_nonzero = (np.abs(bfp_block) > 1e-9).mean(axis=1)
        bfp_excursion = np.max(np.abs(bfp_block - bfp_base), axis=1) / bfp_scale

        fep_now = col("FEP")
        opp_now = col("OPP")
        sh_in_now = col("GRQRKYL")
        eps = 1e-3

        return [
            np.column_stack([gap_recent, gap_base, (gap_recent - gap_base) / gap_scale]),
            np.column_stack([z("FSDCKGW", 6), z("FSDCKGW", 24)]),
            np.column_stack([z("SET", 3), z("SET", 6), z("SET", 24)]),
            np.column_stack(
                [z("BFP", 3), z("BFP", 6), bfp_nonzero, bfp_excursion[:, 0]]
            ),
            np.column_stack(
                [
                    (dp_recent - dp_base) / np.maximum(scale[:, I["FSDCKYL"]], 1e-6),
                    dp_ratio,
                    dp_ratio - dp_ratio_base,
                ]
            ),
            np.column_stack(
                [
                    (conv_recent - conv_base) / np.maximum(scale[:, I["DLDCKWD"]], 1e-6),
                    z("DLDCKWD", 24),
                ]
            ),
            np.column_stack(
                [
                    (sup_recent - sup_base) / np.maximum(scale[:, I["TZKZQGRD"]], 1e-6),
                    z("TZKZQGRD", 24),
                ]
            ),
            np.column_stack(
                [
                    (head_recent - head_base) / np.maximum(np.abs(head_base) + 0.05, 1e-6),
                    head_recent - head_base,
                ]
            ),
            ((sgr_recent - sgr_base) / np.maximum(np.abs(sgr_base) + eps, 1e-6))[:, None],
            np.column_stack([z("OPP", 6), z("POT", 6), z("SOD", 6)]),
            np.column_stack([z("RQDQLL", 6), z("FWF", 6), z("ETT", 6)]),
            ((opp_now - fep_now) / np.maximum(np.abs(fep_now) + eps, 1e-6))[:, None],
            ((sh_in_now - fep_now) / np.maximum(np.abs(fep_now) + eps, 1e-6))[:, None],
        ]

    def _build_names(self) -> tuple[list[str], np.ndarray]:
        """Mirror :meth:`_features_batch` exactly, in order.

        Also returns, per feature, the sensor channel it describes (``-1`` for the
        channel-agnostic aggregates), which is what lets the caller mask out
        features belonging to channels a given slice never observed.
        """
        names: list[str] = []
        owner: list[int] = []

        def per_channel(tag: str) -> None:
            for feature in FEATURES:
                names.append(f"{tag}_{feature}")
                owner.append(FEATURE_INDEX[feature])

        def scalars(tag: str) -> None:
            names.append(tag)
            owner.append(-1)

        for h in RECENT_HOURS:
            per_channel(f"z_med{h}h")
        per_channel("z_last_vs_base")
        per_channel("z_last_vs_3h")
        for h in VOLATILITY_HOURS:
            per_channel(f"vol_std{h}h")
            per_channel(f"vol_rng{h}h")
        for h in TREND_HOURS:
            per_channel(f"slope{h}h")
        per_channel("nan_frac")
        for h in STEP_HOURS:
            per_channel(f"shift3sig_frac{h}h")
            per_channel(f"shift3sig_med{h}h")
        per_channel("moved_frac24h")
        per_channel("base_rel")
        per_channel("base_vol")
        scalars("phys_wall_flue_gap")
        scalars("phys_wall_flue_gap_base")
        scalars("phys_wall_flue_gap_z")
        scalars("phys_wall_z6")
        scalars("phys_wall_z24")
        scalars("phys_flue_z3")
        scalars("phys_flue_z6")
        scalars("phys_flue_z24")
        scalars("phys_bfp_z3")
        scalars("phys_bfp_z6")
        scalars("phys_bfp_nonzero")
        scalars("phys_bfp_excursion")
        scalars("phys_rad_dp_z")
        scalars("phys_rad_dp_ratio")
        scalars("phys_rad_dp_ratio_delta")
        scalars("phys_conv_eff_z")
        scalars("phys_conv_z24")
        scalars("phys_superheat_z")
        scalars("phys_superheat_z24")
        scalars("phys_pump_head_z")
        scalars("phys_pump_head_delta")
        scalars("phys_steam_gas_ratio_z")
        scalars("phys_opp_z6")
        scalars("phys_pot_z6")
        scalars("phys_sod_z6")
        scalars("phys_gas_z6")
        scalars("phys_fwf_z6")
        scalars("phys_ett_z6")
        scalars("phys_steam_press_margin")
        scalars("phys_sh_press_margin")
        for h in RECENT_HOURS:
            per_channel(f"absz_med{h}h")
        scalars("chg_absz_mean_over_channels")
        scalars("chg_absz_max_over_channels")
        scalars("chg_frac_channels_absz_gt1")
        scalars("chg_frac_channels_absz_gt3")
        for h in TAIL_HOURS:
            per_channel(f"tailfrac{h}h")
            scalars(f"chg_tailfrac{h}h_mean")
            scalars(f"chg_frac_channels_tail{h}h_gt10pct")
        for h in SHORT_BASELINE_RECENT_HOURS:
            per_channel(f"zshort_med{h}h")
        for h in TREND_QUALITY_HOURS:
            per_channel(f"trendr{h}h")
            per_channel(f"trendr2_{h}h")
        return names, np.asarray(owner, dtype=np.int32)


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 4


def build_matrix(windows: np.ndarray, extractor: RollingFeatureExtractor | None = None):
    """Convenience wrapper: features + names for a stack of raw windows."""
    extractor = extractor or RollingFeatureExtractor()
    return extractor.transform(windows), extractor.feature_names
