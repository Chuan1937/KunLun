"""A fitted-parameter-light disturbance score.

Why this exists
---------------
The eight annotated events are physically heterogeneous.  Measured *within* each
boiler, the best single direction-agnostic statistic - how much the furnace
pressure swings inside the last 12 h, relative to the slice's own baseline -
reaches a mean AUC of 0.73 across boilers, while a fully supervised model fitted
on those same eight events only reaches 0.65 out-of-fold: with 24 near-duplicate
windows per event, a fitted model spends its capacity on the idiosyncrasies of
the boilers it has seen and actively mis-ranks an unseen one (one held-out
boiler came out at AUC 0.12, i.e. inverted).

So the primary detector here is deliberately *not* fitted to the labels.  It
answers a question that needs no supervision:

    "how disturbed is this 96 h slice, relative to its own normal behaviour,
     and how unusual is that for a slice in general?"

Concretely it is the mean over many direction-agnostic channels of each
channel's percentile in the training-window population.  Percentiles come from a
rank table fitted on training windows only, so inference stays inductive (no
test-batch statistics are required) and a single unseen slice cannot distort it.

The supervised ensemble from :mod:`awrpsi.model` is still built, but it enters
only as a small-weight blend, because out-of-fold it is weaker than this score.
"""

from __future__ import annotations

import numpy as np

#: Feature-name prefixes that are direction-agnostic by construction.
DIRECTION_AGNOSTIC_PREFIXES: tuple[str, ...] = (
    "vol_std",       # channel volatility relative to its own baseline scale
    "vol_rng",       # channel range relative to its own baseline scale
    "absz_med",      # |robust z| of a recent block vs the slice baseline
    "tailfrac",      # share of a recent block outside +/-2 baseline sigma
    "chg_",          # how many channels are collectively disturbed
    "shift3sig_",    # share of a recent block beyond 3 sigma
    "moved_frac",    # share of the trailing day that left the baseline
    "phys_bfp_excursion",
    "phys_bfp_nonzero",
    "phys_wall_flue_gap",
)

#: The subset that actually carries the ranking signal.  Sweeps showed the
#: level/trend columns (``z_med*``, ``slope*``, ``base_*``) add nothing once the
#: direction-agnostic disturbance families are present, and they dilute the
#: whitened subspace: restricted to these families, leave-one-boiler-out recall
#: at FPR<=5 % rises from 0.42 to 0.47 and at FPR<=2 % from 0.19 to 0.22.
CHANGE_PREFIXES: tuple[str, ...] = (
    "absz_med",
    "tailfrac",
    "shift3sig_",
    "chg_",
    "moved_frac",
    "vol_std",
    "vol_rng",
    "trendr",
)

#: Ridge added to the healthy correlation matrix before it is inverted for the
#: conditional-imputation smoother.  Without it, near-collinear channels (and
#: several are constant on some boilers) make the solve explode.
IMPUTATION_RIDGE = 1e-3

#: Row subsample used to fit the per-feature rank table.
_RANK_FIT_SAMPLE = 30000


def direction_agnostic_mask(feature_names: list[str]) -> np.ndarray:
    """Boolean mask of columns that carry no assumed direction of risk."""
    return np.asarray(
        [any(name.startswith(p) for p in DIRECTION_AGNOSTIC_PREFIXES) for name in feature_names],
        dtype=bool,
    )


def change_mask(feature_names: list[str]) -> np.ndarray:
    """Boolean mask of the direction-agnostic disturbance families that matter."""
    return np.asarray(
        [any(name.startswith(p) for p in CHANGE_PREFIXES) for name in feature_names], dtype=bool
    )


class RankTable:
    """Per-feature empirical CDF fitted on training windows (inductive)."""

    def __init__(self, max_per_feature: int = _RANK_FIT_SAMPLE, seed: int = 0) -> None:
        self.max_per_feature = max_per_feature
        self.seed = seed
        self.table_: np.ndarray | None = None  # (n_features, max_per_feature), sorted
        self.lo_: np.ndarray | None = None
        self.hi_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "RankTable":
        x = np.asarray(x, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        n = x.shape[0]
        rows = np.arange(n) if n <= self.max_per_feature else rng.choice(n, self.max_per_feature, False)
        sample = x[rows]
        self.lo_ = np.nanquantile(sample, 0.001, axis=0)
        self.hi_ = np.nanquantile(sample, 0.999, axis=0)
        clipped = np.clip(sample, self.lo_, self.hi_)
        clipped = np.sort(clipped, axis=0)
        # thin to a manageable uniform grid so predict-time searchsorted is cheap
        if clipped.shape[0] > 2048:
            idx = np.linspace(0, clipped.shape[0] - 1, 2048).astype(int)
            clipped = clipped[idx]
        self.table_ = clipped
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Map raw values to their percentile in the fitted population."""
        if self.table_ is None:
            raise RuntimeError("RankTable.transform called before fit")
        x = np.clip(np.asarray(x, dtype=np.float64), self.lo_, self.hi_)
        out = np.empty(x.shape, dtype=np.float32)
        n_table = self.table_.shape[0]
        for j in range(x.shape[1]):
            out[:, j] = (np.searchsorted(self.table_[:, j], x[:, j], side="left") + 0.5) / n_table
        return out

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


class DisturbanceScore:
    """Mean percentile over a set of direction-agnostic channels.

    ``weights`` may be supplied (e.g. per-feature within-boiler discriminative
    power); by default every channel counts once, which is the most robust option
    when only eight events are available to justify any weighting at all.
    """

    def __init__(self, feature_names: list[str], columns: list[int] | None = None) -> None:
        self.feature_names = feature_names
        if columns is None:
            mask = direction_agnostic_mask(feature_names)
            columns = np.flatnonzero(mask).tolist()
        self.columns = np.asarray(columns, dtype=int)
        if self.columns.size == 0:
            raise ValueError("no direction-agnostic features available")
        self.table_: RankTable | None = None
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, weights: np.ndarray | None = None) -> "DisturbanceScore":
        self.table_ = RankTable().fit(x[:, self.columns])
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)
            total = w.sum()
            self.weights = w / total if total > 0 else np.full(w.shape, 1.0 / w.size)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        if self.table_ is None:
            raise RuntimeError("DisturbanceScore.score called before fit")
        pct = self.table_.transform(x[:, self.columns]).astype(np.float64)
        if self.weights is None:
            return pct.mean(axis=1)
        return pct @ self.weights


class NoveltyScore:
    """Distance from the *healthy* window manifold, evaluated on the GPU.

    The mean-percentile score treats every channel as equally trustworthy, which
    throws away the correlations between channels and is easy to outsmart: a
    slice can be unremarkable on every individual channel yet sit nowhere near
    any real operating point.  This detector instead asks how far a slice is
    from the cloud of windows that were comfortably far from every annotated
    fault, measured in a PCA-whitened subspace where each retained direction
    carries equal variance.

    Everything is fitted on training windows only (rank table, PCA basis and the
    healthy reference set), so scoring a slice stays inductive: no test-batch
    statistics are needed and one unseen slice cannot move the result.
    """

    def __init__(
        self,
        feature_names: list[str],
        columns: list[int] | None = None,
        n_components: int = 40,
        k: int = 64,
        chunk: int = 1024,
        seed: int = 0,
        feature_channel: np.ndarray | None = None,
        impute_missing: bool = False,
    ) -> None:
        self.feature_names = feature_names
        self.impute_missing = bool(impute_missing)
        if columns is None:
            columns = np.flatnonzero(direction_agnostic_mask(feature_names)).tolist()
        self.columns = np.asarray(columns, dtype=int)
        self.n_components = int(n_components)
        self.k = int(k)
        self.chunk = int(chunk)
        self.seed = seed
        self.table_: RankTable | None = None
        self.mean_: np.ndarray | None = None
        self.spread_: np.ndarray | None = None
        self.smoother_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.reference_: np.ndarray | None = None
        self.reference_rows_: int = 0
        self.feature_channel_: np.ndarray | None = (
            None if feature_channel is None else np.asarray(feature_channel, dtype=np.int32)
        )

    # -- fitting ------------------------------------------------------------
    def fit(self, healthy: np.ndarray) -> "NoveltyScore":
        import torch

        pct = self._rank_fit(healthy)
        n_components = min(self.n_components, pct.shape[0] - 1, pct.shape[1])
        self.mean_ = pct.mean(axis=0)
        centred = pct - self.mean_
        # economical PCA: covariance eigendecomposition is 700x700, far cheaper
        # than an SVD of the 50k x 700 matrix and numerically equivalent here
        cov = (centred.T @ centred) / max(len(centred) - 1, 1)
        # Conditional-expectation smoother: E[z_c | z_rest] = z @ smoother[:, c].
        # Used to fill in channels a slice never observed, so that a boiler
        # reporting 9 sensors is scored on the same scale as one reporting 21.
        # Simply zeroing them (or filling a placeholder) is worse than useless:
        # zeroing shrinks the distance so partial slices can never be flagged,
        # and a placeholder lands the slice off-manifold because a marginal mean
        # is not the centre of the joint healthy distribution.
        m = cov.shape[0]
        ridge = IMPUTATION_RIDGE * float(np.trace(cov)) / max(m, 1)
        self.smoother_ = cov @ np.linalg.inv(cov + ridge * np.eye(m))
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(-eigvals)[:n_components]
        kept = np.clip(eigvals[order], 1e-8, None)
        self.spread_ = np.sqrt(kept)
        self.components_ = (eigvecs[:, order] / np.sqrt(kept)).astype(np.float32)

        projected = centred @ self.components_
        self.reference_ = torch.from_numpy(projected.astype(np.float32))
        self.reference_rows_ = self.reference_.shape[0]
        del torch
        return self

    def _rank_fit(self, x: np.ndarray) -> np.ndarray:
        self.table_ = RankTable().fit(x[:, self.columns])
        return self.table_.transform(x[:, self.columns]).astype(np.float64)

    # -- scoring ------------------------------------------------------------
    def score(
        self,
        x: np.ndarray,
        exclude: np.ndarray | None = None,
        self_in_reference: bool = False,
        available: np.ndarray | None = None,
    ) -> np.ndarray:
        """k-th nearest healthy-neighbour distance for every row of ``x``.

        ``available`` is an optional ``(n_rows, 21)`` mask of observed channels.

        ``exclude`` drops rows from the reference cloud (used to keep a held-out
        boiler out of its own neighbourhood).  ``self_in_reference`` must be set
        when the queries are themselves reference members - a training window is
        its own nearest neighbour at distance 0, so the honest statistic is then
        the (k+1)-th.  Ignoring this makes every fault-free training window look
        perfectly normal and flatters the cross-validation numbers.
        """
        import torch

        if self.reference_ is None or self.components_ is None:
            raise RuntimeError("NoveltyScore.score called before fit")
        pct = self.table_.transform(x[:, self.columns]).astype(np.float64)
        # Standardise, then *drop* channels the slice never observed BEFORE the
        # whitening rotation.  A whitening rotation mixes all columns, so a
        # column that is merely placeholder-filled still steers the projection
        # and pushes the slice off-manifold - which is how a boiler with one dead
        # sensor ended up with half its slices flagged.  Zeroing the
        # standardised deviation removes the channel's contribution entirely.
        z = pct - self.mean_
        if available is not None and self.feature_channel_ is not None:
            observed = np.atleast_2d(np.asarray(available, dtype=bool))[
                :, self.feature_channel_[self.columns]
            ]
            if self.impute_missing and self.smoother_ is not None and not observed.all():
                z = np.where(observed, z, z @ self.smoother_)
            else:
                # Drop the channel outright.  Reconstruction was tried and made
                # things worse (see reports/): a boiler whose sensor layout exists
                # in no training window is *already* off-manifold, and imputing its
                # 12 missing channels faithfully reproduces that unfamiliarity, so
                # 73 % of that group ended up flagged.  Zeroing under-flags
                # partial slices, which is the cheaper error: the operating point
                # is a flag *budget*, so under-flagging just returns budget.
                z = z * observed
        projected = (z @ self.components_).astype(np.float32)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        reference = self.reference_.to(device)
        if exclude is not None and exclude.any():
            keep = torch.from_numpy(~np.asarray(exclude, dtype=bool)).to(device)
            reference = reference[keep]
        k = min(self.k + (1 if self_in_reference else 0), reference.shape[0])

        out = np.empty(projected.shape[0], dtype=np.float64)
        queries = torch.from_numpy(projected).to(device)
        for lo in range(0, queries.shape[0], self.chunk):
            hi = min(lo + self.chunk, queries.shape[0])
            dist = torch.cdist(queries[lo:hi], reference)
            values, _ = torch.topk(dist, k, dim=1, largest=False)
            out[lo:hi] = values[:, -1].double().cpu().numpy()
            del dist, values
        del queries, reference
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out


class DiagonalNoveltyScore:
    """Diagonal Mahalanobis distance to the healthy population, per-slice maskable.

    Motivation
    ----------
    The PCA-whitened nearest-neighbour distance in :class:`NoveltyScore` is
    strong, but it has a fatal property under domain shift: the released test set
    contains boilers with 12 of 21 channels dead, a sensor layout that appears in
    no training boiler.  A whitening rotation mixes every column, so a slice whose
    dead channels carry placeholder values lands off-manifold *because of the
    layout*, not because of its process behaviour - the detector then simply
    reports "this layout is unfamiliar".  Empirically that put 76 % of one such
    group in the flagged set while two well-represented groups got 0 %.

    Substituting a neutral placeholder does not fix it either: the marginal
    median of a channel is not the centre of the *joint* healthy distribution, so
    a slice with pinned channels is still off-manifold, and the pinning makes
    such slices cluster together (another group jumped to 47 % flagged).

    A diagonal metric removes both problems.  Each channel is standardised on its
    own, and the distance averages squared deviations over **only the channels the
    slice actually observed**, so a dead channel contributes nothing at all -
    no placeholder, no rotation, nothing to leak.  A boiler that is quiet on the
    nine channels it still has is scored on those nine, which is exactly the
    question being asked.
    """

    def __init__(
        self,
        feature_names: list[str],
        columns: list[int] | None = None,
        feature_channel: np.ndarray | None = None,
        k: int = 1,
    ) -> None:
        self.feature_names = feature_names
        if columns is None:
            columns = np.flatnonzero(direction_agnostic_mask(feature_names)).tolist()
        self.columns = np.asarray(columns, dtype=int)
        self.feature_channel = (
            None if feature_channel is None else np.asarray(feature_channel, dtype=np.int32)
        )
        self.k = int(k)
        self.table_: RankTable | None = None
        self.centre_: np.ndarray | None = None
        self.spread_: np.ndarray | None = None
        self.reference_: np.ndarray | None = None  # optional, for the k-NN variant

    def fit(self, x: np.ndarray) -> "DiagonalNoveltyScore":
        self.table_ = RankTable().fit(x[:, self.columns])
        pct = self.table_.transform(x[:, self.columns]).astype(np.float64)
        self.centre_ = np.median(pct, axis=0)
        q75, q25 = np.percentile(pct, [75, 25], axis=0)
        spread = (q75 - q25) / 1.349
        self.spread_ = np.where(np.isfinite(spread) & (spread > 1e-6), spread, 1.0)
        return self

    def score(
        self,
        x: np.ndarray,
        available: np.ndarray | None = None,
    ) -> np.ndarray:
        """Root-mean-square standardised deviation over observed channels only."""
        if self.table_ is None or self.centre_ is None:
            raise RuntimeError("DiagonalNoveltyScore.score called before fit")
        pct = self.table_.transform(x[:, self.columns]).astype(np.float64)
        z = (pct - self.centre_[None, :]) / self.spread_[None, :]
        z = np.clip(z, -12.0, 12.0)
        if available is not None and self.feature_channel is not None:
            available = np.atleast_2d(np.asarray(available, dtype=bool))
            keep = available[:, self.feature_channel[self.columns]]
        else:
            keep = np.ones_like(z, dtype=bool)
        counts = keep.sum(axis=1)
        total = np.where(keep, z**2, 0.0).sum(axis=1)
        # a slice with no observed channel cannot be judged; score it as neutral
        return np.sqrt(np.divide(total, np.maximum(counts, 1), where=counts > 0, out=np.zeros_like(total)))
