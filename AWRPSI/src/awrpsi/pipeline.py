"""End-to-end fit / predict pipeline for the AWRPSI boiler scaling detector.

Detector
--------
The primary score is a **one-class novelty distance**: how far a 96 h slice sits
from the cloud of training slices that sat comfortably far from every annotated
fault, measured in a PCA-whitened subspace of direction-agnostic channels.  It is
chosen over a fitted classifier on the evidence in ``reports/``:

* a supervised ensemble reaches only ~0.65 pooled out-of-fold AUC, and one
  held-out boiler comes out *inverted* (AUC 0.12) - with 24 near-duplicate
  windows per event it memorises the boilers it has seen;
* the novelty distance reaches ~0.93 pooled out-of-fold AUC and, more to the
  point, ~0.66 Recall at 8 % FPR / ~0.81 at 12 % FPR, which is the region the
  official score actually rewards.

A lightly-weighted logistic member is kept in the blend only where it improves
the leave-one-boiler-out trade-off; by default the blend is pure novelty.

Operating point
---------------
The absolute threshold is *not* transferable: cross-validation negatives number
~54 000 while the released test set has ~500, and the device mix differs.  What
does transfer is the **flag fraction**, because flagging the top ``q`` share of
slices yields ``FPR ~= q`` regardless of how many positives the test set holds.
The submission therefore always flags a fixed fraction, with ``q`` taken from
the leave-one-boiler-out curve, where the official score peaks over
q in [0.12, 0.16].

Leave-one-boiler-out summary for the shipped configuration (k=1, 90 components,
flagging the top 12 %):

    FPR <= 0.05  ->  Recall 0.42  ->  score 42  (tau=0.05)
    FPR <= 0.08  ->  Recall 0.58  ->  score 53
    FPR <= 0.12  ->  Recall 0.88  ->  score 71
    FPR <= 0.16  ->  Recall 0.97  ->  score 70
    FPR <= 0.20  ->  Recall 1.00  ->  score 64
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import WINDOW_ROWS
from .disturbance import NoveltyScore, change_mask, direction_agnostic_mask
from .model import Winsorizer, make_logreg, save_artifact

ARTIFACT_VERSION = "1.1.0"

#: Default novelty hyper-parameters (chosen by the sweep in reports/).
DEFAULT_K = 1
DEFAULT_COMPONENTS = 90
#: A window is "healthy" for reference purposes only if its next fault is further
#: away than this; 288 rows = 24 h, i.e. anything that could not be a positive.
HEALTHY_GUARD_ROWS = 288
#: Share of test slices flagged.  See the module docstring.
DEFAULT_FLAG_FRACTION = 0.13


@dataclass
class ScalingRiskModel:
    """Serialisable detector: rank table + PCA basis + healthy reference cloud."""

    feature_names: list[str]
    columns: list[int]
    k: int = DEFAULT_K
    n_components: int = DEFAULT_COMPONENTS
    flag_fraction: float = DEFAULT_FLAG_FRACTION
    feature_channel: np.ndarray | None = None
    neutral_: np.ndarray | None = None
    novelty_: NoveltyScore | None = None
    winsorizer_: Winsorizer | None = None
    linear_: object | None = None
    linear_columns: list[int] = field(default_factory=list)
    linear_signs: np.ndarray | None = None
    linear_weight: float = 0.0
    metadata: dict = field(default_factory=dict)

    # -- fitting ------------------------------------------------------------
    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        fault_distance_rows: np.ndarray,
        linear_columns: list[int] | None = None,
        linear_signs: np.ndarray | None = None,
        linear_weight: float = 0.0,
    ) -> "ScalingRiskModel":
        healthy = (np.asarray(fault_distance_rows) > HEALTHY_GUARD_ROWS) | ~np.isfinite(
            fault_distance_rows
        )
        self.novelty_ = NoveltyScore(
            self.feature_names,
            columns=self.columns,
            n_components=self.n_components,
            k=self.k,
            feature_channel=self.feature_channel,
        ).fit(x[healthy])
        self.metadata["n_reference"] = int(healthy.sum())
        self.metadata["n_fit_rows"] = int(x.shape[0])
        # Per-feature neutral level: what an unobserved channel looks like.  The
        # released test set contains boilers with 12 of 21 channels dead, a
        # layout absent from training; without this the dead channels would read
        # as "wildly abnormal" purely because of *which* sensors are missing, and
        # the detector would rank that whole group at the top.
        self.neutral_ = np.median(x[healthy], axis=0).astype(np.float64)
        if self.feature_channel is not None:
            self.novelty_.feature_channel_ = self.feature_channel
            self.metadata["n_channel_scoped_features"] = int((self.feature_channel >= 0).sum())

        if linear_columns and linear_weight > 0:
            cols = list(linear_columns)
            signs = (
                np.ones(len(cols), dtype=np.float32)
                if linear_signs is None
                else np.asarray(linear_signs, dtype=np.float32)
            )
            self.winsorizer_ = Winsorizer().fit(x[:, cols])
            self.linear_ = make_logreg()
            self.linear_.fit(self.winsorizer_.transform(x[:, cols]) * signs, y)
            self.linear_columns = cols
            self.linear_signs = signs
            self.linear_weight = float(linear_weight)
        return self

    @staticmethod
    def check_availability(x: np.ndarray, available: np.ndarray | None) -> None:
        if available is None:
            return
        available = np.atleast_2d(np.asarray(available, dtype=bool))
        if available.shape[0] != x.shape[0]:
            raise ValueError("availability rows do not match the feature rows")

    # -- scoring ------------------------------------------------------------
    def score(self, x: np.ndarray, available: np.ndarray | None = None) -> np.ndarray:
        """Higher means more likely to be followed by a scaling fault."""
        if self.novelty_ is None:
            raise RuntimeError("ScalingRiskModel.score called before fit")
        self.check_availability(x, available)
        score = self.novelty_.score(x, available=available)
        if self.linear_ is not None and self.linear_weight > 0:
            linear = self.linear_.predict_proba(
                self.winsorizer_.transform(x[:, self.linear_columns]) * self.linear_signs
            )[:, 1]
            score = _rank01(score) + self.linear_weight * _rank01(linear)
        return score

    def predict(
        self, x: np.ndarray, available: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scores, flags)`` using the fixed flag fraction."""
        scores = self.score(x, available)
        flags = flag_by_fraction(scores, self.flag_fraction)
        return scores, flags

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> None:
        if self.novelty_ is None:
            raise RuntimeError("cannot save an unfitted model")
        save_artifact(
            path,
            {
                "artifact_version": ARTIFACT_VERSION,
                "window_rows": WINDOW_ROWS,
                "feature_names": self.feature_names,
                "columns": self.columns,
                "k": self.k,
                "n_components": self.n_components,
                "flag_fraction": self.flag_fraction,
                "feature_channel": self.feature_channel,
                "neutral": self.neutral_,
                "rank_table": self.novelty_.table_,
                "pca_mean": self.novelty_.mean_,
                "pca_spread": self.novelty_.spread_,
                "smoother": self.novelty_.smoother_,
                "pca_components": self.novelty_.components_,
                "reference": self.novelty_.reference_,
                "winsorizer": self.winsorizer_.to_dict() if self.winsorizer_ else None,
                "linear": self.linear_,
                "linear_columns": self.linear_columns,
                "linear_signs": self.linear_signs,
                "linear_weight": self.linear_weight,
                "metadata": self.metadata,
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> "ScalingRiskModel":
        import joblib

        blob = joblib.load(path)
        if blob.get("artifact_version") != ARTIFACT_VERSION:
            raise ValueError(
                f"artifact version {blob.get('artifact_version')!r} != {ARTIFACT_VERSION!r}"
            )
        model = cls(
            feature_names=list(blob["feature_names"]),
            columns=list(blob["columns"]),
            feature_channel=blob.get("feature_channel"),
            k=int(blob["k"]),
            n_components=int(blob["n_components"]),
            flag_fraction=float(blob["flag_fraction"]),
        )
        novelty = NoveltyScore(
            model.feature_names, columns=model.columns, n_components=model.n_components, k=model.k
        )
        novelty.table_ = blob["rank_table"]
        novelty.mean_ = blob["pca_mean"]
        novelty.spread_ = blob.get("pca_spread")
        novelty.smoother_ = blob.get("smoother")
        novelty.feature_channel_ = model.feature_channel
        novelty.components_ = blob["pca_components"]
        novelty.reference_ = blob["reference"]
        model.novelty_ = novelty
        if blob.get("winsorizer"):
            model.winsorizer_ = Winsorizer.from_dict(blob["winsorizer"])
        model.linear_ = blob.get("linear")
        model.linear_columns = list(blob.get("linear_columns") or [])
        model.linear_signs = blob.get("linear_signs")
        model.linear_weight = float(blob.get("linear_weight") or 0.0)
        model.neutral_ = blob.get("neutral")
        model.metadata = dict(blob.get("metadata") or {})
        return model


def _rank01(values: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    values = np.asarray(values, dtype=np.float64)
    if values.size <= 1:
        return np.zeros_like(values)
    return (rankdata(values) - 0.5) / values.size


def flag_by_fraction(scores: np.ndarray, fraction: float) -> np.ndarray:
    """Flag the top ``fraction`` share of slices; ties broken by slice order."""
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.size
    count = int(np.clip(round(fraction * n), 1 if fraction > 0 else 0, n))
    flags = np.zeros(n, dtype=np.int8)
    if count <= 0:
        return flags
    order = np.argsort(-scores, kind="mergesort")
    flags[order[:count]] = 1
    return flags


def default_columns(feature_names: list[str]) -> list[int]:
    """Columns the shipped detector scores.

    The intersection of "direction-agnostic" and "belongs to the disturbance
    families" so that level/trend columns, which add no ranking power, cannot
    dilute the whitened subspace.
    """
    mask = direction_agnostic_mask(feature_names) & change_mask(feature_names)
    return np.flatnonzero(mask).tolist()
