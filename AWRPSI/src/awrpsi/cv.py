"""Leave-one-device-out and leave-late-time-out cross-validation.

Why LODO and not random K-fold
------------------------------
The training set contains only 11 annotated faults on 8 boilers, and the 24 h
label makes the positive windows of one event near-duplicates of each other.
A random split would put near-identical windows on both sides and report a
flattering score that measures memorisation, not generalisation.

Holding out a whole boiler is also the honest simulation of deployment: the
released test slices carry no device id, so a model that has merely memorised
"this baseline fingerprint belongs to a boiler that faulted once" gets no credit.
Every fold therefore trains on 7 faulting boilers plus all fault-free boilers and
predicts the held-out boiler's windows only.

A second protocol, :func:`run_temporal_holdout`, holds out the *late* part of
every series.  The released test slices do not overlap the training period at
all, so a model must also survive a shift in operating regime; that is what this
second check measures.

Pooled out-of-fold predictions are assembled so the device mix matches the
released test set: each faulting boiler contributes its own fold's predictions
once, and the fault-free boilers contribute the average over folds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import select_threshold, threshold_curve
from .model import RiskEnsemble, default_builders
from .selection import select_features


@dataclass
class OOFResult:
    labels: np.ndarray
    scores: np.ndarray
    devices: np.ndarray
    positives_per_device: dict[str, int]
    threshold: dict
    curve: list[dict]
    per_fold: dict[str, dict]
    feature_names: list[str]


def lodo_groups(devices: np.ndarray, labels: np.ndarray) -> list[str]:
    """Boilers that own at least one positive window; each becomes one fold."""
    device_str = np.asarray([str(d) for d in devices], dtype=object)
    faulting = sorted({d for d, l in zip(device_str, labels) if l == 1})
    if not faulting:
        raise ValueError("no positive windows found; cannot build LODO folds")
    return faulting


#: Weight given to a positive whose fault is ``lead_hours`` away.  Precursors
#: only become visible in the final hours before a trip (see reports/), so
#: up-weighting the near-fault windows spends the tiny positive budget where the
#: signal actually is instead of on the 12-24 h windows that look normal.
LEAD_WEIGHT_BASE = 1.0
LEAD_WEIGHT_GAIN = 3.0
LEAD_WEIGHT_TAU_HOURS = 8.0


def lead_weights(fault_distance_rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Exponential sample weights that decay with the time-to-fault."""
    weights = np.ones(len(labels), dtype=np.float64)
    lead_hours = np.asarray(fault_distance_rows, dtype=np.float64) / 12.0  # 12 rows per hour
    positive = np.asarray(labels).astype(bool) & np.isfinite(lead_hours)
    weights[positive] = LEAD_WEIGHT_BASE + LEAD_WEIGHT_GAIN * np.exp(
        -lead_hours[positive] / LEAD_WEIGHT_TAU_HOURS
    )
    return weights


def _fit_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    dev_train: np.ndarray,
    feature_names: list[str],
    seed: int,
    builders: dict | None,
    top_k: int,
    weights_train: np.ndarray | None = None,
    worst_weight: float = 0.5,
) -> tuple[RiskEnsemble, np.ndarray, list[str]]:
    """Select features on the training fold only, then fit the ensemble.

    Returns the fitted ensemble together with the column indices and sign flips
    it expects, so several evaluation masks can reuse the single fit.
    """
    keep, signs, kept_names = select_features(
        x_train, y_train, dev_train, feature_names, top_k=top_k, worst_weight=worst_weight
    )
    # (1, n_features) so each retained column is scaled by its own sign
    signs_arr = np.asarray(signs, dtype=np.float32).reshape(1, -1)
    model = RiskEnsemble(feature_names=kept_names)
    model.fit(
        x_train[:, keep] * signs_arr,
        y_train,
        builders=builders or default_builders(seed),
        sample_weight=weights_train,
    )
    return model, keep, signs_arr


def run_lodo(
    x: np.ndarray,
    y: np.ndarray,
    devices: np.ndarray,
    feature_names: list[str],
    seed: int = 20260926,
    builders: dict | None = None,
    top_k: int = 60,
    sample_weight: np.ndarray | None = None,
    worst_weight: float = 0.5,
    verbose: bool = True,
) -> OOFResult:
    """Fit one ensemble per held-out boiler and pool the out-of-fold scores."""
    device_str = np.asarray([str(d) for d in devices], dtype=object)
    groups = lodo_groups(device_str, y)
    fault_free = sorted(set(device_str) - set(groups))

    oof = np.zeros(len(y), dtype=np.float64)
    oof_count = np.zeros(len(y), dtype=np.float64)
    per_fold: dict[str, dict] = {}
    last_kept: list[str] = []

    for held in groups:
        test_mask = device_str == held
        train_mask = ~test_mask
        if not test_mask.any() or train_mask.sum() == 0:
            continue
        model, keep, signs = _fit_fold(
            x[train_mask], y[train_mask], device_str[train_mask],
            feature_names, seed, builders, top_k,
            None if sample_weight is None else sample_weight[train_mask],
            worst_weight,
        )
        scores = model.predict_rank(x[test_mask][:, keep] * signs)
        oof[test_mask] += scores
        oof_count[test_mask] += 1.0
        last_kept = model.feature_names
        # fault-free boilers are scored by every fold and averaged at the end
        ff_mask = train_mask & np.isin(device_str, fault_free)
        if ff_mask.any():
            oof[ff_mask] += model.predict_rank(x[ff_mask][:, keep] * signs)
            oof_count[ff_mask] += 1.0
        per_fold[held] = {
            "n_windows": int(test_mask.sum()),
            "n_positive": int(y[test_mask].sum()),
            "fold_auc": float(_auc(y[test_mask], scores)),
        }
        if verbose:
            print(
                f"  fold {held:>10s}  n={test_mask.sum():5d} pos={int(y[test_mask].sum()):3d}"
                f"  auc={per_fold[held]['fold_auc']:.3f}",
                flush=True,
            )

    if (oof_count == 0).any():
        raise RuntimeError("some windows received no out-of-fold prediction")
    oof /= np.maximum(oof_count, 1.0)

    curve = threshold_curve(y, oof)
    threshold = select_threshold(y, oof)
    return OOFResult(
        labels=y,
        scores=oof,
        devices=device_str,
        positives_per_device={g: int(y[device_str == g].sum()) for g in sorted(set(device_str))},
        threshold=threshold,
        curve=curve,
        per_fold=per_fold,
        feature_names=last_kept,
    )


def run_temporal_holdout(
    x: np.ndarray,
    y: np.ndarray,
    devices: np.ndarray,
    end_index: np.ndarray,
    series_lengths: dict[str, int],
    feature_names: list[str],
    seed: int = 20260926,
    builders: dict | None = None,
    top_k: int = 60,
    holdout_fraction: float = 0.30,
    sample_weight: np.ndarray | None = None,
    verbose: bool = True,
) -> OOFResult:
    """Train on early windows, evaluate on late ones (regime-shift rehearsal).

    ``holdout_fraction`` of every device's usable prefix is withheld.  Because a
    positive window is only useful if its fault also falls in the late part, the
    resulting positive count is small by construction; the check exists to catch
    models that only work inside the training period, not to produce a headline
    score.
    """
    device_str = np.asarray([str(d) for d in devices], dtype=object)

    cutoff = {
        d: int(series_lengths[d] * (1.0 - holdout_fraction)) for d in series_lengths
    }
    late = np.zeros(len(y), dtype=bool)
    early = np.zeros(len(y), dtype=bool)
    for d, cut in cutoff.items():
        own = device_str == d
        late |= own & (end_index >= cut)
        early |= own & (end_index < cut - WINDOW_GAP_ROWS)

    if not late.any() or int(y[late].sum()) == 0:
        raise ValueError("temporal holdout contains no positive window; widen the split")

    model, keep, signs = _fit_fold(
        x[early], y[early], device_str[early], feature_names, seed, builders, top_k,
        None if sample_weight is None else sample_weight[early],
    )
    scores = model.predict_rank(x[late][:, keep] * signs)
    kept = model.feature_names
    if verbose:
        print(
            f"  temporal: train n={int(early.sum())} pos={int(y[early].sum())} | "
            f"eval n={int(late.sum())} pos={int(y[late].sum())} auc={_auc(y[late], scores):.3f}",
            flush=True,
        )
    curve = threshold_curve(y[late], scores)
    threshold = select_threshold(y[late], scores)
    return OOFResult(
        labels=y[late],
        scores=scores,
        devices=device_str[late],
        positives_per_device={g: int(y[late][device_str[late] == g].sum()) for g in sorted(set(device_str[late]))},
        threshold=threshold,
        curve=curve,
        per_fold={"temporal": {"auc": float(_auc(y[late], scores))}},
        feature_names=kept,
    )


#: Rows of separation forced between the early and late halves so that no
#: training window overlaps an evaluation window.
WINDOW_GAP_ROWS = 1152


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC that handles heavy ties (no scipy import needed)."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def summarise(result: OOFResult, title: str = "LODO", top: int = 10) -> str:
    """Human-readable report for one cross-validation result."""
    labels = result.labels.astype(bool)
    lines: list[str] = [f"===== {title} ====="]
    lines.append(f"pooled AUC                   : {_auc(labels, result.scores):.4f}")
    lines.append(f"positives / negatives        : {int(labels.sum())} / {int((~labels).sum())}")
    thr = result.threshold
    lines.append(
        f"chosen threshold             : {thr['threshold']:.6f} "
        f"(flags {thr['n_pred']}, recall {thr['recall']:.3f}, FPR {thr['fpr']:.4f})"
    )
    lines.append(
        f"score at that threshold      : worst-tau {thr['score_worst']:.2f} | mean-tau {thr['score_mean']:.2f}"
    )
    for key in sorted(k for k in thr if k.startswith("score_tau")):
        lines.append(f"    {key:>14s} : {thr[key]:.2f}")
    lines.append("FPR-budget frontier:")
    for cand in thr["candidates"]:
        lines.append(
            f"    budget<={cand['fpr_budget']:.2f} thr={cand['threshold']:.4f} "
            f"n={cand['n_pred']:4d} recall={cand['recall']:.3f} fpr={cand['fpr']:.4f} "
            f"worst={cand['score_worst']:.2f}"
        )
    lines.append("best rows of the threshold curve:")
    for row in sorted(result.curve, key=lambda r: -r["score_worst"])[:top]:
        lines.append(
            f"    thr={row['threshold']:.5f} n={row['n_pred']:4d} recall={row['recall']:.3f} "
            f"fpr={row['fpr']:.4f} worst={row['score_worst']:.2f} mean={row['score_mean']:.2f}"
        )
    return "\n".join(lines)
