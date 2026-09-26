"""Competition metric and operating-point selection.

The organiser's score is

    Score = 100 * min(1, Recall * exp(3 * (tau - FPR)))

with a stated baseline of 60 points.  The value of the tolerance ``tau`` is
not published in the statement, so every decision here is made against a
*worst case over a plausible tau grid* rather than a single guess.  That keeps
the submission honest no matter which tolerance the jury actually uses.
"""

from __future__ import annotations

import numpy as np

#: Tolerances the score is stress-tested against.
TAU_GRID: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.10)


def confusion(labels: np.ndarray, preds: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels).astype(bool)
    preds = np.asarray(preds).astype(bool)
    return {
        "TP": int(np.sum(labels & preds)),
        "FN": int(np.sum(labels & ~preds)),
        "FP": int(np.sum(~labels & preds)),
        "TN": int(np.sum(~labels & ~preds)),
    }


def recall_fpr(labels: np.ndarray, preds: np.ndarray) -> tuple[float, float]:
    c = confusion(labels, preds)
    pos, neg = c["TP"] + c["FN"], c["FP"] + c["TN"]
    rec = c["TP"] / pos if pos else 0.0
    fpr = c["FP"] / neg if neg else 0.0
    return rec, fpr


def score(labels: np.ndarray, preds: np.ndarray, tau: float) -> float:
    """Official score for a hard label vector."""
    rec, fpr = recall_fpr(labels, preds)
    return 100.0 * min(1.0, rec * np.exp(3.0 * (tau - fpr)))


def score_at_threshold(labels: np.ndarray, probs: np.ndarray, threshold: float, tau: float) -> float:
    return score(labels, (probs >= threshold).astype(int), tau)


def worst_case_score(labels: np.ndarray, probs: np.ndarray, threshold: float) -> tuple[float, dict]:
    """Lowest official score across :data:`TAU_GRID` for one threshold."""
    per_tau = {t: score_at_threshold(labels, probs, threshold, t) for t in TAU_GRID}
    return min(per_tau.values()), per_tau


def threshold_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> "list[dict]":
    """Evaluate the metric over a grid of decision thresholds."""
    labels = np.asarray(labels).astype(bool)
    probs = np.asarray(probs, dtype=np.float64)
    if thresholds is None:
        thresholds = np.unique(np.concatenate([np.linspace(0.0, 1.0, 201), probs]))
    rows: list[dict] = []
    for t in thresholds:
        preds = probs >= t
        rec, fpr = recall_fpr(labels, preds)
        per_tau = {tau: 100.0 * min(1.0, rec * np.exp(3.0 * (tau - fpr))) for tau in TAU_GRID}
        row = {
            "threshold": float(t),
            "n_pred": int(preds.sum()),
            "recall": rec,
            "fpr": fpr,
            "score_worst": min(per_tau.values()),
            "score_mean": float(np.mean(list(per_tau.values()))),
        }
        row.update({f"score_tau{tau:g}": v for tau, v in per_tau.items()})
        rows.append(row)
    return rows


def select_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    target_fprs: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08),
    objective: str = "worst",
) -> dict:
    """Pick the operating point that maximises a FPR-budgeted score.

    For every requested FPR budget the highest-scoring threshold is found, then
    the budget whose *worst-tau* score is best wins.  Ties break towards the
    lower FPR, which is the safer choice under an unknown ``tau``.
    """
    curve = threshold_curve(labels, probs)
    curve_sorted = sorted(curve, key=lambda r: r["threshold"])
    candidates: list[dict] = []
    for budget in target_fprs:
        feasible = [r for r in curve_sorted if r["fpr"] <= budget]
        if not feasible:
            continue
        key = (lambda r: r["score_worst"]) if objective == "worst" else (lambda r: r["score_mean"])
        best = max(feasible, key=lambda r: (key(r), -r["fpr"]))
        candidates.append({**best, "fpr_budget": budget})
    if not candidates:
        raise ValueError("no threshold satisfies the requested FPR budgets")

    pick_key = (lambda r: r["score_worst"]) if objective == "worst" else (lambda r: r["score_mean"])
    chosen = max(candidates, key=lambda r: (pick_key(r), -r["fpr"]))
    chosen["candidates"] = [
        {k: c[k] for k in ("fpr_budget", "threshold", "n_pred", "recall", "fpr", "score_worst", "score_mean")}
        for c in candidates
    ]
    return chosen


def budget_threshold(probs: np.ndarray, max_count: int) -> float:
    """Threshold that flags at most ``max_count`` slices (rank-budget rule)."""
    probs = np.asarray(probs, dtype=np.float64)
    if max_count <= 0:
        return float("inf")
    if max_count >= probs.size:
        return float("-inf")
    return float(np.sort(probs)[-max_count])
