"""Feature selection that cannot see a device fingerprint.

The released test slices carry no device id, so any feature that merely says
"this baseline belongs to a boiler that faulted once" is worthless in deployment
(and actively harmful: it would suppress a genuine fault on a boiler that has
never faulted before).

The selection criterion is therefore computed **strictly inside each boiler**:
for a candidate feature we measure how well it separates that boiler's positive
windows from that same boiler's own negative windows, then average over the
faulting boilers.  A fingerprint feature scores ~0.5 here and is discarded; a
genuine physical precursor scores well on every boiler and survives.

Requiring a consistent sign across boilers additionally removes channels whose
apparent power comes from one odd device.
"""

from __future__ import annotations

import numpy as np

#: Channels the statement explicitly ties to scaling, always kept so the model
#: can never lose the physics even if the statistics are thin.
PHYSICS_ALWAYS_KEEP: tuple[str, ...] = (
    "phys_wall_flue_gap_z",
    "phys_wall_z6",
    "phys_wall_z24",
    "phys_flue_z3",
    "phys_flue_z6",
    "phys_flue_z24",
    "phys_bfp_nonzero",
    "phys_bfp_excursion",
    "phys_rad_dp_z",
    "phys_rad_dp_ratio",
    "phys_conv_eff_z",
    "phys_superheat_z",
    "phys_superheat_z24",
    "phys_steam_gas_ratio_z",
)


def _rank_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Tie-aware AUC of ``pos`` against ``neg`` via mid-ranks."""
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < scores.size:
        j = i
        while j + 1 < scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def per_device_auc(x: np.ndarray, y: np.ndarray, devices: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Within-boiler AUC of every feature against that boiler's own negatives."""
    device_str = np.asarray([str(d) for d in devices], dtype=object)
    labels = np.asarray(y).astype(bool)
    faulting = sorted({d for d in device_str[labels]})
    out = np.full((len(faulting), x.shape[1]), np.nan, dtype=np.float64)
    for i, device in enumerate(faulting):
        own = device_str == device
        pos, neg = x[own & labels], x[own & ~labels]
        if pos.shape[0] == 0 or neg.shape[0] == 0:
            continue
        for j in range(x.shape[1]):
            out[i, j] = _rank_auc(pos[:, j], neg[:, j])
    return out, faulting


def selection_scores(x: np.ndarray, y: np.ndarray, devices: np.ndarray) -> dict[str, np.ndarray]:
    """Robust per-feature ranking statistics, all computed *within* boilers.

    ``strength`` is the mean signed separation over boilers, ``worst`` is the
    separation on the *least* cooperative boiler, and ``consistency`` is the
    share of boilers agreeing with the dominant direction.

    Ranking on ``worst`` is the point of this module.  The organiser's score is
    driven by Recall, i.e. by the *least* lucky boiler, so a feature that is
    excellent on five boilers and useless on three is worth much less here than
    a slightly weaker feature that works on all eight.  Ranking on raw strength
    (the obvious choice) systematically promotes exactly those fragile features.
    """
    per_device, faulting = per_device_auc(x, y, devices)
    with np.errstate(invalid="ignore"):
        centred = per_device - 0.5
        # dominant direction per feature: +1 when larger values mean more risk
        direction = np.sign(np.nanmean(np.sign(centred), axis=0))
        direction[direction == 0] = 1.0
        signed = centred * direction
        strength = np.nanmean(signed, axis=0)
        worst = np.nanmin(signed, axis=0)
        above = np.nanmean(per_device > 0.5, axis=0)
    consistency = np.maximum(above, 1.0 - above)
    return {
        "per_device": per_device,
        "faulting": np.asarray(faulting, dtype=object),
        "direction": direction,
        "strength": np.nan_to_num(strength, nan=-1.0),
        "worst": np.nan_to_num(worst, nan=-1.0),
        "consistency": np.nan_to_num(consistency, nan=0.0),
    }


def within_device_scores(
    x: np.ndarray, y: np.ndarray, devices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Backwards-compatible view returning ``(strength, consistency)``."""
    stats = selection_scores(x, y, devices)
    return np.abs(stats["strength"]), stats["consistency"]


#: How much weight the worst boiler carries relative to the mean.  0 reproduces
#: a plain mean-separation ranking; 1 is a strict max-min criterion.
WORST_WEIGHT = 0.5
#: A candidate is skipped when it is this correlated with an already-chosen
#: feature.  The raw matrix contains whole families of near-duplicate columns
#: (missingness is row-wise, so all 21 ``nan_frac_*`` entries are literally the
#: same number; ``base_rel_*``/``base_vol_*`` move together), and without a
#: diversity cap the top of the ranking degenerates into 21 copies of one signal.
MAX_ABS_CORRELATION = 0.90
#: Rows sampled when estimating the correlation between candidates.
_CORRELATION_SAMPLE = 4000


def _correlation_block(x: np.ndarray, indices: list[int], rng: np.random.Generator) -> np.ndarray:
    """Pearson correlation of ``x[:, indices]`` on a fixed random row sample."""
    rows = rng.choice(x.shape[0], size=min(_CORRELATION_SAMPLE, x.shape[0]), replace=False)
    sub = x[np.ix_(rows, indices)].astype(np.float64)
    std = sub.std(axis=0)
    keep = std > 1e-9
    sub = sub[:, keep]
    norms = np.linalg.norm(sub, axis=0)
    norms[norms < 1e-12] = 1.0
    return np.abs((sub / norms).T @ (sub / norms))


def select_features(
    x: np.ndarray,
    y: np.ndarray,
    devices: np.ndarray,
    feature_names: list[str],
    top_k: int = 60,
    min_worst: float = -1.0,
    always_keep: tuple[str, ...] = PHYSICS_ALWAYS_KEEP,
    worst_weight: float = WORST_WEIGHT,
    max_correlation: float = MAX_ABS_CORRELATION,
    seed: int = 0,
) -> tuple[list[int], list[int], list[str]]:
    """Greedily pick ``top_k`` features that separate positives on *every* boiler.

    Candidates are ordered by ``worst_weight * worst + (1 - worst_weight) * mean``
    (both already sign-corrected), then accepted greedily while staying below
    ``max_correlation`` with everything already accepted.  Returns ``(indices,
    signs, names)`` where ``signs`` is ``+1`` when a larger value indicates risk;
    callers multiply the selected columns by ``signs`` so that "large == risky"
    holds throughout, which matters a great deal for a linear model fitted on
    eight events.
    """
    stats = selection_scores(x, y, devices)
    robust = worst_weight * stats["worst"] + (1.0 - worst_weight) * stats["strength"]
    eligible = stats["worst"] >= min_worst
    order = [int(j) for j in np.argsort(-np.where(eligible, robust, -np.inf), kind="stable")]

    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for j in order:
        if len(keep) >= top_k:
            break
        if keep:
            corr = _correlation_block(x, keep + [j], rng)[-1, :-1]
            if np.any(corr > max_correlation):
                continue
        keep.append(j)

    signs = [int(stats["direction"][j]) for j in keep]
    chosen = set(keep)
    for name in always_keep:
        if name in feature_names:
            j = feature_names.index(name)
            if j not in chosen:
                keep.append(j)
                signs.append(int(stats["direction"][j]))
    return keep, signs, [feature_names[j] for j in keep]
