"""Nested evaluation of the disturbance score.

The score has essentially no fitted parameters, but choosing *which* channels to
average still uses the labels.  To keep that honest the channel choice is made
with a leave-one-boiler-out loop as well: for the held-out boiler the per-channel
weights come only from the other seven, and the held-out boiler's windows are
scored by a rank table fitted on the other seven too.  A pooled number produced
this way is comparable with the supervised LODO figures.
"""

from __future__ import annotations

import numpy as np

from .disturbance import DisturbanceScore, direction_agnostic_mask
from .metrics import select_threshold, threshold_curve
from .selection import per_device_auc


def _weights_from_other_devices(
    x: np.ndarray,
    y: np.ndarray,
    devices: np.ndarray,
    columns: np.ndarray,
    held_out: str,
) -> np.ndarray:
    """Per-channel within-boiler discriminative power, excluding ``held_out``."""
    keep = devices != held_out
    per_device, _ = per_device_auc(x[keep][:, columns], y[keep], devices[keep])
    with np.errstate(invalid="ignore"):
        power = np.nanmean(np.abs(per_device - 0.5), axis=0)
    return np.nan_to_num(power, nan=0.0)


def run_nested_disturbance(
    x: np.ndarray,
    y: np.ndarray,
    devices: np.ndarray,
    feature_names: list[str],
    n_channels: int | None = None,
    weighted: bool = True,
    verbose: bool = True,
):
    """Leave-one-boiler-out scores for the disturbance detector."""
    from .cv import _auc

    device_str = np.asarray([str(d) for d in devices], dtype=object)
    mask = direction_agnostic_mask(feature_names)
    columns = np.flatnonzero(mask)
    faulting = sorted({d for d in device_str[np.asarray(y).astype(bool)]})
    fault_free = sorted(set(device_str) - set(faulting))

    oof = np.zeros(len(y), dtype=np.float64)
    counts = np.zeros(len(y), dtype=np.float64)
    per_fold: dict[str, dict] = {}

    for held in faulting:
        train = device_str != held
        cols = columns
        if n_channels is not None and n_channels < columns.size:
            weights_all = _weights_from_other_devices(x, y, device_str, columns, held)
            chosen = np.argsort(-weights_all)[:n_channels]
            cols = columns[np.sort(chosen)]
        w = (
            _weights_from_other_devices(x, y, device_str, cols, held)
            if weighted
            else None
        )
        model = DisturbanceScore(feature_names, columns=cols.tolist())
        model.fit(x[train], weights=w)
        test = device_str == held
        oof[test] += model.score(x[test])
        counts[test] += 1.0
        ff = train & np.isin(device_str, fault_free)
        if ff.any():
            oof[ff] += model.score(x[ff])
            counts[ff] += 1.0
        per_fold[held] = {
            "n_windows": int(test.sum()),
            "n_positive": int(y[test].sum()),
            "fold_auc": float(_auc(y[test], oof[test])),
        }
        if verbose:
            print(
                f"  fold {held:>10s} n={test.sum():5d} pos={int(y[test].sum()):3d} "
                f"auc={per_fold[held]['fold_auc']:.3f}",
                flush=True,
            )

    oof /= np.maximum(counts, 1.0)
    return {
        "scores": oof,
        "per_fold": per_fold,
        "auc": float(_auc(y, oof)),
        "curve": threshold_curve(y, oof),
        "threshold": select_threshold(y, oof),
    }
