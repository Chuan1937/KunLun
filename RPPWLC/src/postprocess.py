"""Post-processing: inverse transform, threshold optimization, boundary snapping, clipping."""
import numpy as np
from src.metric import compute_metrics


def inverse_transform_preds(preds, stats):
    """Convert standardized log-space regression predictions to original space.

    Args:
        preds: dict with reg_por, reg_perm, reg_sw (standardized log-space)
        stats: target_stats dict with por/perm/sw mu, sigma, delta

    Returns:
        dict with reg_por, reg_perm, reg_sw in original space
    """
    result = {}

    # POR: z' → z = z'*sigma + mu → POR = exp(z) - delta
    z_std = preds['reg_por']
    z = z_std * stats['por']['sigma'] + stats['por']['mu']
    result['reg_por'] = np.exp(z) - stats.get('por_delta', 0.01)

    # PERM: z' → z = z'*sigma + mu → PERM = 10^z
    z_std = preds['reg_perm']
    z = z_std * stats['perm']['sigma'] + stats['perm']['mu']
    result['reg_perm'] = np.power(10.0, z)

    # SW: z' → z = z'*sigma + mu → SW = exp(z) - delta
    z_std = preds['reg_sw']
    z = z_std * stats['sw']['sigma'] + stats['sw']['mu']
    result['reg_sw'] = np.exp(z) - stats.get('sw_delta', 1.0)

    # Copy gate outputs unchanged
    for g in ['gate_por', 'gate_perm', 'gate_sw', 'gate_joint']:
        if g in preds:
            result[g] = preds[g]

    return result


def optimize_thresholds(oof_preds, oof_targets, oof_boundaries, stats,
                        thr_lo=0.005, thr_hi=0.995):
    """Find optimal gate thresholds using OOF predictions.

    Args:
        oof_preds: dict with raw model outputs (standardized log-space for reg)
        oof_targets: dict with raw target values
        oof_boundaries: dict with boundary masks
        stats: target_stats for inverse transform
        thr_lo: lowest threshold in the search grid (POR/SW gates often hit it)
        thr_hi: highest threshold in the search grid

    Returns:
        dict with thresholds for POR, PERM, SW
    """
    boundaries = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}

    # Inverse transform regression predictions first
    inv_preds = inverse_transform_preds(oof_preds, stats)

    thresholds = {}
    for tgt in ['POR', 'PERM', 'SW']:
        gate_key = f'gate_{tgt.lower()}'
        reg_key = f'reg_{tgt.lower()}'

        if gate_key not in oof_preds or tgt not in oof_targets:
            continue

        gate_probs = oof_preds[gate_key]  # gate probs are already sigmoid-applied
        reg_preds = inv_preds[reg_key]  # inverse-transformed
        y_true = oof_targets[tgt]

        # Valid samples
        if tgt == 'PERM':
            valid = np.isfinite(y_true) & np.isfinite(reg_preds) & (y_true > 0) & (y_true <= 500)
        elif tgt == 'POR':
            valid = np.isfinite(y_true) & np.isfinite(reg_preds) & (y_true >= 0) & (y_true <= 30)
        else:
            valid = np.isfinite(y_true) & np.isfinite(reg_preds) & (y_true >= 0) & (y_true <= 100)

        if valid.sum() == 0:
            thresholds[tgt] = 0.5
            continue

        best_thresh = 0.5
        best_acc = -1
        eps = 1e-5

        # Coarse search
        for thresh in np.arange(thr_lo, thr_hi, 0.005):
            preds = reg_preds.copy()
            bmask = gate_probs >= thresh
            preds[bmask] = boundaries[tgt]

            yt = y_true[valid]
            yp = preds[valid]

            if tgt == 'POR':
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
            elif tgt == 'PERM':
                p = np.maximum(yp, eps)
                acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(p / yt))))
            elif tgt == 'SW':
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))

            if acc > best_acc:
                best_acc = acc
                best_thresh = thresh

        # Fine search
        for thresh in np.arange(max(thr_lo, best_thresh - 0.03),
                                min(thr_hi, best_thresh + 0.03), 0.001):
            preds = reg_preds.copy()
            bmask = gate_probs >= thresh
            preds[bmask] = boundaries[tgt]

            yt = y_true[valid]
            yp = preds[valid]

            if tgt == 'POR':
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
            elif tgt == 'PERM':
                p = np.maximum(yp, eps)
                acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(p / yt))))
            elif tgt == 'SW':
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))

            if acc > best_acc:
                best_acc = acc
                best_thresh = thresh

        thresholds[tgt] = float(best_thresh)

    return thresholds


def apply_postprocess(preds, thresholds, stats, clip_ranges=None):
    """Apply inverse transform, gate thresholds, boundary snapping, and clipping.

    Args:
        preds: dict with gate_*, reg_* (reg_* in standardized log-space)
        thresholds: dict with POR, PERM, SW thresholds
        stats: target_stats for inverse transform
        clip_ranges: optional dict with (lo, hi) per target

    Returns:
        dict with final POR, PERM, SW predictions
    """
    boundaries = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
    if clip_ranges is None:
        clip_ranges = {'POR': (0, 30), 'PERM': (0.001, 500), 'SW': (0, 99.9)}

    # Inverse transform regression predictions
    inv = inverse_transform_preds(preds, stats)

    result = {}
    for tgt in ['POR', 'PERM', 'SW']:
        gate_key = f'gate_{tgt.lower()}'
        reg_key = f'reg_{tgt.lower()}'

        pred = inv[reg_key].copy()
        thresh = thresholds.get(tgt, 0.5)
        gate_mask = preds[gate_key] >= thresh
        pred[gate_mask] = boundaries[tgt]

        lo, hi = clip_ranges[tgt]
        pred = np.clip(pred, lo, hi)
        result[tgt] = pred.astype(np.float32)

    return result
