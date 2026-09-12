"""Post-processing: threshold optimization, boundary snapping, clipping."""
import numpy as np
from src.metric import compute_metrics


def optimize_thresholds(oof_preds, oof_targets, oof_boundaries):
    """Find optimal gate thresholds using OOF predictions.
    
    Returns dict with thresholds for POR, PERM, SW.
    """
    boundaries = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
    thresholds = {}

    for tgt in ['POR', 'PERM', 'SW']:
        gate_key = f'gate_{tgt.lower()}'
        reg_key = f'reg_{tgt.lower()}'
        bnd_key = tgt

        if gate_key not in oof_preds or tgt not in oof_targets:
            continue

        gate_probs = oof_preds[gate_key]
        reg_preds = oof_preds[reg_key]
        y_true = oof_targets[tgt]
        bnd_mask = oof_boundaries.get(bnd_key, np.zeros(len(y_true)))

        # Valid samples
        if tgt == 'PERM':
            valid = np.isfinite(y_true) & np.isfinite(reg_preds) & (y_true > -999) & (y_true > 0)
        else:
            valid = np.isfinite(y_true) & np.isfinite(reg_preds) & (y_true > -999)

        if valid.sum() == 0:
            thresholds[tgt] = 0.5
            continue

        best_thresh = 0.5
        best_acc = -1

        eps = 1e-5
        # Coarse search
        for thresh in np.arange(0.10, 0.96, 0.01):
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
        for thresh in np.arange(max(0.10, best_thresh - 0.03),
                                min(0.95, best_thresh + 0.03), 0.002):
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


def apply_postprocess(preds, thresholds, clip_ranges=None):
    """Apply gate thresholds, boundary snapping, and clipping.
    
    Args:
        preds: dict with gate_por, gate_perm, gate_sw, reg_por, reg_perm, reg_sw
        thresholds: dict with POR, PERM, SW thresholds
    
    Returns:
        dict with final POR, PERM, SW predictions
    """
    boundaries = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
    if clip_ranges is None:
        clip_ranges = {'POR': (0, 30), 'PERM': (0.001, 500), 'SW': (0, 99.9)}

    result = {}
    for tgt in ['POR', 'PERM', 'SW']:
        gate_key = f'gate_{tgt.lower()}'
        reg_key = f'reg_{tgt.lower()}'

        pred = preds[reg_key].copy()
        thresh = thresholds.get(tgt, 0.5)
        gate_mask = preds[gate_key] >= thresh
        pred[gate_mask] = boundaries[tgt]

        lo, hi = clip_ranges[tgt]
        pred = np.clip(pred, lo, hi)
        result[tgt] = pred.astype(np.float32)

    return result
