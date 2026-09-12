"""OOF ensemble optimization: find optimal weights and gate thresholds."""
import numpy as np
from scipy.optimize import minimize
from itertools import product


def optimize_gate_thresholds(y_true, gate_probs, reg_preds, target_name,
                             boundaries={'POR': 0.1, 'PERM': 0.01, 'SW': 99.9},
                             threshold_range=None):
    """Find optimal gate threshold for a single target.
    
    Args:
        y_true: true target values (1D)
        gate_probs: boundary probability predictions (1D)
        reg_preds: regression predictions (1D)
        target_name: 'POR', 'PERM', or 'SW'
        boundaries: boundary values dict
        threshold_range: list of thresholds to search
    
    Returns:
        best_threshold, best_score, final_predictions
    """
    from src.metric import compute_metrics
    
    if threshold_range is None:
        threshold_range = np.arange(0.50, 0.995, 0.01)
    
    boundary_val = boundaries[target_name]
    
    # For compute_metrics we need all 3 targets - use dummy for others
    n = len(y_true)
    
    best_thresh = 0.5
    best_score = -1
    best_preds = reg_preds.copy()
    
    # Precompute valid mask
    if target_name == 'PERM':
        valid_mask = np.isfinite(y_true) & np.isfinite(reg_preds) & (y_true > -999) & (y_true > 0)
    else:
        valid_mask = np.isfinite(y_true) & np.isfinite(reg_preds) & (y_true > -999)

    for thresh in threshold_range:
        preds = reg_preds.copy()
        boundary_mask = gate_probs >= thresh
        preds[boundary_mask] = boundary_val

        eps = 1e-5
        yt = y_true[valid_mask]
        yp = preds[valid_mask]
        if len(yt) == 0:
            continue
        if target_name == 'POR':
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
        elif target_name == 'PERM':
            p = np.maximum(yp, eps)
            acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(p / yt))))
        elif target_name == 'SW':
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))
        else:
            acc = 0

        if acc > best_score:
            best_score = acc
            best_thresh = thresh
            best_preds = preds.copy()

    # Fine search around best
    fine_range = np.arange(max(0.5, best_thresh - 0.05), min(0.999, best_thresh + 0.05), 0.005)
    for thresh in fine_range:
        preds = reg_preds.copy()
        boundary_mask = gate_probs >= thresh
        preds[boundary_mask] = boundary_val

        eps = 1e-5
        yt = y_true[valid_mask]
        yp = preds[valid_mask]
        if len(yt) == 0:
            continue
        if target_name == 'POR':
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
        elif target_name == 'PERM':
            p = np.maximum(yp, eps)
            acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(p / yt))))
        elif target_name == 'SW':
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))
        else:
            acc = 0

        if acc > best_score:
            best_score = acc
            best_thresh = thresh
            best_preds = preds.copy()
    
    return best_thresh, best_score, best_preds


def optimize_gate_alpha(target_gate_probs, joint_gate_probs, y_true, reg_preds,
                        target_name, boundary_val, threshold):
    """Find optimal alpha blending between target gate and joint gate.
    
    p_final = alpha * p_target + (1-alpha) * p_joint
    """
    eps = 1e-5
    best_alpha = 1.0
    best_score = -1
    
    for alpha in np.arange(0, 1.05, 0.1):
        blended = alpha * target_gate_probs + (1 - alpha) * joint_gate_probs
        preds = reg_preds.copy()
        boundary_mask = blended >= threshold
        preds[boundary_mask] = boundary_val
        
        if target_name == 'POR':
            acc = np.mean(np.maximum(0, 1 - np.abs(preds - y_true) / (0.08 * (np.abs(y_true) + eps))))
        elif target_name == 'PERM':
            p = np.maximum(preds, eps)
            acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(p / y_true))))
        elif target_name == 'SW':
            acc = np.mean(np.maximum(0, 1 - np.abs(preds - y_true) / (0.05 * (np.abs(y_true) + eps))))
        else:
            acc = 0
        
        if acc > best_score:
            best_score = acc
            best_alpha = alpha
    
    return best_alpha, best_score


def optimize_ensemble_weights(oof_preds_list, y_true_por, y_true_perm, y_true_sw,
                              model_names=None):
    """Find optimal ensemble weights using OOF predictions.
    
    Args:
        oof_preds_list: list of dicts, each with keys 'POR', 'PERM', 'SW'
        y_true_por, y_true_perm, y_true_sw: true target arrays
        model_names: optional list of model name strings
    
    Returns:
        weights dict, metrics dict
    """
    from src.metric import compute_metrics
    
    n_models = len(oof_preds_list)
    if model_names is None:
        model_names = [f'model_{i}' for i in range(n_models)]
    
    def neg_total_score(weights):
        weights = np.maximum(weights, 0)
        s = weights.sum()
        if s < 1e-8:
            return 999
        weights = weights / s
        
        pred_por = sum(w * m['POR'] for w, m in zip(weights, oof_preds_list))
        pred_perm = sum(w * m['PERM'] for w, m in zip(weights, oof_preds_list))
        pred_sw = sum(w * m['SW'] for w, m in zip(weights, oof_preds_list))
        
        m = compute_metrics(y_true_por, pred_por,
                           y_true_perm, pred_perm,
                           y_true_sw, pred_sw)
        return -m['Total_Score']
    
    # Multi-start optimization
    best_score = 999
    best_weights = np.ones(n_models) / n_models
    
    for _ in range(50):
        w0 = np.random.dirichlet(np.ones(n_models))
        result = minimize(neg_total_score, w0, method='Nelder-Mead',
                         options={'maxiter': 5000, 'xatol': 1e-6})
        if result.fun < best_score:
            best_score = result.fun
            best_weights = np.maximum(result.x, 0)
            best_weights = best_weights / best_weights.sum()
    
    # Compute final metrics
    pred_por = sum(w * m['POR'] for w, m in zip(best_weights, oof_preds_list))
    pred_perm = sum(w * m['PERM'] for w, m in zip(best_weights, oof_preds_list))
    pred_sw = sum(w * m['SW'] for w, m in zip(best_weights, oof_preds_list))
    
    final_metrics = compute_metrics(y_true_por, pred_por,
                                    y_true_perm, pred_perm,
                                    y_true_sw, pred_sw)
    
    weights_dict = {name: float(w) for name, w in zip(model_names, best_weights)}
    
    return weights_dict, final_metrics
