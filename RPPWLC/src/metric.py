"""Official competition metric for POR, PERM, SW prediction."""
import numpy as np


def compute_metrics(y_true_por, y_pred_por,
                    y_true_perm, y_pred_perm,
                    y_true_sw, y_pred_sw):
    """Compute official metrics.
    
    Returns dict with Acc_POR, Acc_PERM, Acc_SW, Total_Score.
    Invalid labels (NaN, sentinel) are masked out per target.
    """
    eps = 1e-5
    
    def _acc_por(yt, yp):
        mask = np.isfinite(yt) & np.isfinite(yp) & (yt > -9999)
        if mask.sum() == 0:
            return np.nan
        yt, yp = yt[mask], yp[mask]
        acc = np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps)))
        return float(np.mean(acc))
    
    def _acc_perm(yt, yp):
        mask = np.isfinite(yt) & np.isfinite(yp) & (yt > -9999) & (yt > 0)
        if mask.sum() == 0:
            return np.nan
        yt, yp = yt[mask], yp[mask]
        yp = np.maximum(yp, eps)
        acc = np.maximum(0, 1 - np.abs(np.log10(yp / yt)))
        return float(np.mean(acc))
    
    def _acc_sw(yt, yp):
        mask = np.isfinite(yt) & np.isfinite(yp) & (yt > -9999)
        if mask.sum() == 0:
            return np.nan
        yt, yp = yt[mask], yp[mask]
        acc = np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps)))
        return float(np.mean(acc))
    
    acc_por = _acc_por(y_true_por, y_pred_por)
    acc_perm = _acc_perm(y_true_perm, y_pred_perm)
    acc_sw = _acc_sw(y_true_sw, y_pred_sw)
    
    total = 0.30 * acc_por + 0.35 * acc_perm + 0.35 * acc_sw
    total_score = total * 100
    
    return {
        'Acc_POR': acc_por,
        'Acc_PERM': acc_perm,
        'Acc_SW': acc_sw,
        'Total_Score': total_score,
    }


def score_submission(y_true_por, y_pred_por,
                     y_true_perm, y_pred_perm,
                     y_true_sw, y_pred_sw):
    """Print-friendly version."""
    m = compute_metrics(y_true_por, y_pred_por,
                        y_true_perm, y_pred_perm,
                        y_true_sw, y_pred_sw)
    print(f"  Acc_POR:    {m['Acc_POR']:.6f}")
    print(f"  Acc_PERM:   {m['Acc_PERM']:.6f}")
    print(f"  Acc_SW:     {m['Acc_SW']:.6f}")
    print(f"  Total_Score:{m['Total_Score']:.4f}")
    return m


def test_metric():
    """Basic sanity check."""
    np.random.seed(42)
    n = 1000
    y_por = np.random.uniform(5, 20, n)
    y_perm = np.random.uniform(0.1, 50, n)
    y_sw = np.random.uniform(20, 90, n)
    
    # Perfect prediction
    m = compute_metrics(y_por, y_por, y_perm, y_perm, y_sw, y_sw)
    assert abs(m['Total_Score'] - 100.0) < 0.01, f"Perfect should score 100, got {m['Total_Score']}"
    
    # Constant boundary baseline
    m = compute_metrics(y_por, np.full(n, 0.1),
                        y_perm, np.full(n, 0.01),
                        y_sw, np.full(n, 99.9))
    print(f"Constant baseline test: {m['Total_Score']:.2f}")
    
    print("Metric tests PASSED")


if __name__ == '__main__':
    test_metric()
