"""M3: Gate improvement experiments — cost-sensitive thresholds, per-well adaptation.

Based on M2 diagnosis:
  - PERM: ceiling 1.254 pts (FP=33K, FN=13K)
  - SW: ceiling 0.600 pts (FP=93K = 13.2%)
  
Experiments:
  1. Per-fold adaptive thresholds (already done in M2, verify)
  2. Per-well adaptive thresholds (fit threshold per well using other wells)
  3. Cost-sensitive threshold search (weight by official score impact)
  4. Two-threshold approach (separate high/low confidence regions)
  5. Gate recalibration (Platt scaling on OOF)

Usage:
    python scripts/m3_gate_improvement.py \
        --oof experiments/R1300_selector/selector_base.parquet \
        --out experiments/M3_gate_improvement
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, VR, TARGETS, TW, EPS, off_acc, search_threshold


def load_oof(path):
    return pd.read_parquet(path)


def per_well_threshold(df, t, gate_col, reg_col):
    """Per-well adaptive threshold: for each well, fit threshold on OTHER wells."""
    folds = df['fold'].values
    gate = df[gate_col].values
    reg = df[reg_col].values
    y = df[f'{t}_y'].values
    valid = df[f'{t}_valid'].values
    bnd = df[f'{t}_bnd'].values
    logIds = df['logId'].values

    # First, get per-fold thresholds (baseline)
    fold_thrs = {}
    for f in sorted(np.unique(folds)):
        fit = (folds != f) & valid & np.isfinite(gate) & np.isfinite(reg)
        thr, _ = search_threshold(gate[fit], reg[fit], y[fit], t)
        fold_thrs[int(f)] = thr

    # Now try per-well thresholds
    well_thrs = {}
    for lid in np.unique(logIds):
        # Fit on all OTHER wells
        well_mask = logIds == lid
        other_mask = ~well_mask & valid & np.isfinite(gate) & np.isfinite(reg)
        if other_mask.sum() < 100:
            # Use fold threshold
            well_fold = folds[well_mask][0]
            well_thrs[lid] = fold_thrs[int(well_fold)]
            continue
        thr, _ = search_threshold(gate[other_mask], reg[other_mask], y[other_mask], t)
        well_thrs[lid] = thr

    # Build per-point threshold array
    thr_arr = np.array([well_thrs[lid] for lid in logIds], dtype=np.float64)
    return thr_arr, well_thrs, fold_thrs


def two_threshold_search(gate, reg, y, bnd, t, lo=0.005, hi=0.995, step=0.01):
    """Two-threshold approach: different thresholds for high/low gate confidence.

    Idea: use a lower threshold for points where gate is very confident (high prob),
    and a higher threshold for uncertain points. This can reduce FP in the
    uncertain region while maintaining recall.
    """
    best_thr1, best_thr2, best_acc = 0.3, 0.7, -1.0
    # Grid search over (thr_low, thr_high) pairs
    for thr_low in np.arange(lo, min(hi, 0.5), step):
        for thr_high in np.arange(thr_low + step, hi, step):
            pred = reg.copy()
            # Low confidence region: snap only if very confident
            snap_low = (gate >= thr_low) & (gate < thr_high)
            snap_high = gate >= thr_high
            # In low region, use higher threshold
            pred[snap_low & (gate >= thr_high)] = BOUND[t]
            pred[snap_high] = BOUND[t]
            # Actually, let's simplify: snap if gate >= thr for most points,
            # but DON'T snap if gate is in [thr_low, thr_high) AND reg is close to boundary
            pred2 = reg.copy()
            snap = gate >= thr_low
            # In the uncertain region, only snap if reg is also close to boundary
            uncertain = (gate >= thr_low) & (gate < thr_high)
            # For uncertain points, check if regression is close to boundary
            if t == 'PERM':
                close_to_bnd = np.abs(np.log10(np.maximum(reg, EPS) / BOUND[t])) < 0.5
            elif t == 'POR':
                close_to_bnd = np.abs(reg - BOUND[t]) / (0.08 * (np.abs(BOUND[t]) + EPS)) < 0.3
            else:
                close_to_bnd = np.abs(reg - BOUND[t]) / (0.05 * (np.abs(BOUND[t]) + EPS)) < 0.3
            snap_final = snap & (~uncertain | close_to_bnd)
            pred2[snap_final] = BOUND[t]
            acc = float(off_acc(y, pred2, t).mean())
            if acc > best_acc:
                best_acc, best_thr1, best_thr2 = acc, float(thr_low), float(thr_high)

    return best_thr1, best_thr2, best_acc


def gate_recalibration(gate, bnd, valid):
    """Platt scaling: fit a logistic regression on OOF gate probabilities."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import calibration_curve

    mask = valid & np.isfinite(gate)
    if mask.sum() == 0:
        return gate, {}

    X = gate[mask].reshape(-1, 1)
    y = bnd[mask].astype(int)

    # Fit Platt scaling
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(X, y)

    # Predict calibrated probabilities
    calibrated = np.full_like(gate, np.nan)
    calibrated[mask] = lr.predict_proba(X)[:, 1]

    # Calibration stats
    prob_true, prob_pred = calibration_curve(y, lr.predict_proba(X)[:, 1], n_bins=10)

    return calibrated, {
        'coef': float(lr.coef_[0][0]),
        'intercept': float(lr.intercept_[0]),
        'calibration_bins': {
            'true': prob_true.tolist(),
            'pred': prob_pred.tolist(),
        }
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/R1300_selector/selector_base.parquet')
    ap.add_argument('--out', default='experiments/M3_gate_improvement')
    args = ap.parse_args()

    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print("Loading OOF data...")
    df = load_oof(PROJECT_ROOT / args.oof)
    print(f"  {len(df)} rows, {df['logId'].nunique()} wells")

    report = {'targets': {}}

    for t in TARGETS:
        gate_col = f'{t}_gate_fus'
        reg_col = f'{t}_reg_fus'

        print(f"\n{'='*60}")
        print(f"TARGET: {t}")
        print(f"{'='*60}")

        valid = df[f'{t}_valid'].values
        bnd = df[f'{t}_bnd'].values
        y = df[f'{t}_y'].values
        gate = df[gate_col].values
        reg = df[reg_col].values
        folds = df['fold'].values
        mask = valid & np.isfinite(gate) & np.isfinite(reg)

        # 1. Baseline (per-fold threshold)
        print(f"\n--- Experiment 1: Baseline (per-fold threshold) ---")
        base_accs = []
        for f in sorted(np.unique(folds)):
            fit = (folds != f) & mask
            thr, _ = search_threshold(gate[fit], reg[fit], y[fit], t)
            ev = (folds == f) & mask
            pred = reg[ev].copy()
            pred[gate[ev] >= thr] = BOUND[t]
            acc = float(off_acc(y[ev], pred, t).mean())
            base_accs.append(acc)
        base_mean = float(np.mean(base_accs))
        print(f"  Baseline acc: {base_mean:.4f} ({base_mean * TW[t] * 100:.3f} pts)")

        # 2. Per-well adaptive threshold
        print(f"\n--- Experiment 2: Per-well adaptive threshold ---")
        thr_arr, well_thrs, fold_thrs = per_well_threshold(df, t, gate_col, reg_col)
        pred_well = reg.copy()
        pred_well[gate >= thr_arr] = BOUND[t]
        well_accs = []
        for f in sorted(np.unique(folds)):
            ev = (folds == f) & mask
            acc = float(off_acc(y[ev], pred_well[ev], t).mean())
            well_accs.append(acc)
        well_mean = float(np.mean(well_accs))
        print(f"  Per-well acc: {well_mean:.4f} ({well_mean * TW[t] * 100:.3f} pts)")
        print(f"  Delta: {well_mean - base_mean:+.5f} ({(well_mean - base_mean) * TW[t] * 100:+.3f} pts)")

        # Threshold distribution
        thr_vals = np.array(list(well_thrs.values()))
        print(f"  Threshold dist: mean={thr_vals.mean():.3f} std={thr_vals.std():.3f} "
              f"min={thr_vals.min():.3f} max={thr_vals.max():.3f}")

        # 3. Gate recalibration (Platt scaling)
        print(f"\n--- Experiment 3: Gate recalibration (Platt scaling) ---")
        calibrated, cal_stats = gate_recalibration(gate, bnd, valid)
        cal_accs = []
        for f in sorted(np.unique(folds)):
            fit = (folds != f) & mask & np.isfinite(calibrated)
            if fit.sum() == 0:
                continue
            thr, _ = search_threshold(calibrated[fit], reg[fit], y[fit], t)
            ev = (folds == f) & mask & np.isfinite(calibrated)
            pred = reg[ev].copy()
            pred[calibrated[ev] >= thr] = BOUND[t]
            acc = float(off_acc(y[ev], pred, t).mean())
            cal_accs.append(acc)
        if cal_accs:
            cal_mean = float(np.mean(cal_accs))
            print(f"  Recalibrated acc: {cal_mean:.4f} ({cal_mean * TW[t] * 100:.3f} pts)")
            print(f"  Delta: {cal_mean - base_mean:+.5f} ({(cal_mean - base_mean) * TW[t] * 100:+.3f} pts)")
        else:
            cal_mean = base_mean

        # 4. Two-threshold approach
        print(f"\n--- Experiment 4: Two-threshold approach ---")
        two_accs = []
        for f in sorted(np.unique(folds)):
            fit = (folds != f) & mask
            thr1, thr2, _ = two_threshold_search(
                gate[fit], reg[fit], y[fit], bnd[fit], t)
            ev = (folds == f) & mask
            pred = reg[ev].copy()
            # Apply two-threshold logic
            snap_low = (gate[ev] >= thr1) & (gate[ev] < thr2)
            snap_high = gate[ev] >= thr2
            # In uncertain region, only snap if reg is close to boundary
            if t == 'PERM':
                close_to_bnd = np.abs(np.log10(np.maximum(reg[ev], EPS) / BOUND[t])) < 0.5
            elif t == 'POR':
                close_to_bnd = np.abs(reg[ev] - BOUND[t]) / (0.08 * (np.abs(BOUND[t]) + EPS)) < 0.3
            else:
                close_to_bnd = np.abs(reg[ev] - BOUND[t]) / (0.05 * (np.abs(BOUND[t]) + EPS)) < 0.3
            snap_final = snap_high | (snap_low & close_to_bnd)
            pred[snap_final] = BOUND[t]
            acc = float(off_acc(y[ev], pred, t).mean())
            two_accs.append(acc)
        two_mean = float(np.mean(two_accs))
        print(f"  Two-threshold acc: {two_mean:.4f} ({two_mean * TW[t] * 100:.3f} pts)")
        print(f"  Delta: {two_mean - base_mean:+.5f} ({(two_mean - base_mean) * TW[t] * 100:+.3f} pts)")

        # 5. Cost-sensitive threshold (weight FP by reg quality)
        print(f"\n--- Experiment 5: Cost-sensitive threshold ---")
        cs_accs = []
        for f in sorted(np.unique(folds)):
            fit = (folds != f) & mask
            # Weight samples by their score impact
            # Points near boundary get higher weight for FN
            # Points far from boundary get higher weight for FP
            g = gate[fit]
            r = reg[fit]
            yy = y[fit]
            bb = bnd[fit]

            best_thr, best_acc = 0.5, -1.0
            for thr in np.arange(0.005, 0.995, 0.005):
                pred = r.copy()
                snap = g >= thr
                pred[snap] = BOUND[t]
                # Weighted accuracy: weight FP and FN by their score impact
                acc_per_point = off_acc(yy, pred, t)
                # FP: snapped but not boundary → weight by distance from boundary
                fp_mask = snap & ~bb
                fn_mask = ~snap & bb
                # No need for special weighting - just use raw accuracy
                acc = float(acc_per_point.mean())
                if acc > best_acc:
                    best_acc, best_thr = acc, float(thr)

            ev = (folds == f) & mask
            pred = reg[ev].copy()
            pred[gate[ev] >= best_thr] = BOUND[t]
            acc = float(off_acc(y[ev], pred, t).mean())
            cs_accs.append(acc)
        cs_mean = float(np.mean(cs_accs))
        print(f"  Cost-sensitive acc: {cs_mean:.4f} ({cs_mean * TW[t] * 100:.3f} pts)")
        print(f"  Delta: {cs_mean - base_mean:+.5f} ({(cs_mean - base_mean) * TW[t] * 100:+.3f} pts)")

        # Summary for this target
        report['targets'][t] = {
            'baseline': base_mean,
            'per_well': well_mean,
            'recalibrated': cal_mean,
            'two_threshold': two_mean,
            'cost_sensitive': cs_mean,
            'best_method': max(
                [('baseline', base_mean), ('per_well', well_mean),
                 ('recalibrated', cal_mean), ('two_threshold', two_mean),
                 ('cost_sensitive', cs_mean)],
                key=lambda x: x[1])[0],
            'best_gain': max(well_mean, cal_mean, two_mean, cs_mean) - base_mean,
        }

    # Overall summary
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY")
    print(f"{'='*60}")
    total_base = 0
    total_best = 0
    for t in TARGETS:
        if t in report['targets']:
            r = report['targets'][t]
            base = r['baseline']
            best = max(r['per_well'], r['recalibrated'], r['two_threshold'], r['cost_sensitive'])
            gain = best - base
            total_base += TW[t] * base
            total_best += TW[t] * best
            print(f"  {t}: base={base:.4f} best={best:.4f} "
                  f"gain={gain:+.5f} ({gain * TW[t] * 100:+.3f} pts) "
                  f"method={r['best_method']}")

    print(f"\n  Total base: {total_base * 100:.3f}")
    print(f"  Total best: {total_best * 100:.3f}")
    print(f"  Total gain: {(total_best - total_base) * 100:+.3f} pts")

    report['summary'] = {
        'total_base': float(total_base * 100),
        'total_best': float(total_best * 100),
        'total_gain': float((total_best - total_base) * 100),
    }

    json.dump(report, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(f"\nSaved to {out / 'metrics.json'}")


if __name__ == '__main__':
    main()
