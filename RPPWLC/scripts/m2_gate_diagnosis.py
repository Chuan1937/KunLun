"""M2: Gate diagnosis — FP/FN per-fold per-well, cost-sensitive threshold, achievable space.

Loads the fused OOF from selector_base.parquet, decomposes gate quality by:
  1. Per-fold FP/FN rates and their score impact
  2. Per-well gate quality distribution (p10, worst)
  3. Per-target/per-fold threshold adaptation (leave-one-out honest)
  4. Cost-sensitive threshold search (official-score-weighted, not logloss)
  5. Achievable space: if gate were perfect, what's the ceiling?

Protocol: 5-fold time-series CV, threshold fitted on other folds (honest).

Usage:
    python scripts/m2_gate_diagnosis.py \
        --oof experiments/R1300_selector/selector_base.parquet \
        --out experiments/M2_gate_diagnosis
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
    """Load selector_base.parquet and return DataFrame with all needed columns."""
    df = pd.read_parquet(path)
    # Use fused predictions as the primary analysis target
    # Columns: {T}_y, {T}_valid, {T}_bnd, {T}_gate_fus, {T}_reg_fus
    return df


def gate_confusion(gate, bnd, thr):
    """Compute TP/FP/FN/TN for gate at threshold."""
    snap = gate >= thr
    tp = (snap & bnd).sum()
    fp = (snap & ~bnd).sum()
    fn = (~snap & bnd).sum()
    tn = (~snap & ~bnd).sum()
    return int(tp), int(fp), int(fn), int(tn)


def score_cost_of_errors(gate, reg, y, bnd, thr, t):
    """Compute score impact of FP and FN errors.

    FP: gate snaps non-boundary point to boundary → loses regression accuracy
    FN: gate misses boundary point → uses regression instead of boundary → loses accuracy
    """
    snap = gate >= thr
    eps = 1e-5

    # Points where gate snaps but truth is NOT boundary (FP)
    fp_mask = snap & ~bnd
    # Points where gate doesn't snap but truth IS boundary (FN)
    fn_mask = ~snap & bnd

    # Score with current gate decision
    pred = reg.copy()
    pred[snap] = BOUND[t]
    acc_current = off_acc(y, pred, t)

    # Score if we fixed all FP (don't snap them)
    pred_fix_fp = pred.copy()
    pred_fix_fp[fp_mask] = reg[fp_mask]
    acc_fix_fp = off_acc(y, pred_fix_fp, t)

    # Score if we fixed all FN (snap them)
    pred_fix_fn = pred.copy()
    pred_fix_fn[fn_mask] = BOUND[t]
    acc_fix_fn = off_acc(y, pred_fix_fn, t)

    # Score if gate were perfect (fix both)
    pred_perfect = reg.copy()
    pred_perfect[bnd] = BOUND[t]
    acc_perfect = off_acc(y, pred_perfect, t)

    n = len(y)
    fp_cost = float((acc_fix_fp - acc_current).sum() / n)  # gain from fixing FP
    fn_cost = float((acc_fix_fn - acc_current).sum() / n)  # gain from fixing FN
    perfect_gain = float((acc_perfect - acc_current).sum() / n)

    return {
        'fp_cost_acc': fp_cost,
        'fn_cost_acc': fn_cost,
        'perfect_gain_acc': perfect_gain,
        'fp_count': int(fp_mask.sum()),
        'fn_count': int(fn_mask.sum()),
        'fp_frac': float(fp_mask.mean()),
        'fn_frac': float(fn_mask.mean()),
    }


def cost_sensitive_threshold(gate, reg, y, bnd, t, lo=0.005, hi=0.995, step=0.005):
    """Search threshold that maximizes official score (cost-sensitive).

    Unlike standard threshold search, this explicitly weights by the official
    scoring formula: FP costs are weighted by regression quality, FN costs
    are weighted by boundary proximity.
    """
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(lo, hi, step):
        pred = reg.copy()
        snap = gate >= thr
        pred[snap] = BOUND[t]
        acc = float(off_acc(y, pred, t).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    return best_thr, best_acc


def per_fold_analysis(df, t, gate_col, reg_col):
    """Analyze gate quality per fold with honest LOO thresholds."""
    folds = df['fold'].values
    gate = df[gate_col].values
    reg = df[reg_col].values
    y = df[f'{t}_y'].values
    valid = df[f'{t}_valid'].values
    bnd = df[f'{t}_bnd'].values
    logIds = df['logId'].values

    results = {}
    for f in sorted(np.unique(folds)):
        # Fit threshold on other folds (honest)
        fit_mask = (folds != f) & valid & np.isfinite(gate) & np.isfinite(reg)
        thr, _ = cost_sensitive_threshold(
            gate[fit_mask], reg[fit_mask], y[fit_mask], bnd[fit_mask], t)

        # Evaluate on this fold
        ev_mask = (folds == f) & valid & np.isfinite(gate) & np.isfinite(reg)
        if ev_mask.sum() == 0:
            continue

        ev_gate = gate[ev_mask]
        ev_reg = reg[ev_mask]
        ev_y = y[ev_mask]
        ev_bnd = bnd[ev_mask]
        ev_logIds = logIds[ev_mask]

        # Gate confusion
        tp, fp, fn, tn = gate_confusion(ev_gate, ev_bnd, thr)

        # Score cost of errors
        costs = score_cost_of_errors(ev_gate, ev_reg, ev_y, ev_bnd, thr, t)

        # Current score
        pred = ev_reg.copy()
        snap = ev_gate >= thr
        pred[snap] = BOUND[t]
        current_acc = float(off_acc(ev_y, pred, t).mean())

        # Per-well analysis
        well_scores = {}
        for lid in np.unique(ev_logIds):
            wmask = ev_logIds == lid
            if wmask.sum() < 5:
                continue
            w_acc = float(off_acc(ev_y[wmask], pred[wmask], t).mean())
            well_scores[lid] = w_acc

        well_accs = np.array(list(well_scores.values()))
        p10 = float(np.percentile(well_accs, 10)) if len(well_accs) > 0 else 0
        worst = float(np.min(well_accs)) if len(well_accs) > 0 else 0
        mean = float(np.mean(well_accs)) if len(well_accs) > 0 else 0

        # Boundary fraction
        bnd_frac = float(ev_bnd.mean())
        snap_frac = float(snap.mean())

        # Precision and recall
        precision = float(tp / max(tp + fp, 1))
        recall = float(tp / max(tp + fn, 1))
        f1 = float(2 * precision * recall / max(precision + recall, 1e-10))

        results[f] = {
            'threshold': float(thr),
            'n_points': int(ev_mask.sum()),
            'bnd_frac': bnd_frac,
            'snap_frac': snap_frac,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'current_acc': current_acc,
            'fp_cost_acc': costs['fp_cost_acc'],
            'fn_cost_acc': costs['fn_cost_acc'],
            'perfect_gain_acc': costs['perfect_gain_acc'],
            'fp_count': costs['fp_count'],
            'fn_count': costs['fn_count'],
            'fp_frac': costs['fp_frac'],
            'fn_frac': costs['fn_frac'],
            'per_well_mean': mean,
            'per_well_p10': p10,
            'per_well_worst': worst,
            'n_wells': len(well_scores),
        }

    return results


def achievable_space(df, t, gate_col, reg_col):
    """Compute the ceiling: what if gate were perfect?"""
    valid = df[f'{t}_valid'].values
    bnd = df[f'{t}_bnd'].values
    gate = df[gate_col].values
    reg = df[reg_col].values
    y = df[f'{t}_y'].values
    folds = df['fold'].values

    mask = valid & np.isfinite(gate) & np.isfinite(reg)
    if mask.sum() == 0:
        return {}

    # Current gate (with honest LOO thresholds)
    current_accs = []
    perfect_accs = []
    for f in sorted(np.unique(folds)):
        fit = (folds != f) & mask
        thr, _ = cost_sensitive_threshold(
            gate[fit], reg[fit], y[fit], bnd[fit], t)
        ev = (folds == f) & mask

        # Current
        pred = reg[ev].copy()
        snap = gate[ev] >= thr
        pred[snap] = BOUND[t]
        current_accs.append(off_acc(y[ev], pred, t))

        # Perfect gate: snap exactly boundary points
        pred_perfect = reg[ev].copy()
        pred_perfect[bnd[ev]] = BOUND[t]
        perfect_accs.append(off_acc(y[ev], pred_perfect, t))

    current = float(np.concatenate(current_accs).mean())
    perfect = float(np.concatenate(perfect_accs).mean())

    return {
        'current_acc': current,
        'perfect_gate_acc': perfect,
        'ceiling_gain_acc': perfect - current,
        'ceiling_gain_total_points': float((perfect - current) * TW[t] * 100),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/R1300_selector/selector_base.parquet')
    ap.add_argument('--out', default='experiments/M2_gate_diagnosis')
    ap.add_argument('--gate-cols', default='fus',
                    help='Which gate columns to use: gbm, uf, tm, fus')
    args = ap.parse_args()

    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print("Loading OOF data...")
    df = load_oof(PROJECT_ROOT / args.oof)
    print(f"  {len(df)} rows, {df['logId'].nunique()} wells, folds={sorted(df['fold'].unique())}")

    report = {'targets': {}}

    for t in TARGETS:
        gate_col = f'{t}_gate_{args.gate_cols}'
        reg_col = f'{t}_reg_{args.gate_cols}'

        if gate_col not in df.columns:
            print(f"  Skipping {t}: {gate_col} not found")
            continue

        print(f"\n{'='*60}")
        print(f"TARGET: {t}")
        print(f"{'='*60}")

        # 1. Per-fold analysis
        print(f"\n--- Per-fold gate analysis ({args.gate_cols}) ---")
        fold_results = per_fold_analysis(df, t, gate_col, reg_col)

        for f, r in sorted(fold_results.items()):
            print(f"  Fold {f}: thr={r['threshold']:.3f} "
                  f"acc={r['current_acc']:.4f} "
                  f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
                  f"FP={r['fp_count']}({r['fp_frac']:.3f}) FN={r['fn_count']}({r['fn_frac']:.3f})")
            print(f"    FP_cost={r['fp_cost_acc']:.5f} FN_cost={r['fn_cost_acc']:.5f} "
                  f"perfect_gain={r['perfect_gain_acc']:.5f}")
            print(f"    wells={r['n_wells']} mean={r['per_well_mean']:.4f} "
                  f"p10={r['per_well_p10']:.4f} worst={r['per_well_worst']:.4f}")

        # Pooled stats
        all_accs = [r['current_acc'] for r in fold_results.values()]
        all_fp = [r['fp_count'] for r in fold_results.values()]
        all_fn = [r['fn_count'] for r in fold_results.values()]
        all_fp_cost = [r['fp_cost_acc'] for r in fold_results.values()]
        all_fn_cost = [r['fn_cost_acc'] for r in fold_results.values()]
        all_perfect = [r['perfect_gain_acc'] for r in fold_results.values()]
        all_p10 = [r['per_well_p10'] for r in fold_results.values()]
        all_worst = [r['per_well_worst'] for r in fold_results.values()]

        pooled = {
            'mean_acc': float(np.mean(all_accs)),
            'std_acc': float(np.std(all_accs)),
            'total_fp': int(sum(all_fp)),
            'total_fn': int(sum(all_fn)),
            'mean_fp_cost': float(np.mean(all_fp_cost)),
            'mean_fn_cost': float(np.mean(all_fn_cost)),
            'mean_perfect_gain': float(np.mean(all_perfect)),
            'worst_p10': float(np.min(all_p10)),
            'worst_well': float(np.min(all_worst)),
        }
        print(f"\n  POOLED: acc={pooled['mean_acc']:.4f}±{pooled['std_acc']:.4f} "
              f"FP={pooled['total_fp']} FN={pooled['total_fn']}")
        print(f"  FP_cost={pooled['mean_fp_cost']:.5f} FN_cost={pooled['mean_fn_cost']:.5f} "
              f"perfect_gain={pooled['mean_perfect_gain']:.5f}")
        print(f"  worst_p10={pooled['worst_p10']:.4f} worst_well={pooled['worst_well']:.4f}")

        # 2. Achievable space
        print(f"\n--- Achievable space ---")
        ceiling = achievable_space(df, t, gate_col, reg_col)
        print(f"  Current acc: {ceiling['current_acc']:.4f}")
        print(f"  Perfect gate acc: {ceiling['perfect_gate_acc']:.4f}")
        print(f"  Ceiling gain: {ceiling['ceiling_gain_acc']:.5f} acc = "
              f"{ceiling['ceiling_gain_total_points']:.3f} total points")

        # 3. Compare gate columns
        print(f"\n--- Gate comparison ---")
        gate_comparison = {}
        for gcol in ['gbm', 'uf', 'tm', 'fus']:
            gc = f'{t}_gate_{gcol}'
            rc = f'{t}_reg_{gcol}'
            if gc not in df.columns:
                continue
            valid = df[f'{t}_valid'].values & np.isfinite(df[gc].values) & np.isfinite(df[rc].values)
            if valid.sum() == 0:
                continue
            folds_arr = df['fold'].values
            accs = []
            for f in sorted(np.unique(folds_arr)):
                fit = (folds_arr != f) & valid
                thr, _ = search_threshold(
                    df[gc].values[fit], df[rc].values[fit],
                    df[f'{t}_y'].values[fit], t)
                ev = (folds_arr == f) & valid
                pred = df[rc].values[ev].copy()
                pred[df[gc].values[ev] >= thr] = BOUND[t]
                a = float(off_acc(df[f'{t}_y'].values[ev], pred, t).mean())
                accs.append(a)
            mean_acc = float(np.mean(accs))
            gate_comparison[gcol] = mean_acc
            print(f"  {gcol:4s}: acc={mean_acc:.4f}")

        report['targets'][t] = {
            'fold_results': {str(k): v for k, v in fold_results.items()},
            'pooled': pooled,
            'ceiling': ceiling,
            'gate_comparison': gate_comparison,
        }

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    total_current = 0
    total_ceiling = 0
    for t in TARGETS:
        if t in report['targets']:
            r = report['targets'][t]
            current = r['pooled']['mean_acc']
            ceiling = r['ceiling']['perfect_gate_acc']
            gain = r['ceiling']['ceiling_gain_acc']
            total_current += TW[t] * current
            total_ceiling += TW[t] * ceiling
            print(f"  {t}: current={current:.4f} ceiling={ceiling:.4f} "
                  f"gain={gain:.5f} ({gain*TW[t]*100:.3f} pts)")

    print(f"\n  Total current: {total_current*100:.3f}")
    print(f"  Total ceiling: {total_ceiling*100:.3f}")
    print(f"  Total gain:    {(total_ceiling-total_current)*100:.3f} pts")

    report['summary'] = {
        'total_current': float(total_current * 100),
        'total_ceiling': float(total_ceiling * 100),
        'total_gain': float((total_ceiling - total_current) * 100),
    }

    json.dump(report, open(out / 'metrics.json', 'w'), indent=2, default=str)
    print(f"\nSaved to {out / 'metrics.json'}")


if __name__ == '__main__':
    main()
