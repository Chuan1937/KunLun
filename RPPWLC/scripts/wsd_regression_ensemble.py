"""WS-D: Regression ensemble optimization — evaluate all model combinations.

Loads all regression predictions (GBM, UFormer, TimeMoE, + TabPFN for PERM),
evaluates per-target optimal ensemble with honest per-fold threshold.

Key insight from M2: gate ceiling is 83.06, but regression quality is the
real bottleneck. POR nb_acc=0.315, PERM nb_acc=0.794, SW nb_acc=0.183.

Usage:
    python scripts/wsd_regression_ensemble.py
"""
import json
import sys
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, VR, TARGETS, TW, EPS, off_acc, search_threshold


def eval_ensemble(regs, weights, gate, y, folds, mask, t, bnd):
    """Evaluate a regression ensemble with honest per-fold gate threshold."""
    # Weighted average
    fused = np.zeros_like(y)
    for r, w in zip(regs, weights):
        fused += w * r
    # Clip to valid range
    fused = np.clip(fused, *VR[t])

    accs = []
    nb_accs = []
    for f in sorted(np.unique(folds)):
        fit = (folds != f) & mask
        ev = (folds == f) & mask
        if fit.sum() == 0 or ev.sum() == 0:
            continue
        # Find threshold on train fold
        thr, _ = search_threshold(gate[fit], fused[fit], y[fit], t)
        # Apply to eval fold
        pred = fused[ev].copy()
        pred[gate[ev] >= thr] = BOUND[t]
        acc = float(off_acc(y[ev], pred, t).mean())
        accs.append(acc)
        # Non-boundary only
        nb_ev = ev & ~bnd
        if nb_ev.sum() > 0:
            nb_acc = float(off_acc(y[nb_ev], fused[nb_ev], t).mean())
            nb_accs.append(nb_acc)

    mean_acc = float(np.mean(accs)) if accs else 0
    mean_nb = float(np.mean(nb_accs)) if nb_accs else 0
    return mean_acc, mean_nb, accs


def main():
    print("Loading data...")
    df = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    folds = df['fold'].values
    out_dir = PROJECT_ROOT / 'experiments/WSD_ensemble'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try to load TabPFN PERM predictions
    tabpfn_perm_path = PROJECT_ROOT / 'experiments/WS_C_tabpfn_perm' / 'oof.npz'
    tabpfn_perm = None
    if tabpfn_perm_path.exists():
        d = np.load(tabpfn_perm_path)
        tabpfn_perm = d['PERM_tabpfn']
        print(f"  Loaded TabPFN PERM predictions ({np.isfinite(tabpfn_perm).sum()} valid)")

    report = {}
    for t in TARGETS:
        print(f"\n{'='*60}")
        print(f"TARGET: {t}")
        print(f"{'='*60}")

        valid = df[f'{t}_valid'].values
        y = df[f'{t}_y'].values
        bnd = df[f'{t}_bnd'].values
        gate = df[f'{t}_gate_fus'].values.copy()
        gate[~np.isfinite(gate)] = 0.5
        mask = valid & np.isfinite(y)

        # Collect all regression models
        models = {}
        for name in ['gbm', 'uf', 'tm']:
            col = f'{t}_reg_{name}'
            if col in df.columns:
                v = df[col].values.copy()
                v[~np.isfinite(v)] = BOUND[t]
                mask = mask & np.isfinite(df[col].values)
                models[name] = v

        # Add fused
        v = df[f'{t}_reg_fus'].values.copy()
        v[~np.isfinite(v)] = BOUND[t]
        models['fus'] = v

        # Add TabPFN PERM if available
        if t == 'PERM' and tabpfn_perm is not None:
            v = tabpfn_perm.copy()
            v[~np.isfinite(v)] = BOUND[t]
            models['tabpfn'] = v

        model_names = sorted(models.keys())
        print(f"  Models: {model_names}")
        print(f"  Valid points: {mask.sum()}")

        # Baseline: fused regression with fused gate
        base_reg = models['fus']
        base_acc, base_nb, _ = eval_ensemble([base_reg], [1.0], gate, y, folds, mask, t, bnd)
        print(f"\n  Baseline (fus): acc={base_acc:.5f} nb={base_nb:.5f}")

        # Evaluate each individual model
        print(f"\n  --- Individual models ---")
        individual = {}
        for name in model_names:
            reg = models[name]
            acc, nb, _ = eval_ensemble([reg], [1.0], gate, y, folds, mask, t, bnd)
            individual[name] = {'acc': acc, 'nb': nb}
            delta = acc - base_acc
            print(f"    {name:8s}: acc={acc:.5f} nb={nb:.5f} delta={delta:+.6f} ({delta*TW[t]*100:+.4f} pts)")

        # Evaluate all pairs
        print(f"\n  --- Model pairs ---")
        best_acc, best_config = base_acc, ('fus', [1.0])
        for i, n1 in enumerate(model_names):
            for n2 in model_names[i+1:]:
                for w1 in np.arange(0.2, 0.9, 0.1):
                    w2 = 1.0 - w1
                    acc, nb, _ = eval_ensemble(
                        [models[n1], models[n2]], [w1, w2],
                        gate, y, folds, mask, t, bnd)
                    delta = acc - base_acc
                    if delta > 0.0005:
                        print(f"    {n1}({w1:.1f})+{n2}({w2:.1f}): acc={acc:.5f} nb={nb:.5f} "
                              f"delta={delta:+.6f}")
                    if acc > best_acc:
                        best_acc = acc
                        best_config = (f'{n1}+{n2}', [w1, w2])

        # Evaluate all triplets
        print(f"\n  --- Model triplets ---")
        for combo in combinations(model_names, 3):
            for w1 in np.arange(0.1, 0.8, 0.2):
                for w2 in np.arange(0.1, 0.8 - w1 + 0.1, 0.2):
                    w3 = 1.0 - w1 - w2
                    if w3 < 0.05:
                        continue
                    acc, nb, _ = eval_ensemble(
                        [models[c] for c in combo], [w1, w2, w3],
                        gate, y, folds, mask, t, bnd)
                    delta = acc - base_acc
                    if delta > 0.001:
                        print(f"    {'+'.join(f'{c}({w:.1f})' for c,w in zip(combo,[w1,w2,w3]))}: "
                              f"acc={acc:.5f} nb={nb:.5f} delta={delta:+.6f}")
                    if acc > best_acc:
                        best_acc = acc
                        best_config = ('+'.join(combo), [w1, w2, w3])

        # Also try simple average of all models
        n_models = len(model_names)
        simple_avg_acc, simple_avg_nb, _ = eval_ensemble(
            [models[n] for n in model_names],
            [1.0/n_models] * n_models,
            gate, y, folds, mask, t, bnd)
        print(f"\n  Simple avg all: acc={simple_avg_acc:.5f} nb={simple_avg_nb:.5f} "
              f"delta={simple_avg_acc - base_acc:+.6f}")
        if simple_avg_acc > best_acc:
            best_acc = simple_avg_acc
            best_config = ('simple_avg_all', [1.0/n_models] * n_models)

        delta = best_acc - base_acc
        print(f"\n  BEST: {best_config[0]} weights={best_config[1]}")
        print(f"  acc={best_acc:.5f} nb delta={best_acc - base_acc:+.6f} "
              f"({delta*TW[t]*100:+.4f} pts)")

        report[t] = {
            'baseline_acc': base_acc,
            'baseline_nb': base_nb,
            'best_acc': best_acc,
            'best_config': best_config[0],
            'best_weights': [float(w) for w in best_config[1]],
            'delta': delta,
            'delta_pts': delta * TW[t] * 100,
            'individual': {k: v for k, v in individual.items()},
        }

    # Overall summary
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY")
    print(f"{'='*60}")
    total_base = sum(TW[t] * report[t]['baseline_acc'] for t in TARGETS if t in report)
    total_best = sum(TW[t] * report[t]['best_acc'] for t in TARGETS if t in report)
    for t in TARGETS:
        if t in report:
            r = report[t]
            print(f"  {t}: base={r['baseline_acc']:.5f} best={r['best_acc']:.5f} "
                  f"delta={r['delta']:+.6f} ({r['delta_pts']:+.4f} pts) "
                  f"config={r['best_config']}")
    print(f"\n  Total base: {total_base*100:.4f}")
    print(f"  Total best: {total_best*100:.4f}")
    print(f"  Total gain: {(total_best-total_base)*100:+.4f} pts")

    report['summary'] = {
        'total_base': float(total_base*100),
        'total_best': float(total_best*100),
        'total_gain': float((total_best-total_base)*100),
    }
    json.dump(report, open(out_dir / 'metrics.json', 'w'), indent=2, default=float)
    print(f"\nSaved to {out_dir / 'metrics.json'}")


if __name__ == '__main__':
    main()
