"""M3a: Gate fusion weight optimization + per-well threshold.

Fast experiments:
  1. Optimize fusion weights (gbm, uf, tm) per target
  2. Per-well threshold adaptation
  3. Gate calibration analysis

Usage:
    python scripts/m3a_gate_fusion.py \
        --oof experiments/R1300_selector/selector_base.parquet \
        --out experiments/M3a_gate_fusion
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/R1300_selector/selector_base.parquet')
    ap.add_argument('--out', default='experiments/M3a_gate_fusion')
    args = ap.parse_args()

    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print("Loading OOF data...")
    df = pd.read_parquet(PROJECT_ROOT / args.oof)
    print(f"  {len(df)} rows, {df['logId'].nunique()} wells")

    report = {'targets': {}}

    for t in TARGETS:
        print(f"\n{'='*60}")
        print(f"TARGET: {t}")
        print(f"{'='*60}")

        valid = df[f'{t}_valid'].values
        bnd = df[f'{t}_bnd'].values
        y = df[f'{t}_y'].values
        reg = df[f'{t}_reg_fus'].values
        folds = df['fold'].values
        mask = valid & np.isfinite(reg) & np.isfinite(y)

        # Get all gate models
        gate_models = {}
        for g in ['gbm', 'uf', 'tm']:
            col = f'{t}_gate_{g}'
            if col in df.columns:
                gval = df[col].values.copy()
                gval[~np.isfinite(gval)] = 0.5
                gate_models[g] = gval

        print(f"  Available gate models: {list(gate_models.keys())}")

        # 1. Baseline: fused gate
        gate_fus = df[f'{t}_gate_fus'].values
        base_accs = []
        for f in sorted(np.unique(folds)):
            fit = (folds != f) & mask & np.isfinite(gate_fus)
            thr, _ = search_threshold(gate_fus[fit], reg[fit], y[fit], t)
            ev = (folds == f) & mask & np.isfinite(gate_fus)
            pred = reg[ev].copy()
            pred[gate_fus[ev] >= thr] = BOUND[t]
            acc = float(off_acc(y[ev], pred, t).mean())
            base_accs.append(acc)
        base_mean = float(np.mean(base_accs))
        print(f"\n  Baseline (fus): {base_mean:.4f} ({base_mean * TW[t] * 100:.3f} pts)")

        # 2. Individual gate models
        print(f"\n  --- Individual gate models ---")
        individual = {}
        for name, gval in gate_models.items():
            accs = []
            for f in sorted(np.unique(folds)):
                fit = (folds != f) & mask
                thr, _ = search_threshold(gval[fit], reg[fit], y[fit], t)
                ev = (folds == f) & mask
                pred = reg[ev].copy()
                pred[gval[ev] >= thr] = BOUND[t]
                acc = float(off_acc(y[ev], pred, t).mean())
                accs.append(acc)
            mean_acc = float(np.mean(accs))
            individual[name] = mean_acc
            print(f"    {name:4s}: {mean_acc:.4f} ({mean_acc * TW[t] * 100:.3f} pts) "
                  f"delta={mean_acc - base_mean:+.5f}")

        # 3. Optimize fusion weights
        print(f"\n  --- Fusion weight optimization ---")
        if len(gate_models) >= 2:
            best_w, best_acc = None, base_mean
            # Grid search over weights
            model_names = sorted(gate_models.keys())
            if len(model_names) == 3:
                for w1 in np.arange(0, 1.05, 0.1):
                    for w2 in np.arange(0, 1.01 - w1, 0.1):
                        w3 = 1.0 - w1 - w2
                        if w3 < -0.01:
                            continue
                        w = {model_names[0]: w1, model_names[1]: w2, model_names[2]: max(0, w3)}
                        # Normalize
                        total = sum(w.values())
                        if total <= 0:
                            continue
                        w = {k: v / total for k, v in w.items()}
                        fused = sum(w[k] * gate_models[k] for k in model_names)
                        accs = []
                        for f in sorted(np.unique(folds)):
                            fit = (folds != f) & mask
                            thr, _ = search_threshold(fused[fit], reg[fit], y[fit], t)
                            ev = (folds == f) & mask
                            pred = reg[ev].copy()
                            pred[fused[ev] >= thr] = BOUND[t]
                            acc = float(off_acc(y[ev], pred, t).mean())
                            accs.append(acc)
                        mean_acc = float(np.mean(accs))
                        if mean_acc > best_acc:
                            best_acc = mean_acc
                            best_w = w.copy()

            if best_w is not None:
                print(f"    Best weights: {best_w}")
                print(f"    Best acc: {best_acc:.4f} ({best_acc * TW[t] * 100:.3f} pts)")
                print(f"    Delta: {best_acc - base_mean:+.5f} ({(best_acc - base_mean) * TW[t] * 100:+.3f} pts)")
            else:
                print(f"    No improvement found")
                best_acc = base_mean
        else:
            best_acc = base_mean

        # 4. Per-well threshold adaptation
        print(f"\n  --- Per-well threshold ---")
        well_accs = []
        logIds = df['logId'].values
        for f in sorted(np.unique(folds)):
            # For each well in this fold, fit threshold on other wells in OTHER folds
            ev_fold = (folds == f) & mask
            fit_fold = (folds != f) & mask
            if ev_fold.sum() == 0:
                continue

            fold_well_accs = []
            for lid in np.unique(logIds[ev_fold]):
                well_ev = (logIds == lid) & ev_fold
                if well_ev.sum() < 5:
                    continue
                # Fit on other folds (excluding this well's fold)
                fit_other = fit_fold & (logIds != lid)
                if fit_other.sum() < 100:
                    # Use fold-level threshold
                    thr, _ = search_threshold(gate_fus[fit_fold], reg[fit_fold], y[fit_fold], t)
                else:
                    thr, _ = search_threshold(gate_fus[fit_other], reg[fit_other], y[fit_other], t)
                pred = reg[well_ev].copy()
                pred[gate_fus[well_ev] >= thr] = BOUND[t]
                acc = float(off_acc(y[well_ev], pred, t).mean())
                fold_well_accs.append(acc)

            if fold_well_accs:
                well_accs.append(np.mean(fold_well_accs))

        well_mean = float(np.mean(well_accs)) if well_accs else base_mean
        print(f"    Per-well acc: {well_mean:.4f} ({well_mean * TW[t] * 100:.3f} pts)")
        print(f"    Delta: {well_mean - base_mean:+.5f} ({(well_mean - base_mean) * TW[t] * 100:+.3f} pts)")

        # 5. FP analysis: what if we reduce FP by raising threshold?
        print(f"\n  --- FP reduction analysis ---")
        fp_accs = []
        for f in sorted(np.unique(folds)):
            fit = (folds != f) & mask
            ev = (folds == f) & mask
            # Current threshold
            thr_curr, _ = search_threshold(gate_fus[fit], reg[fit], y[fit], t)
            # Higher threshold (reduce FP, may increase FN)
            for thr_mult in [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]:
                thr_test = min(thr_curr * thr_mult, 0.99)
                pred = reg[ev].copy()
                pred[gate_fus[ev] >= thr_test] = BOUND[t]
                acc = float(off_acc(y[ev], pred, t).mean())
                fp_accs.append((f, thr_mult, thr_test, acc))

        # Group by thr_mult
        for mult in [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]:
            accs = [a for f, m, thr, a in fp_accs if m == mult]
            mean_a = float(np.mean(accs))
            print(f"    thr_mult={mult:.1f}: acc={mean_a:.4f} delta={mean_a - base_mean:+.5f}")

        report['targets'][t] = {
            'baseline': base_mean,
            'individual': individual,
            'best_fusion': best_acc,
            'per_well': well_mean,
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
            best = max(r['best_fusion'], r['per_well'])
            gain = best - base
            total_base += TW[t] * base
            total_best += TW[t] * best
            print(f"  {t}: base={base:.4f} best={best:.4f} "
                  f"gain={gain:+.5f} ({gain * TW[t] * 100:+.3f} pts)")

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
