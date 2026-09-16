"""M3b: Gate fusion weight optimization (fast vectorized)."""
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

from oof_common import BOUND, VR, TARGETS, TW, EPS, off_acc


def search_thr_fast(gate, reg, y, t, lo=0.005, hi=0.995, step=0.01):
    """Fast threshold search."""
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(lo, hi, step):
        pred = reg.copy()
        pred[gate >= thr] = BOUND[t]
        acc = float(off_acc(y, pred, t).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    # Fine search around best
    for thr in np.arange(max(lo, best_thr - 0.02), min(hi, best_thr + 0.02), 0.002):
        pred = reg.copy()
        pred[gate >= thr] = BOUND[t]
        acc = float(off_acc(y, pred, t).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    return best_thr, best_acc


def main():
    print("Loading data...")
    df = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    folds = df['fold'].values
    out_dir = PROJECT_ROOT / 'experiments/M3b_gate_weights'
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    for t in TARGETS:
        print(f"\n{'='*50} {t} {'='*50}")
        valid = df[f'{t}_valid'].values
        y = df[f'{t}_y'].values
        reg = df[f'{t}_reg_fus'].values
        mask = valid & np.isfinite(reg) & np.isfinite(y)

        # Get gate models (fillna with 0.5)
        g_gbm = df[f'{t}_gate_gbm'].values.copy()
        g_uf = df[f'{t}_gate_uf'].values.copy()
        g_tm = df[f'{t}_gate_tm'].values.copy()
        for g in [g_gbm, g_uf, g_tm]:
            g[~np.isfinite(g)] = 0.5

        # Pre-compute per-fold train/eval masks
        fold_data = {}
        for f in sorted(np.unique(folds)):
            fit = (folds != f) & mask
            ev = (folds == f) & mask
            fold_data[f] = {'fit': fit, 'ev': ev}

        # Baseline: current fused gate
        g_fus = df[f'{t}_gate_fus'].values.copy()
        g_fus[~np.isfinite(g_fus)] = 0.5
        base_per_fold = []
        for f in fold_data:
            fd = fold_data[f]
            _, acc = search_thr_fast(g_fus[fd['fit']], reg[fd['fit']], y[fd['fit']], t)
            _, acc_ev = search_thr_fast(g_fus[fd['fit']], reg[fd['fit']], y[fd['fit']], t)
            # Apply to eval
            thr, _ = search_thr_fast(g_fus[fd['fit']], reg[fd['fit']], y[fd['fit']], t)
            pred = reg[fd['ev']].copy()
            pred[g_fus[fd['ev']] >= thr] = BOUND[t]
            acc_ev = float(off_acc(y[fd['ev']], pred, t).mean())
            base_per_fold.append(acc_ev)
        base_acc = float(np.mean(base_per_fold))
        print(f"  Baseline (fus): {base_acc:.5f}")

        # Individual models
        for name, gval in [('gbm', g_gbm), ('uf', g_uf), ('tm', g_tm)]:
            per_fold = []
            for f in fold_data:
                fd = fold_data[f]
                thr, _ = search_thr_fast(gval[fd['fit']], reg[fd['fit']], y[fd['fit']], t)
                pred = reg[fd['ev']].copy()
                pred[gval[fd['ev']] >= thr] = BOUND[t]
                per_fold.append(float(off_acc(y[fd['ev']], pred, t).mean()))
            mean_acc = float(np.mean(per_fold))
            print(f"  {name:4s}: {mean_acc:.5f} delta={mean_acc - base_acc:+.6f}")

        # Grid search fusion weights
        print(f"\n  Grid search (coarse)...")
        best_acc, best_w = base_acc, None
        step = 0.1
        models = [g_gbm, g_uf, g_tm]
        names = ['gbm', 'uf', 'tm']
        for w1 in np.arange(0, 1.01, step):
            for w2 in np.arange(0, 1.01 - w1 + 0.01, step):
                w3 = 1.0 - w1 - w2
                if w3 < -0.01:
                    continue
                w3 = max(0, w3)
                fused = w1 * g_gbm + w2 * g_uf + w3 * g_tm
                per_fold = []
                for f in fold_data:
                    fd = fold_data[f]
                    thr, _ = search_thr_fast(fused[fd['fit']], reg[fd['fit']], y[fd['fit']], t)
                    pred = reg[fd['ev']].copy()
                    pred[fused[fd['ev']] >= thr] = BOUND[t]
                    per_fold.append(float(off_acc(y[fd['ev']], pred, t).mean()))
                mean_acc = float(np.mean(per_fold))
                if mean_acc > best_acc:
                    best_acc = mean_acc
                    best_w = {'gbm': float(w1), 'uf': float(w2), 'tm': float(w3)}

        # Fine search around best
        if best_w is not None:
            print(f"  Coarse best: {best_w} acc={best_acc:.5f}")
            print(f"  Fine search...")
            w1_c, w2_c = best_w['gbm'], best_w['uf']
            for dw1 in np.arange(-0.08, 0.09, 0.02):
                for dw2 in np.arange(-0.08, 0.09, 0.02):
                    w1 = max(0, min(1, w1_c + dw1))
                    w2 = max(0, min(1, w2_c + dw2))
                    if w1 + w2 > 1:
                        continue
                    w3 = 1.0 - w1 - w2
                    fused = w1 * g_gbm + w2 * g_uf + w3 * g_tm
                    per_fold = []
                    for f in fold_data:
                        fd = fold_data[f]
                        thr, _ = search_thr_fast(fused[fd['fit']], reg[fd['fit']], y[fd['fit']], t)
                        pred = reg[fd['ev']].copy()
                        pred[fused[fd['ev']] >= thr] = BOUND[t]
                        per_fold.append(float(off_acc(y[fd['ev']], pred, t).mean()))
                    mean_acc = float(np.mean(per_fold))
                    if mean_acc > best_acc:
                        best_acc = mean_acc
                        best_w = {'gbm': float(w1), 'uf': float(w2), 'tm': float(w3)}

        delta = best_acc - base_acc
        print(f"\n  RESULT: base={base_acc:.5f} best={best_acc:.5f} "
              f"delta={delta:+.6f} ({delta * TW[t] * 100:+.4f} pts)")
        if best_w:
            print(f"  Weights: {best_w}")

        report[t] = {
            'baseline': base_acc, 'best': best_acc,
            'best_w': best_w, 'delta': delta,
            'delta_pts': delta * TW[t] * 100,
        }

    # Summary
    print(f"\n{'='*50}")
    total_base = sum(TW[t] * report[t]['baseline'] for t in TARGETS if t in report)
    total_best = sum(TW[t] * report[t]['best'] for t in TARGETS if t in report)
    for t in TARGETS:
        if t in report:
            r = report[t]
            print(f"  {t}: {r['baseline']:.5f} → {r['best']:.5f} ({r['delta_pts']:+.4f} pts)")
    print(f"\n  Total: {total_base*100:.4f} → {total_best*100:.4f} ({(total_best-total_base)*100:+.4f} pts)")

    report['summary'] = {'total_base': float(total_base*100), 'total_best': float(total_best*100),
                         'total_gain': float((total_best-total_base)*100)}
    json.dump(report, open(out_dir / 'metrics.json', 'w'), indent=2, default=float)


if __name__ == '__main__':
    main()
