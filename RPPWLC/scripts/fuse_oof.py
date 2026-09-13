"""Honest NN+GBM OOF fusion analysis.

Aligns the rich-GBM OOF (scripts/gbm_rich.py) with an NN OOF dump
(scripts/nn_oof_dump.py) by (logId, depth), then searches gate weights and
thresholds and reports the fused score.

Usage:
    python scripts/fuse_oof.py --gbm experiments/E400E_gbm_logmae \
        --nn experiments/E400B_context_segrefine
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')

from src.preprocessing import prepare_all_wells, load_config

B = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}
TARGETS = ['POR', 'PERM', 'SW']
W = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}


def acc_fn(yt, yp, t):
    eps = 1e-5
    if t == 'POR':
        return np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
    if t == 'PERM':
        return np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / yt))))
    return np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))


def clean(v, t):
    v = v.astype(float).copy()
    v[v < -1e6] = np.nan
    valid = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
    if t == 'PERM':
        valid &= v > 0
    return v, valid


def best_thr(gate, reg, y, t):
    best = (0.5, -1)
    for thr in np.arange(0.01, 0.99, 0.005):
        p = reg.copy()
        p[gate >= thr] = B[t]
        a = acc_fn(y, p, t)
        if a > best[1]:
            best = (thr, a)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gbm', default='experiments/E400E_gbm_logmae')
    ap.add_argument('--nn', default='experiments/E400B_context_segrefine')
    args = ap.parse_args()

    cfg = load_config()
    cfg['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / cfg['train_dir'], config=cfg,
                              has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    lids, deps = [], []
    for w in sorted(wells):
        N = len(wells[w]['depth'])
        lids.extend([w] * N)
        deps.append(wells[w]['depth'])

    g = np.load(PROJECT_ROOT / args.gbm / 'oof.npz')
    gdf = pd.DataFrame({'logId': np.array(lids), 'depth': np.concatenate(deps)})
    for t in TARGETS:
        gdf[f'{t}_gate'] = g[f'{t}_gate']
        gdf[f'{t}_reg'] = g[f'{t}_reg']
        gdf[f'{t}_y'] = g[f'{t}_y']

    n = np.load(PROJECT_ROOT / args.nn / 'nn_oof.npz')
    ndf = pd.DataFrame({'logId': n['logId'], 'depth': n['depth'],
                        'fold': n['folds']})
    for t in TARGETS:
        ndf[f'{t}_gate_n'] = n[f'{t}_gate']
        ndf[f'{t}_reg_n'] = n[f'{t}_reg']
        ndf[f'{t}_y_n'] = n[f'{t}_y']

    m = gdf.merge(ndf, on=['logId', 'depth'])
    print(f"aligned rows (NN folds): {len(m)}  ({m['logId'].nunique()} wells)")
    print(f"folds present: {sorted(m['fold'].unique())}")

    total = {w: 0.0 for w in [0.0, 0.25, 0.5, 0.75, 1.0]}
    per_t = {}
    for t in TARGETS:
        y, valid = clean(m[f'{t}_y'].values, t)
        y2 = m[f'{t}_y_n'].values
        valid2 = valid & np.isfinite(y2) & (np.abs(y - y2) < 1e-3)
        gg = m[f'{t}_gate'].values
        gn = m[f'{t}_gate_n'].values
        rg = m[f'{t}_reg'].values
        rn = m[f'{t}_reg_n'].values
        row = {}
        for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
            gate = w * gg + (1 - w) * gn
            if t == 'PERM':
                reg = 10 ** (w * np.log10(np.maximum(rg, 1e-6)) +
                             (1 - w) * np.log10(np.maximum(rn, 1e-6)))
            else:
                d = 0.01 if t == 'POR' else 1.0
                reg = np.exp(w * np.log(np.maximum(rg, 0) + d) +
                             (1 - w) * np.log(np.maximum(rn, 0) + d)) - d
            reg = np.clip(reg, *VR[t])
            thr, a = best_thr(gate[valid2], reg[valid2], y[valid2], t)
            row[w] = a
            total[w] += W[t] * a
        per_t[t] = row
        print(f"  {t}: " + " ".join(f"w_nn={1-w:.2f}->{row[w]:.4f}" for w in row))
    print("\nFused TOTAL (w_nn = NN weight):")
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        print(f"  w_nn={1-w:.2f}: {total[w]*100:.3f}")


if __name__ == '__main__':
    main()
