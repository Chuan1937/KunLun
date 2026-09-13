"""Honest NN+GBM fusion: leave-one-fold-out weight selection, then submission.

Usage:
    python scripts/fuse_submit.py --gbm experiments/E400E_gbm_logmae \
        --nn experiments/E501T_rich_norm_uformer --output outputs/best/result.json
"""
import argparse
import json
import sys
import warnings
import zipfile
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
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
GRID = [0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 1.0]


def acc_fn(yt, yp, t):
    eps = 1e-5
    if t == 'POR':
        return np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
    if t == 'PERM':
        return np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / yt))))
    return np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))


def clean(v, t):
    v = np.array(v, dtype=float)
    v[v < -1e6] = np.nan
    valid = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
    if t == 'PERM':
        valid &= v > 0
    return v, valid


def fuse_reg(t, rg, rn, w):
    if t == 'PERM':
        return 10 ** (w * np.log10(np.maximum(rg, 1e-6)) +
                      (1 - w) * np.log10(np.maximum(rn, 1e-6)))
    d = 0.01 if t == 'POR' else 1.0
    return np.exp(w * np.log(np.maximum(rg, 0) + d) +
                  (1 - w) * np.log(np.maximum(rn, 0) + d)) - d


def best_thr(gate, reg, y, t):
    best = (0.5, -1)
    for thr in np.arange(0.005, 0.995, 0.005):
        p = reg.copy()
        p[gate >= thr] = B[t]
        a = acc_fn(y, p, t)
        if a > best[1]:
            best = (thr, a)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gbm', default='experiments/E400E_gbm_logmae')
    ap.add_argument('--nn', default='experiments/E501T_rich_norm_uformer')
    ap.add_argument('--output', default='outputs/best/result.json')
    args = ap.parse_args()

    # ---- align OOF ----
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
    ndf = pd.DataFrame({'logId': n['logId'], 'depth': n['depth'], 'fold': n['folds']})
    for t in TARGETS:
        ndf[f'{t}_gate_n'] = n[f'{t}_gate']
        ndf[f'{t}_reg_n'] = n[f'{t}_reg']
        ndf[f'{t}_y_n'] = n[f'{t}_y']
    m = gdf.merge(ndf, on=['logId', 'depth'])
    folds = m['fold'].values

    # ---- honest leave-one-fold-out for each fusion weight ----
    print("Honest LOO fusion weight search (NN weight = 1-w):")
    results = {}
    for w in GRID:
        per_t = {}
        for t in TARGETS:
            y, valid = clean(m[f'{t}_y'].values, t)
            gate = w * m[f'{t}_gate'].values + (1 - w) * m[f'{t}_gate_n'].values
            reg = np.clip(fuse_reg(t, m[f'{t}_reg'].values, m[f'{t}_reg_n'].values, w), *VR[t])
            accs = []
            for f in sorted(set(folds)):
                fit = valid & (folds != f)
                thr, _ = best_thr(gate[fit], reg[fit], y[fit], t)
                ev = valid & (folds == f)
                p = reg[ev].copy()
                p[gate[ev] >= thr] = B[t]
                accs.append(acc_fn(y[ev], p, t))
            per_t[t] = float(np.mean(accs))
        total = sum(TW[t] * per_t[t] for t in TARGETS) * 100
        results[w] = (total, dict(per_t))
        print(f"  w_gbm={w:.2f} (w_nn={1-w:.2f}): " +
              " ".join(f"{t}={per_t[t]:.4f}" for t in TARGETS) + f" | TOTAL={total:.3f}")

    best_w = max(results, key=lambda k: results[k][0])
    print(f"\nBest w_gbm={best_w:.2f} (w_nn={1-best_w:.2f}) honest TOTAL={results[best_w][0]:.3f}")

    # ---- final thresholds on all OOF at best_w ----
    thr_final = {}
    for t in TARGETS:
        y, valid = clean(m[f'{t}_y'].values, t)
        gate = best_w * m[f'{t}_gate'].values + (1 - best_w) * m[f'{t}_gate_n'].values
        reg = np.clip(fuse_reg(t, m[f'{t}_reg'].values, m[f'{t}_reg_n'].values, best_w), *VR[t])
        thr, acc = best_thr(gate[valid], reg[valid], y[valid], t)
        thr_final[t] = thr
        print(f"  {t}: final thr={thr:.3f} in-sample acc={acc:.4f}")

    # ---- fuse test ----
    gtr = np.load(PROJECT_ROOT / args.gbm / 'gbm_test_raw.npz')
    ntr = np.load(PROJECT_ROOT / args.nn / 'nn_test_raw.npz')
    assert len(gtr['logId']) == len(ntr['logId'])
    assert (gtr['logId'] == ntr['logId']).all() and np.allclose(gtr['depth'], ntr['depth'])
    final = {}
    for t in TARGETS:
        gate = best_w * gtr[f'{t}_gate'] + (1 - best_w) * ntr[f'{t}_gate']
        reg = np.clip(fuse_reg(t, gtr[f'{t}_reg'], ntr[f'{t}_reg'], best_w), *VR[t])
        pred = reg.copy()
        pred[gate >= thr_final[t]] = B[t]
        final[t] = np.clip(pred, *VR[t])

    lids_t = gtr['logId']
    depth_t = gtr['depth']
    result_data = []
    for lid in sorted(set(lids_t)):
        idx = np.where(lids_t == lid)[0]
        result_data.append({'logId': lid, 'predictions': [
            {'depth': float(depth_t[i]), 'POR': float(final['POR'][i]),
             'PERM': float(final['PERM'][i]), 'SW': float(final['SW'][i])}
            for i in idx]})
    result = {'modelId': '', 'modelName': f'RPPWLC_NN_GBM_fusion_wnn{1-best_w:.2f}',
              'version': '1.0', 'resultData': result_data}
    out = PROJECT_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    with zipfile.ZipFile(out.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(out, out.name)
    total = sum(len(r['predictions']) for r in result_data)
    print(f"\nSaved {len(result_data)} wells, {total} preds -> {out}")
    print(f"thresholds={thr_final} best_w_gbm={best_w}")


if __name__ == '__main__':
    main()
