"""R1300: assemble the frozen-model selector dataset.

Aligns three frozen models (clean GBM, E501T UFormer, Time-MoE) plus the current
best fusion on the unique key (logId, original_row_index). All continuous
predictions are kept in the ORIGINAL units (inverse-transformed). Saves the
selector base table (keys/labels/model outputs/fused) and F1/F2 feature matrices.

Every alignment invariant is asserted: row counts, depth, and the exact per-well
row order.

Usage:
    python scripts/build_selector_dataset.py --out experiments/R1300_selector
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

from oof_common import (BASE_CURVES, BOUND, TARGETS, TW, VR, build_base_frame,
                        boundary, off_acc, valid_official)

FUSE_W_GBM = 0.65  # from outputs/best modelName RPPWLC_NN_GBM_fusion_wnn0.35
EXP = {'gbm': 'E600A_clean_gbm', 'uf': 'E501T_rich_norm_uformer',
       'tm': 'E700M_time_moe_rich'}
ROLL_W = [10, 50]   # ~1 m and ~5 m at 0.1 m sampling


def fuse_reg(t, a, b, w):
    """Geometric blend of two continuous predictions (fuse_submit semantics)."""
    if t == 'PERM':
        return 10 ** (w * np.log10(np.maximum(a, 1e-6)) +
                      (1 - w) * np.log10(np.maximum(b, 1e-6)))
    d = 0.01 if t == 'POR' else 1.0
    return np.exp(w * np.log(np.maximum(a, 0) + d) +
                  (1 - w) * np.log(np.maximum(b, 0) + d)) - d


def load_nn_oof(exp, fold_map, sorted_wells, lens):
    """Load an nn_oof.npz and reindex to canonical sorted-well row order."""
    d = np.load(PROJECT_ROOT / 'experiments' / exp / 'nn_oof.npz',
                allow_pickle=True)
    # reconstruct the dump order: fold0 wells, fold1 wells, ... each sorted
    order_pos = {}
    k = 0
    for f in sorted(set(fold_map.values())):
        for w in sorted_wells:
            if fold_map[w] == f:
                n = lens[w]
                order_pos[w] = (k, k + n)
                k += n
    assert k == len(d['logId']), f"{exp}: nn rows {len(d['logId'])} != {k}"
    # sanity: logId sequence matches
    exp_lids = np.concatenate([np.array([w] * lens[w]) for f in
                               sorted(set(fold_map.values()))
                               for w in sorted_wells if fold_map[w] == f])
    assert (np.array(d['logId']) == exp_lids).all(), f"{exp}: logId order mismatch"
    # canonical = sorted-well order
    idx = np.empty(sum(lens[w] for w in sorted_wells), dtype=np.int64)
    p = 0
    for w in sorted_wells:
        s, e = order_pos[w]
        idx[p:p + lens[w]] = np.arange(s, e)
        p += lens[w]
    return {k2: d[k2][idx] for k2 in d.files if k2 not in ('logId',)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/R1300_selector')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    df, wells = build_base_frame(f'experiments/{EXP["gbm"]}/oof.npz')
    sorted_wells = sorted(wells)
    lens = {w: len(wells[w]['depth']) for w in sorted_wells}
    fold_map = dict(zip(df['logId'].values, df['fold'].values))
    folds = df['fold'].values

    # GBM outputs are already positional (sorted-well order) from build_base_frame
    base = df[['logId', 'row_idx', 'DEPTH', 'fold']].copy()
    for t in TARGETS:
        base[f'{t}_y'] = df[f'{t}_y'].values
        base[f'{t}_valid'] = df[f'{t}_valid'].values
        base[f'{t}_bnd'] = df[f'{t}_bnd'].values
        base[f'{t}_gate_gbm'] = df[f'{t}_gate'].values
        base[f'{t}_reg_gbm'] = np.clip(df[f'{t}_reg'].values, *VR[t])

    # NN models
    for key, exp in [('uf', EXP['uf']), ('tm', EXP['tm'])]:
        d = load_nn_oof(exp, fold_map, sorted_wells, lens)
        assert len(d['depth']) == len(base)
        assert np.allclose(d['depth'], base['DEPTH'].values, atol=1e-6), \
            f"{exp}: depth mismatch"
        assert (d['folds'] == folds).all(), f"{exp}: fold mismatch"
        for t in TARGETS:
            base[f'{t}_gate_{key}'] = d[f'{t}_gate'].astype(np.float64)
            base[f'{t}_reg_{key}'] = np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t])
            assert np.allclose(d[f'{t}_y'], base[f'{t}_y'].values,
                               atol=1e-3, equal_nan=True), f"{exp}:{t} label mismatch"

    # current best fusion = GBM + UFormer at FUSE_W_GBM
    w = FUSE_W_GBM
    for t in TARGETS:
        g = np.clip(w * base[f'{t}_gate_gbm'].values +
                    (1 - w) * base[f'{t}_gate_uf'].values, 0, 1)
        base[f'{t}_gate_fus'] = g
        base[f'{t}_reg_fus'] = np.clip(
            fuse_reg(t, base[f'{t}_reg_gbm'].values,
                     base[f'{t}_reg_uf'].values, w), *VR[t])

    # ---- candidate scores / oracle (sanity, detailed report in R1300 oracle) --
    checks = {}
    for t in TARGETS:
        y = base[f'{t}_y'].values
        v = base[f'{t}_valid'].values
        b = BOUND[t]
        cands = {'bound': np.full(len(y), b),
                 'reg_gbm': base[f'{t}_reg_gbm'].values,
                 'reg_uf': base[f'{t}_reg_uf'].values,
                 'reg_tm': base[f'{t}_reg_tm'].values,
                 'reg_fus': base[f'{t}_reg_fus'].values}
        sc = {k: off_acc(y[v], c[v], t) for k, c in cands.items()}
        checks[t] = {k: float(s.mean()) for k, s in sc.items()}
        checks[t]['oracle2'] = float(np.maximum(sc['bound'], sc['reg_fus']).mean())
        checks[t]['oracle_multi'] = float(
            np.max(np.stack([sc[k] for k in cands], 0), 0).mean())

    base.to_parquet(out / 'selector_base.parquet', index=False)

    # ---- F1 / F2 features -----------------------------------------------------
    def logdiff(t, x, b):
        if t == 'PERM':
            return np.log10(np.maximum(x, 1e-6)) - np.log10(max(b, 1e-6))
        d = 0.01 if t == 'POR' else 1.0
        return np.log(np.maximum(x, 0) + d) - np.log(b + d)

    f1 = {}
    for t in TARGETS:
        rs = np.stack([base[f'{t}_reg_gbm'].values, base[f'{t}_reg_uf'].values,
                       base[f'{t}_reg_tm'].values], 0)
        f1[f'{t}_reg_gbm'] = rs[0]; f1[f'{t}_reg_uf'] = rs[1]; f1[f'{t}_reg_tm'] = rs[2]
        f1[f'{t}_reg_fus'] = base[f'{t}_reg_fus'].values
        f1[f'{t}_reg_mean'] = rs.mean(0); f1[f'{t}_reg_std'] = rs.std(0)
        f1[f'{t}_reg_maxdiff'] = rs.max(0) - rs.min(0)
        for k in ['gbm', 'uf', 'tm', 'fus']:
            f1[f'{t}_gate_{k}'] = base[f'{t}_gate_{k}'].values
        f1[f'{t}_dist_bound'] = logdiff(t, base[f'{t}_reg_fus'].values, BOUND[t])

    # F2 = F1 + curves + rolling stats
    f2 = dict(f1)
    pos = 0
    curve_cols = {}
    for w_ in sorted_wells:
        d = wells[w_]
        N = lens[w_]
        for c in BASE_CURVES:
            arr = d['channels'].get(c)
            curve_cols.setdefault(c, np.empty(len(base), dtype=np.float32))
            if arr is not None:
                curve_cols[c][pos:pos + N] = np.asarray(arr, dtype=np.float32)
            ml = d['channels'].get(f'{c}_mask')
            key = f'{c}_mask'
            curve_cols.setdefault(key, np.zeros(len(base), dtype=np.float32))
            if ml is not None:
                curve_cols[key][pos:pos + N] = np.asarray(ml, dtype=np.float32)
        pos += N
    for c in BASE_CURVES:
        v = curve_cols[c]
        f2[f'cur_{c}'] = v
        f2[f'cur_{c}_mask'] = curve_cols[f'{c}_mask']
    for c in ['RT', 'RXO']:
        f2[f'cur_log_{c}'] = np.log1p(np.maximum(curve_cols[c], 0))
    f2['cur_CALmBIT'] = curve_cols['CAL'] - curve_cols['BIT']
    # rolling stats, computed strictly within each well
    pos = 0
    for w_ in sorted_wells:
        N = lens[w_]
        for c in CURVES_ROLL:
            s = pd.Series(curve_cols[c][pos:pos + N].astype(np.float64))
            for ww in ROLL_W:
                r = s.rolling(ww, center=True, min_periods=1)
                f2.setdefault(f'roll_{c}_{ww}_mean', np.zeros(len(base), dtype=np.float32))
                f2.setdefault(f'roll_{c}_{ww}_std', np.zeros(len(base), dtype=np.float32))
                f2[f'roll_{c}_{ww}_mean'][pos:pos + N] = r.mean().to_numpy(dtype=np.float32)
                f2[f'roll_{c}_{ww}_std'][pos:pos + N] = r.std().fillna(0).to_numpy(dtype=np.float32)
            d1 = np.diff(curve_cols[c][pos:pos + N], prepend=curve_cols[c][pos]).astype(np.float32)
            f2.setdefault(f'roll_{c}_d1', np.zeros(len(base), dtype=np.float32))
            f2[f'roll_{c}_d1'][pos:pos + N] = d1
        pos += N

    for name, feats in [('f1', f1), ('f2', f2)]:
        names = list(feats.keys())
        M = np.stack([np.asarray(feats[k], dtype=np.float32) for k in names], 1)
        np.savez_compressed(out / f'features_{name}.npz', names=np.array(names),
                            X=M)

    manifest = {
        'rows': int(len(base)), 'wells': len(sorted_wells),
        'key': '(logId, row_idx)', 'fuse_w_gbm': w,
        'models': EXP, 'n_f1': len(f1), 'n_f2': len(f2),
        'label_source': 'frozen-model OOF (continuous predictions inverse-transformed)',
        'alignment_checks': 'logId order, depth, fold, labels asserted per model',
        'candidate_scores': checks,
    }
    json.dump(manifest, open(out / 'manifest.json', 'w'), indent=2, default=float)
    print(json.dumps(manifest['candidate_scores'], indent=2))
    print(f"saved {out}/selector_base.parquet features_f1.npz features_f2.npz")


CURVES_ROLL = ['GR', 'DEN', 'AC', 'CNL', 'RT', 'RXO']

if __name__ == '__main__':
    main()
