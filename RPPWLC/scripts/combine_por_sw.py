"""R19: combine TabPFN POR (R19) + SW-only Time-MoE (R14) on top of frozen gate.

OOF evaluation with per-fold thresholds; writes metrics and (optionally) a
candidate submission. POR test predictions are produced by TabPFN v2 context 10k
fit on all training non-boundary POR points.

Usage:
    python scripts/combine_por_sw.py --out experiments/R19_combine [--submit ...]
"""
import argparse
import json
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, TARGETS, TW, VR, build_base_frame, off_acc, search_threshold
from tabpfn3_regressor import build_matrix

W_GBM = 0.65
GBM_TEST = 'experiments/E600A_clean_gbm/gbm_test_raw.npz'
NN_TEST = 'experiments/E501T_rich_norm_uformer/nn_test_raw.npz'


def fuse_reg(t, a, b, w):
    if t == 'PERM':
        return 10 ** (w * np.log10(np.maximum(a, 1e-6)) + (1 - w) * np.log10(np.maximum(b, 1e-6)))
    d = 0.01 if t == 'POR' else 1.0
    return np.exp(w * np.log(np.maximum(a, 0) + d) + (1 - w) * np.log(np.maximum(b, 0) + d)) - d


def loo_thr(gate, reg, y, valid, folds, t):
    thrs = {}
    for f in np.unique(folds):
        fit = valid & (folds != f)
        thrs[f] = search_threshold(gate[fit], reg[fit], y[fit], t)[0]
    return np.array([thrs[f] for f in folds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/R19_combine')
    ap.add_argument('--submit', default='')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    sb = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    sb['logId'] = sb['logId'].astype(str)
    # POR new reg from R19 points
    pts = pd.concat([pd.read_parquet(PROJECT_ROOT / f'experiments/R19_por_gain/fold{f}_points.parquet')
                     for f in range(5)], ignore_index=True)
    pts['logId'] = pts['logId'].astype(str)
    m = sb.merge(pts[['logId', 'row_idx', 'new_reg']], on=['logId', 'row_idx'],
                 how='left', validate='one_to_one')
    # SW new reg from R14
    d = np.load(PROJECT_ROOT / 'experiments/R1413_sw_D/sw_oof.npz', allow_pickle=True)
    ddf = pd.DataFrame({'logId': d['logId'].astype(str), 'depth': d['depth'],
                        'sw_new': d['sw_reg'].astype(float)})
    ddf['row_idx'] = ddf.groupby('logId').cumcount()
    m['row_idx'] = m.groupby('logId').cumcount()
    m = m.merge(ddf[['logId', 'row_idx', 'sw_new']], on=['logId', 'row_idx'], how='left')
    por_ok = m['new_reg'].notna().values | ~m['POR_valid'].values
    sw_ok = m['sw_new'].notna().values | ~m['SW_valid'].values
    assert por_ok.all(), f"POR alignment failed: {(~por_ok).sum()} valid rows missing"
    assert sw_ok.all(), f"SW alignment failed: {(~sw_ok).sum()} valid rows missing"
    m['new_reg'] = m['new_reg'].fillna(0.0)
    m['sw_new'] = m['sw_new'].fillna(0.0)

    folds = m['fold'].values
    thr = {}
    pred = {}
    # baseline
    for t in TARGETS:
        y = m[f'{t}_y'].values; v = m[f'{t}_valid'].values
        g = m[f'{t}_gate_fus'].values; r = np.clip(m[f'{t}_reg_fus'].values, *VR[t])
        thr[t] = loo_thr(g, r, y, v, folds, t)
        pred[f'base_{t}'] = np.where(g >= thr[t], BOUND[t], r)
    # new POR reg
    por_new = np.clip(m['new_reg'].values, *VR['POR'])
    thr_por_new = loo_thr(m['POR_gate_fus'].values, por_new, m['POR_y'].values,
                          m['POR_valid'].values, folds, 'POR')
    pred['new_POR'] = np.where(m['POR_gate_fus'].values >= thr_por_new, BOUND['POR'], por_new)
    # new SW reg
    sw_new = np.clip(m['sw_new'].values, *VR['SW'])
    thr_sw_new = loo_thr(m['SW_gate_fus'].values, sw_new, m['SW_y'].values,
                         m['SW_valid'].values, folds, 'SW')
    pred['new_SW'] = np.where(m['SW_gate_fus'].values >= thr_sw_new, BOUND['SW'], sw_new)

    def acc(name, t):
        v = m[f'{t}_valid'].values
        return float(off_acc(m[f'{t}_y'].values[v], pred[name][v], t).mean())

    def total(sel):
        return 100 * sum(TW[t] * acc(sel[t], t) for t in TARGETS)

    base = {t: f'base_{t}' for t in TARGETS}
    res = {'baseline_total': total(base)}
    res['por_only'] = total({**base, 'POR': 'new_POR'})
    res['sw_only'] = total({**base, 'SW': 'new_SW'})
    res['both'] = total({'POR': 'new_POR', 'PERM': 'base_PERM', 'SW': 'new_SW'})
    res['por_delta'] = res['por_only'] - res['baseline_total']
    res['sw_delta'] = res['sw_only'] - res['baseline_total']
    res['both_delta'] = res['both'] - res['baseline_total']
    res['acc'] = {t: {'base': acc(f'base_{t}', t)} for t in TARGETS}
    res['acc']['POR']['new'] = acc('new_POR', 'POR')
    res['acc']['SW']['new'] = acc('new_SW', 'SW')
    json.dump(res, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps(res, indent=2))

    if args.submit:
        perform_submit(args, out, m, thr_por_new, thr_sw_new)


def perform_submit(args, out, m, thr_por_new, thr_sw_new):
    import torch  # noqa: F401
    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    cfg = dict(rich_features=True)
    wells = build_base_frame('experiments/E600A_clean_gbm/oof.npz')[1]
    Xtr, lids, cols = build_matrix(wells, 'context', 'POR')
    ytr = m['POR_y'].values
    trm = m['POR_valid'].values & ~m['POR_bnd'].values & np.isfinite(ytr)
    rng = np.random.default_rng(0)
    idx = np.where(trm)[0]
    ids = m['logId'].values[idx]
    per = max(1, 10000 // len(np.unique(ids)))
    sel = np.concatenate([rng.choice(idx[ids == w], size=min(per, (ids == w).sum()), replace=False)
                          for w in np.unique(ids)])
    Xtr = np.nan_to_num(Xtr, nan=0.0)
    fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)  # noqa: E731
    mdl = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device='cuda')
    mdl.fit(Xtr[sel], fwd(ytr[sel]))

    # test features
    from src.preprocessing import prepare_all_wells, load_config
    dcfg = load_config(); dcfg['rich_features'] = True
    tw = prepare_all_wells(PROJECT_ROOT / dcfg['test_dir'], config=dcfg,
                           has_targets=False, cache_dir=PROJECT_ROOT / 'cache' / 'test_wells_rich')
    # build test matrix with same columns
    Xte_all = None
    t_lids, t_deps = [], []
    from tabpfn3_regressor import build_matrix as bm
    Xte, tl, tcols = bm(tw, 'context', 'POR')
    # reindex to train cols
    colmap = {c: i for i, c in enumerate(tcols)}
    Xte2 = np.zeros((Xte.shape[0], len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in colmap:
            Xte2[:, j] = Xte[:, colmap[c]]
    Xte2 = np.nan_to_num(Xte2, nan=0.0)
    inv = lambda z: np.exp(z) - 0.01  # noqa: E731
    por_test = np.clip(inv(mdl.predict(Xte2)), 0, 30)

    gtr = np.load(PROJECT_ROOT / GBM_TEST, allow_pickle=True)
    ntr = np.load(PROJECT_ROOT / NN_TEST, allow_pickle=True)
    str_ = np.load(PROJECT_ROOT / 'experiments/R1413_sw_D/sw_test.npz', allow_pickle=True)
    assert (gtr['logId'] == ntr['logId']).all() and np.allclose(gtr['depth'], ntr['depth'])
    assert (str_['logId'] == gtr['logId']).all() and np.allclose(str_['depth'], gtr['depth'])
    thp = float(np.median(thr_por_new)); ths = float(np.median(thr_sw_new))
    gate_por = W_GBM * gtr['POR_gate'] + (1 - W_GBM) * ntr['POR_gate']
    final_por = np.where(gate_por >= thp, BOUND['POR'], por_test)
    gate_perm = W_GBM * gtr['PERM_gate'] + (1 - W_GBM) * ntr['PERM_gate']
    reg_perm = np.clip(fuse_reg('PERM', gtr['PERM_reg'], ntr['PERM_reg'], W_GBM), *VR['PERM'])
    thperm = 0.435
    final_perm = np.where(gate_perm >= thperm, BOUND['PERM'], reg_perm)
    gate_sw = W_GBM * gtr['SW_gate'] + (1 - W_GBM) * ntr['SW_gate']
    sw_test = np.clip(str_['sw_reg'].astype(float), *VR['SW'])
    final_sw = np.where(gate_sw >= ths, BOUND['SW'], sw_test)

    lids_t = gtr['logId']; dep_t = gtr['depth']
    data = []
    for lid in sorted(set(lids_t)):
        i = np.where(lids_t == lid)[0]
        data.append({'logId': str(lid), 'predictions': [
            {'depth': float(dep_t[j]), 'POR': float(final_por[j]),
             'PERM': float(final_perm[j]), 'SW': float(final_sw[j])} for j in i]})
    obj = {'modelId': '', 'modelName': 'RPPWLC_tabpfnPOR_swTimeMoE', 'version': '1.0',
           'resultData': data}
    sp = PROJECT_ROOT / args.submit
    sp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(sp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    with zipfile.ZipFile(sp.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(sp, sp.name)
    print(f"saved submission {sp} (+zip) wells={len(data)}")


if __name__ == '__main__':
    main()
