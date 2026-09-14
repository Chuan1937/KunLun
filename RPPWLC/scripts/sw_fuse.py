"""Fuse the SW-only Time-MoE (arm D) into the frozen ensemble, evaluate OOF,
and write a candidate submission (SW component swapped only).

Usage:
    python scripts/sw_fuse.py --exp R1413_sw_D --out experiments/R1413_sw_D \
        --submit outputs/candidate_r14_sw/result.json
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
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold

W_GBM = 0.65
GBM_TEST = 'experiments/E600A_clean_gbm/gbm_test_raw.npz'
NN_TEST = 'experiments/E501T_rich_norm_uformer/nn_test_raw.npz'


def fuse_reg(t, a, b, w):
    if t == 'PERM':
        return 10 ** (w * np.log10(np.maximum(a, 1e-6)) +
                      (1 - w) * np.log10(np.maximum(b, 1e-6)))
    dd = 0.01 if t == 'POR' else 1.0
    return np.exp(w * np.log(np.maximum(a, 0) + dd) +
                  (1 - w) * np.log(np.maximum(b, 0) + dd)) - dd


def loo_thr(gate, reg, y, valid, folds, t):
    thrs = {}
    for f in np.unique(folds):
        fit = valid & (folds != f)
        thrs[f] = search_threshold(gate[fit], reg[fit], y[fit], t)[0]
    return np.array([thrs[f] for f in folds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='R1413_sw_D')
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    ap.add_argument('--out', default='experiments/R1413_sw_D')
    ap.add_argument('--submit', default='')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out

    sb = pd.read_parquet(PROJECT_ROOT / args.base_dir / 'selector_base.parquet')
    d = np.load(PROJECT_ROOT / 'experiments' / args.exp / 'sw_oof.npz', allow_pickle=True)
    ddf = pd.DataFrame({'logId': d['logId'].astype(str), 'depth': d['depth'],
                        'sw_new': d['sw_reg'].astype(float)})
    ddf['ri'] = ddf.groupby('logId').cumcount()
    sb2 = sb.copy(); sb2['logId'] = sb2['logId'].astype(str)
    sb2['ri'] = sb2.groupby('logId').cumcount()
    m = sb2.merge(ddf[['logId', 'ri', 'sw_new']], on=['logId', 'ri'], how='left')
    assert m['sw_new'].notna().all(), "SW OOF alignment failed"
    assert len(m) == len(sb), f"row mismatch {len(m)} vs {len(sb)}"

    folds = m['fold'].values
    res = {}
    # baseline SW
    swv = m['SW_valid'].values; swy = m['SW_y'].values; swb = m['SW_bnd'].values
    gate_sw = m['SW_gate_fus'].values
    base_sw = np.clip(m['SW_reg_fus'].values, *VR['SW'])
    new_sw = np.clip(m['sw_new'].values, *VR['SW'])
    nb = swv & ~swb
    res['sw_nb_baseline'] = float(off_acc(swy[nb], base_sw[nb], 'SW').mean())
    res['sw_nb_new'] = float(off_acc(swy[nb], new_sw[nb], 'SW').mean())
    res['sw_nb_delta'] = res['sw_nb_new'] - res['sw_nb_baseline']

    thr = {}
    pred = {}
    for t in TARGETS:
        y = m[f'{t}_y'].values; v = m[f'{t}_valid'].values; g = m[f'{t}_gate_fus'].values
        r = np.clip(m[f'{t}_reg_fus'].values, *VR[t])
        thr[t] = loo_thr(g, r, y, v, folds, t)
        pred[t] = np.where(g >= thr[t], BOUND[t], r)
    # SW new
    thr_new = loo_thr(gate_sw, new_sw, swy, swv, folds, 'SW')
    pred_new = dict(pred)
    pred_new['SW'] = np.where(gate_sw >= thr_new, BOUND['SW'], new_sw)

    def total(preds):
        return 100 * sum(TW[t] * float(off_acc(m[f'{t}_y'].values[m[f'{t}_valid'].values],
                                               preds[t][m[f'{t}_valid'].values], t).mean())
                         for t in TARGETS)
    res['total_baseline'] = total(pred)
    res['total_new_sw'] = total(pred_new)
    res['total_delta'] = res['total_new_sw'] - res['total_baseline']
    res['thresholds_baseline'] = {t: float(thr[t][0]) for t in TARGETS}
    res['thresholds_new_sw'] = {t: float(thr_new[0]) for t in TARGETS}
    # per-well SW delta
    pw = []
    lids = m['logId'].values
    for w in np.unique(lids):
        wm = (lids == w) & nb
        if wm.sum():
            pw.append({'logId': w, 'n_nb': int(wm.sum()),
                       'base': float(off_acc(swy[wm], base_sw[wm], 'SW').mean()),
                       'new': float(off_acc(swy[wm], new_sw[wm], 'SW').mean())})
    pwdf = pd.DataFrame(pw); pwdf['delta'] = pwdf['new'] - pwdf['base']
    pwdf.to_csv(out / 'sw_fuse_per_well.csv', index=False)
    res['per_well_positive'] = int((pwdf['delta'] > 0).sum())
    res['per_well_negative'] = int((pwdf['delta'] < 0).sum())
    res['per_well_mean_delta'] = float(pwdf['delta'].mean())
    json.dump(res, open(out / 'sw_fuse_metrics.json', 'w'), indent=2)
    print(json.dumps(res, indent=2))

    if args.submit:
        gtr = np.load(PROJECT_ROOT / GBM_TEST, allow_pickle=True)
        ntr = np.load(PROJECT_ROOT / NN_TEST, allow_pickle=True)
        str_ = np.load(PROJECT_ROOT / 'experiments' / args.exp / 'sw_test.npz',
                       allow_pickle=True)
        assert (gtr['logId'] == ntr['logId']).all() and np.allclose(gtr['depth'], ntr['depth'])
        assert (str_['logId'] == gtr['logId']).all() and np.allclose(str_['depth'], gtr['depth'])
        final = {}
        for t in TARGETS:
            gate = W_GBM * gtr[f'{t}_gate'] + (1 - W_GBM) * ntr[f'{t}_gate']
            if t == 'SW':
                reg = np.clip(str_['sw_reg'].astype(float), *VR[t])
                th = float(np.median(thr_new))
            else:
                reg = np.clip(fuse_reg(t, gtr[f'{t}_reg'], ntr[f'{t}_reg'], W_GBM), *VR[t])
                th = float(np.median(thr[t]))
            p = reg.copy(); p[gate >= th] = BOUND[t]
            final[t] = np.clip(p, *VR[t])
        lids_t = gtr['logId']; dep_t = gtr['depth']
        data = []
        for lid in sorted(set(lids_t)):
            idx = np.where(lids_t == lid)[0]
            data.append({'logId': str(lid), 'predictions': [
                {'depth': float(dep_t[i]), 'POR': float(final['POR'][i]),
                 'PERM': float(final['PERM'][i]), 'SW': float(final['SW'][i])}
                for i in idx]})
        obj = {'modelId': '', 'modelName': 'RPPWLC_fusion_SWtimemoeD', 'version': '1.0',
               'resultData': data}
        sp = PROJECT_ROOT / args.submit
        sp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(obj, open(sp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        with zipfile.ZipFile(sp.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
            z.write(sp, sp.name)
        print(f"saved submission {sp} (+zip) wells={len(data)}")


if __name__ == '__main__':
    main()
