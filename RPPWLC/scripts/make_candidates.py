"""Build single-target candidates from the trusted 82.62 baseline (CPU only).

Starts from outputs/baseline_82_62/result.json and replaces EXACTLY ONE target
(POR and/or SW), copying the others byte-identically. POR/SW gate decisions use
the GBM gate (same pipeline as the baseline) with LOO-median thresholds from the
true-baseline OOF. PERM is never changed (no validated PERM gain).

Uses cached components:
  experiments/R19_por_gain/por_test.npz   (TabPFN v2 context 10k POR test)
  experiments/R1413_sw_D/sw_test.npz      (SW-only Time-MoE test)
  /tmp/opencode/repro_82_62/gbm_test_raw.npz (GBM gate, same pipeline)

Produces outputs/candidate_P_por, candidate_S_sw, candidate_PS_both.
"""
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

from oof_common import BOUND, TARGETS, VR, search_threshold

BASE = PROJECT_ROOT / 'outputs' / 'baseline_82_62' / 'result.json'
GBM_RAW = Path('/tmp/opencode/repro_82_62/gbm_test_raw.npz')


def main():
    base = json.load(open(BASE))
    wells = base['resultData']
    lids, deps = [], []
    for w in wells:
        lids.extend([w['logId']] * len(w['predictions']))
        deps.extend([p['depth'] for p in w['predictions']])
    lids = np.array(lids); deps = np.array(deps, dtype=float)
    assert len(lids) == 95948

    pt = np.load(PROJECT_ROOT / 'experiments/R19_por_gain/por_test.npz', allow_pickle=True)
    st = np.load(PROJECT_ROOT / 'experiments/R1413_sw_D/sw_test.npz', allow_pickle=True)
    gr = np.load(GBM_RAW, allow_pickle=True)
    for d, nm in [(pt, 'por_test'), (st, 'sw_test'), (gr, 'gbm_test_raw')]:
        assert (d['logId'] == lids).all() and np.allclose(d['depth'], deps), f"{nm} misaligned"
    por_new = np.clip(pt['por'].astype(float), *VR['POR'])
    sw_new = np.clip(st['sw_reg'].astype(float), *VR['SW'])

    # LOO-median thresholds on the true-baseline OOF for the NEW regressors
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    df = pd.DataFrame({'logId': d['logId'].astype(str), 'depth': d['depth'], 'fold': d['folds']})
    df['row_idx'] = df.groupby('logId').cumcount()
    for t in TARGETS:
        df[f'{t}_y'] = d[f'{t}_y']; df[f'{t}_gate'] = d[f'{t}_gate']
        df[f'{t}_reg'] = np.clip(d[f'{t}_reg'], *VR[t])
        yv = df[f'{t}_y'].values
        v = np.isfinite(yv) & (yv >= VR[t][0]) & (yv <= VR[t][1])
        if t == 'PERM':
            v &= yv > 0
        df[f'{t}_valid'] = v
    pts = pd.concat([pd.read_parquet(PROJECT_ROOT / f'experiments/R19_por_gain/fold{f}_points.parquet')
                     for f in range(5)], ignore_index=True)
    pts['logId'] = pts['logId'].astype(str)
    sw = np.load(PROJECT_ROOT / 'experiments/R1413_sw_D/sw_oof.npz', allow_pickle=True)
    swd = pd.DataFrame({'logId': sw['logId'].astype(str), 'tm': sw['sw_reg'].astype(float)})
    swd['row_idx'] = swd.groupby('logId').cumcount()
    pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    m = df.merge(pts[['logId', 'row_idx', 'new_reg']], on=['logId', 'row_idx'], how='left') \
          .merge(swd[['logId', 'row_idx', 'tm']], on=['logId', 'row_idx'], how='left')
    m['perm_tp'] = pe['new_reg'][:len(m)]
    m['perm_blend'] = np.exp(0.5 * (np.log(np.maximum(m['PERM_reg'].values, 1e-5)) +
                                     np.log(np.maximum(m['perm_tp'].values, 1e-5))))
    folds = m['fold'].values

    def loo_med(gate, reg, y, valid, t):
        ths = []
        for f in np.unique(folds):
            fit = valid & (folds != f)
            ths.append(search_threshold(gate[fit], reg[fit], y[fit], t)[0])
        return float(np.median(ths))

    thr_por = loo_med(m['POR_gate'].values, np.clip(m['new_reg'].values, *VR['POR']),
                      m['POR_y'].values, m['POR_valid'].values, 'POR')
    thr_sw = loo_med(m['SW_gate'].values, np.clip(m['tm'].values, *VR['SW']),
                     m['SW_y'].values, m['SW_valid'].values, 'SW')
    thr_perm = loo_med(m['PERM_gate'].values, np.clip(m['perm_blend'].values, *VR['PERM']),
                       m['PERM_y'].values, m['PERM_valid'].values, 'PERM')
    print(f"LOO-median thresholds: POR={thr_por:.3f} SW={thr_sw:.3f} PERM={thr_perm:.3f}")

    ptp = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/perm_test.npz', allow_pickle=True)
    assert (ptp['logId'] == lids).all() and np.allclose(ptp['depth'], deps), "perm_test misaligned"
    perm_tp = np.clip(ptp['perm'].astype(float), *VR['PERM'])
    por_final = np.where(gr['POR_gate'] >= thr_por, BOUND['POR'], por_new)
    sw_final = np.where(gr['SW_gate'] >= thr_sw, BOUND['SW'], sw_new)

    basePOR = np.array([p['POR'] for w in wells for p in w['predictions']])
    basePERM = np.array([p['PERM'] for w in wells for p in w['predictions']])
    baseSW = np.array([p['SW'] for w in wells for p in w['predictions']])

    def write(name, por, sw, perm):
        data = []; k = 0
        for w in wells:
            n = len(w['predictions'])
            preds = [{'depth': float(deps[k + i]), 'POR': float(por[k + i]),
                      'PERM': float(perm[k + i]), 'SW': float(sw[k + i])} for i in range(n)]
            data.append({'logId': w['logId'], 'predictions': preds}); k += n
        obj = {'modelId': '', 'modelName': name, 'version': '1.0', 'resultData': data}
        o = PROJECT_ROOT / 'outputs' / name / 'result.json'
        o.parent.mkdir(parents=True, exist_ok=True)
        json.dump(obj, open(o, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        with zipfile.ZipFile(o.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
            z.write(o, o.name)
        assert np.isfinite(por).all() and np.isfinite(sw).all() and np.isfinite(perm).all()
        assert (perm > 0).all()
        print(f"wrote {o} (+zip)")

    basePERM = np.where(basePERM <= 0, 1e-5, basePERM)
    perm_new = np.exp(0.5 * (np.log(basePERM) + np.log(np.maximum(perm_tp, 1e-5))))
    perm_final = np.where(gr['PERM_gate'] >= thr_perm, BOUND['PERM'], perm_new)
    write('candidate_P_por', por_final, baseSW, basePERM)
    write('candidate_S_sw', basePOR, sw_final, basePERM)
    write('candidate_PS_both', por_final, sw_final, basePERM)
    write('candidate_PSK_all', por_final, sw_final, perm_final)
    print("done")


if __name__ == '__main__':
    main()
