"""Build candidate S2c: variance-reduced multi-seed ensemble from the 82.62 baseline.

POR = TabPFN v2 [0.5..100] m                     (same as S2b)
SW  = 0.7*mean_log10(TimeMoE seeds 26/42/123/2024) + 0.3*TabPFN[0.5..100m]
PERM= 0.4*GBM + 0.6*TabPFN
Gate = GBM gate; LOO-median thresholds from R23 OOF.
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
Lsw = lambda z: np.log(np.maximum(z, 0) + 1.0)     # noqa: E731
Lp = lambda z: np.log10(np.maximum(z, 1e-5))       # noqa: E731
TM_OOF = ['experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
          'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']
TM_TEST = ['experiments/R1413_sw_D/sw_test.npz', 'experiments/R37_sw_seed42/sw_test.npz',
           'experiments/R37_sw_seed123/sw_test.npz', 'experiments/R37_sw_seed2024/sw_test.npz']


def main():
    base = json.load(open(BASE)); wells = base['resultData']
    lids, deps = [], []
    for w in wells:
        lids.extend([w['logId']] * len(w['predictions'])); deps.extend([p['depth'] for p in w['predictions']])
    lids = np.array(lids); deps = np.array(deps, float)
    gr = np.load(GBM_RAW, allow_pickle=True)
    assert (gr['logId'] == lids).all() and np.allclose(gr['depth'], deps)

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)}); bdf['ri'] = bdf.groupby('logId').cumcount()

    def swcomp(rel):
        a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
        x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': a['sw_reg'].astype(float)})
        x['ri'] = x.groupby('logId').cumcount()
        return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values
    tm_oof = np.mean([Lsw(np.clip(swcomp(r), *VR['SW'])) for r in TM_OOF], axis=0)
    s28b = np.load(PROJECT_ROOT / 'experiments/R28b_longctx_sw/oof.npz', allow_pickle=True)
    sw_100 = s28b['new_reg'][:len(bdf)].astype(float)
    sw_oof = np.exp(0.7 * tm_oof + 0.3 * Lsw(np.clip(sw_100, *VR['SW']))) - 1.0
    # relative sanity
    def loo_med(t, gate, reg, y, v):
        ths = []
        for f in np.unique(folds):
            fit = v & (folds != f)
            ths.append(search_threshold(gate[fit], np.clip(reg[fit], *VR[t]), y[fit], t)[0])
        return float(np.median(ths))
    ysw = d['SW_y'].astype(float); vsw = np.isfinite(ysw) & (ysw >= 0) & (ysw <= 100)
    thr_sw = loo_med('SW', d['SW_gate'], sw_oof, ysw, vsw)

    p28b = np.load(PROJECT_ROOT / 'experiments/R28b_longctx_por/oof.npz', allow_pickle=True)
    por_oof = p28b['new_reg'][:len(bdf)].astype(float)
    ypor = d['POR_y'].astype(float); vpor = np.isfinite(ypor) & (ypor >= 0) & (ypor <= 30)
    thr_por = loo_med('POR', d['POR_gate'], por_oof, ypor, vpor)
    pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    perm_oof = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'], *VR['PERM'])) + 0.6 * Lp(pe['new_reg'][:len(bdf)].astype(float)))
    yperm = d['PERM_y'].astype(float); vperm = np.isfinite(yperm) & (yperm > 0) & (yperm <= 500)
    thr_perm = loo_med('PERM', d['PERM_gate'], perm_oof, yperm, vperm)
    print(f"thr POR={thr_por:.3f} SW={thr_sw:.3f} PERM={thr_perm:.3f}")

    # ---- test side ----
    tm_t = np.mean([Lsw(np.clip(np.load(PROJECT_ROOT / r, allow_pickle=True)['sw_reg'].astype(float), *VR['SW']))
                    for r in TM_TEST], axis=0)
    st100 = np.load(PROJECT_ROOT / 'experiments/R28b_longctx_sw/_test.npz', allow_pickle=True)
    sw_t = np.exp(0.7 * tm_t + 0.3 * Lsw(np.clip(st100['SW'].astype(float), *VR['SW']))) - 1.0
    pt = np.load(PROJECT_ROOT / 'experiments/R28b_longctx_por/_test.npz', allow_pickle=True)
    por_t = np.clip(pt['POR'].astype(float), *VR['POR'])
    pm = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/perm_test.npz', allow_pickle=True)
    perm_t = 10 ** (0.4 * Lp(np.clip(gr['PERM_reg'], *VR['PERM'])) + 0.6 * Lp(np.clip(pm['perm'].astype(float), *VR['PERM'])))
    por_f = np.where(gr['POR_gate'] >= thr_por, BOUND['POR'], por_t)
    sw_f = np.where(gr['SW_gate'] >= thr_sw, BOUND['SW'], sw_t)
    perm_f = np.where(gr['PERM_gate'] >= thr_perm, BOUND['PERM'], perm_t)

    data = []; k = 0
    for w in wells:
        n = len(w['predictions'])
        preds = [{'depth': float(deps[k + i]), 'POR': float(por_f[k + i]),
                  'PERM': float(perm_f[k + i]), 'SW': float(sw_f[k + i])} for i in range(n)]
        data.append({'logId': w['logId'], 'predictions': preds}); k += n
    obj = {'modelId': '', 'modelName': 'RPPWLC_s2c_seedavg', 'version': '1.0', 'resultData': data}
    o = PROJECT_ROOT / 'outputs' / 'candidate_S2c' / 'result.json'
    o.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(o, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    with zipfile.ZipFile(o.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(o, o.name)
    assert np.isfinite(por_f).all() and np.isfinite(sw_f).all() and np.isfinite(perm_f).all()
    assert (perm_f > 0).all()
    print(f"wrote {o} (+zip)")


if __name__ == '__main__':
    main()
