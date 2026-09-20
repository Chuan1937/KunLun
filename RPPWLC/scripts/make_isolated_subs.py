"""Build single-target isolation submissions from the trusted 82.62 baseline.

Each submission replaces exactly ONE target with the new model(s) and keeps the
other two byte-identical to the baseline, to isolate which swap transfers.
"""
import json
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')
from src.preprocessing import load_config  # noqa: F401

BASE = PROJECT_ROOT / 'outputs' / 'archive' / 'baseline_82_62' / 'result.json'
GBM_RAW = Path('/tmp/opencode/repro_82_62/gbm_test_raw.npz')
A = PROJECT_ROOT / 'experiments'
BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0.0, 30.0], 'PERM': [0.001, 500.0], 'SW': [0.0, 100.0]}
THR = {'POR': 0.185, 'PERM': 0.380, 'SW': 0.100}
Lsw = lambda z: np.log(np.maximum(z, 0.0) + 1.0)   # noqa: E731
Lp = lambda z: np.log10(np.maximum(z, 1e-5))       # noqa: E731


def main():
    base = json.load(open(BASE)); wells = base['resultData']
    lids, deps = [], []
    for w in wells:
        lids.extend([w['logId']] * len(w['predictions'])); deps.extend([p['depth'] for p in w['predictions']])
    lids = np.array(lids); deps = np.array(deps, float)
    base_t = {t: np.array([p[t] for w in wells for p in w['predictions']], float) for t in ['POR', 'PERM', 'SW']}
    gr = np.load(GBM_RAW, allow_pickle=True)
    assert (gr['logId'] == lids).all() and np.allclose(gr['depth'], deps)

    por_paths = ['experiments/R28b_longctx_por/_test.npz'] + \
                [f'experiments/R45_tta_test/POR_seed{s}_test.npz' for s in (1, 2, 3)]
    por = np.mean([np.clip(np.load(PROJECT_ROOT / p, allow_pickle=True)['POR'].astype(float), *VR['POR'])
                   for p in por_paths], axis=0)
    sw_tp = np.mean([Lsw(np.clip(np.load(PROJECT_ROOT / ('experiments/R45_tta_test/SW_seed%d_test.npz' % s if s else 'experiments/R28b_longctx_sw/_test.npz'), allow_pickle=True)['SW'].astype(float), *VR['SW'])) for s in range(4)], axis=0)
    sw_tm = np.mean([Lsw(np.clip(np.load(PROJECT_ROOT / p, allow_pickle=True)['sw_reg'].astype(float), *VR['SW'])) for p in
                     ['experiments/R1413_sw_D/sw_test.npz', 'experiments/R37_sw_seed42/sw_test.npz',
                      'experiments/R37_sw_seed123/sw_test.npz', 'experiments/R37_sw_seed2024/sw_test.npz']], axis=0)
    sw = np.exp(0.7 * sw_tm + 0.3 * sw_tp) - 1.0
    perm_tp = np.clip(np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/perm_test.npz', allow_pickle=True)['perm'].astype(float), *VR['PERM'])
    perm = 10 ** (0.4 * Lp(np.clip(gr['PERM_reg'], *VR['PERM'])) + 0.6 * Lp(perm_tp))
    por_g = np.where(gr['POR_gate'] >= THR['POR'], BOUND['POR'], por)
    sw_g = np.where(gr['SW_gate'] >= THR['SW'], BOUND['SW'], sw)
    perm_g = np.where(gr['PERM_gate'] >= THR['PERM'], BOUND['PERM'], perm)

    variants = {
        '04_por_tabpfn_only': ('POR', por_g),
        '05_sw_timemoe_only': ('SW', sw_g),
        '06_perm_tabpfn_only': ('PERM', perm_g),
    }
    for name, (target, new) in variants.items():
        cols = {'POR': base_t['POR'].copy(), 'PERM': base_t['PERM'].copy(), 'SW': base_t['SW'].copy()}
        cols[target] = new
        data = []; k = 0
        for w in wells:
            n = len(w['predictions'])
            preds = [{'depth': float(deps[k + i]), 'POR': float(cols['POR'][k + i]),
                      'PERM': float(cols['PERM'][k + i]), 'SW': float(cols['SW'][k + i])} for i in range(n)]
            data.append({'logId': w['logId'], 'predictions': preds}); k += n
        obj = {'modelId': '', 'modelName': f'RPPWLC_{name}', 'version': '1.0', 'resultData': data}
        d = PROJECT_ROOT / 'outputs' / 'submissions' / name; d.mkdir(parents=True, exist_ok=True)
        o = d / 'result.json'
        json.dump(obj, open(o, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        with zipfile.ZipFile(d / 'result.zip', 'w', zipfile.ZIP_DEFLATED) as z:
            z.write(o, 'result.json')
        chg = float((cols[target] != base_t[target]).mean())
        print(f"{name}: replaced {target}, {chg*100:.1f}% values changed")


if __name__ == '__main__':
    main()
