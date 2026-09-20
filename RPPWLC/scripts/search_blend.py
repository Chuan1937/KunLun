"""Fast per-target blend search: singles -> pairwise (best + others) -> limited triple.

Threshold sweep uses step 0.02 for speed. Prints progress per target.
"""
import itertools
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
from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold

d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
folds = d['folds']
ids = pd.Series(d['logId'].astype(str))
idx = pd.MultiIndex.from_arrays([ids.values, ids.groupby(ids).cumcount().values], names=['logId', 'ri'])


def ser(rel, key):
    a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
    arr = a[key] if key in a else a['sw_reg']
    if 'logId' not in a:
        return np.asarray(arr, float)
    df = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
    df['ri'] = df.groupby('logId').cumcount()
    return df.set_index(['logId', 'ri'])['v'].reindex(idx).values


Y = {t: np.asarray(d[f'{t}_y'], float) for t in TARGETS}
G = {t: np.asarray(d[f'{t}_gate'], float) for t in TARGETS}
B = {t: np.clip(d[f'{t}_reg'], *VR[t]) for t in TARGETS}
Lf = {'POR': lambda z: np.log(np.maximum(z, 0) + 0.01), 'SW': lambda z: np.log(np.maximum(z, 0) + 1.0),
      'PERM': lambda z: np.log10(np.maximum(z, 1e-5))}
If = {'POR': lambda z: np.exp(z) - 0.01, 'SW': lambda z: np.exp(z) - 1.0, 'PERM': lambda z: 10 ** z}
_POR_SEEDS = [ser(f'experiments/R28b_longctx_por/oof.npz', 'new_reg'),
              ser('experiments/R34_tta_por/oof.npz', 'new_reg'),
              ser('experiments/R36_seed2_por/oof.npz', 'new_reg'),
              ser('experiments/R36_seed3_por/oof.npz', 'new_reg')]
_SW_SEEDS = [ser('experiments/R28b_longctx_sw/oof.npz', 'new_reg'),
             ser('experiments/R34_tta_sw/oof.npz', 'new_reg'),
             ser('experiments/R36_seed2_sw/oof.npz', 'new_reg'),
             ser('experiments/R36_seed3_sw/oof.npz', 'new_reg')]
def _avg_log(t, arrs):
    return If[t](np.mean([Lf[t](np.asarray(a, float)) for a in arrs], axis=0))
POR_SAVG = _avg_log('POR', _POR_SEEDS)
SW_SAVG = _avg_log('SW', _SW_SEEDS)
C = {
    'POR': {'base': B['POR'], 'tabm': ser('experiments/R44_tabm/POR_oof.npz','reg'), 'lgbm': ser('experiments/R41_altreg/POR_lgbm.npz','reg'), 'cat': ser('experiments/R41_altreg/POR_cat.npz','reg'), 'savg': POR_SAVG, 'ext50': ser('experiments/R28_s2_multiscale_por/oof.npz', 'new_reg'),
            'ext100': ser('experiments/R28b_longctx_por/oof.npz', 'new_reg'),
            'ext200': ser('experiments/R28c_200m_por/oof.npz', 'new_reg'),
            'ext4': ser('experiments/R33_ext4_por/oof.npz', 'new_reg'),
            'tta': ser('experiments/R34_tta_por/oof.npz', 'new_reg')},
    'SW': {'base': B['SW'], 'tabm': ser('experiments/R44_tabm/SW_oof.npz','reg'), 'lgbm': ser('experiments/R41_altreg/SW_lgbm.npz','reg'), 'cat': ser('experiments/R41_altreg/SW_cat.npz','reg'), 'savg': SW_SAVG, 'tm26': ser('experiments/R1413_sw_D/sw_oof.npz', 'sw_reg'),
           'tm77': ser('experiments/R26_sw_seed777/sw_oof.npz', 'sw_reg'),
           'ext50': ser('experiments/R28_s2_multiscale_sw/oof.npz', 'new_reg'),
           'ext100': ser('experiments/R28b_longctx_sw/oof.npz', 'new_reg'),
           'ext200': ser('experiments/R28c_200m_sw/oof.npz', 'new_reg'),
           'ext4': ser('experiments/R33_ext4_sw/oof.npz', 'new_reg'),
           'tta': ser('experiments/R34_tta_sw/oof.npz', 'new_reg'),
           'tm42': ser('experiments/R37_sw_seed42/sw_oof.npz', 'sw_reg'),
           'tm123': ser('experiments/R37_sw_seed123/sw_oof.npz', 'sw_reg'),
           'tm2024': ser('experiments/R37_sw_seed2024/sw_oof.npz', 'sw_reg'),
           'tmavg': _avg_log('SW', [ser('experiments/R1413_sw_D/sw_oof.npz', 'sw_reg'),
                                    ser('experiments/R26_sw_seed777/sw_oof.npz', 'sw_reg'),
                                    ser('experiments/R37_sw_seed42/sw_oof.npz', 'sw_reg'),
                                    ser('experiments/R37_sw_seed123/sw_oof.npz', 'sw_reg'),
                                    ser('experiments/R37_sw_seed2024/sw_oof.npz', 'sw_reg')])},
    'PERM': {'base': B['PERM'], 'tp': ser('experiments/R24_tabpfn_perm/oof.npz', 'new_reg')},
}
TH = {}
for f in np.unique(folds):
    TH[f] = None


def loo(t, r):
    y = Y[t]; v = np.isfinite(y) & (y >= VR[t][0]) & (y <= VR[t][1])
    if t == 'PERM':
        v &= y > 0
    r = np.clip(r, *VR[t]); th = {}
    for f in np.unique(folds):
        fit = v & (folds != f)
        th[f] = search_threshold(G[t][fit], r[fit], y[fit], t, step=0.02)[0]
    thr = np.array([th[f] for f in folds]); p = np.where(G[t] >= thr, BOUND[t], r)
    return float(off_acc(y[v], p[v], t).mean())


def mix(t, comp):
    z = sum(w * Lf[t](np.asarray(C[t][k], float)) for k, w in comp.items())
    z = If[t](z)
    return np.where(np.isfinite(z), z, B[t] if 'base' not in comp else C[t]['base'])


out = {}
total = 0.0
for t in TARGETS:
    keys = list(C[t])
    sc = {k: loo(t, C[t][k]) for k in keys}
    best_k = max(sc, key=sc.get)
    print(f"[{t}] singles " + " ".join(f"{k}={v:.4f}" for k, v in sorted(sc.items(), key=lambda x: -x[1])), flush=True)
    best = (sc[best_k], {best_k: 1.0})
    for k in keys:  # pairwise best + other
        if k == best_k:
            continue
        for w in np.arange(0.1, 1.0, 0.1):
            a = loo(t, mix(t, {best_k: 1 - w, k: w}))
            if a > best[0]:
                best = (a, {best_k: round(1 - w, 2), k: round(w, 2)})
    # add third around best pair
    if len(best[1]) == 2:
        pair = best[1]
        for k in keys:
            if k in pair:
                continue
            for w in [0.1, 0.2, 0.3, 0.4]:
                comp = {kk: vv * (1 - w) for kk, vv in pair.items()}
                comp[k] = w
                a = loo(t, mix(t, comp))
                if a > best[0]:
                    best = (a, {kk: round(vv, 2) for kk, vv in comp.items()})
    out[t] = {'acc': best[0], 'weights': best[1]}
    total += TW[t] * best[0]
    print(f"[{t}] best={best[0]:.4f} {best[1]}", flush=True)
print(f"TOTAL={100*total:.4f} delta={100*total-80.2078:+.4f}")
json.dump({'chosen': out, 'total': 100 * total, 'delta': 100 * total - 80.2078},
          open(PROJECT_ROOT / 'experiments/R35_blend.json', 'w'), indent=2, default=float)
