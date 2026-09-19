"""Greedy forward component selection per target (gated OOF total vs true baseline).

All components are aligned by (logId, within-well row index) against the R23
baseline and blended in the target's log space. Greedy: repeatedly add the
component/weight that most improves the gated official accuracy (LOO thresholds).
"""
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


def series_from_npz(rel, arrkey, name):
    a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
    arr = a[arrkey] if arrkey in a else a['sw_reg']
    df = pd.DataFrame({'logId': a['logId'].astype(str), name: np.asarray(arr, float)})
    df['ri'] = df.groupby('logId').cumcount()
    return df.set_index(['logId', 'ri'])[name]


def main():
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    idx = pd.MultiIndex.from_arrays(
        [pd.Series(d['logId'].astype(str)).values,
         pd.Series(d['logId'].astype(str)).groupby(pd.Series(d['logId'].astype(str))).cumcount().values],
        names=['logId', 'ri'])
    base = {}
    for t in TARGETS:
        base[f'{t}_y'] = np.asarray(d[f'{t}_y'], float)
        base[f'{t}_gate'] = np.asarray(d[f'{t}_gate'], float)
        base[f'{t}_base'] = np.clip(d[f'{t}_reg'], *VR[t])
        y = base[f'{t}_y']
        v = np.isfinite(y) & (y >= VR[t][0]) & (y <= VR[t][1])
        if t == 'PERM':
            v &= y > 0
        base[f'{t}_valid'] = v
        base[f'{t}_bnd'] = np.isclose(y, BOUND[t]) & v

    comps = {}
    # POR
    for nm, rel in [('ext50', 'experiments/R28_s2_multiscale_por/oof.npz'),
                    ('ext100', 'experiments/R28b_longctx_por/oof.npz'),
                    ('ext200', 'experiments/R28c_200m_por/oof.npz'),
                    ('ext4', 'experiments/R33_ext4_por/oof.npz'),
                    ('tta', 'experiments/R34_tta_por/oof.npz')]:
        comps[f'POR_{nm}'] = series_from_npz(rel, 'new_reg', f'POR_{nm}').reindex(idx).values
    pts = pd.concat([pd.read_parquet(PROJECT_ROOT / f'experiments/R19_por_gain/fold{f}_points.parquet')
                     for f in range(5)], ignore_index=True)
    pidx = pd.MultiIndex.from_arrays([pts['logId'].astype(str).values, pts['row_idx'].values],
                                     names=['logId', 'ri'])
    comps['POR_tp8'] = pd.Series(pts['new_reg'].values, index=pidx).reindex(idx).values
    # SW
    for nm, rel in [('tm26', 'experiments/R1413_sw_D/sw_oof.npz'),
                    ('tm77', 'experiments/R26_sw_seed777/sw_oof.npz'),
                    ('ext50', 'experiments/R28_s2_multiscale_sw/oof.npz'),
                    ('ext100', 'experiments/R28b_longctx_sw/oof.npz'),
                    ('ext200', 'experiments/R28c_200m_sw/oof.npz'),
                    ('ext4', 'experiments/R33_ext4_sw/oof.npz'),
                    ('tta', 'experiments/R34_tta_sw/oof.npz')]:
        comps[f'SW_{nm}'] = series_from_npz(rel, 'new_reg', f'SW_{nm}').reindex(idx).values
    # PERM
    pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    comps['PERM_tp'] = series_from_npz('experiments/R24_tabpfn_perm/oof.npz', 'new_reg', 'PERM_tp').reindex(idx).values

    Lf = {'POR': lambda z: np.log(np.maximum(z, 0) + 0.01),
          'SW': lambda z: np.log(np.maximum(z, 0) + 1.0),
          'PERM': lambda z: np.log10(np.maximum(z, 1e-5))}
    If = {'POR': lambda z: np.exp(z) - 0.01, 'SW': lambda z: np.exp(z) - 1.0,
          'PERM': lambda z: 10 ** z}

    def gated(t, reg):
        y = base[f'{t}_y']; v = base[f'{t}_valid']; g = base[f'{t}_gate']
        r = np.clip(reg, *VR[t]); th = {}
        for f in np.unique(folds):
            fit = v & (folds != f)
            th[f] = search_threshold(g[fit], r[fit], y[fit], t, step=0.01)[0]
        thr = np.array([th[f] for f in folds])
        p = np.where(g >= thr, BOUND[t], r)
        return float(off_acc(y[v], p[v], t).mean())

    total = 0.0
    chosen = {}
    for t in TARGETS:
        cand = [c for c in comps if c.startswith(f'{t}_') and np.isfinite(comps[c]).sum() > 0]
        cur = {f'{t}_base': 1.0}
        best = gated(t, base[f'{t}_base'])
        improved = True
        while improved and len(cur) < 5:
            improved = False
            keys = list(cur)
            arr = lambda k: (base[k] if k in base else comps[k])  # noqa: E731
            blend = If[t](sum(w * Lf[t](arr(k)) for k, w in cur.items()))
            for c in cand:
                if c in cur:
                    continue
                for w in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
                    nb = (1 - w) * Lf[t](blend) + w * Lf[t](comps[c])
                    nb = np.where(np.isfinite(nb), nb, Lf[t](base[f'{t}_base']))
                    a = gated(t, If[t](nb))
                    if a > best + 1e-5:
                        best, improved = a, True
                        cur = {**{k: v * (1 - w) for k, v in cur.items()}, c: w}
        chosen[t] = {'acc': best, 'weights': {k: round(v, 3) for k, v in cur.items()}}
        total += TW[t] * best
        print(f"{t}: gated={best:.4f}  {chosen[t]['weights']}")
    print(f"TOTAL={100*total:.4f}  delta={100*total-80.2078:+.4f}")
    json.dump({'chosen': chosen, 'total': 100 * total, 'delta': 100 * total - 80.2078},
              open(PROJECT_ROOT / 'experiments/R35_ensemble_final.json', 'w'), indent=2, default=float)


if __name__ == '__main__':
    main()
