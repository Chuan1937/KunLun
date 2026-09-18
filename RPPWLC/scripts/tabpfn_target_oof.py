"""TabPFN (v2, context features) OOF for a target, measured against the true
82.62 pipeline (experiments/R23_gbm8262_oof). Replaces only that target's reg,
keeps the GBM gate and LOO thresholds; reports nb score and full-total delta.

Usage:
    HF_ENDPOINT=... TABPFN_ALLOW_OFFLINE=1 python scripts/tabpfn_target_oof.py \
        --target PERM --folds 0,1 --context 10000
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold
from tabpfn3_regressor import build_matrix
from oof_common import load_wells


def tfwd(t):
    if t == 'PERM':
        return (lambda z: np.log10(np.maximum(z, 1e-5))), (lambda z: 10 ** z)
    if t == 'POR':
        return (lambda z: np.log(np.maximum(z, 0.0) + 0.01)), (lambda z: np.exp(z) - 0.01)
    return (lambda z: np.log(np.maximum(z, 0.0) + 1.0)), (lambda z: np.exp(z) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='PERM')
    ap.add_argument('--features', default='context')
    ap.add_argument('--context', type=int, default=10000)
    ap.add_argument('--folds', default='0')
    ap.add_argument('--version', default='V2')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    t = args.target
    out = PROJECT_ROOT / (args.out or f'experiments/R24_tabpfn_{t.lower()}')
    out.mkdir(parents=True, exist_ok=True)

    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion as MV

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    df = pd.DataFrame({'logId': d['logId'].astype(str), 'depth': d['depth'], 'fold': d['folds']})
    for tt in TARGETS:
        df[f'{tt}_y'] = d[f'{tt}_y']; df[f'{tt}_gate'] = d[f'{tt}_gate']
        df[f'{tt}_reg'] = np.clip(d[f'{tt}_reg'], *VR[tt])
    folds = df['fold'].values

    wells = load_wells(rich=True)
    X, lids, cols = build_matrix(wells, args.features, t)
    Xs = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    assert len(Xs) == len(df)
    y = df[f'{t}_y'].values
    valid = np.isfinite(y) & (y >= VR[t][0]) & (y <= VR[t][1])
    if t == 'PERM':
        valid &= y > 0
    bnd = np.isclose(y, BOUND[t]) & valid
    nb = valid & ~bnd
    fwd, inv = tfwd(t)

    run = [int(x) for x in args.folds.split(',')]
    new_reg = np.full(len(df), np.nan)
    for f in run:
        tr = np.where(nb & (folds != f))[0]
        ev = np.where(valid & (folds == f))[0]
        rng = np.random.default_rng(2026 + f)
        if len(tr) > args.context:
            ids = lids[tr]; per = max(1, args.context // len(np.unique(ids)))
            tr = np.concatenate([rng.choice(tr[ids == w], size=min(per, (ids == w).sum()), replace=False)
                                 for w in np.unique(ids)])
            if len(tr) > args.context:
                tr = rng.choice(tr, size=args.context, replace=False)
        t0 = time.time()
        m = TabPFNRegressor.create_default_for_version(MV[args.version], device='cuda')
        m.fit(Xs[tr], fwd(y[tr]))
        for i in range(0, len(ev), 16384):
            idx = ev[i:i + 16384]
            new_reg[idx] = np.clip(inv(m.predict(Xs[idx])), *VR[t])
        print(f"  {t} fold{f}: ctx={len(tr)} n={len(ev)} {time.time()-t0:.0f}s", flush=True)
        del m
        import torch; torch.cuda.empty_cache()

    def loo(g, r, yv, vv, tt):
        th = {}
        for f in np.unique(folds):
            fit = vv & (folds != f)
            th[f] = search_threshold(g[fit], r[fit], yv[fit], tt)[0]
        return np.array([th[f] for f in folds])

    def total(reg_t):
        accs = {}
        for tt in TARGETS:
            r = reg_t if tt == t else df[f'{tt}_reg'].values
            g = df[f'{tt}_gate'].values; yv = df[f'{tt}_y'].values
            vv = np.isfinite(yv) & (yv >= VR[tt][0]) & (yv <= VR[tt][1]) & np.isin(folds, run)
            if tt == 'PERM':
                vv &= yv > 0
            r = np.clip(r, *VR[tt]); th = loo(g, r, yv, vv, tt)
            p = np.where(g >= th, BOUND[tt], r)
            accs[tt] = float(off_acc(yv[vv], p[vv], tt).mean())
        return 100 * sum(TW[tt] * accs[tt] for tt in TARGETS), accs

    ev_mask = valid & np.isin(folds, run) & np.isfinite(new_reg)
    nb_ev = nb & np.isin(folds, run) & np.isfinite(new_reg)
    base_tot, base_acc = total(df[f'{t}_reg'].values)
    new_tot, new_acc = total(new_reg)
    res = {'target': t, 'features': args.features, 'context': args.context,
           'folds': args.folds, 'version': args.version,
           'nb_base': float(off_acc(y[nb_ev], df[f'{t}_reg'].values[nb_ev], t).mean()),
           'nb_new': float(off_acc(y[nb_ev], new_reg[nb_ev], t).mean()),
           'total_base': base_tot, 'total_new': new_tot, 'delta_total': new_tot - base_tot,
           'acc_base': base_acc, 'acc_new': new_acc}
    np.savez_compressed(out / 'oof.npz', logId=df['logId'].values,
                        row_idx=np.arange(len(df)),
                        new_reg=new_reg, folds=folds)
    import json
    json.dump(res, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
