"""S2: formation-scale multi-scale context for TabPFN, validated vs true baseline.

Extends the context features from [0.5, 2, 8] m to [0.5, 2, 8, 16, 32, 50] m and
re-runs TabPFN (v2, 10k) OOF for a target, reporting nb score and full-total
delta against the true 82.62 pipeline (R23).

Usage:
    HF_ENDPOINT=... TABPFN_ALLOW_OFFLINE=1 python scripts/s2_multiscale.py \
        --target POR --folds 0,1 --context 10000
"""
import argparse
import json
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

from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold, load_wells
from tabpfn3_regressor import (build_matrix, CTX_METRES_EXT, CTX_METRES_EXT2,
                               CTX_METRES_EXT3, CTX_METRES_EXT4)


def tfwd(t):
    if t == 'PERM':
        return (lambda z: np.log10(np.maximum(z, 1e-5))), (lambda z: 10 ** z)
    if t == 'POR':
        return (lambda z: np.log(np.maximum(z, 0.0) + 0.01)), (lambda z: np.exp(z) - 0.01)
    return (lambda z: np.log(np.maximum(z, 0.0) + 1.0)), (lambda z: np.exp(z) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='POR')
    ap.add_argument('--context', type=int, default=10000)
    ap.add_argument('--folds', default='0,1')
    ap.add_argument('--version', default='V2')
    ap.add_argument('--out', default='')
    ap.add_argument('--long-ctx', action='store_true')
    ap.add_argument('--very-long', action='store_true')
    ap.add_argument('--ctx', default='ext', choices=['ext', 'ext2', 'ext3', 'ext4'])
    ap.add_argument('--sample-seed', type=int, default=0)
    args = ap.parse_args()
    t = args.target
    out = PROJECT_ROOT / (args.out or f'experiments/R28_s2_multiscale_{t.lower()}')
    out.mkdir(parents=True, exist_ok=True)

    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion as MV

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    df = pd.DataFrame({'logId': d['logId'].astype(str), 'fold': d['folds']})
    folds = df['fold'].values

    wells = load_wells(rich=True)
    MSETS = {'ext': CTX_METRES_EXT, 'ext2': CTX_METRES_EXT2, 'ext3': CTX_METRES_EXT3, 'ext4': CTX_METRES_EXT4}
    metres = MSETS[args.ctx]
    X, lids, cols = build_matrix(wells, 'context', t, ctx_metres=metres)
    Xs = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    assert len(Xs) == len(df)
    y = d[f'{t}_y'].astype(float)
    valid = np.isfinite(y) & (y >= VR[t][0]) & (y <= VR[t][1])
    if t == 'PERM':
        valid &= y > 0
    nb = valid & ~np.isclose(y, BOUND[t])
    fwd, inv = tfwd(t)

    run = [int(x) for x in args.folds.split(',')]
    new_reg = np.full(len(df), np.nan)
    for f in run:
        tr = np.where(nb & (folds != f))[0]
        ev = np.where(valid & (folds == f))[0]
        rng = np.random.default_rng(2026 + f + args.sample_seed)
        if len(tr) > args.context:
            ids = lids[tr]; per = max(1, args.context // len(np.unique(ids)))
            tr = np.concatenate([rng.choice(tr[ids == w], size=min(per, (ids == w).sum()), replace=False)
                                 for w in np.unique(ids)])
            if len(tr) > args.context:
                tr = rng.choice(tr, size=args.context, replace=False)
        t0 = time.time()
        m = TabPFNRegressor.create_default_for_version(MV[args.version], device='cuda',
                                                      ignore_pretraining_limits=True)
        m.fit(Xs[tr], fwd(y[tr]))
        for i in range(0, len(ev), 16384):
            idx = ev[i:i + 16384]
            new_reg[idx] = np.clip(inv(m.predict(Xs[idx])), *VR[t])
        print(f"  fold{f}: ctx={len(tr)} nfeat={Xs.shape[1]} {time.time()-t0:.0f}s", flush=True)
        del m
        import torch; torch.cuda.empty_cache()

    def total(reg_t):
        accs = {}
        for tt in TARGETS:
            r = reg_t if tt == t else np.clip(d[f'{tt}_reg'], *VR[tt])
            g = d[f'{tt}_gate']; yv = d[f'{tt}_y'].astype(float)
            vv = np.isfinite(yv) & (yv >= VR[tt][0]) & (yv <= VR[tt][1]) & np.isin(folds, run)
            if tt == 'PERM':
                vv &= yv > 0
            r = np.clip(r, *VR[tt])
            th = {}
            for f in np.unique(folds):
                fit = vv & (folds != f)
                th[f] = search_threshold(g[fit], r[fit], yv[fit], tt)[0]
            thr = np.array([th[f] for f in folds])
            p = np.where(g >= thr, BOUND[tt], r)
            accs[tt] = float(off_acc(yv[vv], p[vv], tt).mean())
        return 100 * sum(TW[tt] * accs[tt] for tt in TARGETS), accs

    ev_mask = valid & np.isin(folds, run) & np.isfinite(new_reg)
    nb_ev = nb & np.isin(folds, run) & np.isfinite(new_reg)
    bt, ba = total(np.clip(d[f'{t}_reg'], *VR[t]))
    nt, na = total(new_reg)
    res = {'target': t, 'ctx_metres': args.ctx, 'sample_seed': args.sample_seed, 'context': args.context,
           'folds': args.folds, 'n_features': int(Xs.shape[1]),
           'nb_base': float(off_acc(y[nb_ev], np.clip(d[f'{t}_reg'], *VR[t])[nb_ev], t).mean()),
           'nb_new': float(off_acc(y[nb_ev], new_reg[nb_ev], t).mean()),
           'total_base': bt, 'total_new': nt, 'delta_total': nt - bt,
           'acc_base': ba, 'acc_new': na}
    np.savez_compressed(out / 'oof.npz', logId=df['logId'].values, new_reg=new_reg, folds=folds)
    json.dump(res, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
