"""TabICLv2 as an in-context regressor for the non-boundary targets.

Keeps the existing (honest) GBM gate and replaces only the continuous
regressor. For each fold, a context set is sampled across training wells and
used to predict the validation wells. Reports pooled official score and the
gate/non-boundary decomposition.

Requires HF_ENDPOINT=https://hf-mirror.com for checkpoint download.

Usage:
    HF_ENDPOINT=https://hf-mirror.com python scripts/tabicl_regressor.py \
        --target POR --features rich --context 10000 --folds 0
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')

from src.preprocessing import get_feature_channel_names

BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}
EPS = 1e-5


def off_acc(yt, yp, t):
    yt = yt.astype(np.float64); yp = yp.astype(np.float64)
    if t == 'PERM':
        e = np.abs(np.log10(np.clip(yp / np.maximum(yt, EPS), EPS, None)))
    elif t == 'POR':
        e = np.abs(yp - yt) / (0.08 * (np.abs(yt) + EPS))
    else:
        e = np.abs(yp - yt) / (0.05 * (np.abs(yt) + EPS))
    return np.maximum(0.0, 1.0 - e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='POR')
    ap.add_argument('--features', choices=['compact', 'rich'], default='rich')
    ap.add_argument('--context', type=int, default=10000)
    ap.add_argument('--folds', default='0')
    ap.add_argument('--gbm-oof', default='experiments/E600A_clean_gbm/oof.npz')
    args = ap.parse_args()
    t = args.target

    # ---- flat features from the rich cache ----
    cache = PROJECT_ROOT / 'cache' / 'train_wells_rich'
    files = sorted(cache.glob('*.npz'))
    names = ([n for n in get_feature_channel_names(rich=True) if n.startswith('ft_')]
             if args.features == 'rich' else get_feature_channel_names(rich=False))
    Xs, ys, lids = [], [], []
    for fp in files:
        d = np.load(fp, allow_pickle=True)
        N = len(d['depth'])
        Xs.append(np.stack([d['ch_' + n] for n in names], axis=1).astype(np.float32))
        ys.append(d['tgt_' + t].astype(np.float32))
        lids.extend([fp.stem] * N)
    X = np.concatenate(Xs, 0)
    y = np.concatenate(ys)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in lids])
    print(f"X={X.shape} target={t} features={args.features}")

    # valid / boundary (official: finite and perm>0)
    valid = np.isfinite(y)
    if t == 'PERM':
        valid &= y > 0
    bnd = np.isclose(y, BOUND[t]) & valid
    nb = valid & ~bnd

    # GBM gate OOF
    g = np.load(PROJECT_ROOT / args.gbm_oof)
    gate = g[f'{t}_gate']
    gbm_reg = g[f'{t}_reg']

    from tabicl import TabICLRegressor
    reg_oof = gbm_reg.copy()
    for f in [int(x) for x in args.folds.split(',')]:
        tr = (folds != f) & nb
        vl = (folds == f) & valid
        ctx_idx = np.where(tr)[0]
        rng = np.random.default_rng(2026 + f)
        if len(ctx_idx) > args.context:
            # well-balanced sampling: cap per well
            ctx_lid = np.array(lids)[ctx_idx]
            per_well = max(1, args.context // max(1, len(np.unique(ctx_lid))))
            chosen = []
            for w in np.unique(ctx_lid):
                idx = ctx_idx[ctx_lid == w]
                chosen.append(rng.choice(idx, size=min(per_well, len(idx)), replace=False))
            ctx_idx = np.concatenate(chosen)
            if len(ctx_idx) > args.context:
                ctx_idx = rng.choice(ctx_idx, size=args.context, replace=False)
        q_idx = np.where(vl)[0]
        ytr = np.log10(np.maximum(y[ctx_idx], 1e-5)) if t == 'PERM' else y[ctx_idx]
        t0 = time.time()
        model = TabICLRegressor(device='cuda')
        model.fit(X[ctx_idx], ytr)
        print(f"  fold{f}: fitted ctx={len(ctx_idx)} in {time.time()-t0:.0f}s", flush=True)
        chunk = 8192
        n_done = 0
        for i in range(0, len(q_idx), chunk):
            idx = q_idx[i:i + chunk]
            tc = time.time()
            p = model.predict(X[idx])
            if t == 'PERM':
                p = 10 ** p
            reg_oof[idx] = np.clip(p, *VR[t])
            n_done += len(idx)
            if (i // chunk) % 5 == 0:
                rate = n_done / max(time.time() - t0, 1e-6)
                eta = (len(q_idx) - n_done) / max(rate, 1e-6)
                print(f"    {n_done}/{len(q_idx)}  {rate:.0f} rows/s  eta={eta:.0f}s",
                      flush=True)
        print(f"  fold{f}: ctx={len(ctx_idx)} query={len(q_idx)} {time.time()-t0:.0f}s",
              flush=True)

    # evaluate only on the folds actually run, with finite predictions/gate
    run_folds = [int(x) for x in args.folds.split(',')]
    ev = valid & np.isin(folds, run_folds) & np.isfinite(reg_oof) & np.isfinite(gate)
    best = (0.5, -1)
    for thr in np.arange(0.005, 0.996, 0.005):
        p = reg_oof.copy()
        p[gate >= thr] = BOUND[t]
        a = off_acc(y[ev], p[ev], t).mean()
        if a > best[1]:
            best = (thr, a)
    thr, acc = best
    final = reg_oof.copy(); final[gate >= thr] = BOUND[t]
    nb = nb & ev
    print(f"\n[{t}] TabICL({args.features},ctx={args.context}) pooled acc={acc:.4f} "
          f"thr={thr:.3f}")
    print(f"  non-boundary acc: TabICL={off_acc(y[nb], final[nb], t).mean():.4f} "
          f"vs GBM_reg={off_acc(y[nb], np.clip(gbm_reg[nb], *VR[t]), t).mean():.4f}")

    out = PROJECT_ROOT / 'experiments' / f'E800_tabicl_{args.features}'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{t}_tabicl_reg.npz', folds=folds,
                        reg=reg_oof, gate=gate, y=y)
    json.dump({'target': t, 'features': args.features, 'context': args.context,
               'folds': args.folds, 'pooled_acc': float(acc), 'threshold': float(thr),
               'nonboundary_tabicl': float(off_acc(y[nb], final[nb], t).mean()),
               'nonboundary_gbm': float(off_acc(y[nb], np.clip(gbm_reg[nb], *VR[t]), t).mean())},
              open(out / f'{t}_metrics.json', 'w'), indent=2)
    print(f"saved {out}")


if __name__ == '__main__':
    main()
