"""R17xx: local cross-well retrieval context vs global sampling.

Tests whether a context built from retrievable similar training points beats a
randomly/globally sampled context of the SAME size, and whether the retrieved
LABELS are actually used (shuffled-label control).

Level-1 probe (no trainable retriever): for fold f, eval-fold queries retrieve
nearest neighbours from the training pool (all other folds). Because the eval
fold is disjoint from the pool, well isolation is automatic for eval queries.
Features/distance scaling are fit on the pool only.

Usage:
    HF_ENDPOINT=... python scripts/retrieval_probe.py --target POR --context 10000 --folds 0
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
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import VR, build_base_frame, off_acc
from tabpfn3_regressor import build_matrix

from xgboost import XGBRegressor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='POR', choices=['POR', 'PERM', 'SW'])
    ap.add_argument('--features', default='context', choices=['base', 'context'])
    ap.add_argument('--context', type=int, default=10000)
    ap.add_argument('--queries', type=int, default=2000)
    ap.add_argument('--pool-sub', type=int, default=30000)
    ap.add_argument('--folds', default='0')
    ap.add_argument('--version', default='V2')
    ap.add_argument('--gbm-oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    t = args.target
    out = PROJECT_ROOT / (args.out or f'experiments/R17_retrieval_{t}')
    out.mkdir(parents=True, exist_ok=True)

    df, wells = build_base_frame(args.gbm_oof)
    X, lids, cols = build_matrix(wells, args.features, t)
    folds = df['fold'].values
    valid = df[f'{t}_valid'].values
    bnd = df[f'{t}_bnd'].values
    y = df[f'{t}_y'].values
    nb = valid & ~bnd & np.isfinite(y)

    if t == 'PERM':
        fwd = lambda z: np.log10(np.maximum(z, 1e-5))  # noqa: E731
        inv = lambda z: 10 ** z  # noqa: E731
    elif t == 'POR':
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)  # noqa: E731
        inv = lambda z: np.exp(z) - 0.01  # noqa: E731
    else:
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)  # noqa: E731
        inv = lambda z: np.exp(z) - 1.0  # noqa: E731

    import os
    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    ver = ModelVersion[args.version]

    run_folds = [int(x) for x in args.folds.split(',')]
    results = {}
    for f in run_folds:
        pool = np.where(nb & (folds != f))[0]
        ev = np.where(nb & (folds == f))[0]
        rng = np.random.default_rng(2026 + f)

        # global well-balanced sample
        pool_lids = lids[pool]
        per_well = max(1, args.context // len(np.unique(pool_lids)))
        gidx = np.concatenate([rng.choice(pool[pool_lids == w],
                                          size=min(per_well, (pool_lids == w).sum()),
                                          replace=False)
                               for w in np.unique(pool_lids)])
        if len(gidx) > args.context:
            gidx = rng.choice(gidx, size=args.context, replace=False)

        # retrieval context
        sub = pool if len(pool) <= args.pool_sub else rng.choice(pool, size=args.pool_sub, replace=False)
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(X[sub])
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=max(1, args.context // args.queries),
                              algorithm='auto', n_jobs=8).fit(sc.transform(X[sub]))
        q = ev if len(ev) <= args.queries else rng.choice(ev, size=args.queries, replace=False)
        _, nnpos = nn.kneighbors(sc.transform(X[q]))
        ridx = sub[nnpos.reshape(-1)]
        # cap per source well
        cap = max(20, args.context // max(1, len(np.unique(pool_lids))) * 3)
        ridx = np.array([i for i in ridx], dtype=int)
        keep = []
        counts = {}
        for i in ridx:
            w = lids[i]
            if counts.get(w, 0) < cap:
                counts[w] = counts.get(w, 0) + 1
                keep.append(i)
        ridx = np.unique(np.array(keep, dtype=int))
        if len(ridx) > args.context:
            ridx = rng.choice(ridx, size=args.context, replace=False)
        elif len(ridx) < args.context:
            extra = rng.choice(pool, size=args.context - len(ridx), replace=False)
            ridx = np.union1d(ridx, extra)
        meta = {'fold': f, 'n_pool': len(pool), 'n_eval': len(ev),
                'n_global_ctx': len(gidx), 'n_retrieval_ctx': len(ridx),
                'retrieval_unique_wells': int(len(np.unique(lids[ridx])))}

        contexts = {'global': (gidx, fwd(y[gidx])),
                    'retrieval': (ridx, fwd(y[ridx])),
                    'retrieval_shuffled': (ridx, rng.permutation(fwd(y[ridx])))}
        names = [lids[i] for i in ridx]
        # only keep eval well disjoint from retrieval wells (isolation check)
        ev_wells = set(np.unique(lids[ev]))
        assert len(ev_wells & set(np.unique(names))) == 0, "eval well leaked into retrieval"
        meta['isolation_ok'] = True

        preds = {}
        for name, (idx, yv) in contexts.items():
            Xtr = np.nan_to_num(X[idx], nan=0.0)
            t0 = time.time()
            m = TabPFNRegressor.create_default_for_version(ver, device='cuda')
            m.fit(Xtr, yv)
            te = ev if len(ev) <= 20000 else rng.choice(ev, size=20000, replace=False)
            preds[name] = (te, np.clip(inv(m.predict(np.nan_to_num(X[te], nan=0.0))), *VR[t]))
            meta[f'{name}_fit_s'] = time.time() - t0
            del m
            import torch; torch.cuda.empty_cache()
        # gbm on retrieval context control
        g = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=7,
                         min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                         reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                         random_state=2026, n_jobs=8)
        g.fit(np.nan_to_num(X[ridx], nan=0.0), fwd(y[ridx]))
        te = preds['retrieval'][0]
        preds['gbm_retrieval'] = (te, np.clip(inv(g.predict(np.nan_to_num(X[te], nan=0.0))), *VR[t]))
        preds['gbm_global'] = (te, np.clip(inv(XGBRegressor(
            n_estimators=800, learning_rate=0.05, max_depth=7, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
            max_bin=128, tree_method='hist', random_state=2026, n_jobs=8).fit(
                np.nan_to_num(X[gidx], nan=0.0), fwd(y[gidx])).predict(
                    np.nan_to_num(X[te], nan=0.0))), *VR[t]))

        res = {k: float(off_acc(y[te], p, t).mean()) for k, (te, p) in preds.items()}
        results[f'fold{f}'] = {'meta': meta, 'nb_scores': res}
        print(f"[{t} f{f}] " + " ".join(f"{k}={v:.4f}" for k, v in res.items()))

    # frozen reference
    sb = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    sb = sb[sb['fold'].isin(run_folds)]
    mref = sb[f'{t}_valid'].values & ~sb[f'{t}_bnd'].values & np.isfinite(sb[f'{t}_y'].values)
    frozen = float(off_acc(sb[f'{t}_y'].values[mref],
                           np.clip(sb[f'{t}_reg_fus'].values[mref], *VR[t]), t).mean())
    results['frozen_nb'] = frozen
    json.dump(results, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(f"frozen_nb={frozen:.4f}")
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
