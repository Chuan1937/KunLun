"""R49b: true KNN ceiling with full rich features (well-isolated).

For each target, on non-boundary valid points only:
  - 5-fold well CV: train KNN on other wells, predict held-out well
  - report official nb score of (a) KNN mean (b) KNN median (c) GBM OOF baseline
This estimates how much of SW/POR error is irreducible given the curves.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from gbm_submit import build_wells
from gbm_honest import clean_target, BOUND, VR
from src.preprocessing import load_config

TAU = {'POR': 0.08, 'SW': 0.05}
EPS = 1e-5
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}


def score(t, a, y):
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.maximum(0.0, 1.0 - np.abs(np.log10(np.maximum(a, EPS) / np.maximum(y, EPS))))
    return np.maximum(0.0, 1.0 - np.abs(a - y) / (TAU[t] * (np.abs(y) + EPS)))


def main():
    out = PROJECT_ROOT / 'experiments/R49b_knn_ceiling'
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    train_files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    print('building features...', flush=True)
    X, depth, wids, y, feat_cols = build_wells(train_files, cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print('X', X.shape, flush=True)

    # subsample rows per well for speed (keep order)
    rng = np.random.default_rng(0)
    report = {}
    for t in ['POR', 'PERM', 'SW']:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        m = valid & (~bnd)
        # subsample: max 3000 pts per well
        keep = np.zeros(len(v), dtype=bool)
        for w in np.unique(wids):
            idx = np.where(m & (np.array(wids) == w))[0]
            if len(idx) > 3000:
                idx = rng.choice(idx, 3000, replace=False)
            keep[idx] = True
        m = keep
        Xi, vi, fi = X[m], v[m], folds[m]
        # nan -> 0 and scale
        Xi = np.nan_to_num(Xi, nan=0.0, posinf=0.0, neginf=0.0)
        mu = Xi.mean(0, keepdims=True)
        sd = Xi.std(0, keepdims=True) + 1e-6
        Zi = (Xi - mu) / sd

        preds_mean = np.zeros(len(vi))
        preds_med = np.zeros(len(vi))
        for f in [0, 1, 2, 3, 4]:
            tr = fi != f
            vl = fi == f
            if tr.sum() == 0 or vl.sum() == 0:
                continue
            # use a moderate k, sample train for speed
            tr_idx = np.where(tr)[0]
            if len(tr_idx) > 40000:
                tr_idx = rng.choice(tr_idx, 40000, replace=False)
            knn = KNeighborsRegressor(n_neighbors=25, weights='distance', n_jobs=-1)
            knn.fit(Zi[tr_idx], vi[tr_idx])
            # full neighbour targets for median
            dist, ind = knn.kneighbors(Zi[vl])
            neigh = vi[tr_idx][ind]
            wts = 1.0 / (dist + 1e-6)
            preds_mean[vl] = (neigh * wts).sum(1) / wts.sum(1)
            preds_med[vl] = np.median(neigh, axis=1)
            print(f'  {t} fold{f} done', flush=True)

        preds_mean = np.clip(preds_mean, *VR[t])
        preds_med = np.clip(preds_med, *VR[t])
        s_mean = score(t, preds_mean, vi).mean()
        s_med = score(t, preds_med, vi).mean()
        report[t] = {
            'n_nb_sampled': int(len(vi)),
            'knn_mean_nb': float(s_mean),
            'knn_median_nb': float(s_med),
        }
        print(f'{t}: knn_mean={s_mean:.4f} knn_median={s_med:.4f} n={len(vi)}', flush=True)

    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('saved', out / 'metrics.json')
    print(report)


if __name__ == '__main__':
    main()
