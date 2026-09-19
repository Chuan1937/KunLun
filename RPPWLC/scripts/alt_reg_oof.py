"""R41: alternative base regressors (LightGBM / CatBoost) OOF for POR/PERM/SW.

Same features/transform/objective as the 82.62 GBM (log target, L1 loss, trained
on non-boundary points only), but a different learner family, to test whether
they add orthogonal signal to the ensemble.

Usage:
    python scripts/alt_reg_oof.py --models lgbm,cat --targets POR,PERM,SW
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
from gbm_honest import BOUND, VR, TARGETS, clean_target


def get_X():
    z = np.load('/tmp/opencode/gate_X.npz', allow_pickle=True)
    return z['X'], z['depth'], z['wids'], {t: z[f'y_{t}'] for t in TARGETS}, z['folds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='lgbm,cat')
    ap.add_argument('--targets', default='POR,PERM,SW')
    ap.add_argument('--out', default='experiments/R41_altreg')
    args = ap.parse_args()
    X, depth, wids, y, folds = get_X()
    out = PROJECT_ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    store = {}
    for t in args.targets.split(','):
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        if t == 'PERM':
            fwd = lambda z: np.log10(np.maximum(z, 1e-5)); inv = lambda z: 10.0 ** z
        else:
            d = 0.01 if t == 'POR' else 1.0
            fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
            inv = lambda z, d=d: np.exp(z) - d
        for model in args.models.split(','):
            reg_oof = np.full(len(X), np.nan)
            for f in np.unique(folds):
                tr = (folds != f) & valid & (~bnd); vl = (folds == f) & valid
                t0 = time.time()
                if model == 'lgbm':
                    import lightgbm as lgb
                    m = lgb.LGBMRegressor(objective='l1', n_estimators=1200, learning_rate=0.04,
                                          num_leaves=95, min_child_samples=40, subsample=0.8,
                                          colsample_bytree=0.8, n_jobs=-1, verbose=-1)
                elif model == 'cat':
                    from catboost import CatBoostRegressor
                    m = CatBoostRegressor(loss_function='MAE', iterations=1200, learning_rate=0.05,
                                          depth=8, verbose=0, thread_count=-1)
                elif model == 'xgb':
                    from xgboost import XGBRegressor
                    m = XGBRegressor(objective='reg:absoluteerror', n_estimators=800, learning_rate=0.05,
                                     max_depth=7, min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                                     tree_method='hist', n_jobs=-1)
                m.fit(X[tr], fwd(v[tr]))
                reg_oof[vl] = np.clip(inv(m.predict(X[vl])), *VR[t])
                print(f"  {t} {model} f{f} {time.time()-t0:.0f}s", flush=True)
            np.savez_compressed(out / f'{t}_{model}.npz', logId=wids, reg=reg_oof)
            store[f'{t}_{model}'] = reg_oof
            print(f"done {t} {model}", flush=True)
    json.dump({k: 'saved' for k in store}, open(out / 'metrics.json', 'w'), indent=2)
    print("saved", out)


if __name__ == '__main__':
    main()
