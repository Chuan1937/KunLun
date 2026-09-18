"""Dump 5-fold OOF for a stronger GBM (more trees) on one target.

Same features/pipeline as gbm_submit.py but REG n_estimators configurable
(default 2000) and only the requested target(s). Used as an extra ensemble
component against the true 82.62 baseline.

Usage:
    python scripts/gbm2000_oof_dump.py --targets PERM --trees 2000 --out experiments/R25_gbm2000
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from src.preprocessing import load_config
from gbm_submit import build_wells
from gbm_honest import BOUND, VR, TARGETS, CLS, REG, clean_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='PERM')
    ap.add_argument('--trees', type=int, default=2000)
    ap.add_argument('--out', default='experiments/R25_gbm2000')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    X, depth, wids, y, feat_cols = build_wells(files, cfg)
    wf = dict(zip(pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')['logId'],
                  pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')['fold']))
    folds = np.array([wf[w] for w in wids])
    print(f"features={len(feat_cols)} X={X.shape}")

    save = {'folds': folds, 'logId': np.array(wids), 'depth': depth}
    for t in args.targets.split(','):
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        gate = np.full(len(X), np.nan); reg = np.full(len(X), np.nan)
        for f in range(5):
            tr = (folds != f) & valid; vl = (folds == f) & valid
            t0 = time.time()
            clf = XGBClassifier(**CLS); clf.fit(X[tr], bnd[tr].astype(int))
            gate[vl] = clf.predict_proba(X[vl])[:, 1]
            rp = dict(REG); rp['n_estimators'] = args.trees
            rp['objective'] = 'reg:absoluteerror'
            r = XGBRegressor(**rp)
            rtr = tr & (~bnd)
            if t == 'PERM':
                f2 = lambda z: np.log10(np.maximum(z, 1e-5)); i2 = lambda z: 10.0 ** z
            else:
                d0 = 0.01 if t == 'POR' else 1.0
                f2 = lambda z, d0=d0: np.log(np.maximum(z, 0.0) + d0)
                i2 = lambda z, d0=d0: np.exp(z) - d0
            r.fit(X[rtr], f2(v[rtr]))
            reg[vl] = np.clip(i2(r.predict(X[vl])), *VR[t])
            print(f"  {t} fold{f} {time.time()-t0:.0f}s", flush=True)
        save[f'{t}_gate'] = gate; save[f'{t}_reg'] = reg; save[f'{t}_y'] = v
    np.savez_compressed(out / 'oof.npz', **save)
    print(f"saved {out/'oof.npz'}")


if __name__ == '__main__':
    main()
