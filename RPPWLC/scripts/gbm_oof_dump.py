"""Dump OOF gate/reg for the exact 82.62 pipeline (gbm_submit.py logic).

Same features/model/transform/objective as scripts/gbm_submit.py, but stores the
5-fold well-level OOF predictions instead of the test submission. Used to measure
component gains against the TRUE online baseline (pure GBM), not the fusion.

Usage:
    python scripts/gbm_oof_dump.py --out experiments/R23_gbm8262_oof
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
from gbm_honest import BOUND, VR, TARGETS, CLS, REG, clean_target, search_threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/R23_gbm8262_oof')
    ap.add_argument('--folds', default='0,1,2,3,4')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    train_files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    Xtr, depth, wids, y, feat_cols = build_wells(train_files, cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print(f"features={len(feat_cols)} X={Xtr.shape}")

    use = [int(x) for x in args.folds.split(',')]
    oof = {t: {'gate': np.full(len(Xtr), np.nan), 'reg': np.full(len(Xtr), np.nan)}
           for t in TARGETS}
    ylog = {}
    for t in TARGETS:
        v, valid = clean_target(y[t], t)
        ylog[t] = v
        bnd = np.isclose(v, BOUND[t]) & valid
        for f in use:
            tr = (folds != f) & valid
            vl = (folds == f) & valid
            t0 = time.time()
            clf = XGBClassifier(**CLS); clf.fit(Xtr[tr], bnd[tr].astype(int))
            oof[t]['gate'][vl] = clf.predict_proba(Xtr[vl])[:, 1]
            reg_params = dict(REG); reg_params['objective'] = 'reg:absoluteerror'
            reg = XGBRegressor(**reg_params)
            rtr = tr & (~bnd)
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5)); inv = lambda z: 10.0 ** z
            else:
                d = 0.01 if t == 'POR' else 1.0
                fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
                inv = lambda z, d=d: np.exp(z) - d
            reg.fit(Xtr[rtr], fwd(v[rtr]))
            oof[t]['reg'][vl] = np.clip(inv(reg.predict(Xtr[vl])), *VR[t])
            print(f"  {t} fold{f} {time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(out / 'oof.npz', folds=folds, logId=np.array(wids),
                        depth=depth,
                        **{f'{t}_gate': oof[t]['gate'] for t in TARGETS},
                        **{f'{t}_reg': oof[t]['reg'] for t in TARGETS},
                        **{f'{t}_y': ylog[t] for t in TARGETS})
    for t in TARGETS:
        v, valid = clean_target(ylog[t], t)
        thr, acc = search_threshold(oof[t]['gate'][valid], oof[t]['reg'][valid],
                                    v[valid], np.ones(valid.sum(), bool), t)
        pred = oof[t]['reg'][valid].copy(); pred[oof[t]['gate'][valid] >= thr] = BOUND[t]
        a = np.mean(np.maximum(0, 1 - np.abs(pred - v[valid]) / (0.08 * (np.abs(v[valid]) + 1e-5))))
        print(f"  {t}: thr={thr:.3f} OOF_acc={a:.4f}")
    print(f"saved {out/'oof.npz'}")


if __name__ == '__main__':
    main()
