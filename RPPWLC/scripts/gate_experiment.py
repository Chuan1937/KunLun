"""R39: dedicated boundary-gate classifiers vs the frozen XGB gate.

Builds the same rich feature matrix as the 82.62 pipeline, trains 5-fold OOF
boundary classifiers (LightGBM / CatBoost / XGB) per target, and scores the
gated official accuracy using the frozen R23 regression. Reports AUROC and the
number of gate errors (non-boundary -> boundary, boundary -> regression).

Usage:
    python scripts/gate_experiment.py --models lgbm,xgb --targets POR,PERM,SW
"""
import argparse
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
from src.preprocessing import load_config
from gbm_submit import build_wells
from gbm_honest import BOUND, VR, TARGETS, clean_target
from sklearn.metrics import roc_auc_score

CACHE = Path('/tmp/opencode/gate_X.npz')


def get_X():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return z['X'], z['depth'], z['wids'], {t: z[f'y_{t}'] for t in TARGETS}, z['folds']
    cfg = load_config()
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    X, depth, wids, y, feat_cols = build_wells(files, cfg)
    fd = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fd['logId'], fd['fold']))
    folds = np.array([wf[w] for w in wids])
    np.savez_compressed(CACHE, X=X.astype(np.float32), depth=depth, wids=np.array(wids),
                        folds=folds, **{f'y_{t}': y[t].astype(np.float64) for t in TARGETS})
    print(f"built X={X.shape} -> {CACHE}")
    return X, depth, np.array(wids), {t: y[t] for t in TARGETS}, folds


def loo_gated(gate, reg, y, valid, t, folds):
    from oof_common import search_threshold, off_acc
    ths = []
    for f in np.unique(folds):
        fit = valid & (folds != f)
        ths.append(search_threshold(gate[fit], reg[fit], y[fit], t, step=0.02)[0])
    thr = np.median(ths)
    p = np.where(gate >= thr, BOUND[t], reg)
    return float(off_acc(y[valid], p[valid], t).mean()), float(thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='lgbm,xgb')
    ap.add_argument('--targets', default='POR,PERM,SW')
    ap.add_argument('--out', default='experiments/R39_gate')
    args = ap.parse_args()
    X, depth, wids, y, folds = get_X()
    ref = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    out = PROJECT_ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    res = {}
    for t in args.targets.split(','):
        v, valid = clean_target(y[t], t)
        bnd = (np.isclose(v, BOUND[t]) & valid).astype(int)
        reg = np.clip(ref[f'{t}_reg'].astype(float), *VR[t])
        base_gate = ref[f'{t}_gate'].astype(float)
        ga0 = roc_auc_score(bnd[valid], base_gate[valid])
        acc0, thr0 = loo_gated(base_gate, reg, v, valid, t, folds)
        print(f"[{t}] XGB gate AUROC={ga0:.4f} gated={acc0:.4f}", flush=True)
        for model in args.models.split(','):
            gate = np.full(len(X), np.nan)
            for f in np.unique(folds):
                tr = (folds != f) & valid; vl = (folds == f) & valid
                t0 = time.time()
                if model == 'lgbm':
                    import lightgbm as lgb
                    clf = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63,
                                             min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                                             n_jobs=-1, verbose=-1)
                    clf.fit(X[tr], bnd[tr])
                    gate[vl] = clf.predict_proba(X[vl])[:, 1]
                elif model == 'cat':
                    from catboost import CatBoostClassifier
                    clf = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6,
                                             verbose=0, thread_count=-1)
                    clf.fit(X[tr], bnd[tr])
                    gate[vl] = clf.predict_proba(X[vl])[:, 1]
                elif model == 'xgb':
                    from xgboost import XGBClassifier
                    clf = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                                        min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                                        tree_method='hist', n_jobs=-1, eval_metric='logloss')
                    clf.fit(X[tr], bnd[tr])
                    gate[vl] = clf.predict_proba(X[vl])[:, 1]
                print(f"    {t} {model} f{f} {time.time()-t0:.0f}s", flush=True)
            ga = roc_auc_score(bnd[valid], gate[valid])
            acc, thr = loo_gated(gate, reg, v, valid, t, folds)
            fp = int(((gate[valid] >= thr) & (bnd[valid] == 0)).sum())
            fn = int(((gate[valid] < thr) & (bnd[valid] == 1)).sum())
            res[f'{t}_{model}'] = {'auroc': ga, 'gated': acc, 'thr': thr, 'fp': fp, 'fn': fn}
            print(f"[{t}] {model} AUROC={ga:.4f} gated={acc:.4f} (base {acc0:.4f}) FP={fp} FN={fn}", flush=True)
            np.savez_compressed(out / f'gate_{t}_{model}.npz', logId=wids, gate=gate)
    import json
    json.dump(res, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print("saved", out / 'metrics.json')


if __name__ == '__main__':
    main()
