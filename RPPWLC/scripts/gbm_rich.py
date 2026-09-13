"""E400D: honest GBM with the full engineered feature set (267 features).

Same honest protocol as E400C (predicted-gate snapping), but uses the rich
multi-scale / well-normalization features from src/features.py.

Usage:
    python scripts/gbm_rich.py --out experiments/E400D_gbm_rich
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from src.preprocessing import load_config, load_well
from src.features import build_features_for_well, get_feature_columns
from src.metric import compute_metrics
from gbm_honest import BOUND, VR, TARGETS, CLS, REG, clean_target, search_threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/E400D_gbm_rich')
    ap.add_argument('--folds', default='0,1,2,3,4')
    args = ap.parse_args()

    cfg = load_config()
    tdir = PROJECT_ROOT / cfg['train_dir']
    files = sorted(tdir.glob('*.txt'))
    print(f"Building rich features for {len(files)} wells ...")
    Xs, Ys, wids = [], {t: [] for t in TARGETS}, []
    feat_cols = None
    for i, fp in enumerate(files):
        df = load_well(fp)
        lid = fp.stem
        feats, _ = build_features_for_well(df)
        drop_cols = [c for c in cfg.get('drop_columns', []) if c in feats.columns]
        if drop_cols:
            feats = feats.drop(columns=drop_cols)
        if feat_cols is None:
            feat_cols = get_feature_columns(feats)
        feats = feats.reindex(columns=feat_cols, fill_value=0.0)
        Xs.append(np.nan_to_num(feats.values.astype(np.float32), nan=-999.0))
        for t in TARGETS:
            v = df[t].values.astype(np.float64)
            v[np.abs(v + 99999) < 1e-3] = np.nan
            v[v < -1e6] = np.nan
            Ys[t].append(v.astype(np.float32))
        wids.extend([lid] * len(df))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(files)} wells")
    X = np.concatenate(Xs, 0)
    y = {t: np.concatenate(Ys[t]) for t in TARGETS}
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print(f"X={X.shape}, features={len(feat_cols)}, wells={len(files)}")

    use_folds = [int(x) for x in args.folds.split(',')]
    oof = {t: {'gate': np.full(len(X), np.nan), 'reg': np.full(len(X), np.nan)}
           for t in TARGETS}
    ylog = {}
    for t in TARGETS:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        ylog[t] = v
        for f in use_folds:
            tr = (folds != f) & valid
            vl = (folds == f) & valid
            t0 = time.time()
            clf = XGBClassifier(**CLS)
            clf.fit(X[tr], bnd[tr].astype(int))
            oof[t]['gate'][vl] = clf.predict_proba(X[vl])[:, 1]
            reg_tr = tr & (~bnd)
            reg = XGBRegressor(**REG)
            if t == 'PERM':
                reg.fit(X[reg_tr], np.log10(np.maximum(v[reg_tr], 1e-5)))
            else:
                reg.fit(X[reg_tr], v[reg_tr])
            rv = reg.predict(X[vl])
            if t == 'PERM':
                rv = 10 ** rv
            oof[t]['reg'][vl] = np.clip(rv, *VR[t])
            print(f"  {t} fold{f} done in {time.time()-t0:.0f}s")

    per_target = {}
    print("\n--- per-fold honest OOF (threshold fitted on other folds) ---")
    for t in TARGETS:
        _, valid = clean_target(ylog[t], t)
        accs = []
        for f in use_folds:
            fit = np.isin(folds, [g for g in use_folds if g != f]) & valid
            g_fit = oof[t]['gate'][fit]
            thr, _ = search_threshold(g_fit, oof[t]['reg'][fit], ylog[t][fit],
                                      np.ones(g_fit.shape, dtype=bool), t)
            m = (folds == f) & valid
            pred = oof[t]['reg'][m].copy()
            pred[oof[t]['gate'][m] >= thr] = BOUND[t]
            eps = 1e-5
            if t == 'POR':
                acc = np.mean(np.maximum(0, 1 - np.abs(pred - ylog[t][m]) / (0.08 * (np.abs(ylog[t][m]) + eps))))
            elif t == 'PERM':
                acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(pred, eps) / ylog[t][m]))))
            else:
                acc = np.mean(np.maximum(0, 1 - np.abs(pred - ylog[t][m]) / (0.05 * (np.abs(ylog[t][m]) + eps))))
            accs.append(acc)
            print(f"  {t} fold{f}: thr={thr:.3f} acc={acc:.4f}")
        per_target[t] = float(np.mean(accs))
        print(f"  {t} mean acc = {per_target[t]:.4f}")

    total = 0.30 * per_target['POR'] + 0.35 * per_target['PERM'] + 0.35 * per_target['SW']
    print(f"\nHONEST RICH GBM Total_Score = {total*100:.4f}")
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    json.dump({'experiment': args.out.split('/')[-1], 'Acc_POR': per_target['POR'],
               'Acc_PERM': per_target['PERM'], 'Acc_SW': per_target['SW'],
               'Total_Score': total * 100, 'n_features': len(feat_cols),
               'note': 'honest: predicted-gate snapping'},
              open(out / 'metrics.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
