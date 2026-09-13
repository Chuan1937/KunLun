"""E400C: honest GBM gate + regression baseline.

Reproduces the old pipeline's model family but removes the label leakage: the
validation predictions are snapped using the *predicted* gate probability with a
threshold search, never the ground-truth boundary mask.

Usage:
    python scripts/gbm_honest.py --out experiments/E400C_gbm_honest
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import prepare_all_wells, load_config, get_feature_channel_names
from src.metric import compute_metrics

BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}
TARGETS = ['POR', 'PERM', 'SW']

CLS = dict(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10,
           subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
           max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)
REG = dict(n_estimators=800, learning_rate=0.05, max_depth=7, min_child_weight=10,
           subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
           max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)


def build_flat(wells, feat_names):
    Xs, ys, folds, well_ids = [], {t: [] for t in TARGETS}, [], []
    for lid, d in wells.items():
        ch = d['channels']
        N = len(d['depth'])
        Xs.append(np.stack([ch.get(n, np.zeros(N, dtype=np.float32))
                            for n in feat_names], axis=1))
        for t in TARGETS:
            ys[t].append(d['targets'][t])
        well_ids.extend([lid] * N)
    X = np.nan_to_num(np.concatenate(Xs, 0), nan=-999.0)
    y = {t: np.concatenate(ys[t], 0).astype(np.float32) for t in TARGETS}
    return X, y, well_ids


def clean_target(v, t):
    v = v.astype(np.float64).copy()
    v[np.abs(v + 99999) < 1e-3] = np.nan
    v[v < -1e6] = np.nan
    valid = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
    if t == 'PERM':
        valid &= v > 0
    return v, valid


def search_threshold(gate, reg, yt, valid, t):
    eps = 1e-5
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.005, 0.995, 0.005):
        pred = reg.copy()
        pred[gate >= thr] = BOUND[t]
        yp = pred[valid]
        if t == 'POR':
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
        elif t == 'PERM':
            acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / yt))))
        else:
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    return float(best_thr), float(best_acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/E400C_gbm_honest')
    ap.add_argument('--folds', default='0,1,2,3,4')
    args = ap.parse_args()

    config = load_config()
    wells = prepare_all_wells(PROJECT_ROOT / config['train_dir'], config=config,
                              has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_v2')
    feat = get_feature_channel_names()
    X, y, well_ids = build_flat(wells, feat)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in well_ids])
    print(f"X={X.shape}, features={len(feat)}, wells={len(wells)}")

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
            gate_vl = clf.predict_proba(X[vl])[:, 1]

            reg_tr = tr & (~bnd)
            reg_model = XGBRegressor(**REG)
            if t == 'PERM':
                reg_model.fit(X[reg_tr], np.log10(np.maximum(v[reg_tr], 1e-5)))
            else:
                reg_model.fit(X[reg_tr], v[reg_tr])
            reg_vl = reg_model.predict(X[vl])
            if t == 'PERM':
                reg_vl = 10 ** reg_vl
            reg_vl = np.clip(reg_vl, *VR[t])

            oof[t]['gate'][vl] = gate_vl
            oof[t]['reg'][vl] = reg_vl
            print(f"  {t} fold{f} done in {time.time()-t0:.0f}s "
                  f"(train bnd={bnd[tr].mean():.3f})")

    # threshold search on pooled OOF (leave-one-fold-out to avoid overfit)
    print("\n--- per-fold honest OOF (threshold fitted on other folds) ---")
    per_target = {}
    for t in TARGETS:
        _, valid = clean_target(ylog[t], t)
        yt = ylog[t][valid]
        thr_folds, accs = [], []
        for f in use_folds:
            fit = np.isin(folds, [g for g in use_folds if g != f]) & valid
            g_fit = oof[t]['gate'][fit]
            thr, _ = search_threshold(g_fit, oof[t]['reg'][fit], ylog[t][fit],
                                      np.ones(g_fit.shape, dtype=bool), t)
            m = (folds == f) & valid
            pred = oof[t]['reg'][m].copy()
            pred[oof[t]['gate'][m] >= thr] = BOUND[t]
            yp = pred
            ytv = ylog[t][m]
            eps = 1e-5
            if t == 'POR':
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - ytv) / (0.08 * (np.abs(ytv) + eps))))
            elif t == 'PERM':
                acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / ytv))))
            else:
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - ytv) / (0.05 * (np.abs(ytv) + eps))))
            thr_folds.append(thr); accs.append(acc)
            print(f"  {t} fold{f}: thr={thr:.3f} acc={acc:.4f}")
        per_target[t] = np.mean(accs)
        print(f"  {t} mean acc = {np.mean(accs):.4f}")

    total = 0.30 * per_target['POR'] + 0.35 * per_target['PERM'] + 0.35 * per_target['SW']
    print(f"\nHONEST GBM Total_Score = {total*100:.4f}")
    out = Path(PROJECT_ROOT / args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({'experiment': args.out.split('/')[-1],
               'Acc_POR': per_target['POR'], 'Acc_PERM': per_target['PERM'],
               'Acc_SW': per_target['SW'], 'Total_Score': total * 100,
               'note': 'honest: predicted-gate snapping, no oracle boundary'},
              open(out / 'metrics.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
