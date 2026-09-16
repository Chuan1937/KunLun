"""LightGBM baseline with enhanced hyperparameters.

Uses the same rich features as E400D/E600A but with LightGBM for potentially
better performance. Tests both standard and enhanced (with Archie) features.

Usage:
    python scripts/lgbm_baseline.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from src.preprocessing import load_config, load_well, clean_raw_df
from src.features import build_features_for_well, get_feature_columns

BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}
TARGETS = ['POR', 'PERM', 'SW']
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
EPS = 1e-5


def clean_target(v, t):
    v = v.astype(np.float64).copy()
    v[np.abs(v + 99999) < 1e-3] = np.nan
    v[v < -1e6] = np.nan
    valid = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
    if t == 'PERM': valid &= v > 0
    return v, valid


def search_threshold(gate, reg, yt, valid, t):
    eps = 1e-5
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.005, 0.995, 0.005):
        pred = reg.copy(); pred[gate >= thr] = BOUND[t]
        yp = pred[valid]; yv = yt[valid]
        if t == 'POR':
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yv) / (0.08 * (np.abs(yv) + eps))))
        elif t == 'PERM':
            acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / yv))))
        else:
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yv) / (0.05 * (np.abs(yv) + eps))))
        if acc > best_acc: best_acc, best_thr = acc, thr
    return float(best_thr), float(best_acc)


def main():
    cfg = load_config()
    tdir = PROJECT_ROOT / cfg['train_dir']
    files = sorted(tdir.glob('*.txt'))
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))

    print(f"Building features for {len(files)} wells ...")
    Xs, Ys, wids, fold_arr = [], {t: [] for t in TARGETS}, [], []
    feat_cols = None
    for i, fp in enumerate(files):
        raw = load_well(fp); lid = fp.stem
        df = clean_raw_df(raw, cfg)
        feats, _ = build_features_for_well(df)
        drop = [c for c in cfg.get('drop_columns', []) if c in feats.columns]
        if drop: feats = feats.drop(columns=drop)
        if feat_cols is None: feat_cols = get_feature_columns(feats)
        feats = feats.reindex(columns=feat_cols, fill_value=np.nan)
        X = feats.values.astype(np.float32); X[~np.isfinite(X)] = np.nan
        Xs.append(X)
        for t in TARGETS: Ys[t].append(df[t].values.astype(np.float32))
        wids.extend([lid] * len(df))
        fold_arr.extend([wf[lid]] * len(df))
        if (i+1) % 20 == 0: print(f"  {i+1}/{len(files)}")

    X = np.concatenate(Xs, 0)
    y = {t: np.concatenate(Ys[t]) for t in TARGETS}
    folds = np.array(fold_arr)
    print(f"X={X.shape} features={len(feat_cols)}")

    # LightGBM params - optimized for accuracy
    CLS_PARAMS = dict(
        n_estimators=2000, learning_rate=0.02, max_depth=7, num_leaves=63,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.1, reg_lambda=3, random_state=2026, n_jobs=8,
        verbose=-1, importance_type='gain')
    REG_PARAMS = dict(
        n_estimators=2000, learning_rate=0.02, max_depth=8, num_leaves=127,
        min_child_samples=15, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.1, reg_lambda=3, random_state=2026, n_jobs=8,
        verbose=-1, importance_type='gain',
        objective='huber', huber_delta=0.5)  # Huber loss for robustness

    oof = {t: {'gate': np.full(len(X), np.nan), 'reg': np.full(len(X), np.nan)}
           for t in TARGETS}
    ylog = {}

    for t in TARGETS:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        ylog[t] = v

        for f in range(5):
            tr = (folds != f) & valid
            vl = (folds == f) & valid
            t0 = time.time()

            # Gate
            clf = lgb.LGBMClassifier(**CLS_PARAMS)
            clf.fit(X[tr], bnd[tr].astype(int))
            oof[t]['gate'][vl] = clf.predict_proba(X[vl])[:, 1]

            # Regression (non-boundary only)
            reg_tr = tr & (~bnd)
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5))
                inv = lambda z: 10 ** z
            elif t == 'POR':
                fwd = lambda z: np.log(np.maximum(z, 0) + 0.01)
                inv = lambda z: np.exp(z) - 0.01
            else:
                fwd = lambda z: np.log(np.maximum(z, 0) + 1.0)
                inv = lambda z: np.exp(z) - 1.0

            reg = lgb.LGBMRegressor(**REG_PARAMS)
            reg.fit(X[reg_tr], fwd(v[reg_tr]))
            rv = inv(reg.predict(X[vl]))
            oof[t]['reg'][vl] = np.clip(rv, *VR[t])

            print(f"  {t} fold{f} done in {time.time()-t0:.0f}s")

    # Honest evaluation
    print("\n--- Per-fold honest OOF ---")
    per_target = {}
    for t in TARGETS:
        _, valid = clean_target(ylog[t], t)
        accs = []
        for f in range(5):
            fit = np.isin(folds, [g for g in range(5) if g != f]) & valid
            g_fit = oof[t]['gate'][fit]
            thr, _ = search_threshold(g_fit, oof[t]['reg'][fit], ylog[t][fit],
                                      np.ones(g_fit.shape, dtype=bool), t)
            m = (folds == f) & valid
            pred = oof[t]['reg'][m].copy()
            pred[oof[t]['gate'][m] >= thr] = BOUND[t]
            yp = pred; ytv = ylog[t][m]; eps = 1e-5
            if t == 'POR':
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - ytv) / (0.08 * (np.abs(ytv) + eps))))
            elif t == 'PERM':
                acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / ytv))))
            else:
                acc = np.mean(np.maximum(0, 1 - np.abs(yp - ytv) / (0.05 * (np.abs(ytv) + eps))))
            accs.append(acc)
            print(f"  {t} fold{f}: thr={thr:.3f} acc={acc:.4f}")
        per_target[t] = np.mean(accs)
        print(f"  {t} mean acc = {per_target[t]:.4f}")

    total = sum(TW[t] * per_target[t] for t in TARGETS) * 100
    print(f"\nLightGBM Total_Score = {total:.4f}")

    # Compare with E600A
    e600a = {'POR': 0.7583, 'PERM': 0.8969, 'SW': 0.7441, 'Total': 80.18}
    print(f"\nvs E600A baseline:")
    for t in TARGETS:
        delta = per_target[t] - e600a[t]
        print(f"  {t}: {per_target[t]:.4f} vs {e600a[t]:.4f} delta={delta:+.4f}")
    print(f"  Total: {total:.2f} vs {e600a['Total']:.2f} delta={total-e600a['Total']:+.2f}")

    out = PROJECT_ROOT / 'experiments' / 'lgbm_baseline'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'oof.npz', folds=folds,
                        **{f'{t}_gate': oof[t]['gate'] for t in TARGETS},
                        **{f'{t}_reg': oof[t]['reg'] for t in TARGETS},
                        **{f'{t}_y': ylog[t] for t in TARGETS})
    json.dump({'experiment': 'lgbm_baseline', 'Acc_POR': per_target['POR'],
               'Acc_PERM': per_target['PERM'], 'Acc_SW': per_target['SW'],
               'Total_Score': total, 'n_features': len(feat_cols),
               'note': 'LightGBM + Huber loss + 2000 trees'},
              open(out / 'metrics.json', 'w'), indent=2)
    print(f"Saved to {out / 'metrics.json'}")


if __name__ == '__main__':
    main()
