"""Aggressive SW improvement: Archie equation as physics regressor + enhanced features.

Archie: SW = (a * Rw / (POR^m * RT))^(1/n)
Estimate Rw per well from low percentile of RT in known water-bearing intervals.
Use multiple (a,m,n) combinations as features.

Also adds enhanced physics features for all targets.

Usage:
    python scripts/aggressive_physics.py
"""
import json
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

from src.preprocessing import load_config, load_well, clean_raw_df
from src.features import build_features_for_well, get_feature_columns
from src.metric import compute_metrics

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
        yv = yt[valid]
        if t == 'POR':
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yv) / (0.08 * (np.abs(yv) + eps))))
        elif t == 'PERM':
            acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / yv))))
        else:
            acc = np.mean(np.maximum(0, 1 - np.abs(yp - yv) / (0.05 * (np.abs(yv) + eps))))
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    return float(best_thr), float(best_acc)


def off_acc(yt, yp, t):
    yt = np.asarray(yt, dtype=np.float64)
    yp = np.asarray(yp, dtype=np.float64)
    if t == 'PERM':
        e = np.abs(np.log10(np.clip(yp / np.maximum(yt, EPS), EPS, None)))
    elif t == 'POR':
        e = np.abs(yp - yt) / (0.08 * (np.abs(yt) + EPS))
    else:
        e = np.abs(yp - yt) / (0.05 * (np.abs(yt) + EPS))
    return np.maximum(0.0, 1.0 - e)


def add_archie_sw_features(df):
    """Add Archie equation SW predictions as features."""
    eps = 1e-5
    # Use density porosity as POR estimate
    por_cols = [c for c in df.columns if c.startswith('phiD_') or c == 'phiN' or c == 'phiS']
    
    if 'RT' not in df.columns:
        return df
    
    rt = np.maximum(df['RT'].values.astype(np.float64), eps)
    log_rt = np.log(rt)
    
    # Estimate Rw from low percentile of RT in this well
    rt_valid = rt[np.isfinite(rt) & (rt > 0)]
    if len(rt_valid) > 10:
        rw_p5 = np.percentile(rt_valid, 5)
        rw_p10 = np.percentile(rt_valid, 10)
        rw_p15 = np.percentile(rt_valid, 15)
    else:
        rw_p5 = rw_p10 = rw_p15 = 0.1  # default
    
    # Get best porosity estimate
    for por_col in ['phiD_265', 'phiD_271', 'phiN']:
        if por_col not in df.columns:
            continue
        phi = np.clip(df[por_col].values.astype(np.float64), eps, 0.6)
        log_phi = np.log(phi)
        
        for rw_name, rw_val in [('p5', rw_p5), ('p10', rw_p10), ('p15', rw_p15)]:
            for m in [1.5, 2.0, 2.5]:
                for n in [1.5, 2.0, 2.5]:
                    # SW = (a * Rw / (phi^m * RT))^(1/n)
                    # log(SW) = (1/n) * log(a * Rw / (phi^m * RT))
                    # = (1/n) * (log(Rw) - m*log(phi) - log(RT))  [a=1]
                    log_sw = (1.0/n) * (np.log(rw_val) - m * log_phi - log_rt)
                    sw_pred = np.clip(np.exp(log_sw), 0, 1)
                    
                    tag = f'archie_{por_col}_{rw_name}_m{m}_n{n}'
                    df[tag] = sw_pred.astype(np.float32)
    
    # Also add RT/phi ratio features (proxy for water saturation)
    for por_col in ['phiD_265', 'phiD_271', 'phiN']:
        if por_col not in df.columns:
            continue
        phi = np.clip(df[por_col].values.astype(np.float64), eps, 0.6)
        # R0 = Rw / phi^m (formation factor * Rw)
        for m in [1.5, 2.0, 2.5]:
            r0 = rw_p5 / (phi ** m)
            sw_ratio = np.clip(rt / np.maximum(r0, eps), 0.01, 1000)
            df[f'RT_R0_ratio_{por_col}_m{m}'] = np.log(sw_ratio).astype(np.float32)
    
    return df


def main():
    cfg = load_config()
    tdir = PROJECT_ROOT / cfg['train_dir']
    files = sorted(tdir.glob('*.txt'))
    
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    
    print(f"Building enhanced features for {len(files)} wells ...")
    Xs, Ys, wids, fold_arr = [], {t: [] for t in TARGETS}, [], []
    feat_cols = None
    
    for i, fp in enumerate(files):
        raw = load_well(fp)
        lid = fp.stem
        df = clean_raw_df(raw, cfg)
        feats, _ = build_features_for_well(df)
        
        # Add Archie SW features
        feats = add_archie_sw_features(feats)
        
        drop_cols = [c for c in cfg.get('drop_columns', []) if c in feats.columns]
        if drop_cols:
            feats = feats.drop(columns=drop_cols)
        if feat_cols is None:
            feat_cols = get_feature_columns(feats)
        feats = feats.reindex(columns=feat_cols, fill_value=np.nan)
        X = feats.values.astype(np.float32)
        X[~np.isfinite(X)] = np.nan
        Xs.append(X)
        for t in TARGETS:
            Ys[t].append(df[t].values.astype(np.float32))
        wids.extend([lid] * len(df))
        fold_arr.extend([wf[lid]] * len(df))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(files)} wells")
    
    X = np.concatenate(Xs, 0)
    y = {t: np.concatenate(Ys[t]) for t in TARGETS}
    folds = np.array(fold_arr)
    print(f"X={X.shape} features={len(feat_cols)} wells={len(files)}")
    
    # Count new Archie features
    archie_cols = [c for c in feat_cols if 'archie' in c or 'RT_R0' in c]
    print(f"Archie features: {len(archie_cols)}")
    
    CLS = dict(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10,
               subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
               max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)
    REG = dict(n_estimators=800, learning_rate=0.05, max_depth=7, min_child_weight=10,
               subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
               max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)
    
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
            clf = XGBClassifier(**CLS)
            clf.fit(X[tr], bnd[tr].astype(int))
            oof[t]['gate'][vl] = clf.predict_proba(X[vl])[:, 1]
            
            # Regression (on non-boundary)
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
            
            reg_model = XGBRegressor(**REG)
            reg_model.fit(X[reg_tr], fwd(v[reg_tr]))
            rv = inv(reg_model.predict(X[vl]))
            oof[t]['reg'][vl] = np.clip(rv, *VR[t])
            
            print(f"  {t} fold{f} done in {time.time()-t0:.0f}s")
    
    # Honest evaluation
    print("\n--- Per-fold honest OOF ---")
    per_target = {}
    for t in TARGETS:
        _, valid = clean_target(ylog[t], t)
        yt = ylog[t][valid]
        accs = []
        for f in range(5):
            fit = np.isin(folds, [g for g in range(5) if g != f]) & valid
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
            accs.append(acc)
            print(f"  {t} fold{f}: thr={thr:.3f} acc={acc:.4f}")
        per_target[t] = np.mean(accs)
        print(f"  {t} mean acc = {per_target[t]:.4f}")
    
    total = sum(TW[t] * per_target[t] for t in TARGETS) * 100
    print(f"\nHONEST GBM + ARCHIE Total_Score = {total:.4f}")
    
    # Save
    out = PROJECT_ROOT / 'experiments' / 'aggressive_physics'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'oof.npz',
                        folds=folds,
                        **{f'{t}_gate': oof[t]['gate'] for t in TARGETS},
                        **{f'{t}_reg': oof[t]['reg'] for t in TARGETS},
                        **{f'{t}_y': ylog[t] for t in TARGETS})
    json.dump({'experiment': 'aggressive_physics',
               'Acc_POR': per_target['POR'], 'Acc_PERM': per_target['PERM'],
               'Acc_SW': per_target['SW'], 'Total_Score': total,
               'n_features': len(feat_cols), 'n_archie_features': len(archie_cols),
               'note': 'honest GBM + Archie SW features'},
              open(out / 'metrics.json', 'w'), indent=2)
    print(f"Saved to {out / 'metrics.json'}")


if __name__ == '__main__':
    main()
