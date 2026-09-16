"""Stacked meta-learner: per-point model blending to exploit model diversity.

Strategy:
  - Keep the fused gate (near-optimal at F1=0.91-0.96) for boundary detection
  - Replace regression with a stacked XGBoost that blends GBM/UF/TM/TabPFN/R1413
    predictions using model outputs + curve features as meta-features
  - All base predictions are OOF (honest); meta-learner trained fold-aware

Usage:
    cd RPPWLC && python scripts/stacked_meta.py [--max-depth 6] [--n-est 500]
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

from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold


def load_selector():
    s = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    s['logId'] = s['logId'].astype(str)
    return s


def load_tabpfn_por(s):
    """Load TabPFN POR predictions (from R19_por_gain)."""
    try:
        pts = pd.concat([pd.read_parquet(PROJECT_ROOT / f'experiments/R19_por_gain/fold{f}_points.parquet')
                         for f in range(5)], ignore_index=True)
        pts['logId'] = pts['logId'].astype(str)
        s = s.merge(pts[['logId', 'row_idx', 'new_reg']].rename(columns={'new_reg': 'POR_reg_tabpfn'}),
                    on=['logId', 'row_idx'], how='left')
    except Exception as e:
        print(f"Warning: TabPFN POR not available: {e}")
        s['POR_reg_tabpfn'] = np.nan
    return s


def load_tabpfn_perm(s):
    """Load TabPFN PERM predictions (from WS_C_tabpfn_perm)."""
    try:
        d = np.load(PROJECT_ROOT / 'experiments/WS_C_tabpfn_perm/oof.npz', allow_pickle=True)
        ddf = pd.DataFrame({'logId': d['logId'].astype(str), 'perm_tabpfn': d['perm_reg'].astype(float)})
        ddf['row_idx'] = ddf.groupby('logId').cumcount()
        s['row_idx'] = s.groupby('logId').cumcount()
        s = s.merge(ddf[['logId', 'row_idx', 'perm_tabpfn']], on=['logId', 'row_idx'], how='left')
    except Exception as e:
        print(f"Warning: TabPFN PERM not available: {e}")
        s['PERM_reg_tabpfn'] = np.nan
    return s


def load_r1413_sw(s):
    """Load R1413 SW predictions."""
    try:
        d = np.load(PROJECT_ROOT / 'experiments/R1413_sw_D/sw_oof.npz', allow_pickle=True)
        ddf = pd.DataFrame({'logId': d['logId'].astype(str), 'sw_r1413': d['sw_reg'].astype(float)})
        ddf['row_idx'] = ddf.groupby('logId').cumcount()
        if 'row_idx' not in s.columns:
            s['row_idx'] = s.groupby('logId').cumcount()
        s = s.merge(ddf[['logId', 'row_idx', 'sw_r1413']], on=['logId', 'row_idx'], how='left')
    except Exception as e:
        print(f"Warning: R1413 SW not available: {e}")
        s['SW_reg_r1413'] = np.nan
    return s


def load_well_curves():
    """Load basic well curve features from cached data."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.preprocessing import prepare_all_wells, load_config
    cfg = load_config()
    cfg['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / cfg['train_dir'], config=cfg,
                              has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    # Build basic curve features per point
    CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
    rows = []
    for w in sorted(wells):
        d = wells[w]
        N = len(d['depth'])
        ch = d['channels']
        dep = np.asarray(d['depth'])
        row = {'logId': w, 'row_idx': np.arange(N), 'DEPTH': dep}
        for c in CURVES:
            v = np.asarray(ch.get(c, np.zeros(N, np.float32)), np.float64)
            row[c] = v
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True)


def build_meta_features(s, target):
    """Build meta-feature matrix for a target."""
    models = ['gbm', 'uf', 'tm', 'fus']
    
    # Add TabPFN/R1413 if available
    extra_reg_cols = []
    if target == 'POR' and 'POR_reg_tabpfn' in s.columns:
        extra_reg_cols.append('POR_reg_tabpfn')
    if target == 'PERM' and 'PERM_reg_tabpfn' in s.columns:
        extra_reg_cols.append('PERM_reg_tabpfn')
    if target == 'SW' and 'SW_reg_r1413' in s.columns:
        extra_reg_cols.append('SW_reg_r1413')
    
    features = {}
    t = target
    
    # Model regression predictions (clipped)
    for m in models:
        col = f'{t}_reg_{m}'
        if col in s.columns:
            features[f'reg_{m}'] = np.clip(s[col].values, *VR[t])
    
    # Extra model predictions
    for col in extra_reg_cols:
        short = col.replace(f'{t}_reg_', 'reg_')
        features[short] = np.clip(s[col].values, *VR[t])
    
    # Gate probabilities
    for m in models:
        col = f'{t}_gate_{m}'
        if col in s.columns:
            features[f'gate_{m}'] = s[col].values
    
    # Regression statistics across models
    reg_cols = [c for c in features if c.startswith('reg_')]
    if len(reg_cols) >= 2:
        reg_stack = np.stack([features[c] for c in reg_cols], axis=1)
        features['reg_mean'] = np.nanmean(reg_stack, axis=1)
        features['reg_std'] = np.nanstd(reg_stack, axis=1)
        features['reg_range'] = np.nanmax(reg_stack, axis=1) - np.nanmin(reg_stack, axis=1)
        features['reg_median'] = np.nanmedian(reg_stack, axis=1)
        # Relative position within range
        for c in reg_cols:
            features[f'{c}_rank'] = np.nanmean(reg_stack <= features[c].reshape(-1, 1), axis=1)
    
    # Gate statistics
    gate_cols = [c for c in features if c.startswith('gate_')]
    if len(gate_cols) >= 2:
        gate_stack = np.stack([features[c] for c in gate_cols], axis=1)
        features['gate_mean'] = np.nanmean(gate_stack, axis=1)
        features['gate_std'] = np.nanstd(gate_stack, axis=1)
        features['gate_min'] = np.nanmin(gate_stack, axis=1)
        features['gate_max'] = np.nanmax(gate_stack, axis=1)
    
    # Curve-derived features (depth, GR, RT, DEN are most informative)
    for c in ['DEPTH', 'GR', 'RT', 'DEN', 'CNL', 'AC', 'PE']:
        if c in s.columns:
            features[c] = s[c].values
    
    # Log-transformed curves (RT and PERM are log-scaled)
    if 'RT' in s.columns:
        features['log_RT'] = np.log1p(np.maximum(s['RT'].values, 0))
    if 'RXO' in s.columns:
        features['log_RXO'] = np.log1p(np.maximum(s['RXO'].values, 0))
    
    # Depth-normalized features
    if 'DEPTH' in s.columns:
        dep = s['DEPTH'].values
        # Per-well depth position
        if 'logId' in s.columns:
            for lid in s['logId'].unique():
                mask = s['logId'].values == lid
                d = dep[mask]
                span = max(d[-1] - d[0], 1e-6) if len(d) > 1 else 1.0
                features.setdefault('depth_pos', np.full(len(s), np.nan))
                features['depth_pos'][mask] = (d - d[0]) / span
    
    # Cross-features: model prediction * gate probability
    for m in models:
        rkey = f'reg_{m}'
        gkey = f'gate_{m}'
        if rkey in features and gkey in features:
            features[f'{rkey}_x_{gkey}'] = features[rkey] * features[gkey]
    
    return features


def train_meta_learner(s, target, n_est=500, max_depth=6, lr=0.05):
    """Train a stacked meta-learner for one target using OOF protocol."""
    from xgboost import XGBRegressor
    
    t = target
    y = s[f'{t}_y'].values
    v = s[f'{t}_valid'].values
    b = s[f'{t}_bnd'].values
    nb = v & ~b & np.isfinite(y)
    folds = s['fold'].values
    
    features = build_meta_features(s, t)
    feat_names = sorted(features.keys())
    X = np.column_stack([features[c] for c in feat_names]).astype(np.float32)
    
    # Replace inf/nan in features with 0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"\n{target}: X={X.shape} features={len(feat_names)} nb={nb.sum()}")
    
    # Transform target
    if t == 'PERM':
        fwd = lambda z: np.log10(np.maximum(z, 1e-5))
        inv = lambda z: 10 ** z
    elif t == 'POR':
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)
        inv = lambda z: np.exp(z) - 0.01
    else:
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)
        inv = lambda z: np.exp(z) - 1.0
    
    # OOF predictions from meta-learner
    meta_pred = np.full(len(X), np.nan)
    
    params = dict(
        n_estimators=n_est, learning_rate=lr, max_depth=max_depth,
        min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
        random_state=2026, n_jobs=8
    )
    
    for f in sorted(np.unique(folds)):
        tr = nb & (folds != f)
        te = v & (folds == f)
        
        Xtr, ytr = X[tr], fwd(y[tr])
        
        mdl = XGBRegressor(**params)
        mdl.fit(Xtr, ytr)
        
        raw_pred = inv(mdl.predict(X[te]))
        meta_pred[te] = np.clip(raw_pred, *VR[t])
        
        # Fold-level metrics
        te_nb = te & ~b
        fold_acc = float(off_acc(y[te_nb], meta_pred[te_nb], t).mean()) if te_nb.sum() > 0 else 0
        fus_acc = float(off_acc(y[te_nb], np.clip(s[f'{t}_reg_fus'].values[te_nb], *VR[t]), t).mean()) if te_nb.sum() > 0 else 0
        print(f"  fold{f}: meta_nb={fold_acc:.4f} fus_nb={fus_acc:.4f} delta={fold_acc-fus_acc:+.4f} (n_tr={tr.sum()} n_te={te.sum()})")
    
    return meta_pred, feat_names, X


def evaluate(s, meta_preds, out_dir):
    """Evaluate meta-learner predictions with gate + LOO thresholds."""
    folds = s['fold'].values
    results = {}
    total = 0
    
    for t in TARGETS:
        y = s[f'{t}_y'].values
        v = s[f'{t}_valid'].values
        b = s[f'{t}_bnd'].values
        nb = v & ~b
        gate = s[f'{t}_gate_fus'].values
        reg_fus = np.clip(s[f'{t}_reg_fus'].values, *VR[t])
        
        if t in meta_preds:
            reg_meta = meta_preds[t]
        else:
            reg_meta = reg_fus
        
        # LOO thresholds for meta regression
        thrs_meta = {}
        for f in sorted(np.unique(folds)):
            fit = v & (folds != f)
            thrs_meta[int(f)] = search_threshold(gate[fit], reg_meta[fit], y[fit], t)[0]
        thr_pt_meta = np.array([thrs_meta[int(f)] for f in folds])
        pred_meta = np.where(gate >= thr_pt_meta, BOUND[t], reg_meta)
        
        # LOO thresholds for baseline (fus)
        thrs_base = {}
        for f in sorted(np.unique(folds)):
            fit = v & (folds != f)
            thrs_base[int(f)] = search_threshold(gate[fit], reg_fus[fit], y[fit], t)[0]
        thr_pt_base = np.array([thrs_base[int(f)] for f in folds])
        pred_base = np.where(gate >= thr_pt_base, BOUND[t], reg_fus)
        
        acc_meta = float(off_acc(y[v], pred_meta[v], t).mean())
        acc_base = float(off_acc(y[v], pred_base[v], t).mean())
        nb_meta = float(off_acc(y[nb], reg_meta[nb], t).mean())
        nb_base = float(off_acc(y[nb], reg_fus[nb], t).mean())
        
        contrib_meta = TW[t] * acc_meta * 100
        contrib_base = TW[t] * acc_base * 100
        total += contrib_meta
        
        results[t] = {
            'meta_full': acc_meta, 'base_full': acc_base,
            'meta_nb': nb_meta, 'base_nb': nb_base,
            'meta_thr': thrs_meta, 'base_thr': thrs_base,
            'contrib_meta': contrib_meta, 'contrib_base': contrib_base,
            'delta': contrib_meta - contrib_base
        }
        
        print(f"{t}: meta_full={acc_meta:.4f} base_full={acc_base:.4f} "
              f"meta_nb={nb_meta:.4f} base_nb={nb_base:.4f} "
              f"delta={results[t]['delta']:+.3f}")
        print(f"  meta_thr={thrs_meta} base_thr={thrs_base}")
    
    results['total_meta'] = total
    results['total_base'] = sum(TW[t] * results[t]['base_full'] * 100 for t in TARGETS)
    results['total_delta'] = total - results['total_base']
    print(f"\nTotal: meta={total:.3f} base={results['total_base']:.3f} delta={results['total_delta']:+.3f}")
    
    # Per-fold analysis
    print("\nPer-fold total scores:")
    for f in sorted(np.unique(folds)):
        fold_total_meta = 0
        fold_total_base = 0
        for t in TARGETS:
            y = s[f'{t}_y'].values
            v = s[f'{t}_valid'].values & (folds == f)
            gate = s[f'{t}_gate_fus'].values
            reg_fus = np.clip(s[f'{t}_reg_fus'].values, *VR[t])
            reg_meta = meta_preds.get(t, reg_fus)
            
            thr_m = results[t]['meta_thr'].get(int(f), 0.5)
            thr_b = results[t]['base_thr'].get(int(f), 0.5)
            pred_m = np.where(gate >= thr_m, BOUND[t], reg_meta)
            pred_b = np.where(gate >= thr_b, BOUND[t], reg_fus)
            
            fold_total_meta += TW[t] * float(off_acc(y[v], pred_m[v], t).mean()) * 100
            fold_total_base += TW[t] * float(off_acc(y[v], pred_b[v], t).mean()) * 100
        
        delta = fold_total_meta - fold_total_base
        print(f"  fold{f}: meta={fold_total_meta:.3f} base={fold_total_base:.3f} delta={delta:+.3f}")
    
    json.dump(results, open(out_dir / 'metrics.json', 'w'), indent=2, default=float)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-est', type=int, default=500)
    ap.add_argument('--max-depth', type=int, default=6)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--out', default='experiments/R20_stacked_meta')
    ap.add_argument('--with-curves', action='store_true', default=True,
                    help='Include curve features (DEPTH, GR, RT, etc)')
    args = ap.parse_args()
    
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    
    print("Loading selector...")
    s = load_selector()
    
    print("Loading extra model predictions...")
    s = load_tabpfn_por(s)
    s = load_tabpfn_perm(s)
    s = load_r1413_sw(s)
    
    # Add row_idx if not present
    if 'row_idx' not in s.columns:
        s['row_idx'] = s.groupby('logId').cumcount()
    
    if args.with_curves:
        print("Loading well curves...")
        curves = load_well_curves()
        curves['logId'] = curves['logId'].astype(str)
        s = s.merge(curves, on=['logId', 'row_idx'], how='left', suffixes=('', '_curve'))
        # Handle duplicate DEPTH columns
        if 'DEPTH_curve' in s.columns:
            s['DEPTH'] = s['DEPTH'].fillna(s['DEPTH_curve'])
            s.drop(columns=['DEPTH_curve'], inplace=True)
    
    print(f"Selector shape: {s.shape}")
    
    meta_preds = {}
    all_feat_names = {}
    for t in TARGETS:
        print(f"\n{'='*60}")
        print(f"Training meta-learner for {t}...")
        print(f"{'='*60}")
        meta_pred, feat_names, X = train_meta_learner(
            s, t, n_est=args.n_est, max_depth=args.max_depth, lr=args.lr)
        meta_preds[t] = meta_pred
        all_feat_names[t] = feat_names
    
    # Feature importance analysis
    print("\n" + "="*60)
    print("Feature importance (top 10 per target):")
    print("="*60)
    for t in TARGETS:
        # Retrain one model to get importances
        y = s[f'{t}_y'].values
        v = s[f'{t}_valid'].values
        b = s[f'{t}_bnd'].values
        nb = v & ~b & np.isfinite(y)
        features = build_meta_features(s, t)
        feat_names = sorted(features.keys())
        X = np.column_stack([features[c] for c in feat_names]).astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        from xgboost import XGBRegressor
        if t == 'PERM':
            fwd = lambda z: np.log10(np.maximum(z, 1e-5))
        elif t == 'POR':
            fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)
        else:
            fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)
        
        mdl = XGBRegressor(n_estimators=args.n_est, learning_rate=args.lr,
                           max_depth=args.max_depth, tree_method='hist',
                           random_state=2026, n_jobs=8)
        mdl.fit(X[nb], fwd(y[nb]))
        imp = mdl.feature_importances_
        top_idx = np.argsort(imp)[::-1][:10]
        print(f"\n{t}:")
        for i in top_idx:
            print(f"  {feat_names[i]:30s}: {imp[i]:.4f}")
    
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    results = evaluate(s, meta_preds, out)
    
    # Save predictions
    np.savez_compressed(out / 'meta_pred.npz',
                        **{f'{t}_meta_reg': meta_preds[t] for t in TARGETS},
                        folds=s['fold'].values,
                        logId=s['logId'].values)
    print(f"\nSaved predictions to {out / 'meta_pred.npz'}")
    print(f"Saved metrics to {out / 'metrics.json'}")


if __name__ == '__main__':
    main()
