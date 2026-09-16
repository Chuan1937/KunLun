"""R20: Pseudo-labeling with test wells + CatBoost diversity.

Strategy:
  1. Load R19 submission as pseudo-labels for 10 test wells
  2. Train XGBoost/CatBoost on 80 train wells + 10 pseudo-labeled test wells
  3. Evaluate with 5-fold CV on real train wells only (pseudo wells always in train)
  
Usage:
    cd RPPWLC && python scripts/aggressive_r20.py [--approach pseudo|catboost|all]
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


def load_train_data():
    """Load training wells with rich features."""
    from src.preprocessing import prepare_all_wells, load_config, get_feature_channel_names
    config = load_config()
    config['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / config['train_dir'], config=config,
                              has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    feat_names = get_feature_channel_names(rich=True)
    
    Xs, ys, well_ids = [], {t: [] for t in TARGETS}, []
    for lid in sorted(wells):
        d = wells[lid]
        ch = d['channels']
        N = len(d['depth'])
        Xs.append(np.stack([ch.get(n, np.zeros(N, dtype=np.float32))
                            for n in feat_names], axis=1))
        for t in TARGETS:
            ys[t].append(np.asarray(d['targets'][t], dtype=np.float64))
        well_ids.extend([lid] * N)
    
    X = np.nan_to_num(np.concatenate(Xs, 0), nan=-999.0)
    y = {t: np.concatenate(ys[t], 0) for t in TARGETS}
    
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in well_ids])
    
    return X, y, np.array(well_ids), folds, feat_names


def load_pseudo_data(feat_names):
    """Load test well features + R19 pseudo-labels."""
    cache_dir = PROJECT_ROOT / 'cache' / 'test_wells_rich'
    test_files = sorted(cache_dir.glob('*.npz'))
    
    # Load R19 submission
    with open(PROJECT_ROOT / 'outputs' / 'best_submission_R19.json') as f:
        submission = json.load(f)
    sub_map = {}
    for w in submission['resultData']:
        sub_map[w['logId']] = w['predictions']
    
    Xs, pseudo_y = [], {t: [] for t in TARGETS}
    test_lids = []
    
    for fp in test_files:
        d = np.load(fp, allow_pickle=True)
        lid = fp.stem
        N = len(d['depth'])
        
        # Build feature matrix
        row = np.zeros((N, len(feat_names)), dtype=np.float32)
        for j, name in enumerate(feat_names):
            key = f'ch_{name}'
            if key in d:
                row[:, j] = d[key]
        Xs.append(row)
        test_lids.extend([lid] * N)
        
        # Extract pseudo-labels
        preds = sub_map.get(lid, [])
        por = np.full(N, np.nan)
        perm = np.full(N, np.nan)
        sw = np.full(N, np.nan)
        for i in range(min(N, len(preds))):
            por[i] = preds[i]['POR']
            perm[i] = preds[i]['PERM']
            sw[i] = preds[i]['SW']
        pseudo_y['POR'].append(por)
        pseudo_y['PERM'].append(perm)
        pseudo_y['SW'].append(sw)
    
    X_test = np.nan_to_num(np.concatenate(Xs, 0), nan=-999.0)
    pseudo_y = {t: np.concatenate(pseudo_y[t]) for t in TARGETS}
    test_lids = np.array(test_lids)
    
    # Stats
    print(f"Test wells: {len(test_files)}, points: {len(X_test)}")
    for t in TARGETS:
        bnd = np.isclose(pseudo_y[t], BOUND[t], atol=0.01)
        print(f"  {t}: boundary={bnd.sum()}/{len(bnd)} ({bnd.mean()*100:.1f}%)")
    
    return X_test, pseudo_y, test_lids


def evaluate_full(oof_gate, oof_reg, y, valid, bnd, folds, label=""):
    """Full evaluation with LOO thresholds."""
    results = {}
    total = 0
    
    for t in TARGETS:
        v = valid[t]
        yt = y[t]
        gate = oof_gate[t]
        reg = oof_reg[t]
        
        # LOO threshold
        thrs = {}
        for f in sorted(np.unique(folds)):
            fit = v & (folds != f)
            thr, _ = search_threshold(gate[fit], reg[fit], yt[fit], t)
            thrs[int(f)] = thr
        thr_pt = np.array([thrs[int(f)] for f in folds])
        pred = np.where(gate >= thr_pt, BOUND[t], reg)
        
        full_acc = float(off_acc(yt[v], pred[v], t).mean())
        nb = v & ~bnd[t]
        nb_acc = float(off_acc(yt[nb], reg[nb], t).mean()) if nb.sum() > 0 else 0
        contrib = TW[t] * full_acc * 100
        total += contrib
        
        results[t] = {'full': full_acc, 'nb': nb_acc, 'contrib': contrib, 'thr': thrs}
        print(f"  {t}: full={full_acc:.4f} nb={nb_acc:.4f} thr={list(thrs.values())}")
    
    results['total'] = total
    print(f"  {label} TOTAL: {total:.3f}")
    
    # Per-fold
    for f in sorted(np.unique(folds)):
        ft = 0
        for t in TARGETS:
            v = valid[t] & (folds == f)
            thr = results[t]['thr'].get(int(f), 0.5)
            pred = np.where(oof_gate[t] >= thr, BOUND[t], oof_reg[t])
            ft += TW[t] * float(off_acc(y[t][v], pred[v], t).mean()) * 100
        print(f"    fold{f}: {ft:.3f}")
    
    return results


def run_xgb_pseudo(X_tr, y_tr, folds_tr, well_ids, X_pseudo, y_pseudo, out_dir):
    """XGBoost with pseudo-labeled test wells."""
    from xgboost import XGBClassifier, XGBRegressor
    
    N_tr = len(X_tr)
    N_pseudo = len(X_pseudo)
    
    valid = {}
    bnd = {}
    for t in TARGETS:
        v = y_tr[t]
        valid[t] = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
        if t == 'PERM': valid[t] &= v > 0
        bnd[t] = np.isclose(v, BOUND[t], atol=1e-6) & valid[t]
    
    oof_gate = {t: np.full(N_tr, np.nan) for t in TARGETS}
    oof_reg = {t: np.full(N_tr, np.nan) for t in TARGETS}
    
    cls_params = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                      min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                      reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                      random_state=2026, n_jobs=8)
    reg_params = dict(n_estimators=800, learning_rate=0.05, max_depth=7,
                      min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                      reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                      random_state=2026, n_jobs=8)
    
    for f in sorted(np.unique(folds_tr)):
        tr = (folds_tr != f)
        vl = (folds_tr == f)
        
        for t in TARGETS:
            # Pseudo-labels for this target
            pseudo_bnd = np.isclose(y_pseudo[t], BOUND[t], atol=0.01)
            
            # Training data: real + pseudo
            X_comb = np.vstack([X_tr[tr], X_pseudo])
            y_comb = np.concatenate([y_tr[t][tr], y_pseudo[t]])
            
            t0 = time.time()
            # Gate: train on real + pseudo boundary labels
            v_tr = valid[t] & tr
            bnd_real = bnd[t][tr]
            bnd_pseudo_t = pseudo_bnd
            bnd_comb = np.concatenate([bnd_real, bnd_pseudo_t])
            
            clf = XGBClassifier(**cls_params)
            clf.fit(np.vstack([X_tr[v_tr], X_pseudo]), 
                    np.concatenate([bnd_real[:v_tr.sum()].astype(int), 
                                   bnd_pseudo_t.astype(int)]))
            oof_gate[t][vl] = clf.predict_proba(X_tr[vl])[:, 1]
            
            # Regression: train on non-boundary real + non-boundary pseudo
            nb_real = v_tr & ~bnd[t]
            nb_pseudo = ~pseudo_bnd
            X_reg = np.vstack([X_tr[nb_real], X_pseudo[nb_pseudo]])
            y_reg = np.concatenate([y_tr[t][nb_real], y_pseudo[t][nb_pseudo]])
            
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5))
                inv = lambda z: 10 ** z
            elif t == 'POR':
                fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)
                inv = lambda z: np.exp(z) - 0.01
            else:
                fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)
                inv = lambda z: np.exp(z) - 1.0
            
            reg_mdl = XGBRegressor(**reg_params)
            reg_mdl.fit(X_reg, fwd(y_reg))
            oof_reg[t][vl] = np.clip(inv(reg_mdl.predict(X_tr[vl])), *VR[t])
            
            print(f"  {t} fold{f}: {time.time()-t0:.0f}s (tr={X_comb.shape[0]} pseudo={N_pseudo})")
    
    print("\n--- XGBoost + Pseudo-labeling ---")
    results = evaluate_full(oof_gate, oof_reg, y_tr, valid, bnd, folds_tr, "XGB+Pseudo")
    json.dump(results, open(out_dir / 'metrics.json', 'w'), indent=2, default=float)
    return results


def run_catboost(X_tr, y_tr, folds_tr, well_ids, X_pseudo, y_pseudo, out_dir):
    """CatBoost with pseudo-labeled test wells."""
    from catboost import CatBoostClassifier, CatBoostRegressor
    
    N_tr = len(X_tr)
    
    valid = {}
    bnd = {}
    for t in TARGETS:
        v = y_tr[t]
        valid[t] = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
        if t == 'PERM': valid[t] &= v > 0
        bnd[t] = np.isclose(v, BOUND[t], atol=1e-6) & valid[t]
    
    oof_gate = {t: np.full(N_tr, np.nan) for t in TARGETS}
    oof_reg = {t: np.full(N_tr, np.nan) for t in TARGETS}
    
    for f in sorted(np.unique(folds_tr)):
        tr = (folds_tr != f)
        vl = (folds_tr == f)
        
        for t in TARGETS:
            pseudo_bnd = np.isclose(y_pseudo[t], BOUND[t], atol=0.01)
            v_tr = valid[t] & tr
            
            t0 = time.time()
            # Gate
            X_gate = np.vstack([X_tr[v_tr], X_pseudo])
            y_gate = np.concatenate([bnd[t][tr][:v_tr.sum()].astype(int),
                                     pseudo_bnd.astype(int)])
            clf = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6,
                                     l2_leaf_reg=3, subsample=0.8, random_seed=2026,
                                     thread_count=8, verbose=0)
            clf.fit(X_gate, y_gate)
            oof_gate[t][vl] = clf.predict_proba(X_tr[vl])[:, 1]
            
            # Regression
            nb_real = v_tr & ~bnd[t]
            nb_pseudo = ~pseudo_bnd
            X_reg = np.vstack([X_tr[nb_real], X_pseudo[nb_pseudo]])
            y_reg = np.concatenate([y_tr[t][nb_real], y_pseudo[t][nb_pseudo]])
            
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5))
                inv = lambda z: 10 ** z
            elif t == 'POR':
                fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)
                inv = lambda z: np.exp(z) - 0.01
            else:
                fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)
                inv = lambda z: np.exp(z) - 1.0
            
            reg = CatBoostRegressor(iterations=800, learning_rate=0.05, depth=7,
                                    l2_leaf_reg=3, subsample=0.8, random_seed=2026,
                                    thread_count=8, verbose=0)
            reg.fit(X_reg, fwd(y_reg))
            oof_reg[t][vl] = np.clip(inv(reg.predict(X_tr[vl])), *VR[t])
            
            print(f"  {t} fold{f}: {time.time()-t0:.0f}s")
    
    print("\n--- CatBoost + Pseudo-labeling ---")
    results = evaluate_full(oof_gate, oof_reg, y_tr, valid, bnd, folds_tr, "CB+Pseudo")
    json.dump(results, open(out_dir / 'metrics.json', 'w'), indent=2, default=float)
    return results


def run_xgb_baseline(X_tr, y_tr, folds_tr, out_dir):
    """XGBoost baseline (no pseudo-labels) for comparison."""
    from xgboost import XGBClassifier, XGBRegressor
    
    N_tr = len(X_tr)
    valid = {}
    bnd = {}
    for t in TARGETS:
        v = y_tr[t]
        valid[t] = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
        if t == 'PERM': valid[t] &= v > 0
        bnd[t] = np.isclose(v, BOUND[t], atol=1e-6) & valid[t]
    
    oof_gate = {t: np.full(N_tr, np.nan) for t in TARGETS}
    oof_reg = {t: np.full(N_tr, np.nan) for t in TARGETS}
    
    cls_params = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                      min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                      reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                      random_state=2026, n_jobs=8)
    reg_params = dict(n_estimators=800, learning_rate=0.05, max_depth=7,
                      min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                      reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                      random_state=2026, n_jobs=8)
    
    for f in sorted(np.unique(folds_tr)):
        tr = (folds_tr != f)
        vl = (folds_tr == f)
        
        for t in TARGETS:
            v_tr = valid[t] & tr
            t0 = time.time()
            
            # Gate
            clf = XGBClassifier(**cls_params)
            clf.fit(X_tr[v_tr], bnd[t][tr][:v_tr.sum()].astype(int))
            oof_gate[t][vl] = clf.predict_proba(X_tr[vl])[:, 1]
            
            # Regression
            nb = v_tr & ~bnd[t]
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5))
                inv = lambda z: 10 ** z
            elif t == 'POR':
                fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)
                inv = lambda z: np.exp(z) - 0.01
            else:
                fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)
                inv = lambda z: np.exp(z) - 1.0
            
            reg = XGBRegressor(**reg_params)
            reg.fit(X_tr[nb], fwd(y_tr[t][nb]))
            oof_reg[t][vl] = np.clip(inv(reg.predict(X_tr[vl])), *VR[t])
            
            print(f"  {t} fold{f}: {time.time()-t0:.0f}s")
    
    print("\n--- XGBoost Baseline (no pseudo) ---")
    results = evaluate_full(oof_gate, oof_reg, y_tr, valid, bnd, folds_tr, "XGB-Baseline")
    json.dump(results, open(out_dir / 'metrics.json', 'w'), indent=2, default=float)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--approach', default='all', choices=['all', 'pseudo', 'catboost', 'baseline'])
    ap.add_argument('--out', default='experiments/R20_aggressive')
    args = ap.parse_args()
    
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    
    print("Loading training data...")
    X_tr, y_tr, well_ids, folds_tr, feat_names = load_train_data()
    print(f"Training: {X_tr.shape}, wells={len(set(well_ids))}")
    
    print("\nLoading pseudo-labels...")
    X_pseudo, y_pseudo, test_lids = load_pseudo_data(feat_names)
    
    all_results = {}
    
    if args.approach in ['all', 'baseline']:
        base_out = out / 'baseline'
        base_out.mkdir(exist_ok=True)
        all_results['baseline'] = run_xgb_baseline(X_tr, y_tr, folds_tr, base_out)
    
    if args.approach in ['all', 'pseudo']:
        pseudo_out = out / 'pseudo'
        pseudo_out.mkdir(exist_ok=True)
        all_results['pseudo'] = run_xgb_pseudo(
            X_tr, y_tr, folds_tr, well_ids, X_pseudo, y_pseudo, pseudo_out)
    
    if args.approach in ['all', 'catboost']:
        cb_out = out / 'catboost'
        cb_out.mkdir(exist_ok=True)
        all_results['catboost'] = run_catboost(
            X_tr, y_tr, folds_tr, well_ids, X_pseudo, y_pseudo, cb_out)
    
    # Summary
    print("\n" + "="*60)
    print("FINAL COMPARISON")
    print("="*60)
    baseline_total = 80.508  # from selector_base
    for name, res in all_results.items():
        delta = res['total'] - baseline_total
        print(f"{name}: total={res['total']:.3f} (vs selector baseline: {delta:+.3f})")
        for t in TARGETS:
            print(f"  {t}: full={res[t]['full']:.4f} nb={res[t]['nb']:.4f}")
    
    json.dump(all_results, open(out / 'summary.json', 'w'), indent=2, default=float)


if __name__ == '__main__':
    main()
