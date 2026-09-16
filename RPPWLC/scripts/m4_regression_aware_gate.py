"""M4: Gate with regression-aware features.

Train a new XGBoost gate that uses regression predictions + distance-to-boundary
as additional features. This lets the gate learn that points where regression
is far from boundary are unlikely to be true boundary points → reduces FP.

Protocol: 5-fold honest CV, same as all other experiments.

Usage:
    python scripts/m4_regression_aware_gate.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, VR, TARGETS, TW, off_acc, search_threshold, load_wells
from src.features import build_features_for_well, get_feature_columns
from src.preprocessing import load_config, load_well, clean_raw_df


def build_features():
    """Build the 267-dim feature matrix from wells."""
    cfg = load_config()
    tdir = PROJECT_ROOT / cfg['train_dir']
    files = sorted(tdir.glob('*.txt'))
    Xs, wids = [], []
    feat_cols = None
    for fp in files:
        raw = load_well(fp)
        df = clean_raw_df(raw, cfg)
        feats, _ = build_features_for_well(df)
        drop = [c for c in cfg.get('drop_columns', []) if c in feats.columns]
        if drop:
            feats = feats.drop(columns=drop)
        if feat_cols is None:
            feat_cols = get_feature_columns(feats)
        feats = feats.reindex(columns=feat_cols, fill_value=np.nan)
        X = feats.values.astype(np.float32)
        X[~np.isfinite(X)] = np.nan
        Xs.append(X)
        wids.extend([fp.stem] * len(df))
    return np.concatenate(Xs, 0), np.array(wids), feat_cols


def main():
    out = PROJECT_ROOT / 'experiments/M4_regression_aware_gate'
    out.mkdir(parents=True, exist_ok=True)

    # Load selector_base for regression predictions + labels
    print("Loading selector_base.parquet...")
    sb = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    folds = sb['fold'].values

    # Build features
    print("Building features (267 dims)...")
    X, wids, feat_cols = build_features()
    assert len(X) == len(sb), f"Row mismatch: {len(X)} vs {len(sb)}"
    print(f"  X={X.shape}, features={len(feat_cols)}")

    # XGBoost gate params
    CLS = dict(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10,
               subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
               max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)

    report = {}
    for t in TARGETS:
        print(f"\n{'='*60}")
        print(f"TARGET: {t}")
        print(f"{'='*60}")

        valid = sb[f'{t}_valid'].values
        y = sb[f'{t}_y'].values
        bnd = sb[f'{t}_bnd'].values
        gate_old = sb[f'{t}_gate_fus'].values.copy()
        gate_old[~np.isfinite(gate_old)] = 0.5
        reg_fus = sb[f'{t}_reg_fus'].values.copy()
        reg_fus[~np.isfinite(reg_fus)] = BOUND[t]
        mask = valid & np.isfinite(y)

        # Build extended features: original + regression values + distance to boundary
        # For each model (gbm, uf, tm): reg value, gate value, dist to boundary
        extra_feats = []
        extra_names = []
        for m in ['gbm', 'uf', 'tm']:
            rc = f'{t}_reg_{m}'
            gc = f'{t}_gate_{m}'
            if rc in sb.columns:
                rv = sb[rc].values.copy()
                rv[~np.isfinite(rv)] = BOUND[t]
                extra_feats.append(rv)
                extra_names.append(f'reg_{m}')
                # Distance to boundary in official metric space
                if t == 'PERM':
                    dist = np.abs(np.log10(np.maximum(rv, 1e-6) / BOUND[t]))
                elif t == 'POR':
                    dist = np.abs(rv - BOUND[t]) / (0.08 * (np.abs(BOUND[t]) + 1e-5))
                else:
                    dist = np.abs(rv - BOUND[t]) / (0.05 * (np.abs(BOUND[t]) + 1e-5))
                extra_feats.append(dist)
                extra_names.append(f'dist_{m}')
            if gc in sb.columns:
                gv = sb[gc].values.copy()
                gv[~np.isfinite(gv)] = 0.5
                extra_feats.append(gv)
                extra_names.append(f'gate_{m}')

        X_ext = np.column_stack([X] + extra_feats).astype(np.float32)
        X_ext[~np.isfinite(X_ext)] = np.nan
        print(f"  Extended features: {X_ext.shape[1]} (base {X.shape[1]} + {len(extra_names)})")

        # Evaluate: baseline (old gate) vs new gate (XGB with extended features)
        print(f"\n  --- Per-fold evaluation ---")
        old_accs, new_accs = [], []
        old_per_fold, new_per_fold = [], []

        for f in sorted(np.unique(folds)):
            tr = (folds != f) & mask
            ev = (folds == f) & mask
            if tr.sum() == 0 or ev.sum() == 0:
                continue

            t0 = time.time()
            # Train new gate with extended features
            clf = XGBClassifier(**CLS)
            clf.fit(X_ext[tr], bnd[tr].astype(int))
            gate_new = clf.predict_proba(X_ext[ev])[:, 1]
            dt = time.time() - t0

            # Find threshold on train fold for both gates
            # Old gate
            thr_old, _ = search_threshold(gate_old[tr], reg_fus[tr], y[tr], t)
            pred_old = reg_fus[ev].copy()
            pred_old[gate_old[ev] >= thr_old] = BOUND[t]
            acc_old = float(off_acc(y[ev], pred_old, t).mean())

            # New gate (need to search threshold on train fold using new gate)
            # But we don't have new gate on train fold... use OOF-like approach
            # Actually, we can use the old reg with new gate on eval fold
            # Find best threshold for new gate on train fold
            gate_new_tr = clf.predict_proba(X_ext[tr])[:, 1]
            thr_new, _ = search_threshold(gate_new_tr, reg_fus[tr], y[tr], t)
            pred_new = reg_fus[ev].copy()
            pred_new_full = np.full(ev.sum(), np.nan)
            # Apply new gate to eval fold
            pred_new_eval = reg_fus[ev].copy()
            pred_new_eval[gate_new >= thr_new] = BOUND[t]
            acc_new = float(off_acc(y[ev], pred_new_eval, t).mean())

            old_accs.append(acc_old)
            new_accs.append(acc_new)

            # Per-well analysis
            ev_logIds = sb['logId'].values[ev]
            well_deltas = {}
            for lid in np.unique(ev_logIds):
                wmask = ev_logIds == lid
                if wmask.sum() < 5:
                    continue
                w_old = float(off_acc(y[ev][wmask], pred_old[wmask], t).mean())
                w_new = float(off_acc(y[ev][wmask], pred_new_eval[wmask], t).mean())
                well_deltas[lid] = w_new - w_old
            wd = np.array(list(well_deltas.values()))
            p10 = float(np.percentile(wd, 10)) if len(wd) > 0 else 0
            worst = float(np.min(wd)) if len(wd) > 0 else 0

            # Gate quality comparison
            old_snap = gate_old[ev] >= thr_old
            new_snap = gate_new >= thr_new
            old_tp = int((old_snap & bnd[ev]).sum())
            old_fp = int((old_snap & ~bnd[ev]).sum())
            new_tp = int((new_snap & bnd[ev]).sum())
            new_fp = int((new_snap & ~bnd[ev]).sum())

            delta = acc_new - acc_old
            old_per_fold.append({'fold': int(f), 'acc': acc_old, 'tp': old_tp, 'fp': old_fp})
            new_per_fold.append({'fold': int(f), 'acc': acc_new, 'tp': new_tp, 'fp': new_fp,
                                 'delta': delta, 'p10': p10, 'worst': worst})

            print(f"  Fold {f}: old={acc_old:.5f} new={acc_new:.5f} delta={delta:+.6f} "
                  f"({delta*TW[t]*100:+.4f}pts) FP: {old_fp}→{new_fp} [{dt:.0f}s]")

        mean_old = float(np.mean(old_accs))
        mean_new = float(np.mean(new_accs))
        mean_delta = mean_new - mean_old
        print(f"\n  POOLED: old={mean_old:.5f} new={mean_new:.5f} "
              f"delta={mean_delta:+.6f} ({mean_delta*TW[t]*100:+.4f}pts)")
        print(f"  Direction: {sum(1 for a,b in zip(new_accs, old_accs) if a>b)}/5 positive")

        report[t] = {
            'old_acc': mean_old,
            'new_acc': mean_new,
            'delta': mean_delta,
            'delta_pts': mean_delta * TW[t] * 100,
            'direction': f"{sum(1 for a,b in zip(new_accs, old_accs) if a>b)}/5",
            'per_fold_old': old_per_fold,
            'per_fold_new': new_per_fold,
            'extra_features': extra_names,
        }

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    total_old = sum(TW[t] * report[t]['old_acc'] for t in TARGETS if t in report)
    total_new = sum(TW[t] * report[t]['new_acc'] for t in TARGETS if t in report)
    for t in TARGETS:
        if t in report:
            r = report[t]
            print(f"  {t}: {r['old_acc']:.5f} → {r['new_acc']:.5f} "
                  f"({r['delta']:+.6f} = {r['delta_pts']:+.4f}pts) [{r['direction']}]")
    print(f"\n  Total: {total_old*100:.4f} → {total_new*100:.4f} "
          f"({(total_new-total_old)*100:+.4f}pts)")
    print(f"  (vs R19 baseline 80.806: +{(total_new*100 - 80.806):.4f}pts)")

    report['summary'] = {
        'total_old': float(total_old*100),
        'total_new': float(total_new*100),
        'total_gain': float((total_new-total_old)*100),
    }
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(f"\nSaved to {out / 'metrics.json'}")


if __name__ == '__main__':
    main()
