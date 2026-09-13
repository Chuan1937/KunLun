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
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from src.preprocessing import load_config, load_well, clean_raw_df
from src.features import build_features_for_well, get_feature_columns
from src.metric import compute_metrics
from gbm_honest import BOUND, VR, TARGETS, CLS, REG, clean_target, search_threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/E400D_gbm_rich')
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--target-transform', choices=['raw', 'log'], default='raw')
    ap.add_argument('--reg-objective', choices=['mse', 'mae'], default='mse')
    args = ap.parse_args()
    reg_params = dict(REG)
    reg_params['objective'] = ('reg:absoluteerror' if args.reg_objective == 'mae'
                               else 'reg:squarederror')

    cfg = load_config()
    tdir = PROJECT_ROOT / cfg['train_dir']
    files = sorted(tdir.glob('*.txt'))
    print(f"Building rich features for {len(files)} wells ...")
    Xs, Ys, wids = [], {t: [] for t in TARGETS}, []
    feat_cols = None
    for i, fp in enumerate(files):
        raw = load_well(fp)
        lid = fp.stem
        # shared cleaning BEFORE feature construction (sentinel/range/BIT)
        df = clean_raw_df(raw, cfg)
        feats, _ = build_features_for_well(df)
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
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5))
                inv = lambda z: 10.0 ** z
            elif args.target_transform == 'log':
                d = 0.01 if t == 'POR' else 1.0
                fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
                inv = lambda z, d=d: np.exp(z) - d
            else:
                fwd = lambda z: z
                inv = lambda z: z
            reg = XGBRegressor(**reg_params)
            reg.fit(X[reg_tr], fwd(v[reg_tr]))
            rv = inv(reg.predict(X[vl]))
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

        # ---- decomposition: gate quality vs non-boundary regression ----
        g_all = oof[t]['gate'][valid]
        r_all = oof[t]['reg'][valid]
        v_all = ylog[t][valid]
        b_all = np.isclose(v_all, BOUND[t])
        if b_all.sum() > 0 and (~b_all).sum() > 0:
            auc = roc_auc_score(b_all.astype(int), g_all)
            thr_all, _ = search_threshold(g_all, r_all, v_all,
                                          np.ones(len(v_all), dtype=bool), t)
            snap = g_all >= thr_all
            pred = r_all.copy()
            pred[snap] = BOUND[t]
            eps = 1e-5
            if t == 'POR':
                af = lambda yt, yp: np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
            elif t == 'PERM':
                af = lambda yt, yp: np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / yt))))
            else:
                af = lambda yt, yp: np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))
            rec = snap[b_all].mean()
            prec = b_all[snap].mean() if snap.any() else 0.0
            bnd_acc = af(v_all[b_all], pred[b_all])
            nonb_acc = af(v_all[~b_all], pred[~b_all])
            print(f"    bnd_frac={b_all.mean():.3f} gate_AUROC={auc:.4f} thr={thr_all:.3f} "
                  f"snap_recall={rec:.3f} snap_prec={prec:.3f}")
            print(f"    boundary_acc={bnd_acc:.4f} nonboundary_acc={nonb_acc:.4f} "
                  f"overall={af(v_all, pred):.4f} | max_if_perfect_gate="
                  f"{b_all.mean() + (1 - b_all.mean()) * nonb_acc:.4f}")

    total = 0.30 * per_target['POR'] + 0.35 * per_target['PERM'] + 0.35 * per_target['SW']
    print(f"\nHONEST RICH GBM Total_Score = {total*100:.4f}")
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'oof.npz',
                        folds=folds,
                        **{f'{t}_gate': oof[t]['gate'] for t in TARGETS},
                        **{f'{t}_reg': oof[t]['reg'] for t in TARGETS},
                        **{f'{t}_y': ylog[t] for t in TARGETS})
    print(f"Saved OOF to {out / 'oof.npz'}")
    json.dump({'experiment': args.out.split('/')[-1], 'Acc_POR': per_target['POR'],
               'Acc_PERM': per_target['PERM'], 'Acc_SW': per_target['SW'],
               'Total_Score': total * 100, 'n_features': len(feat_cols),
               'note': 'honest: predicted-gate snapping'},
              open(out / 'metrics.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
