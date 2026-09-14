"""R1320: strict nested validation of the score selector, one outer fold.

Uses the clean GBM as the only base model so the whole pipeline can be retrained
honestly and cheaply:

  outer fold f (16 eval wells)
    * 64 outer-train wells -> internal 4-fold cross-fit (using their own fold
      ids as inner folds) -> internal OOF gate/reg (labels never seen by the
      model that produced a point's prediction);
    * selector (features = GBM outputs + label-free curves) trained on the
      internal OOF score-difference labels;
    * GBM retrained on all 64 wells -> outer-eval gate/reg;
    * selector chooses boundary vs continuous; final score computed with the
      outer labels only at the very end.

The inner threshold for the gate baseline is chosen on internal OOF only.

Usage:
    python scripts/strict_selector_validation.py --outer-fold 0 \
        --out experiments/R1320_strict
"""
import argparse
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
from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold

CLS = dict(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10,
           subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
           max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)
REG = dict(n_estimators=800, learning_rate=0.05, max_depth=7, min_child_weight=10,
           subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
           max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)
SEL = dict(n_estimators=600, learning_rate=0.03, max_depth=3, min_child_weight=20,
           subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=10,
           tree_method='hist', random_state=2026, n_jobs=8)


def build_all():
    cfg = load_config()
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    Xs, Ys, wids, curves = [], {t: [] for t in TARGETS}, [], []
    feat_cols = None
    for fp in files:
        raw = load_well(fp)
        lid = fp.stem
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
        c = np.stack([feats[c2].values.astype(np.float32)
                      for c2 in ['GR', 'DEN', 'AC', 'CNL', 'RT', 'RXO']], 1)
        curves.append(c)
        wids.extend([lid] * len(df))
    X = np.concatenate(Xs, 0)
    y = {t: np.concatenate(Ys[t]) for t in TARGETS}
    curves = np.nan_to_num(np.concatenate(curves, 0), nan=0.0)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    return X, y, curves, folds, np.array(wids), feat_cols


def fit_gbm(X, y_raw, tr, t, seed):
    v, valid = clean_target(y_raw, t)
    tr = tr & valid
    bnd = np.isclose(v, BOUND[t]) & valid
    clf = XGBClassifier(**{**CLS, 'random_state': seed})
    clf.fit(X[tr], bnd[tr].astype(int))
    reg_tr = tr & (~bnd)
    reg = XGBRegressor(**{**REG, 'random_state': seed})
    if t == 'PERM':
        reg.fit(X[reg_tr], np.log10(np.maximum(v[reg_tr], 1e-5)))
    else:
        reg.fit(X[reg_tr], v[reg_tr])
    return clf, reg


def predict_gbm(clf, reg, X, t):
    g = clf.predict_proba(X)[:, 1]
    r = reg.predict(X)
    if t == 'PERM':
        r = 10 ** r
    return g, np.clip(r, *VR[t])


def clean_target(y, t):
    v = np.asarray(y, dtype=np.float64).copy()
    v[np.abs(v + 99999) < 1e-3] = np.nan
    v[v < -1e6] = np.nan
    valid = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
    if t == 'PERM':
        valid &= v > 0
    return v, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outer-fold', type=int, default=0)
    ap.add_argument('--out', default='experiments/R1320_strict')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    f_out = args.outer_fold

    X, y, curves, folds, wids, feat_cols = build_all()
    print(f"X={X.shape} wells={len(np.unique(wids))} outer_fold={f_out}")
    inner_folds = [g for g in sorted(np.unique(folds)) if g != f_out]
    tr_outer = folds != f_out
    ev_outer = folds == f_out

    report = {'outer_fold': f_out, 'n_inner_folds': len(inner_folds),
              'n_features': int(X.shape[1]), 'targets': {}}

    for t in TARGETS:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        # ---- internal cross-fit (clean OOF on the 64 outer-train wells) ----
        oof_g = np.full(len(X), np.nan); oof_r = np.full(len(X), np.nan)
        for g in inner_folds:
            tr = tr_outer & (folds != g) & valid
            te = tr_outer & (folds == g) & valid
            clf, reg = fit_gbm(X, y[t], tr, t, seed=2026 + g)
            gg, rr = predict_gbm(clf, reg, X[te], t)
            oof_g[te] = gg; oof_r[te] = rr
        # inner baseline threshold (LOO over inner folds)
        thr_in = {}
        for g in inner_folds:
            fit = tr_outer & (folds != g) & valid & np.isfinite(oof_g)
            thr_in[g] = search_threshold(oof_g[fit], oof_r[fit], v[fit], t)[0]
        thr_in_pt = np.array([thr_in.get(int(g), 0.5) for g in folds])
        base_in = np.where(oof_g >= thr_in_pt, BOUND[t], oof_r)
        # selector supervision on internal OOF
        d_in = off_acc(v, oof_r, t) - off_acc(v, np.full(len(v), BOUND[t]), t)
        d_in = np.where(tr_outer & valid & np.isfinite(oof_r), d_in, np.nan)

        # selector features: GBM outputs + label-free curves
        logd = (np.log10(np.maximum(oof_r, 1e-6)) - np.log10(max(BOUND[t], 1e-6))
                if t == 'PERM' else
                np.log(np.maximum(oof_r, 0) + (0.01 if t == 'POR' else 1.0))
                - np.log(BOUND[t] + (0.01 if t == 'POR' else 1.0)))
        Fsel = np.column_stack([oof_g, oof_r, logd, curves]).astype(np.float32)
        Fsel = np.nan_to_num(Fsel, nan=0.0)
        mtr = np.isfinite(d_in)
        sel = XGBRegressor(objective='reg:squarederror', **SEL)
        sel.fit(Fsel[mtr], d_in[mtr])

        # ---- retrain GBM on all 64 outer-train wells, predict outer eval ----
        clf, reg = fit_gbm(X, y[t], tr_outer, t, seed=2026)
        gg, rr = predict_gbm(clf, reg, X[ev_outer & valid], t)
        ev_idx = np.where(ev_outer & valid)[0]
        yv = v[ev_idx]
        # baseline gate threshold chosen on internal OOF (clean)
        thr_b = search_threshold(oof_g[tr_outer & valid & np.isfinite(oof_g)],
                                 oof_r[tr_outer & valid & np.isfinite(oof_r)],
                                 v[tr_outer & valid & np.isfinite(oof_r)], t)[0]
        base_pred = np.where(gg >= thr_b, BOUND[t], rr)
        # selector on outer eval
        logd_o = (np.log10(np.maximum(rr, 1e-6)) - np.log10(max(BOUND[t], 1e-6))
                  if t == 'PERM' else
                  np.log(np.maximum(rr, 0) + (0.01 if t == 'POR' else 1.0))
                  - np.log(BOUND[t] + (0.01 if t == 'POR' else 1.0)))
        Fo = np.nan_to_num(np.column_stack([gg, rr, logd_o, curves[ev_idx]]),
                           nan=0.0).astype(np.float32)
        dhat = sel.predict(Fo)
        sel_pred = np.where(dhat > 0.0, rr, BOUND[t])
        # oracle2 on outer eval
        s_b = off_acc(yv, np.full(len(yv), BOUND[t]), t)
        s_r = off_acc(yv, rr, t)
        report['targets'][t] = {
            'n_eval': int(len(yv)),
            'inner_baseline_acc': float(off_acc(v[mtr], base_in[mtr], t).mean()),
            'outer_baseline_acc': float(off_acc(yv, base_pred, t).mean()),
            'outer_selector_acc': float(off_acc(yv, sel_pred, t).mean()),
            'outer_delta': float(off_acc(yv, sel_pred, t).mean()
                                 - off_acc(yv, base_pred, t).mean()),
            'outer_oracle2_acc': float(np.maximum(s_b, s_r).mean()),
            'outer_switch_frac': float(np.mean(dhat > 0.0)),
            'outer_thr_baseline': float(thr_b),
        }
        print(f"[{t}] outer base={report['targets'][t]['outer_baseline_acc']:.4f} "
              f"sel={report['targets'][t]['outer_selector_acc']:.4f} "
              f"({report['targets'][t]['outer_delta']:+.4f}) "
              f"oracle2={report['targets'][t]['outer_oracle2_acc']:.4f}")

    bt = 100 * sum(TW[t] * report['targets'][t]['outer_baseline_acc'] for t in TARGETS)
    st = 100 * sum(TW[t] * report['targets'][t]['outer_selector_acc'] for t in TARGETS)
    ot = 100 * sum(TW[t] * report['targets'][t]['outer_oracle2_acc'] for t in TARGETS)
    report['outer_total'] = {'baseline': bt, 'selector': st, 'delta': st - bt,
                             'oracle2': ot}
    print(f"\nOUTER FOLD {f_out}: base={bt:.3f} sel={st:.3f} ({st-bt:+.3f}) "
          f"oracle2={ot:.3f}")
    json.dump(report, open(out / f'fold{f_out}_metrics.json', 'w'),
              indent=2, default=float)
    print(f"saved {out}/fold{f_out}_metrics.json")


if __name__ == '__main__':
    main()
