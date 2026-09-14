"""E601: cross-target stacking for the non-boundary regressors.

Stage-2 regressor features = rich features + other targets' OOF predictions
(reg value and gate probability). Gate kept from the base GBM.

NOTE: this first version uses the base-model OOF (well-level CV) as stage-2
features, which is approximate stacking. A positive result must be re-verified
with strict inner-fold nesting before being trusted.

Usage:
    python scripts/cross_stack.py --base experiments/E600A_clean_gbm/oof.npz \
        --out experiments/E1100_cross_stack
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from src.preprocessing import load_config, load_well, clean_raw_df
from src.features import build_features_for_well, get_feature_columns
from gbm_honest import BOUND, VR, TARGETS, CLS, REG

EPS = 1e-5
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}


def off_acc(yt, yp, t):
    if t == 'PERM':
        e = np.abs(np.log10(np.clip(yp / np.maximum(yt, EPS), EPS, None)))
    elif t == 'POR':
        e = np.abs(yp - yt) / (0.08 * (np.abs(yt) + EPS))
    else:
        e = np.abs(yp - yt) / (0.05 * (np.abs(yt) + EPS))
    return np.maximum(0.0, 1.0 - e)


def build_flat(cfg):
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    Xs, Ys, wids = [], {t: [] for t in TARGETS}, []
    feat_cols = None
    for i, fp in enumerate(files):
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
        for t in TARGETS:
            v = df[t].values.astype(np.float64)
            v[np.abs(v + 99999) < 1e-3] = np.nan
            v[v < -1e6] = np.nan
            Ys[t].append(v.astype(np.float32))
        wids.extend([fp.stem] * len(df))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(files)} wells")
    return np.concatenate(Xs, 0), {t: np.concatenate(Ys[t]) for t in TARGETS}, wids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--out', default='experiments/E1100_cross_stack')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    print("building physics-rich features...")
    X, y, wids = build_flat(cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print("X", X.shape)

    base = np.load(PROJECT_ROOT / args.base)
    bgate = {t: base[f'{t}_gate'] for t in TARGETS}
    breg = {t: base[f'{t}_reg'] for t in TARGETS}
    by = {t: base[f'{t}_y'] for t in TARGETS}

    def valid_of(t, v):
        m = np.isfinite(v)
        if t == 'PERM':
            m &= v > 0
        return m

    report = {}
    pooled = {}
    stack_store = {}
    for t in TARGETS:
        v = by[t]
        val = valid_of(t, v) & np.isfinite(breg[t]) & np.isfinite(bgate[t])
        bnd = np.isclose(v, BOUND[t]) & val
        nb = val & ~bnd
        others = [o for o in TARGETS if o != t]
        # stage-2 feature matrix
        extra = []
        for o in others:
            extra.append(np.nan_to_num(bgate[o], nan=0.5))
            extra.append(np.nan_to_num(np.log(np.maximum(breg[o], 1e-6)), nan=0.0))
        X2 = np.column_stack([X] + extra).astype(np.float32)

        d = 0.01 if t == 'POR' else 1.0
        if t == 'PERM':
            fwd = lambda z: np.log10(np.maximum(z, 1e-5))
            inv = lambda z: 10.0 ** z
        else:
            fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
            inv = lambda z, d=d: np.exp(z) - d
        rp = dict(REG); rp['objective'] = 'reg:absoluteerror'

        stack_oof = breg[t].copy()
        for f in sorted(set(folds)):
            tr = (folds != f) & nb
            vl = (folds == f) & val
            m = XGBRegressor(**rp)
            m.fit(X2[tr], fwd(v[tr]))
            stack_oof[vl] = np.clip(inv(m.predict(X2[vl])), *VR[t])

        def eval_reg(reg):
            best = (0.5, -1)
            for thr in np.arange(0.005, 0.996, 0.005):
                p = reg.copy(); p[bgate[t] >= thr] = BOUND[t]
                a = off_acc(v[val], p[val], t).mean()
                if a > best[1]:
                    best = (float(thr), float(a))
            return best

        thr_b, acc_base = eval_reg(breg[t])
        thr_s, acc_stack = eval_reg(stack_oof)
        # non-boundary comparison
        nb_acc_base = off_acc(v[nb], breg[t][nb], t).mean()
        nb_acc_stack = off_acc(v[nb], stack_oof[nb], t).mean()
        report[t] = {'base_acc': acc_base, 'stack_acc': acc_stack,
                     'gain': acc_stack - acc_base,
                     'nb_base': nb_acc_base, 'nb_stack': nb_acc_stack}
        pooled[t] = acc_stack
        stack_store[t] = stack_oof
        print(f"{t}: base={acc_base:.4f} stack={acc_stack:.4f} gain={acc_stack-acc_base:+.4f} "
              f"| nonb base={nb_acc_base:.4f} stack={nb_acc_stack:.4f}")

    base_total = sum(TW[t] * report[t]['base_acc'] for t in TARGETS) * 100
    stack_total = sum(TW[t] * pooled[t] for t in TARGETS) * 100
    print(f"\ncross-target stacking: base={base_total:.3f} stack={stack_total:.3f} "
          f"gain={stack_total-base_total:+.3f}")
    np.savez_compressed(out / 'stack.npz', folds=folds,
                        **{f'{t}_stack': stack_store[t] for t in TARGETS},
                        **{f'{t}_gate': bgate[t] for t in TARGETS},
                        **{f'{t}_y': y[t] for t in TARGETS})
    json.dump({'base_total': base_total, 'stack_total': stack_total, 'per_target': report},
              open(out / 'metrics.json', 'w'), indent=2)
    print(f"saved {out}/metrics.json")


if __name__ == '__main__':
    main()
