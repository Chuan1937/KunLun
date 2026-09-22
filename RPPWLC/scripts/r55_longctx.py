"""R55: long-context (20/50/100m) features + stronger GBM → OOF.

Extends the S2 win (context ~100m was the TabPFN optimum) into the full
82.62 pipeline features and retunes tree capacity.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from gbm_honest import BOUND, VR, CLS, REG, clean_target, search_threshold
from src.preprocessing import load_config, load_well, clean_raw_df
from src.features import build_features_for_well, get_feature_columns

TAU = {'POR': 0.08, 'SW': 0.05}
EPS = 1e-5
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
TARGETS = ['POR', 'PERM', 'SW']


def score(t, a, y):
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.maximum(0.0, 1.0 - np.abs(np.log10(np.maximum(a, EPS) / np.maximum(y, EPS))))
    return np.maximum(0.0, 1.0 - np.abs(a - y) / (TAU[t] * (np.abs(y) + EPS)))


def add_long_ctx(df):
    cols = ['GR', 'AC', 'DEN', 'CNL', 'SP', 'PE', 'log_RT', 'log_RXO',
            'RT_RXO_ratio', 'phiD_265', 'phiN']
    cols = [c for c in cols if c in df.columns]
    for c in cols:
        s = df[c].astype(np.float32)
        for w in (201, 501, 1001):
            p = f'{c}_L{w}'
            df[f'{p}_mean'] = s.rolling(w, center=True, min_periods=5).mean().astype(np.float32)
            df[f'{p}_std'] = s.rolling(w, center=True, min_periods=5).std().fillna(0).astype(np.float32)
            df[f'{p}_p10'] = s.rolling(w, center=True, min_periods=5).quantile(0.1).astype(np.float32)
            df[f'{p}_p90'] = s.rolling(w, center=True, min_periods=5).quantile(0.9).astype(np.float32)
            # cheap slope via endpoint difference of rolling means
            rm = s.rolling(w, center=True, min_periods=5).mean()
            df[f'{p}_slope'] = ((rm - rm.shift(w // 2)) / (w // 2)).astype(np.float32)
            # local contrast: value minus long mean
            df[f'{p}_dev'] = (s - rm).astype(np.float32)
    return df


def main():
    cfg = load_config()
    train_files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))

    print('building long-ctx features...', flush=True)
    Xs, ys, wids = [], {t: [] for t in TARGETS}, []
    feat_cols = None
    for fp in train_files:
        raw = load_well(fp)
        df = clean_raw_df(raw, cfg)
        feats, _ = build_features_for_well(df)
        feats = add_long_ctx(feats)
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
            if t in df.columns:
                v = df[t].values.astype(np.float64)
                v[np.abs(v + 99999) < 1e-3] = np.nan
                v[v < -1e6] = np.nan
                ys[t].append(v.astype(np.float32))
        wids.extend([fp.stem] * len(df))
        print(f'  {fp.stem[:8]} n={len(df)}', flush=True)

    X = np.concatenate(Xs, 0)
    y = {t: np.concatenate(ys[t]) for t in TARGETS}
    wids = np.array(wids)
    folds = np.array([wf[w] for w in wids])
    print('X', X.shape, 'feat', len(feat_cols), flush=True)

    out = PROJECT_ROOT / 'experiments/R55_longctx'
    out.mkdir(parents=True, exist_ok=True)

    oof = {t: {'gate': np.full(len(X), np.nan), 'reg': np.full(len(X), np.nan)} for t in TARGETS}
    reg_params = dict(REG)
    reg_params['n_estimators'] = 1200
    reg_params['max_depth'] = 8
    reg_params['learning_rate'] = 0.04
    cls_params = dict(CLS)
    cls_params['n_estimators'] = 800
    cls_params['max_depth'] = 7

    for t in TARGETS:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        if t == 'PERM':
            fwd = lambda z: np.log10(np.maximum(z, 1e-5))
            inv = lambda z: 10.0 ** z
        else:
            d = 0.01 if t == 'POR' else 1.0
            fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
            inv = lambda z, d=d: np.exp(z) - d
        for f in range(5):
            tr = (folds != f) & valid
            vl = (folds == f) & valid
            t0 = time.time()
            clf = XGBClassifier(**cls_params)
            clf.fit(X[tr], bnd[tr].astype(int))
            oof[t]['gate'][vl] = clf.predict_proba(X[vl])[:, 1]
            rp = dict(reg_params)
            rp['objective'] = 'reg:absoluteerror'
            reg = XGBRegressor(**rp)
            rtr = tr & (~bnd)
            reg.fit(X[rtr], fwd(v[rtr]))
            oof[t]['reg'][vl] = np.clip(inv(reg.predict(X[vl])), *VR[t])
            print(f'  {t} fold{f} {time.time() - t0:.0f}s', flush=True)

    results = {}
    for t in TARGETS:
        v, valid = clean_target(y[t], t)
        g = oof[t]['gate'][valid]
        r = oof[t]['reg'][valid]
        yv = v[valid]
        _, thr = search_threshold(g, r, yv, np.ones(len(yv), bool), t)
        pred = np.where(g >= thr, BOUND[t], r)
        acc = float(score(t, pred, yv).mean())
        bnd = np.isclose(yv, BOUND[t])
        nb = float(score(t, r, yv)[~bnd].mean()) if (~bnd).sum() else 0.0
        results[t] = {'acc': acc, 'thr': float(thr), 'nb_acc': nb}
        print(f'{t}: acc={acc:.4f} thr={thr:.3f} nb={nb:.4f}', flush=True)

    total = sum(TW[t] * results[t]['acc'] for t in results) * 100
    print('TOTAL longctx GBM', total)
    json.dump({'total': total, 'per_target': results, 'n_feat': len(feat_cols)},
              open(out / 'metrics.json', 'w'), indent=2)
    np.savez_compressed(
        out / 'oof.npz', folds=folds, logId=wids,
        **{f'{t}_gate': oof[t]['gate'] for t in TARGETS},
        **{f'{t}_reg': oof[t]['reg'] for t in TARGETS},
        **{f'{t}_y': y[t] for t in TARGETS})
    print('saved', out)


if __name__ == '__main__':
    main()
