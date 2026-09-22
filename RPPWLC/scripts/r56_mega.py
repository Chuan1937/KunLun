"""R56: mega-ensemble toward OOF>=85.

Caches long-context features, then trains diverse models:
  - XGBoost (multiple seeds)
  - LightGBM
  - CatBoost
  - PyTorch MLP (GPU, official-loss capable)
and blends in log space with optimized gate thresholds.
"""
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


def search(g, r, y, t):
    """Return (acc, thr)."""
    best_thr, best = 0.5, -1.0
    for thr in np.arange(0.005, 0.995, 0.005):
        acc = score(t, np.where(g >= thr, BOUND[t], r), y).mean()
        if acc > best:
            best, best_thr = acc, thr
    for thr in np.arange(max(0.005, best_thr - 0.03), min(0.995, best_thr + 0.03), 0.001):
        acc = score(t, np.where(g >= thr, BOUND[t], r), y).mean()
        if acc > best:
            best, best_thr = acc, thr
    return best, float(best_thr)


def fwd(t, v):
    if t == 'PERM':
        return np.log10(np.maximum(v, 1e-5))
    if t == 'POR':
        return np.log(np.maximum(v, 0.0) + 0.01)
    return np.log(np.maximum(v, 0.0) + 1.0)


def inv(t, z):
    if t == 'PERM':
        return 10.0 ** z
    if t == 'POR':
        return np.exp(z) - 0.01
    return np.exp(z) - 1.0


def add_long_ctx(df):
    cols = ['GR', 'AC', 'DEN', 'CNL', 'SP', 'PE', 'log_RT', 'log_RXO',
            'RT_RXO_ratio', 'phiD_265', 'phiN']
    cols = [c for c in cols if c in df.columns]
    for c in cols:
        s = df[c].astype(np.float32)
        for w in (201, 501, 1001):
            p = f'{c}_L{w}'
            rm = s.rolling(w, center=True, min_periods=5).mean()
            df[f'{p}_mean'] = rm.astype(np.float32)
            df[f'{p}_std'] = s.rolling(w, center=True, min_periods=5).std().fillna(0).astype(np.float32)
            df[f'{p}_p10'] = s.rolling(w, center=True, min_periods=5).quantile(0.1).astype(np.float32)
            df[f'{p}_p90'] = s.rolling(w, center=True, min_periods=5).quantile(0.9).astype(np.float32)
            df[f'{p}_slope'] = ((rm - rm.shift(w // 2)) / (w // 2)).astype(np.float32)
            df[f'{p}_dev'] = (s - rm).astype(np.float32)
    return df


def build_or_load(cache=PROJECT_ROOT / 'cache' / 'longctx_v1.npz'):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z['X'], z['y_por'], z['y_perm'], z['y_sw'], z['wids'], list(z['feat_cols'])
    cfg = load_config()
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    Xs, ys, wids = [], {t: [] for t in TARGETS}, []
    feat_cols = None
    for fp in files:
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
        print('  feat', fp.stem[:8], len(df), flush=True)
    X = np.concatenate(Xs, 0)
    y = {t: np.concatenate(ys[t]) for t in TARGETS}
    wids = np.array(wids)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y_por=y['POR'], y_perm=y['PERM'], y_sw=y['SW'],
                        wids=wids, feat_cols=np.array(feat_cols))
    print('cached', cache, X.shape, flush=True)
    return X, y['POR'], y['PERM'], y['SW'], wids, feat_cols


def eval_oof(gate, reg, y, t):
    m = np.isfinite(y)
    if t == 'PERM':
        m &= (y > 0) & (y <= 500)
    else:
        hi = 30 if t == 'POR' else 100
        m &= (y >= 0) & (y <= hi)
    acc, thr = search(gate[m], reg[m], y[m], t)
    pred = np.where(gate[m] >= thr, BOUND[t], reg[m])
    acc2 = float(score(t, pred, y[m]).mean())
    bnd = np.isclose(y[m], BOUND[t])
    nb = float(score(t, reg[m], y[m])[~bnd].mean()) if (~bnd).sum() else 0.0
    return {'acc': acc2, 'thr': thr, 'nb': nb, 'n': int(m.sum())}


def main():
    out = PROJECT_ROOT / 'experiments/R56_mega'
    out.mkdir(parents=True, exist_ok=True)
    print('features...', flush=True)
    X, y_por, y_perm, y_sw, wids, feat_cols = build_or_load()
    ys = {'POR': y_por, 'PERM': y_perm, 'SW': y_sw}
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print('X', X.shape, flush=True)

    # store OOF per model family
    models = {}

    # ---------- XGBoost 3 seeds ----------
    from xgboost import XGBClassifier, XGBRegressor
    for seed in (2026, 7, 99):
        key = f'xgb{seed}'
        models[key] = {t: {'gate': np.full(len(X), np.nan), 'reg': np.full(len(X), np.nan)} for t in TARGETS}
        for t in TARGETS:
            v, valid = clean_target(ys[t], t)
            bnd = np.isclose(v, BOUND[t]) & valid
            for f in range(5):
                tr = (folds != f) & valid
                vl = (folds == f) & valid
                cls = dict(CLS); cls['random_state'] = seed
                cls['n_estimators'] = 600
                clf = XGBClassifier(**cls)
                clf.fit(X[tr], bnd[tr].astype(int))
                models[key][t]['gate'][vl] = clf.predict_proba(X[vl])[:, 1]
                rp = dict(REG); rp['random_state'] = seed
                rp['n_estimators'] = 900
                rp['objective'] = 'reg:absoluteerror'
                reg = XGBRegressor(**rp)
                rtr = tr & (~bnd)
                reg.fit(X[rtr], fwd(t, v[rtr]))
                models[key][t]['reg'][vl] = np.clip(inv(t, reg.predict(X[vl])), *VR[t])
            print(f'  {key} {t} done', flush=True)

    # ---------- LightGBM ----------
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
        key = 'lgb'
        models[key] = {t: {'gate': np.full(len(X), np.nan), 'reg': np.full(len(X), np.nan)} for t in TARGETS}
        for t in TARGETS:
            v, valid = clean_target(ys[t], t)
            bnd = np.isclose(v, BOUND[t]) & valid
            for f in range(5):
                tr = (folds != f) & valid
                vl = (folds == f) & valid
                clf = LGBMClassifier(n_estimators=800, learning_rate=0.04, num_leaves=64,
                                     subsample=0.8, colsample_bytree=0.7, random_state=2026,
                                     n_jobs=-1, verbose=-1)
                clf.fit(X[tr], bnd[tr].astype(int))
                models[key][t]['gate'][vl] = clf.predict_proba(X[vl])[:, 1]
                reg = LGBMRegressor(n_estimators=1000, learning_rate=0.04, num_leaves=64,
                                    objective='mae', subsample=0.8, colsample_bytree=0.7,
                                    random_state=2026, n_jobs=-1, verbose=-1)
                rtr = tr & (~bnd)
                reg.fit(X[rtr], fwd(t, v[rtr]))
                models[key][t]['reg'][vl] = np.clip(inv(t, reg.predict(X[vl])), *VR[t])
            print(f'  {key} {t} done', flush=True)
    except Exception as e:
        print('LightGBM failed', e, flush=True)

    # ---------- CatBoost ----------
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
        key = 'cat'
        models[key] = {t: {'gate': np.full(len(X), np.nan), 'reg': np.full(len(X), np.nan)} for t in TARGETS}
        for t in TARGETS:
            v, valid = clean_target(ys[t], t)
            bnd = np.isclose(v, BOUND[t]) & valid
            for f in range(5):
                tr = (folds != f) & valid
                vl = (folds == f) & valid
                clf = CatBoostClassifier(iterations=800, depth=7, learning_rate=0.05,
                                         random_seed=2026, verbose=0, allow_writing_files=False)
                clf.fit(X[tr], bnd[tr].astype(int))
                models[key][t]['gate'][vl] = clf.predict_proba(X[vl])[:, 1]
                reg = CatBoostRegressor(iterations=800, depth=7, learning_rate=0.05,
                                        loss_function='MAE', random_seed=2026, verbose=0,
                                        allow_writing_files=False)
                rtr = tr & (~bnd)
                reg.fit(X[rtr], fwd(t, v[rtr]))
                models[key][t]['reg'][vl] = np.clip(inv(t, reg.predict(X[vl])), *VR[t])
            print(f'  {key} {t} done', flush=True)
    except Exception as e:
        print('CatBoost failed', e, flush=True)

    # ---------- individual + greedy blend ----------
    report = {'single': {}, 'blends': {}}
    for key in models:
        accs = {}
        for t in TARGETS:
            r = eval_oof(models[key][t]['gate'], models[key][t]['reg'], ys[t], t)
            accs[t] = r
        total = sum(TW[t] * accs[t]['acc'] for t in TARGETS) * 100
        report['single'][key] = {'total': total, 'per_target': accs}
        print(f'SINGLE {key}: total={total:.3f} ' +
              str({t: round(accs[t]['acc'], 4) for t in TARGETS}), flush=True)

    # greedy forward blend of reg (log-space) + gate mean
    keys = list(models.keys())
    chosen = []
    best_total = -1
    best_pred = None
    for step in range(len(keys)):
        best_add, best_add_tot = None, -1
        for k in keys:
            if k in chosen:
                continue
            trial = chosen + [k]
            accs = {}
            for t in TARGETS:
                gs = [models[x][t]['gate'] for x in trial]
                rs = [fwd(t, models[x][t]['reg']) for x in trial]
                g = np.mean(gs, 0)
                r = inv(t, np.mean(rs, 0))
                accs[t] = eval_oof(g, r, ys[t], t)
            total = sum(TW[t] * accs[t]['acc'] for t in TARGETS) * 100
            if total > best_add_tot:
                best_add_tot, best_add = total, k
                best_add_preds = {t: (np.mean([models[x][t]['gate'] for x in trial], 0),
                                      inv(t, np.mean([fwd(t, models[x][t]['reg']) for x in trial], 0)))
                                  for t in TARGETS}
                best_add_acc = accs
        if best_add is None:
            break
        chosen.append(best_add)
        best_total = best_add_tot
        best_pred = best_add_preds
        report['blends'][f'step{step+1}'] = {
            'added': best_add, 'chosen': list(chosen), 'total': best_total,
            'per_target': best_add_acc,
        }
        print(f'BLEND +{best_add}: total={best_total:.3f} chosen={chosen}', flush=True)

    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    if best_pred is not None:
        np.savez_compressed(out / 'best_oof.npz',
                            folds=folds, logId=wids, wids=wids,
                            **{f'{t}_gate': best_pred[t][0] for t in TARGETS},
                            **{f'{t}_reg': best_pred[t][1] for t in TARGETS},
                            **{f'{t}_y': ys[t] for t in TARGETS})
    print('BEST TOTAL', best_total)
    print('saved', out)


if __name__ == '__main__':
    main()
