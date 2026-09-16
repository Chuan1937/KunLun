"""
RPPWLC储层参数预测 — PERM MoE + XGBoost门控回归

用法：
    python predict.py --data_dir ./RPPWLC/test --output ./result.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import prepare_all_wells, load_config, get_feature_channel_names
from xgboost import XGBClassifier, XGBRegressor

BOUNDARIES = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}
TARGETS = ['POR', 'PERM', 'SW']

CLS = dict(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10,
           subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
           max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)
REG = dict(n_estimators=800, learning_rate=0.05, max_depth=7, min_child_weight=10,
           subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
           max_bin=128, tree_method='hist', random_state=2026, n_jobs=8)


def build_matrix(wells, feat_names):
    Xs, lids = [], []
    for lid in sorted(wells):
        ch = wells[lid]['channels']
        N = len(wells[lid]['depth'])
        Xs.append(np.stack([ch.get(n, np.zeros(N, dtype=np.float32)) for n in feat_names], axis=1))
        lids.extend([lid] * N)
    return np.nan_to_num(np.concatenate(Xs, 0), nan=-999.0), np.array(lids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--train_dir', default='')
    parser.add_argument('--output', default='result.json')
    args = parser.parse_args()

    config = load_config()
    feat_names = get_feature_channel_names()
    train_dir = Path(args.train_dir) if args.train_dir else Path(args.data_dir).parent / 'train'

    # Train
    print(f"Train: {train_dir}")
    train_wells = prepare_all_wells(str(train_dir), config=config, has_targets=True)
    X, well_ids = build_matrix(train_wells, feat_names)
    print(f"  X={X.shape} features={len(feat_names)}")

    # Test
    print(f"Test: {args.data_dir}")
    test_wells = prepare_all_wells(args.data_dir, config=config, has_targets=False)
    X_test, test_lids = build_matrix(test_wells, feat_names)
    test_depths = np.concatenate([test_wells[lid]['depth'] for lid in sorted(test_wells)])

    # Labels
    info = {}
    for t in TARGETS:
        y = np.concatenate([train_wells[lid]['targets'][t] for lid in sorted(train_wells)]).astype(np.float64)
        if t == 'PERM':
            valid = np.isfinite(y) & (y > 0) & (y <= 500)
        elif t == 'POR':
            valid = np.isfinite(y) & (y >= 0) & (y <= 30)
        else:
            valid = np.isfinite(y) & (y >= 0) & (y <= 100)
        bnd = np.isclose(y, BOUNDARIES[t], atol=1e-6) & valid
        info[t] = {'y': y, 'valid': valid, 'bnd': bnd, 'nb': valid & ~bnd}

    thr = {'POR': 0.30, 'PERM': 0.42, 'SW': 0.27}
    preds_out = {}

    # PERM MoE
    print("PERM MoE...")
    t = 'PERM'; L = info[t]
    clf = XGBClassifier(**CLS); clf.fit(X[L['valid']], L['bnd'][L['valid']].astype(int))
    gate = clf.predict_proba(X_test)[:, 1]
    log_y = np.log10(np.maximum(L['y'], 1e-6)); nb = L['nb']
    rp = {}
    for lo, hi, nm in [(-6, 0, 'low'), (0, 1.5, 'mid'), (1.5, 6, 'high')]:
        m = nb & (log_y >= lo) & (log_y < hi)
        if m.sum() < 50: continue
        r = XGBRegressor(**REG); r.fit(X[m], np.log10(np.maximum(L['y'][m], 1e-5)))
        rp[nm] = np.clip(10 ** r.predict(X_test), 0.001, 500)
    lt = np.log10(np.maximum(np.mean(list(rp.values()), axis=0), 1e-6))
    bl = np.zeros(len(X_test)); tw = np.zeros(len(X_test))
    for nm, pr in rp.items():
        if nm == 'low': w = np.clip(1 - lt / 1.5, 0, 1)
        elif nm == 'mid': w = np.clip(1 - np.abs(lt - 0.75) / 0.75, 0, 1)
        else: w = np.clip((lt - 0.75) / 1.5, 0, 1)
        bl += w * pr; tw += w
    preds_out[t] = {'gate': gate, 'reg': np.clip(bl / np.maximum(tw, 1e-6), 0.001, 500)}

    # POR
    print("POR...")
    t = 'POR'; L = info[t]
    clf = XGBClassifier(**CLS); clf.fit(X[L['valid']], L['bnd'][L['valid']].astype(int))
    gate = clf.predict_proba(X_test)[:, 1]
    r = XGBRegressor(**REG)
    r.fit(X[L['nb']], np.log(np.maximum(L['y'][L['nb']], 0.0) + 0.01))
    preds_out[t] = {'gate': gate, 'reg': np.clip(np.exp(r.predict(X_test)) - 0.01, *VR[t])}

    # SW
    print("SW...")
    t = 'SW'; L = info[t]
    clf = XGBClassifier(**CLS); clf.fit(X[L['valid']], L['bnd'][L['valid']].astype(int))
    gate = clf.predict_proba(X_test)[:, 1]
    r = XGBRegressor(**REG)
    r.fit(X[L['nb']], np.log(np.maximum(L['y'][L['nb']], 0.0) + 1.0))
    preds_out[t] = {'gate': gate, 'reg': np.clip(np.exp(r.predict(X_test)) - 1.0, *VR[t])}

    # JSON
    print("Writing result...")
    result_data = []
    off = 0
    for lid in sorted(test_wells):
        N = len(test_wells[lid]['depth'])
        preds = []
        for i in range(N):
            idx = off + i
            p = {'depth': float(test_depths[idx])}
            for t in TARGETS:
                p[t] = BOUNDARIES[t] if preds_out[t]['gate'][idx] >= thr[t] else float(preds_out[t]['reg'][idx])
            preds.append(p)
        result_data.append({'logId': str(lid), 'predictions': preds})
        off += N

    out = {'modelId': '', 'modelName': 'PERM_MoE_XGBoost', 'version': '4.0', 'resultData': result_data}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Done: {args.output} ({len(result_data)} wells, {sum(len(w['predictions']) for w in result_data)} pts)")


if __name__ == '__main__':
    main()
