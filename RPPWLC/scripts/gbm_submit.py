"""Submit the honest rich-GBM gate+regression pipeline.

- Rich 267-dim features (src/features.py), computed per well (no leakage).
- 5-fold well CV; test predictions averaged over fold models.
- Gate threshold fitted on held-out OOF; snapping uses PREDICTED gate only.
- Writes the competition result.json (+ zip).

Usage:
    python scripts/gbm_submit.py --output outputs/best/result.json
"""
import argparse
import json
import sys
import time
import warnings
import zipfile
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
from gbm_honest import BOUND, VR, TARGETS, CLS, REG, clean_target, search_threshold


def build_wells(files, cfg, feat_cols=None):
    Xs, depths, lids = [], [], []
    gt = {t: [] for t in TARGETS}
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
        depths.append(df['DEPTH'].values.astype(np.float64))
        lids.extend([fp.stem] * len(df))
        for t in TARGETS:
            if t in df.columns:
                v = df[t].values.astype(np.float64)
                v[np.abs(v + 99999) < 1e-3] = np.nan
                v[v < -1e6] = np.nan
                gt[t].append(v.astype(np.float32))
    X = np.concatenate(Xs, 0)
    depth = np.concatenate(depths, 0)
    y = {t: np.concatenate(gt[t]) for t in TARGETS} if gt['POR'] else None
    return X, depth, lids, y, feat_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default='outputs/best/result.json')
    args = ap.parse_args()

    cfg = load_config()
    train_files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    test_files = sorted((PROJECT_ROOT / cfg['test_dir']).glob('*.txt'))
    print(f"train wells={len(train_files)} test wells={len(test_files)}")

    Xtr, _, wids, y, feat_cols = build_wells(train_files, cfg)
    Xte, te_depth, te_lids, _, _ = build_wells(test_files, cfg, feat_cols)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print(f"features={len(feat_cols)} Xtr={Xtr.shape} Xte={Xte.shape}")

    n_folds = 5
    gate_oof = np.full(len(Xtr), np.nan)
    reg_oof = np.full(len(Xtr), np.nan)
    test_gate = {t: np.zeros(len(Xte)) for t in TARGETS}
    test_reg = {t: np.zeros(len(Xte)) for t in TARGETS}
    thresholds = {}

    for t in TARGETS:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        for f in range(n_folds):
            tr = (folds != f) & valid
            vl = (folds == f) & valid
            t0 = time.time()
            clf = XGBClassifier(**CLS)
            clf.fit(Xtr[tr], bnd[tr].astype(int))
            gate_oof[vl] = clf.predict_proba(Xtr[vl])[:, 1]
            test_gate[t] += clf.predict_proba(Xte)[:, 1] / n_folds

            reg_params = dict(REG)
            reg_params['objective'] = 'reg:absoluteerror'
            reg = XGBRegressor(**reg_params)
            rtr = tr & (~bnd)
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5))
                inv = lambda z: 10.0 ** z
            else:
                d = 0.01 if t == 'POR' else 1.0
                fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
                inv = lambda z, d=d: np.exp(z) - d
            reg.fit(Xtr[rtr], fwd(v[rtr]))
            rv = inv(reg.predict(Xtr[vl]))
            tv = inv(reg.predict(Xte))
            reg_oof[vl] = np.clip(rv, *VR[t])
            test_reg[t] += np.clip(tv, *VR[t]) / n_folds
            print(f"  {t} fold{f} {time.time()-t0:.0f}s")

        # threshold on full OOF (used for the test set)
        fit = valid
        thr, acc = search_threshold(gate_oof[fit], reg_oof[fit], v[fit],
                                    np.ones(fit.sum(), dtype=bool), t)
        thresholds[t] = thr
        m = valid
        pred = reg_oof[m].copy()
        pred[gate_oof[m] >= thr] = BOUND[t]
        eps = 1e-5
        if t == 'POR':
            oof_acc = np.mean(np.maximum(0, 1 - np.abs(pred - v[m]) / (0.08 * (np.abs(v[m]) + eps))))
        elif t == 'PERM':
            oof_acc = np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(pred, eps) / v[m]))))
        else:
            oof_acc = np.mean(np.maximum(0, 1 - np.abs(pred - v[m]) / (0.05 * (np.abs(v[m]) + eps))))
        print(f"  {t}: threshold={thr:.3f} OOF_acc={oof_acc:.4f}")

    # Snap test predictions with predicted gate
    test_final = {}
    for t in TARGETS:
        pred = test_reg[t].copy()
        pred[test_gate[t] >= thresholds[t]] = BOUND[t]
        test_final[t] = np.clip(pred, *VR[t])

    raw_dir = PROJECT_ROOT / args.output
    np.savez_compressed(raw_dir.parent / 'gbm_test_raw.npz',
                        logId=np.array(te_lids), depth=te_depth,
                        **{f'{t}_gate': test_gate[t] for t in TARGETS},
                        **{f'{t}_reg': test_reg[t] for t in TARGETS})
    print(f"Saved raw GBM test predictions -> {raw_dir.parent / 'gbm_test_raw.npz'}")

    # Build result.json
    result_data = []
    for lid in sorted(set(te_lids)):
        idx = np.where(np.array(te_lids) == lid)[0]
        preds = [{
            'depth': float(te_depth[i]),
            'POR': float(test_final['POR'][i]),
            'PERM': float(test_final['PERM'][i]),
            'SW': float(test_final['SW'][i]),
        } for i in idx]
        result_data.append({'logId': lid, 'predictions': preds})

    result = {'modelId': '', 'modelName': 'RPPWLC_GBM_rich_honest',
              'version': '1.0', 'resultData': result_data}
    out = PROJECT_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    total = sum(len(r['predictions']) for r in result_data)
    print(f"Saved {len(result_data)} wells, {total} predictions -> {out}")
    zpath = out.with_suffix('.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(out, out.name)
    print(f"Zipped -> {zpath}  thresholds={thresholds}")


if __name__ == '__main__':
    main()
