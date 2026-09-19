"""R16xx: pretrained TabPFN (v3 by default) for POR/SW + GBM same-subset control.

Two input sets:
  base    : raw curves, depth, masks, angular encodings, simple ratios
  context : base + local rolling median/std/slope at 0.5 / 2 / 8 m (per well)

Context rows are sampled from training-well non-boundary valid labels, balanced
across wells. A GBM is fit on the SAME subset so that model differences are not
confounded with training-size differences. Evaluation reports the official
non-boundary score (ungated) and the full total with the frozen ensemble.

Requires HF access to the gated checkpoint (set HF_TOKEN, accept terms online).

Usage:
    HF_ENDPOINT=https://hf-mirror.com HF_TOKEN=... python scripts/tabpfn3_regressor.py \
        --target POR --features base --context 10000 --folds 0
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

from oof_common import BOUND, TARGETS, TW, VR, build_base_frame, off_acc, search_threshold

BASE_CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
CTX_CURVES = ['GR', 'DEN', 'AC', 'CNL', 'RT', 'RXO']
CTX_METRES = [0.5, 2.0, 8.0]
CTX_METRES_EXT = [0.5, 2.0, 8.0, 16.0, 32.0, 50.0]
CTX_METRES_EXT2 = [0.5, 2.0, 8.0, 16.0, 32.0, 50.0, 100.0]
CTX_METRES_EXT3 = [0.5, 2.0, 8.0, 16.0, 32.0, 50.0, 100.0, 200.0]
CTX_METRES_EXT4 = [0.5, 2.0, 8.0, 16.0, 32.0, 50.0, 64.0, 100.0, 128.0]


def build_matrix(wells, features, target, ctx_metres=None):
    """Flat feature matrix + labels, concatenated in sorted-well order."""
    cols, blocks = None, []
    lids = []
    for w in sorted(wells):
        d = wells[w]
        ch = d['channels']
        N = len(d['depth'])
        f = {}
        for c in BASE_CURVES:
            f[c] = np.asarray(ch.get(c, np.zeros(N, np.float32)), np.float64)
            f[f'{c}_mask'] = np.asarray(ch.get(f'{c}_mask', np.zeros(N, np.float32)), np.float64)
        dep = np.asarray(d['depth'], np.float64)
        span = max(dep[-1] - dep[0], 1e-6)
        f['depth_norm'] = (dep - dep[0]) / span
        az = ch.get('AZIM')
        if az is not None:
            az = np.asarray(az, np.float64)
            f['AZIM_sin'] = np.sin(np.deg2rad(az)); f['AZIM_cos'] = np.cos(np.deg2rad(az))
        dv = np.asarray(ch.get('DEVI', np.zeros(N, np.float32)), np.float64)
        f['DEVI_sin'] = np.sin(np.deg2rad(dv)); f['DEVI_cos'] = np.cos(np.deg2rad(dv))
        f['log_RT'] = np.log1p(np.maximum(f['RT'], 0)); f['log_RXO'] = np.log1p(np.maximum(f['RXO'], 0))
        f['CAL_minus_BIT'] = f['CAL'] - f['BIT']; f['DEN_x_CNL'] = f['DEN'] * f['CNL']
        if features == 'context':
            dt = float(np.median(np.diff(dep))) if N > 1 else 0.1
            dt = dt if np.isfinite(dt) and dt > 0 else 0.1
            metres = ctx_metres if ctx_metres is not None else CTX_METRES
            for c in CTX_CURVES:
                s = pd.Series(f[c])
                for m in metres:
                    ww = max(3, int(round(m / dt)))
                    r = s.rolling(ww, center=True, min_periods=1)
                    f[f'{c}_r{m}m_med'] = r.median().to_numpy()
                    f[f'{c}_r{m}m_std'] = r.std().fillna(0).to_numpy()
                f[f'{c}_slope'] = (s.diff().fillna(0) / dt).to_numpy()
        names = sorted(f.keys())
        if cols is None:
            cols = names
        blocks.append(np.stack([f[c] for c in cols], 1))
        lids.extend([w] * N)
    X = np.concatenate(blocks, 0)
    return X.astype(np.float32), np.array(lids), cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='POR', choices=['POR', 'SW'])
    ap.add_argument('--version', default='V3')
    ap.add_argument('--features', default='base', choices=['base', 'context'])
    ap.add_argument('--context', type=int, default=10000)
    ap.add_argument('--folds', default='0')
    ap.add_argument('--gbm-oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    ap.add_argument('--legacy', action='store_true', help='use public TabPFN v2')
    ap.add_argument('--ckpt', default='', help='absolute model_path (specific v3 variant)')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    t = args.target
    out = PROJECT_ROOT / (args.out or f'experiments/R16_tabpfn_{args.version.lower()}_{t.lower()}_{args.features}')
    out.mkdir(parents=True, exist_ok=True)

    df, wells = build_base_frame(args.gbm_oof)
    X, lids, cols = build_matrix(wells, args.features, t)
    assert len(X) == len(df), (len(X), len(df))
    folds = df['fold'].values
    valid = df[f'{t}_valid'].values
    bnd = df[f'{t}_bnd'].values
    y = df[f'{t}_y'].values
    nb = valid & ~bnd & np.isfinite(y)
    print(f"X={X.shape} target={t} feats={args.features} nb={nb.sum()}")

    import os
    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True

    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    ver = ModelVersion[args.version]

    from xgboost import XGBRegressor
    gbm_params = dict(n_estimators=800, learning_rate=0.05, max_depth=7,
                      min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                      reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                      random_state=2026, n_jobs=8)
    if t == 'PERM':
        fwd = lambda z: np.log10(np.maximum(z, 1e-5))  # noqa: E731
        inv = lambda z: 10 ** z  # noqa: E731
    elif t == 'POR':
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)  # noqa: E731
        inv = lambda z: np.exp(z) - 0.01  # noqa: E731
    else:
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)  # noqa: E731
        inv = lambda z: np.exp(z) - 1.0  # noqa: E731

    run_folds = [int(x) for x in args.folds.split(',')]
    tp_pred = np.full(len(X), np.nan)
    gbm_pred = np.full(len(X), np.nan)
    meta = {}
    for f in run_folds:
        tr = nb & (folds != f)
        te = valid & (folds == f)
        tr_idx = np.where(tr)[0]
        rng = np.random.default_rng(2026 + f)
        if len(tr_idx) > args.context:
            lid_tr = lids[tr_idx]
            per_well = max(1, args.context // len(np.unique(lid_tr)))
            chosen = []
            for w in np.unique(lid_tr):
                idx = tr_idx[lid_tr == w]
                chosen.append(rng.choice(idx, size=min(per_well, len(idx)), replace=False))
            tr_idx = np.concatenate(chosen)
            if len(tr_idx) > args.context:
                tr_idx = rng.choice(tr_idx, size=args.context, replace=False)
        te_idx = np.where(te)[0]
        Xtr, ytr = X[tr_idx], fwd(y[tr_idx])
        # TabPFN
        t0 = time.time()
        m = (TabPFNRegressor(model_path=args.ckpt, device='cuda')
             if args.ckpt else
             TabPFNRegressor.create_default_for_version(
                 ModelVersion.V2 if args.legacy else ver, device='cuda'))
        m.fit(Xtr, ytr)
        chunk = 8192
        for i in range(0, len(te_idx), chunk):
            idx = te_idx[i:i + chunk]
            tp_pred[idx] = np.clip(inv(m.predict(X[idx])), *VR[t])
        meta[f'tabpfn_fit_s_{f}'] = time.time() - t0
        del m
        import torch; torch.cuda.empty_cache()
        # GBM same subset
        g = XGBRegressor(**gbm_params); g.fit(Xtr, ytr)
        gbm_pred[te_idx] = np.clip(inv(g.predict(X[te_idx])), *VR[t])
        print(f"  fold{f}: ctx={len(tr_idx)} query={len(te_idx)} "
              f"tabpfn={time.time()-t0:.0f}s", flush=True)

    ev = valid & np.isin(folds, run_folds)
    nb_ev = nb & np.isin(folds, run_folds)
    res = {'target': t, 'version': ('V2_legacy' if args.legacy else args.version), 'ckpt': args.ckpt, 'features': args.features,
           'context': args.context, 'folds': args.folds, 'n_features': X.shape[1],
           'n_context_used': int(min(args.context, nb.sum())), 'meta': meta}
    for name, pred in [('tabpfn', tp_pred), ('gbm', gbm_pred)]:
        mm = np.isfinite(pred)
        res[f'{name}_nb'] = float(off_acc(y[nb_ev & mm], pred[nb_ev & mm], t).mean())
        # full total with frozen gate/other targets
        sb = pd.read_parquet(PROJECT_ROOT / args.base_dir / 'selector_base.parquet')
        res[f'{name}_nb_n'] = int((nb_ev & mm).sum())
    # frozen reference on same points
    sb = pd.read_parquet(PROJECT_ROOT / args.base_dir / 'selector_base.parquet')
    sb = sb[sb['fold'].isin(run_folds)].reset_index(drop=True)
    fro = sb[f'{t}_reg_fus'].values
    yv = sb[f'{t}_y'].values; vv = sb[f'{t}_valid'].values; bb = sb[f'{t}_bnd'].values
    frz_nb = vv & ~bb & np.isfinite(yv)
    res['frozen_nb'] = float(off_acc(yv[frz_nb], np.clip(fro[frz_nb], *VR[t]), t).mean())

    json.dump(res, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps(res, indent=2))
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
