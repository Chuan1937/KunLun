"""R49c: Archie-prior + residual GBM for SW non-boundary.

Per well (no labels):
  - estimate Rw from low percentile of RT in high-phi zones
  - estimate m,n on a small grid, pick by consistency of log-sw vs log(phi^m*RT)
  - produce SW_archie
Then 5-fold GBM residual: predict log(SW) - log(SW_archie) from rich features.
Also GBM-direct baseline for comparison, same splits.

Usage: python scripts/r49c_archie_sw.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from gbm_submit import build_wells
from gbm_honest import clean_target, BOUND, VR, REG
from src.preprocessing import load_config

EPS = 1e-5
TAU = {'SW': 0.05}


def score_sw(a, y):
    return np.maximum(0.0, 1.0 - np.abs(a - y) / (TAU['SW'] * (np.abs(y) + EPS)))


def archie_sw_for_well(rt, phi, eps=1e-5):
    """Return SW_archie (0-100) and chosen params."""
    rt = np.maximum(np.asarray(rt, dtype=np.float64), eps)
    phi = np.clip(np.asarray(phi, dtype=np.float64), 1e-3, 0.5)
    ok = np.isfinite(rt) & np.isfinite(phi) & (rt > 0) & (phi > 0)
    if ok.sum() < 50:
        return np.full_like(rt, 80.0), {'rw': 0.1, 'm': 2.0, 'n': 2.0}
    # Rw proxy: low RT in high-porosity zone (likely water)
    hi = phi >= np.nanmedian(phi[ok])
    pool = rt[ok & hi] if (ok & hi).sum() > 20 else rt[ok]
    rw = float(np.percentile(pool, 15))
    rw = float(np.clip(rw * 0.5, 0.01, 5.0))  # rough conversion Rt->Rw
    best = (1e9, 2.0, 2.0, 80.0)
    for m in (1.6, 1.8, 2.0, 2.2, 2.4):
        for n in (1.6, 1.8, 2.0, 2.2, 2.4):
            # SW = (a Rw / (phi^m Rt))^(1/n), a=1, SW fraction
            log_sw = (1.0 / n) * (np.log(rw) - m * np.log(phi) - np.log(rt))
            sw = np.exp(log_sw)
            # prefer SW in [0.05, 1] mostly; penalize mass outside
            pen = np.mean(np.clip(sw - 1.0, 0, None) ** 2) + np.mean(np.clip(0.02 - sw, 0, None) ** 2)
            # prefer filling the histogram toward mid-high SW (this field is water-wet heavy)
            pen += np.mean((sw - 0.7) ** 2) * 0.1
            if pen < best[0]:
                best = (pen, m, n, rw)
    _, m, n, rw = best
    log_sw = (1.0 / n) * (np.log(rw) - m * np.log(phi) - np.log(rt))
    sw = np.clip(np.exp(log_sw), 0.0, 1.0) * 100.0
    return sw, {'rw': rw, 'm': m, 'n': n}


def main():
    out = PROJECT_ROOT / 'experiments/R49c_archie_sw'
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    print('features...', flush=True)
    X, depth, wids, y, feat = build_wells(files, cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    idx = {n: i for i, n in enumerate(feat)}

    rt = X[:, idx['RT']] if 'RT' in idx else np.full(len(X), 10.0)
    phi = X[:, idx['phiD_265']] if 'phiD_265' in idx else np.full(len(X), 0.1)

    # per-well Archie prior
    sw_a = np.zeros(len(X))
    wids = np.array(wids)
    for w in np.unique(wids):
        m = wids == w
        sw_a[m], _ = archie_sw_for_well(rt[m], phi[m])
        sw_a[m] = np.nan_to_num(sw_a[m], nan=80.0)

    v, valid = clean_target(y['SW'], 'SW')
    bnd = np.isclose(v, BOUND['SW']) & valid
    m = valid & (~bnd)
    print('nb', m.sum(), 'archie-only', score_sw(sw_a[m], v[m]).mean(), flush=True)

    reg_params = dict(REG)
    reg_params['n_estimators'] = 500
    oof_direct = np.zeros(len(v))
    oof_resid = np.zeros(len(v))
    oof_full = np.zeros(len(v))  # archie + residual
    for f in range(5):
        tr = (folds != f) & m
        vl = (folds == f) & m
        if tr.sum() == 0:
            continue
        # direct
        p = dict(reg_params); p['objective'] = 'reg:absoluteerror'
        md = XGBRegressor(**p)
        md.fit(X[tr], np.log(np.maximum(v[tr], 0) + 1.0))
        oof_direct[vl] = np.clip(np.exp(md.predict(X[vl])) - 1.0, *VR['SW'])

        # residual on log(SW) - log(SW_archie+1)
        tgt = np.log(np.maximum(v[tr], 0) + 1.0) - np.log(np.maximum(sw_a[tr], 0) + 1.0)
        mr = XGBRegressor(**p)
        mr.fit(X[tr], tgt)
        base = np.log(np.maximum(sw_a[vl], 0) + 1.0)
        pred = np.exp(base + mr.predict(X[vl])) - 1.0
        oof_resid[vl] = mr.predict(X[vl])
        oof_full[vl] = np.clip(pred, *VR['SW'])
        print(f'fold{f} direct={score_sw(oof_direct[vl], v[vl]).mean():.4f} '
              f'full={score_sw(oof_full[vl], v[vl]).mean():.4f}', flush=True)

    s_dir = score_sw(oof_direct[m], v[m]).mean()
    s_full = score_sw(oof_full[m], v[m]).mean()
    s_arch = score_sw(sw_a[m], v[m]).mean()
    report = {
        'n_nb': int(m.sum()),
        'archie_only': float(s_arch),
        'gbm_direct': float(s_dir),
        'archie_plus_residual': float(s_full),
    }
    print(report)
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
