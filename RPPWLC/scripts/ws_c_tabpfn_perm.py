"""WS-C: TabPFN for PERM regression — honest 5-fold OOF evaluation.

Uses selector_base.parquet directly (no oof.npz needed). Runs TabPFN and GBM
on the same subset for fair comparison, evaluates with frozen gate.

Protocol:
  - 5-fold time-series CV (same folds as GBM)
  - Threshold fitted on OTHER folds (honest)
  - Per-well and per-fold reporting
  - Non-boundary accuracy comparison

Usage:
    python scripts/ws_c_tabpfn_perm.py \
        --version V2 --features context --context 10000 \
        --folds 0,1,2,3,4 \
        --out experiments/WS_C_tabpfn_perm
"""
import argparse
import json
import os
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

from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold, load_wells

BASE_CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
CTX_CURVES = ['GR', 'DEN', 'AC', 'CNL', 'RT', 'RXO']
CTX_METRES = [0.5, 2.0, 8.0]


def build_matrix(wells, features, target):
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
            f['AZIM_sin'] = np.sin(np.deg2rad(az))
            f['AZIM_cos'] = np.cos(np.deg2rad(az))
        dv = np.asarray(ch.get('DEVI', np.zeros(N, np.float32)), np.float64)
        f['DEVI_sin'] = np.sin(np.deg2rad(dv))
        f['DEVI_cos'] = np.cos(np.deg2rad(dv))
        f['log_RT'] = np.log1p(np.maximum(f['RT'], 0))
        f['log_RXO'] = np.log1p(np.maximum(f['RXO'], 0))
        f['CAL_minus_BIT'] = f['CAL'] - f['BIT']
        f['DEN_x_CNL'] = f['DEN'] * f['CNL']
        if features == 'context':
            dt = float(np.median(np.diff(dep))) if N > 1 else 0.1
            dt = dt if np.isfinite(dt) and dt > 0 else 0.1
            for c in CTX_CURVES:
                s = pd.Series(f[c])
                for m in CTX_METRES:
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
    ap.add_argument('--version', default='V2')
    ap.add_argument('--features', default='context', choices=['base', 'context'])
    ap.add_argument('--context', type=int, default=10000)
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    ap.add_argument('--legacy', action='store_true', default=True)
    ap.add_argument('--out', default='experiments/WS_C_tabpfn_perm')
    args = ap.parse_args()
    t = 'PERM'
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    # Load selector_base.parquet for aligned labels/folds/gates
    print("Loading selector_base.parquet...")
    sb = pd.read_parquet(PROJECT_ROOT / args.base_dir / 'selector_base.parquet')
    print(f"  {len(sb)} rows, {sb['logId'].nunique()} wells")

    # Load wells for feature building
    print("Loading wells for features...")
    wells = load_wells(rich=False)
    X, lids, cols = build_matrix(wells, args.features, t)
    assert len(X) == len(sb), f"Row mismatch: {len(X)} vs {len(sb)}"
    print(f"X={X.shape} target={t} feats={args.features}")

    folds = sb['fold'].values.astype(int)
    valid = sb[f'{t}_valid'].values.astype(bool)
    bnd = sb[f'{t}_bnd'].values.astype(bool)
    y = sb[f'{t}_y'].values.astype(np.float64)
    nb = valid & ~bnd & np.isfinite(y)
    gate_fus = sb[f'{t}_gate_fus'].values.astype(np.float64)
    reg_fus = sb[f'{t}_reg_fus'].values.astype(np.float64)
    logIds = sb['logId'].values
    print(f"  valid={valid.sum()} nb={nb.sum()} bnd={bnd.sum()}")

    # Prepare TabPFN
    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from xgboost import XGBRegressor

    ver = ModelVersion.V2 if args.legacy else ModelVersion[args.version]

    # PERM transform: log10
    fwd = lambda z: np.log10(np.maximum(z, 1e-5))
    inv = lambda z: 10.0 ** z

    gbm_params = dict(n_estimators=800, learning_rate=0.05, max_depth=7,
                      min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                      reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                      random_state=2026, n_jobs=8)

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
        m = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2 if args.legacy else ver, device='cuda')
        m.fit(Xtr, ytr)
        chunk = 8192
        for i in range(0, len(te_idx), chunk):
            idx = te_idx[i:i + chunk]
            tp_pred[idx] = np.clip(inv(m.predict(X[idx])), *VR[t])
        tabpfn_time = time.time() - t0
        meta[f'tabpfn_fit_s_{f}'] = tabpfn_time
        del m
        import torch; torch.cuda.empty_cache()

        # GBM same subset
        t1 = time.time()
        g = XGBRegressor(**gbm_params)
        g.fit(Xtr, ytr)
        gbm_pred[te_idx] = np.clip(inv(g.predict(X[te_idx])), *VR[t])
        gbm_time = time.time() - t1
        print(f"  fold{f}: ctx={len(tr_idx)} query={len(te_idx)} "
              f"tabpfn={tabpfn_time:.0f}s gbm={gbm_time:.0f}s", flush=True)

    # ---- Honest evaluation with frozen gate ----
    print(f"\n{'='*60}")
    print(f"WS-C PERM EVALUATION")
    print(f"{'='*60}")

    fold_results = {}
    for f in run_folds:
        ev_mask = (folds == f) & valid & np.isfinite(y)
        fit_mask = (folds != f) & valid & np.isfinite(y)

        if ev_mask.sum() == 0:
            continue

        # Honest threshold for frozen gate (fitted on other folds)
        thr, _ = search_threshold(
            gate_fus[fit_mask], reg_fus[fit_mask], y[fit_mask], t)

        # Points where we have both predictions
        both_mask = ev_mask & np.isfinite(tp_pred) & np.isfinite(gbm_pred)
        if both_mask.sum() == 0:
            continue

        # GBM (same subset) with frozen gate
        gbm_ev = gbm_pred[both_mask]
        tp_ev = tp_pred[both_mask]
        y_ev = y[both_mask]
        gate_ev = gate_fus[both_mask]
        snap = gate_ev >= thr

        # Gated predictions
        gbm_gated = gbm_ev.copy()
        gbm_gated[snap] = BOUND[t]
        tp_gated = tp_ev.copy()
        tp_gated[snap] = BOUND[t]

        gbm_acc = off_acc(y_ev, np.clip(gbm_gated, *VR[t]), t)
        tp_acc = off_acc(y_ev, np.clip(tp_gated, *VR[t]), t)

        # Also evaluate frozen reg_fus baseline
        reg_ev = reg_fus[both_mask]
        fus_gated = reg_ev.copy()
        fus_gated[snap] = BOUND[t]
        fus_acc = off_acc(y_ev, np.clip(fus_gated, *VR[t]), t)

        # Non-boundary comparison (ungated)
        nb_both = both_mask & nb
        nb_tp = off_acc(y[nb_both], tp_pred[nb_both], t).mean()
        nb_gbm = off_acc(y[nb_both], gbm_pred[nb_both], t).mean()
        nb_fus = off_acc(y[nb_both], np.clip(reg_fus[nb_both], *VR[t]), t).mean()

        # Per-well analysis
        ev_logIds = logIds[both_mask]
        well_deltas = {}
        for lid in np.unique(ev_logIds):
            wmask = ev_logIds == lid
            if wmask.sum() < 5:
                continue
            w_fus = float(fus_acc[wmask].mean())
            w_tp = float(tp_acc[wmask].mean())
            well_deltas[lid] = w_tp - w_fus

        well_delta_arr = np.array(list(well_deltas.values()))
        p10 = float(np.percentile(well_delta_arr, 10)) if len(well_delta_arr) > 0 else 0
        worst = float(np.min(well_delta_arr)) if len(well_delta_arr) > 0 else 0

        fold_result = {
            'fold': f,
            'n_eval': int(both_mask.sum()),
            'n_nb_eval': int(nb_both.sum()),
            'thr': float(thr),
            'fus_gated_acc': float(fus_acc.mean()),
            'gbm_gated_acc': float(gbm_acc.mean()),
            'tp_gated_acc': float(tp_acc.mean()),
            'delta_tp_vs_fus': float(tp_acc.mean() - fus_acc.mean()),
            'delta_tp_vs_fus_pts': float((tp_acc.mean() - fus_acc.mean()) * TW[t] * 100),
            'delta_tp_vs_gbm': float(tp_acc.mean() - gbm_acc.mean()),
            'nb_fus_acc': float(nb_fus),
            'nb_gbm_acc': float(nb_gbm),
            'nb_tp_acc': float(nb_tp),
            'nb_delta_tp_vs_fus': float(nb_tp - nb_fus),
            'nb_delta_tp_vs_gbm': float(nb_tp - nb_gbm),
            'per_well_mean_delta': float(well_delta_arr.mean()) if len(well_delta_arr) > 0 else 0,
            'per_well_p10_delta': p10,
            'per_well_worst_delta': worst,
            'n_wells_better': int((well_delta_arr > 0).sum()),
            'n_wells_worse': int((well_delta_arr < 0).sum()),
        }
        fold_results[f] = fold_result
        print(f"\nFold {f}: thr={thr:.3f} n={both_mask.sum()}")
        print(f"  Gated: fus={fold_result['fus_gated_acc']:.4f} "
              f"gbm_ss={fold_result['gbm_gated_acc']:.4f} "
              f"tabpfn={fold_result['tp_gated_acc']:.4f}")
        print(f"  Delta vs fus: {fold_result['delta_tp_vs_fus']:+.5f} "
              f"({fold_result['delta_tp_vs_fus_pts']:+.3f} pts)")
        print(f"  NB:    fus={nb_fus:.4f} gbm_ss={nb_gbm:.4f} tabpfn={nb_tp:.4f}")
        print(f"  NB delta vs fus: {fold_result['nb_delta_tp_vs_fus']:+.5f}")
        print(f"  Wells: better={fold_result['n_wells_better']} "
              f"worse={fold_result['n_wells_worse']} "
              f"p10={p10:+.5f} worst={worst:+.5f}")

    # Pooled summary
    if fold_results:
        deltas_fus = [r['delta_tp_vs_fus'] for r in fold_results.values()]
        deltas_gbm = [r['delta_tp_vs_gbm'] for r in fold_results.values()]
        nb_deltas = [r['nb_delta_tp_vs_fus'] for r in fold_results.values()]

        mean_delta_fus = float(np.mean(deltas_fus))
        mean_delta_gbm = float(np.mean(deltas_gbm))
        mean_nb_delta = float(np.mean(nb_deltas))

        print(f"\n{'='*60}")
        print(f"WS-C PERM SUMMARY")
        print(f"{'='*60}")
        print(f"  Features: {args.features}, Context: {args.context}")
        print(f"  Mean delta vs frozen fus: {mean_delta_fus:+.5f} acc = "
              f"{mean_delta_fus * TW[t] * 100:+.3f} total pts")
        print(f"  Mean delta vs GBM same:  {mean_delta_gbm:+.5f} acc = "
              f"{mean_delta_gbm * TW[t] * 100:+.3f} total pts")
        print(f"  Mean NB delta vs fus:    {mean_nb_delta:+.5f} acc")
        print(f"  Per-fold deltas (vs fus):{[f'{d:+.5f}' for d in deltas_fus]}")

        # Frozen reference
        sb_val = sb[sb['fold'].isin(run_folds)].reset_index(drop=True)
        fro = sb_val[f'{t}_reg_fus'].values
        yv = sb_val[f'{t}_y'].values
        vv = sb_val[f'{t}_valid'].values
        frz_nb = vv & ~np.isclose(yv, BOUND[t]) & np.isfinite(yv) & np.isfinite(fro)
        frozen_nb_acc = float(off_acc(yv[frz_nb], np.clip(fro[frz_nb], *VR[t]), t).mean())
        print(f"  Frozen NB acc:    {frozen_nb_acc:.4f}")

        summary = {
            'target': t,
            'version': args.version if not args.legacy else 'V2_legacy',
            'features': args.features,
            'context': args.context,
            'n_features': len(cols),
            'mean_delta_vs_fus_acc': mean_delta_fus,
            'mean_delta_vs_fus_pts': float(mean_delta_fus * TW[t] * 100),
            'mean_delta_vs_gbm_acc': mean_delta_gbm,
            'mean_delta_vs_gbm_pts': float(mean_delta_gbm * TW[t] * 100),
            'mean_nb_delta_vs_fus': mean_nb_delta,
            'frozen_nb_acc': frozen_nb_acc,
            'per_fold': {str(k): v for k, v in fold_results.items()},
            'meta': meta,
        }
        json.dump(summary, open(out / 'metrics.json', 'w'), indent=2, default=float)

        # Save per-point predictions
        np.savez_compressed(out / 'oof.npz',
                            folds=folds,
                            PERM_tabpfn=tp_pred,
                            PERM_gbm_same=gbm_pred,
                            PERM_gate_fus=gate_fus,
                            PERM_reg_fus=reg_fus,
                            PERM_y=y)
        print(f"\nSaved to {out / 'metrics.json'}")


if __name__ == '__main__':
    main()
