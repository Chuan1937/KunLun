"""R19: quantify the real full-gain of the TabPFN POR improvement.

Re-runs the winning config (TabPFN v2 + context + 10k) for POR, saves per-row
validation predictions, aligns them to the frozen baseline by (logId, row_idx),
and computes the true total-score delta after applying the FROZEN gate.

Four groups = (true boundary?) x (old gate decides boundary?):
  bnd/gate  : true boundary, gate snaps    -> replacement must not change
  bnd/cont  : true boundary, gate misses   -> check
  nb/gate   : non-boundary, gate snaps     -> improvement masked by gate
  nb/cont   : non-boundary, gate continuous-> where the improvement lands

Usage:
    HF_ENDPOINT=... python scripts/tabpfn_por_gain.py --fold 0 --context 10000 \
        --version V2 --out experiments/R19_por_gain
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

from oof_common import BOUND, VR, build_base_frame, off_acc, search_threshold
from tabpfn3_regressor import build_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--context', type=int, default=10000)
    ap.add_argument('--features', default='context')
    ap.add_argument('--version', default='V2')
    ap.add_argument('--legacy', action='store_true', default=True)
    ap.add_argument('--gbm-oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    ap.add_argument('--out', default='experiments/R19_por_gain')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t = 'POR'; f = args.fold

    df, wells = build_base_frame(args.gbm_oof)
    X, lids, cols = build_matrix(wells, args.features, t)
    assert len(X) == len(df)
    folds = df['fold'].values
    valid = df[f'{t}_valid'].values
    bnd = df[f'{t}_bnd'].values
    y = df[f'{t}_y'].values
    nb = valid & ~bnd & np.isfinite(y)

    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from sklearn.preprocessing import StandardScaler
    Xs = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)  # noqa: E731
    inv = lambda z: np.exp(z) - 0.01  # noqa: E731

    tr = np.where(nb & (folds != f))[0]
    ev = np.where(valid & (folds == f))[0]     # predict ALL valid eval points
    rng = np.random.default_rng(2026 + f)
    if len(tr) > args.context:
        lid_tr = lids[tr]
        per = max(1, args.context // len(np.unique(lid_tr)))
        sel = np.concatenate([rng.choice(tr[lid_tr == w],
                                         size=min(per, (lid_tr == w).sum()), replace=False)
                              for w in np.unique(lid_tr)])
        if len(sel) > args.context:
            sel = rng.choice(sel, size=args.context, replace=False)
        tr = sel
    ver = ModelVersion.V2 if args.legacy else ModelVersion[args.version]
    t0 = time.time()
    m = TabPFNRegressor.create_default_for_version(ver, device='cuda')
    m.fit(Xs[tr], fwd(y[tr]))
    new_reg = np.full(len(df), np.nan)
    for i in range(0, len(ev), 8192):
        idx = ev[i:i + 8192]
        new_reg[idx] = np.clip(inv(m.predict(Xs[idx])), *VR[t])
    print(f"TabPFN {args.version} ctx={len(tr)} fit+predict {time.time()-t0:.0f}s")

    # ---- align to frozen baseline by (logId, row_idx) ----
    ndf = df[['logId', 'row_idx']].copy()
    ndf['new_reg'] = new_reg
    sb = pd.read_parquet(PROJECT_ROOT / args.base_dir / 'selector_base.parquet')
    sb = sb[['logId', 'row_idx', 'fold', f'{t}_y', f'{t}_valid', f'{t}_bnd',
             f'{t}_gate_fus', f'{t}_reg_fus']].copy()
    sb['logId'] = sb['logId'].astype(str); ndf['logId'] = ndf['logId'].astype(str)
    m2 = sb.merge(ndf, on=['logId', 'row_idx'], how='inner', validate='one_to_one')
    assert len(m2) == len(sb), f"merge lost rows: {len(m2)} vs {len(sb)}"
    evm = (m2['fold'] == f).values & m2[f'{t}_valid'].values
    sub = m2[evm].reset_index(drop=True)

    yy = sub[f'{t}_y'].values
    gate = sub[f'{t}_gate_fus'].values
    old_reg = np.clip(sub[f'{t}_reg_fus'].values, *VR[t])
    newr = np.clip(sub['new_reg'].values, *VR[t])
    bndm = sub[f'{t}_bnd'].values
    fin = np.isfinite(newr)
    yy, gate, old_reg, newr, bndm = yy[fin], gate[fin], old_reg[fin], newr[fin], bndm[fin]

    # frozen threshold fit on the OTHER folds
    trm = ((m2['fold'] != f).values & m2[f'{t}_valid'].values
           & np.isfinite(m2[f'{t}_gate_fus'].values)
           & np.isfinite(m2[f'{t}_reg_fus'].values))
    thr = search_threshold(m2[f'{t}_gate_fus'].values[trm],
                           m2[f'{t}_reg_fus'].values[trm],
                           m2[f'{t}_y'].values[trm], t)[0]
    old_final = np.where(gate >= thr, BOUND[t], old_reg)
    new_final = np.where(gate >= thr, BOUND[t], newr)
    s_old = off_acc(yy, old_final, t)
    s_new = off_acc(yy, new_final, t)
    s_old_reg = off_acc(yy, old_reg, t)
    s_new_reg = off_acc(yy, newr, t)

    gate_snap = gate >= thr
    groups = {
        'bnd_gate': bndm & gate_snap,
        'bnd_cont': bndm & ~gate_snap,
        'nb_gate': ~bndm & gate_snap,
        'nb_cont': ~bndm & ~gate_snap,
    }
    n_por = len(yy)
    dtotal = 100 * 0.30 * float((s_new - s_old).mean())
    res = {
        'fold': f, 'version': args.version, 'context': args.context, 'threshold': float(thr),
        'n_valid_por_eval': int(n_por), 'nb_frac': float((~bndm).mean()),
        'old_total_por_acc': float(s_old.mean()), 'new_total_por_acc': float(s_new.mean()),
        'por_acc_delta': float(s_new.mean() - s_old.mean()),
        'delta_total_points': dtotal,
        'nb_ungated_old': float(s_old_reg[~bndm].mean()),
        'nb_ungated_new': float(s_new_reg[~bndm].mean()),
        'nb_ungated_delta': float(s_new_reg[~bndm].mean() - s_old_reg[~bndm].mean()),
        'groups': {}, 'per_fold_support_frac': float(np.mean(folds == f)),
    }
    for g, msk in groups.items():
        res['groups'][g] = {
            'n': int(msk.sum()), 'frac': float(msk.mean()),
            'sum_delta_score': float((s_new[msk] - s_old[msk]).sum()),
            'contrib_total_points': float(100 * 0.30 * (s_new[msk] - s_old[msk]).mean() * msk.mean()),
            'old_acc': float(s_old[msk].mean()) if msk.any() else None,
            'new_acc': float(s_new[msk].mean()) if msk.any() else None,
        }
    grp = np.array([''] * len(yy), dtype=object)
    for g, msk in groups.items():
        grp[msk] = g
    # save per-point table
    pd.DataFrame({
        'logId': sub['logId'].values[fin], 'row_idx': sub['row_idx'].values[fin],
        'fold': f, 'POR_true': yy, 'POR_valid': True, 'POR_boundary': bndm,
        'old_gate': gate, 'frozen_threshold': thr, 'old_reg': old_reg, 'new_reg': newr,
        'old_final': old_final, 'new_final': new_final,
        'old_point_score': s_old, 'new_point_score': s_new,
        'group': grp,
    }).to_parquet(out / f'fold{f}_points.parquet', index=False)
    json.dump(res, open(out / f'fold{f}_metrics.json', 'w'), indent=2, default=float)
    print(json.dumps(res, indent=2))
    print(f"saved {out/f'fold{f}_metrics.json'}")


if __name__ == '__main__':
    main()
