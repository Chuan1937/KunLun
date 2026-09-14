"""R1210/R1211/R1220: calibration-potential oracle diagnostics.

DIAGNOSTIC ONLY: uses labels of the query wells to fit low-capacity per-well /
per-segment corrections. This is NOT a deployable scheme and NOT a score target.
Every output carries diagnostic_uses_target_labels=true.

Three support/query arrangements:
  well    : disjoint 20 m depth blocks across the whole well (block%3 groups,
            3 partitions); query points kept >=2 m away from support.
  segment : within each 20 m block, support = shallow 40%, query = deep 40%,
             middle 20% dropped as an isolation band (local interpolation).
  extrap  : support = shallow half of the well, query = deep half (no check that
            local interpolation is enough).

Low-capacity corrections, fitted in transform space (POR log(y+.01),
PERM log10(y), SW log(y+1)) with raw-space contrasted separately:
  none, global_bias, well_bias, well_affine, well_spline{4,8}

Usage:
    python scripts/calibration_probe.py --mode all --oof experiments/E600A_clean_gbm/oof.npz \
        --out experiments/R1210_calibration
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import (BOUND, TARGETS, TW, VR, build_base_frame, loo_thresholds,
                        off_acc)

DELTA = {'POR': 0.01, 'PERM': 0.0, 'SW': 1.0}
BLOCK_M = 20.0
ISO_M = 2.0
BUDGETS = [10, 50, 200, 0]  # 0 == all available support


def fwd(t, y):
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.log10(np.maximum(y, 1e-5))
    return np.log(np.maximum(y, 0.0) + DELTA[t])


def inv(t, u):
    return 10 ** u if t == 'PERM' else np.exp(u) - DELTA[t]


def _ridge_spline(pred_u, targ_u, query_u, n_knots, alpha=1.0):
    x = pred_u
    lo, hi = np.min(x), np.max(x)
    span = max(hi - lo, 1e-6)
    xs = (x - lo) / span
    qs = (query_u - lo) / span
    knots = np.quantile(xs, np.linspace(0.1, 0.9, n_knots))
    B = lambda z: np.column_stack([np.ones_like(z)] +
                                  [np.maximum(z - k, 0.0) for k in knots])
    A, Y = B(xs), targ_u
    n = A.shape[1]
    coef = np.linalg.solve(A.T @ A + alpha * np.eye(n), A.T @ Y)
    return B(qs) @ coef


def fit_apply(method, t, sup_pred, sup_y, qry_pred, rng, reg_k=50.0):
    """Return corrected query predictions (raw space) for one well/method."""
    up, uy, uq = fwd(t, sup_pred), fwd(t, sup_y), fwd(t, qry_pred)
    if method.startswith('well_spline'):
        K = int(method.replace('well_spline', ''))
        if len(up) < K + 3:
            return qry_pred.copy()
        uc = _ridge_spline(up, uy, uq, K, alpha=1.0)
    else:
        if len(up) < 5:
            return qry_pred.copy()
        if method == 'well_affine':
            A = np.column_stack([up, np.ones_like(up)])
            coef = np.linalg.lstsq(A, uy, rcond=None)[0]
            a, b = float(coef[0]), float(coef[1])
        elif method == 'well_bias':
            a, b = 1.0, float(np.median(uy - up))
        else:
            return qry_pred.copy()
        w = len(up) / (len(up) + reg_k)
        a = 1.0 + w * (a - 1.0)
        b = w * b
        uc = a * uq + b
    return inv(t, uc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--out', default='experiments/R1210_calibration')
    ap.add_argument('--mode', default='all',
                    choices=['well', 'segment', 'extrap', 'all'])
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    df, wells = build_base_frame(args.oof)
    folds = df['fold'].values
    lids = df['logId'].values
    methods = ['none', 'global_bias', 'well_bias', 'well_affine',
               'well_spline4', 'well_spline8']

    # precompute LOO thresholds and gate for the total score
    thr = {}
    gate = {}
    for t in TARGETS:
        thr[t], _ = loo_thresholds(df, t)
        gate[t] = df[f'{t}_gate'].values

    results = {}
    modes = ['well', 'segment', 'extrap'] if args.mode == 'all' else [args.mode]

    for mode in modes:
        # accumulators: (partition, budget, method) -> per target lists
        acc = {}
        n_part = 1 if mode == 'extrap' else 3
        for p in range(n_part):
            for b in BUDGETS:
                for m in methods:
                    acc[(p, b, m)] = {t: {'y': [], 'base': [], 'corr': [],
                                          'gate': [], 'thr': [], 'w': []}
                                      for t in TARGETS}
        global_bias = {t: 0.0 for t in TARGETS}
        # global bias fitted on all non-boundary support once per mode
        for t in TARGETS:
            nb = df[f'{t}_valid'].values & ~df[f'{t}_bnd'].values
            global_bias[t] = float(np.median(fwd(t, df[f'{t}_y'].values[nb]) -
                                             fwd(t, df[f'{t}_reg'].values[nb])))

        for w in sorted(wells):
            wm = lids == w
            dep = df['DEPTH'].values[wm]
            rel = (dep - dep.min()) / max(dep.max() - dep.min(), 1e-6)
            for t in TARGETS:
                yv = df[f'{t}_y'].values[wm]
                rv = np.clip(df[f'{t}_reg'].values[wm], *VR[t])
                gv = gate[t][wm]
                thv = thr[t][wm]
                vb = df[f'{t}_valid'].values[wm] & ~df[f'{t}_bnd'].values[wm]
                vb &= np.isfinite(rv) & np.isfinite(yv)
                block = np.floor((dep - dep.min()) / BLOCK_M).astype(int)
                for p in range(n_part):
                    if mode == 'well':
                        sup = vb & (block % 3 == p)
                        qry = vb & (block % 3 != p)
                    elif mode == 'segment':
                        frac = (dep - dep.min()) % BLOCK_M / BLOCK_M
                        sup = vb & (frac < 0.4) & (block % 2 == p % 2)
                        qry = vb & (frac > 0.6) & (block % 2 == p % 2)
                    else:  # extrap: shallow support, deep query
                        sup = vb & (rel < 0.5)
                        qry = vb & (rel > 0.6)
                    # isolation: drop query points within ISO_M of any support pt
                    if sup.sum() and qry.sum():
                        sd = np.sort(dep[sup])
                        qi = np.where(qry)[0]
                        idx = np.searchsorted(sd, dep[qi])
                        d1 = np.abs(dep[qi] - sd[np.clip(idx, 0, len(sd) - 1)])
                        d2 = np.abs(dep[qi] - sd[np.clip(idx - 1, 0, len(sd) - 1)])
                        keep = np.minimum(d1, d2) >= ISO_M
                        tmp = np.zeros_like(qry)
                        tmp[qi[keep]] = True
                        qry = tmp
                    if sup.sum() < 5 or qry.sum() == 0:
                        continue
                    rng = np.random.default_rng(abs(hash((w, p, mode))) % (2**32))
                    sup_idx_all = np.where(sup)[0]
                    for b in BUDGETS:
                        if b == 0 or b >= len(sup_idx_all):
                            sup_idx = sup_idx_all
                        else:
                            sup_idx = rng.choice(sup_idx_all, size=b, replace=False)
                        qidx = np.where(qry)[0]
                        yq, rq, gq = yv[qidx], rv[qidx], gv[qidx]
                        for m in methods:
                            if m == 'none':
                                corr = rq
                            elif m == 'global_bias':
                                corr = inv(t, fwd(t, rq) + global_bias[t])
                            else:
                                corr = fit_apply(m, t, rv[sup_idx], yv[sup_idx],
                                                 rq, rng)
                            a = acc[(p, b, m)][t]
                            a['y'].append(yq); a['base'].append(rq)
                            a['corr'].append(np.clip(corr, *VR[t]))
                            a['gate'].append(gq); a['thr'].append(thv[qidx])
                            a['w'].append(np.full(len(qidx), w))

        # ---- aggregate -------------------------------------------------------
        mode_out = {}
        for p in range(n_part):
            for b in BUDGETS:
                row = {}
                tot_base, tot_corr = [], []
                for m in methods:
                    per_t = {}
                    base_tot_terms, corr_tot_terms = [], []
                    for t in TARGETS:
                        a = acc[(p, b, m)][t]
                        yq = np.concatenate(a['y']); rq = np.concatenate(a['base'])
                        cq = np.concatenate(a['corr']); gq = np.concatenate(a['gate'])
                        nb_base = float(off_acc(yq, rq, t).mean())
                        nb_corr = float(off_acc(yq, cq, t).mean())
                        # total with original gate on same query set
                        thr_p = np.concatenate(a['thr'])
                        pb = np.where(gq >= thr_p, BOUND[t], rq)
                        pc = np.where(gq >= thr_p, BOUND[t], cq)
                        tot_b = float(off_acc(yq, pb, t).mean())
                        tot_c = float(off_acc(yq, pc, t).mean())
                        per_t[t] = {'n': int(len(yq)), 'nb_base': nb_base,
                                    'nb_corr': nb_corr, 'nb_delta': nb_corr - nb_base,
                                    'tot_base': tot_b, 'tot_corr': tot_c,
                                    'tot_delta': tot_c - tot_b}
                        base_tot_terms.append(TW[t] * tot_b)
                        corr_tot_terms.append(TW[t] * tot_c)
                    row[m] = {'per_target': per_t,
                              'tot_base_x100': 100 * sum(base_tot_terms),
                              'tot_corr_x100': 100 * sum(corr_tot_terms),
                              'tot_delta': 100 * (sum(corr_tot_terms) - sum(base_tot_terms))}
                mode_out[f'p{p}_budget{b if b else "all"}'] = row
        results[mode] = mode_out

    report = {'diagnostic_uses_target_labels': True,
              'oof': args.oof, 'block_m': BLOCK_M, 'iso_m': ISO_M,
              'budgets': BUDGETS, 'results': results}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2, default=float)

    # concise print
    for mode, mo in results.items():
        print(f"\n=== mode={mode} ===")
        for key, row in mo.items():
            gb = row['global_bias']['tot_delta']
            wa = row['well_affine']['tot_delta']
            wb = row['well_bias']['tot_delta']
            s4 = row['well_spline4']['tot_delta']
            print(f"  {key}: base={row['none']['tot_base_x100']:.2f} | "
                  f"gbias={gb:+.3f} wbias={wb:+.3f} waffine={wa:+.3f} spl4={s4:+.3f}")
    print(f"\nsaved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
