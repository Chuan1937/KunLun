"""R1230: predict per-well calibration parameters from label-free inputs.

Supervision: per-well bias b_w (and affine a_w) estimated from the baseline
well-level OOF residuals (transform space, non-boundary points only). Inputs:
label-free whole-well summaries of the curves plus the distribution of the
baseline's own predictions. A shallow Ridge with strong shrinkage; honest
grouped CV by the existing 5 well folds.

Compares: none / train-fold global bias / input-conditioned / oracle(true b_w).

Usage:
    python scripts/train_input_calibrator.py --oof experiments/E600A_clean_gbm/oof.npz \
        --out experiments/R1230_input_calibrator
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

from oof_common import (BASE_CURVES, BOUND, TARGETS, TW, VR, build_base_frame,
                        loo_thresholds, off_acc)

DELTA = {'POR': 0.01, 'PERM': 0.0, 'SW': 1.0}
ALPHAS = [0.3, 1, 3, 10, 30, 100, 300, 1000]
B_CLIP = 2.0


def fwd(t, y):
    y = np.asarray(y, dtype=np.float64)
    return (np.log10(np.maximum(y, 1e-5)) if t == 'PERM'
            else np.log(np.maximum(y, 0.0) + DELTA[t]))


def inv(t, u):
    return 10 ** u if t == 'PERM' else np.exp(u) - DELTA[t]


def well_summaries(wells, df):
    rows = {}
    for w in sorted(wells):
        d = wells[w]
        dep = np.asarray(d['depth'], dtype=np.float64)
        f = {'depth_span': float(dep[-1] - dep[0]) if len(dep) > 1 else 0.0,
             'n_rows': float(len(dep))}
        for c in BASE_CURVES:
            v = d['channels'].get(c)
            if v is None:
                continue
            v = np.asarray(v, dtype=np.float64)
            vv = v[np.isfinite(v)]
            mk = d['channels'].get(f'{c}_mask')
            f[f'{c}_miss'] = float(np.mean(np.asarray(mk) > 0.5)) if mk is not None else 0.0
            if len(vv) == 0:
                f[f'{c}_mean'] = 0.0; f[f'{c}_std'] = 0.0
                f[f'{c}_p10'] = 0.0; f[f'{c}_p50'] = 0.0; f[f'{c}_p90'] = 0.0
                continue
            f[f'{c}_mean'] = float(vv.mean()); f[f'{c}_std'] = float(vv.std())
            f[f'{c}_p10'], f[f'{c}_p50'], f[f'{c}_p90'] = \
                [float(np.percentile(vv, q)) for q in (10, 50, 90)]
        rows[w] = f
    # prediction-distribution summaries (label-free)
    lids = df['logId'].values
    for t in TARGETS:
        for w in sorted(wells):
            wm = lids == w
            u = fwd(t, df[f'{t}_reg'].values[wm])
            u = u[np.isfinite(u)]
            g = df[f'{t}_gate'].values[wm]
            g = g[np.isfinite(g)]
            f = rows[w]
            if len(u):
                f[f'{t}_regp10'], f[f'{t}_regp50'], f[f'{t}_regp90'] = \
                    [float(np.percentile(u, q)) for q in (10, 50, 90)]
                f[f'{t}_regstd'] = float(u.std())
            else:
                f[f'{t}_regp10'] = f[f'{t}_regp50'] = f[f'{t}_regp90'] = 0.0
                f[f'{t}_regstd'] = 0.0
            f[f'{t}_gatemean'] = float(g.mean()) if len(g) else 0.0
    return rows


def fit_ridge(Xtr, ytr, Xte):
    from sklearn.linear_model import Ridge
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    best = None
    # inner CV by leave-one-out on training wells
    from sklearn.model_selection import KFold
    for a in ALPHAS:
        errs = []
        for tr, va in KFold(5, shuffle=True, random_state=0).split(Xtr):
            m = Ridge(alpha=a).fit(Xtr[tr], ytr[tr])
            errs.append(np.mean((m.predict(Xtr[va]) - ytr[va]) ** 2))
        e = float(np.mean(errs))
        if best is None or e < best[0]:
            best = (e, a)
    m = Ridge(alpha=best[1]).fit(Xtr, ytr)
    return m.predict(Xte), best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--out', default='experiments/R1230_input_calibrator')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    df, wells = build_base_frame(args.oof)
    lids = df['logId'].values
    folds = df['fold'].values
    fold_map = dict(zip(df['logId'].values, df['fold'].values))
    summ = well_summaries(wells, df)
    wells_sorted = sorted(wells)
    feat_names = sorted(summ[wells_sorted[0]].keys())
    Xw = np.array([[summ[w][k] for k in feat_names] for w in wells_sorted],
                  dtype=np.float64)
    Xw = np.nan_to_num(Xw, nan=0.0, posinf=0.0, neginf=0.0)
    wfold = np.array([fold_map[w] for w in wells_sorted])

    gate = {t: df[f'{t}_gate'].values for t in TARGETS}
    thr = {t: loo_thresholds(df, t)[0] for t in TARGETS}

    report = {'oof': args.oof, 'n_wells': len(wells_sorted),
              'n_features': len(feat_names), 'uses_query_labels': False,
              'targets': {}}

    for t in TARGETS:
        y = df[f'{t}_y'].values
        reg = np.clip(df[f'{t}_reg'].values, *VR[t])
        va = df[f'{t}_valid'].values
        bnd = df[f'{t}_bnd'].values
        nb = va & ~bnd & np.isfinite(reg) & np.isfinite(y)

        # per-well oracle params (bias + affine) from OOF residuals
        b_or, a_or, c_or, npts = {}, {}, {}, {}
        for w in wells_sorted:
            wm = nb & (lids == w)
            if wm.sum() < 10:
                b_or[w] = np.nan; a_or[w] = np.nan; c_or[w] = np.nan
                npts[w] = int(wm.sum())
                continue
            up, uy = fwd(t, reg[wm]), fwd(t, y[wm])
            b_or[w] = float(np.median(uy - up))
            A = np.column_stack([up, np.ones_like(up)])
            coef = np.linalg.lstsq(A, uy, rcond=None)[0]
            a_or[w] = float(np.clip(coef[0], 0.5, 1.5))
            c_or[w] = float(np.clip(coef[1], -B_CLIP, B_CLIP))
            npts[w] = int(wm.sum())
        valid_w = np.array([w for w in wells_sorted
                            if np.isfinite(b_or[w])], dtype=object)
        vidx = np.array([wells_sorted.index(w) for w in valid_w])
        yb = np.array([b_or[w] for w in valid_w])
        ya = np.array([a_or[w] for w in valid_w])
        yc = np.array([c_or[w] for w in valid_w])

        # honest CV by well folds: predict params for held-out wells
        b_pred = np.full(len(wells_sorted), np.nan)
        a_pred = np.full(len(wells_sorted), np.nan)
        c_pred = np.full(len(wells_sorted), np.nan)
        alpha_used = {t: []}
        for f in sorted(np.unique(wfold)):
            tr = vidx[wfold[vidx] != f]
            te = vidx[wfold[vidx] == f]
            if len(tr) < 10 or len(te) == 0:
                continue
            pb, al = fit_ridge(Xw[tr], yb[np.isin(vidx, tr)], Xw[te])
            b_pred[te] = np.clip(pb, -B_CLIP, B_CLIP)
            pa, _ = fit_ridge(Xw[tr], ya[np.isin(vidx, tr)], Xw[te])
            a_pred[te] = np.clip(pa, 0.5, 1.5)
            pc, _ = fit_ridge(Xw[tr], yc[np.isin(vidx, tr)], Xw[te])
            c_pred[te] = np.clip(pc, -B_CLIP, B_CLIP)
            alpha_used[t].append(al)

        # global (train-fold) bias baseline
        b_glob = np.full(len(wells_sorted), np.nan)
        for f in sorted(np.unique(wfold)):
            trw = [w for w in valid_w if fold_map[w] != f]
            if trw:
                gb = float(np.median([b_or[w] for w in trw]))
            else:
                gb = 0.0
            for w in valid_w:
                if fold_map[w] == f:
                    b_glob[wells_sorted.index(w)] = gb

        # evaluate on non-boundary points, per variant: u_corr = a*u + c
        n_w = len(wells_sorted)
        one = np.ones(n_w)
        zero = np.zeros(n_w)
        a_or_arr = np.array([a_or[w] if np.isfinite(a_or[w]) else 1.0
                             for w in wells_sorted])
        c_or_arr = np.array([c_or[w] if np.isfinite(c_or[w]) else 0.0
                             for w in wells_sorted])

        def score_with(a_arr, c_arr):
            corr = reg.copy()
            for w in valid_w:
                i = wells_sorted.index(w)
                wm = nb & (lids == w)
                u = a_arr[i] * fwd(t, reg[wm]) + c_arr[i]
                corr[wm] = np.clip(inv(t, u), *VR[t])
            pb = np.where(gate[t] >= thr[t], BOUND[t], reg)
            pc = np.where(gate[t] >= thr[t], BOUND[t], corr)
            ev = nb
            return {
                'nb_none': float(off_acc(y[ev], reg[ev], t).mean()),
                'nb_corr': float(off_acc(y[ev], corr[ev], t).mean()),
                'tot_none': float(off_acc(y[ev], pb[ev], t).mean()),
                'tot_corr': float(off_acc(y[ev], pc[ev], t).mean())}

        none = score_with(one, zero)
        glob = score_with(one, b_glob)
        cond_b = score_with(one, b_pred)
        cond_ab = score_with(a_pred, c_pred)
        oracle = score_with(a_or_arr, c_or_arr)

        # correlation predicted vs oracle
        yb_full = np.array([b_or[w] for w in wells_sorted])
        m = np.isfinite(b_pred) & np.isfinite(yb_full)
        corr_pb = float(np.corrcoef(b_pred[m], yb_full[m])[0, 1]) if m.sum() > 2 else np.nan
        report['targets'][t] = {
            'n_wells_scored': int(len(valid_w)),
            'oracle_b_std': float(yb.std()), 'oracle_b_absmean': float(np.abs(yb).mean()),
            'pred_b_std': float(np.nanstd(b_pred)),
            'corr_pred_oracle_b': corr_pb,
            'alpha_per_fold': alpha_used[t],
            'none': none, 'global_bias': glob,
            'cond_bias': cond_b, 'cond_affine': cond_ab, 'oracle': oracle,
        }
        print(f"[{t}] wells={len(valid_w)} oracle_b |b|mean={np.abs(yb).mean():.3f} "
              f"std={yb.std():.3f} | pred_b std={np.nanstd(b_pred):.3f} "
              f"corr={corr_pb:.3f}")
        for name, d in [('none', none), ('global', glob), ('cond_bias', cond_b),
                        ('cond_affine', cond_ab), ('oracle', oracle)]:
            print(f"    {name:12s} nb={d['nb_corr']:.4f} (d={d['nb_corr']-none['nb_corr']:+.4f}) "
                  f"tot={d['tot_corr']:.4f} (d={d['tot_corr']-none['tot_corr']:+.4f})")

    # total deltas (weighted)
    def wtot(d, kind):
        return 100 * sum(TW[t] * report['targets'][t][d][kind] for t in TARGETS)
    print("\n=== total score over non-boundary points ===")
    for d in ['none', 'global_bias', 'cond_bias', 'cond_affine', 'oracle']:
        print(f"  {d:12s} tot={wtot(d,'tot_corr'):.3f} "
              f"(delta vs none {wtot(d,'tot_corr')-wtot('none','tot_corr'):+.3f}) "
              f"nb={wtot(d,'nb_corr'):.3f} "
              f"(delta {wtot(d,'nb_corr')-wtot('none','nb_corr'):+.3f})")

    json.dump(report, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
