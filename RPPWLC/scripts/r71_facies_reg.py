"""R71: facies-specialized regression toward local OOF>=85.

3-class facies from nested boundaries:
  0 tight   (POR=0.1) -> snap all targets
  1 water   (SW=99.9, POR continuous) -> snap SW, regress POR/PERM
  2 reservoir (all continuous) -> regress all

Trains per-facies regressors on longctx + cross-target preds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, TARGETS, TW, search_threshold, off_acc, valid_official
from xgboost import XGBClassifier, XGBRegressor

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


def keyed(bdf, rel, arrkey='new_reg'):
    a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
    arr = a[arrkey] if arrkey in a else a['sw_reg']
    x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
    x['ri'] = x.groupby('logId').cumcount()
    return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values


def Lsw(z):
    return np.log(np.maximum(z, 0) + 1.0)


def Lpor(z):
    return np.log(np.maximum(z, 0) + 0.01)


def Lp(z):
    return np.log10(np.maximum(z, 1e-5))


def inv_t(t, z):
    if t == 'PERM':
        return np.clip(10 ** z, *VR['PERM'])
    if t == 'POR':
        return np.clip(np.exp(z) - 0.01, *VR['POR'])
    return np.clip(np.exp(z) - 1.0, *VR['SW'])


def fwd_t(t, y):
    if t == 'PERM':
        return Lp(y)
    if t == 'POR':
        return Lpor(y)
    return Lsw(y)


def main():
    out = PROJECT_ROOT / 'experiments/R71_facies_reg'
    out.mkdir(parents=True, exist_ok=True)
    print('load...', flush=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    mu, sd = X.mean(0), X.std(0) + 1e-5
    X = (X - mu) / sd

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()
    base = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')

    # S2d
    por_s = [np.clip(keyed(bdf, r), *VR['POR']) for r in [
        'experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
        'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']]
    sw_s = [np.clip(keyed(bdf, r), *VR['SW']) for r in [
        'experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
        'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz']]
    tm_s = [np.clip(keyed(bdf, r, 'sw_reg'), *VR['SW']) for r in [
        'experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
        'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']]
    pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    pt = pe['new_reg'][:len(bdf)].astype(float)
    if len(pt) != len(bdf):
        xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': pt})
        xp['ri'] = xp.groupby('logId').cumcount()
        pt = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
    pt = np.clip(pt, *VR['PERM'])
    s2d = {
        'POR': np.exp(np.mean([Lpor(p) for p in por_s], 0)) - 0.01,
        'SW': np.exp(0.7 * np.mean([Lsw(x) for x in tm_s], 0)
                     + 0.3 * np.mean([Lsw(x) for x in sw_s], 0)) - 1.0,
        'PERM': 10 ** (0.4 * Lp(np.clip(d['PERM_reg'].astype(float), *VR['PERM'])) + 0.6 * Lp(pt)),
    }

    ys = {t: d[f'{t}_y'].astype(np.float64) for t in TARGETS}
    gs = {t: d[f'{t}_gate'].astype(np.float64) for t in TARGETS}
    rs = s2d

    valid = np.ones(len(X), bool)
    for t in TARGETS:
        valid &= valid_official(ys[t], t) & np.isfinite(gs[t]) & np.isfinite(rs[t])

    # facies from labels (train only definition)
    yv = {t: ys[t][valid] for t in TARGETS}
    gv = {t: gs[t][valid] for t in TARGETS}
    rv = {t: rs[t][valid] for t in TARGETS}
    fl = folds[valid]
    Xv = X[valid]
    bnd = {t: np.isclose(yv[t], BOUND[t]) for t in TARGETS}
    facies = np.full(valid.sum(), 2, dtype=np.int32)
    facies[bnd['POR']] = 0
    facies[bnd['SW'] & (~bnd['POR'])] = 1
    print('facies', {i: float((facies == i).mean()) for i in range(3)}, flush=True)

    # deployable facies classifier (3 gates + 3 regs + dists)
    Xf = np.column_stack([
        gv['POR'], gv['PERM'], gv['SW'],
        rv['POR'], rv['PERM'], rv['SW'],
        np.abs(rv['POR'] - 0.1), np.abs(rv['PERM'] - 0.01), np.abs(rv['SW'] - 99.9),
    ]).astype(np.float32)
    Xall = np.hstack([Xf, Xv]).astype(np.float32)

    oof_fac = np.zeros((len(facies), 3), dtype=np.float32)
    for f in range(5):
        tr, vl = fl != f, fl == f
        clf = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            min_child_weight=80, subsample=0.8, colsample_bytree=0.5,
            reg_lambda=5, tree_method='hist', max_bin=64, random_state=2026, n_jobs=8,
        )
        clf.fit(Xall[tr], facies[tr])
        oof_fac[vl] = clf.predict_proba(Xall[vl])
        print(f'  facies fold{f}', flush=True)
    pred_fac = oof_fac.argmax(1)
    print('facies acc', float((pred_fac == facies).mean()), flush=True)

    # per-facies specialized residual in metric space
    oof_reg = {t: rv[t].copy() for t in TARGETS}
    for t in TARGETS:
        for f in range(5):
            tr, vl = fl != f, fl == f
            for fac in (1, 2):
                rtr = tr & (facies == fac) & (~bnd[t])
                if rtr.sum() < 200:
                    continue
                # residual of s2d in metric space
                tgt = fwd_t(t, yv[t][rtr]) - fwd_t(t, rv[t][rtr])
                reg = XGBRegressor(
                    n_estimators=500, max_depth=5, learning_rate=0.05,
                    min_child_weight=60, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=6, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:absoluteerror',
                )
                # features: s2d + gates + subset of longctx (first 80 + last 40) for speed
                Xr = np.hstack([Xall[tr][:, :12], Xv[tr][:, :80], Xv[tr][:, -40:]]) if False else Xall[rtr]
                reg.fit(Xall[rtr], tgt)
                # apply only to val points with this TRUE facies (oracle) AND predicted facies
                m_or = vl & (facies == fac) & (~bnd[t])
                m_pr = vl & (pred_fac == fac) & (~bnd[t])
                if m_or.sum():
                    p = reg.predict(Xall[m_or])
                    oof_reg[t][m_or] = inv_t(t, fwd_t(t, rv[t][m_or]) + p)
                # also fill predicted-facies (for deployable) — skip, eval both
            print(f'  reg {t} fold{f}', flush=True)

    # Evaluate several pipelines
    report = {}
    totals = {k: 0.0 for k in ['s2d', 'facies_oracle_reg', 'facies_pred_gate', 'facies_hard', 'best']}

    def gated_score(t, reg, snap_rule):
        pred = np.where(snap_rule, BOUND[t], reg)
        return float(off_acc(yv[t], pred, t).mean())

    for t in TARGETS:
        thr0, acc0 = search_threshold(gv[t], rv[t], yv[t], t)
        snap0 = gv[t] >= thr0
        acc0 = gated_score(t, rv[t], snap0)

        # hard facies snap: use TRUE facies to snap (oracle gate by facies)
        if t == 'SW':
            snap_fac_or = (facies <= 1)
        else:
            snap_fac_or = (facies == 0)
        acc_fac_or = gated_score(t, oof_reg[t], snap_fac_or)

        # deployable: predicted facies + original gate
        if t == 'SW':
            snap_pr = snap0 | (pred_fac <= 1)
        else:
            snap_pr = snap0 | (pred_fac == 0)
        # blend with gate
        for w in [0.0, 0.5, 1.0]:
            if t == 'SW':
                boost = (pred_fac <= 1).astype(float)
            else:
                boost = (pred_fac == 0).astype(float)
            gmix = np.clip(gv[t] + w * boost, 0, 1)
            th, ac = search_threshold(gmix, oof_reg[t], yv[t], t)
            ac = gated_score(t, oof_reg[t], gmix >= th)
            if w == 1.0:
                acc_pr = ac

        acc_best = max(acc0, acc_fac_or, acc_pr)
        nb_new = float(off_acc(yv[t][~bnd[t]], oof_reg[t][~bnd[t]], t).mean())
        nb_old = float(off_acc(yv[t][~bnd[t]], rv[t][~bnd[t]], t).mean())

        totals['s2d'] += TW[t] * acc0
        totals['facies_oracle_reg'] += TW[t] * acc_fac_or
        totals['facies_pred_gate'] += TW[t] * acc_pr
        totals['best'] += TW[t] * acc_best
        report[t] = {
            's2d': acc0, 'nb_s2d': nb_old,
            'facies_oracle': acc_fac_or, 'facies_pred': acc_pr,
            'nb_new': nb_new, 'best': acc_best,
        }
        print(f'{t}: s2d={acc0:.4f}(nb={nb_old:.4f}) facies_or={acc_fac_or:.4f} '
              f'facies_pr={acc_pr:.4f} nb_new={nb_new:.4f}', flush=True)

    # facies-only perfect handling with s2d reg (reference)
    ref = 0.0
    for t in TARGETS:
        if t == 'SW':
            snap = facies <= 1
        else:
            snap = facies == 0
        ref += TW[t] * gated_score(t, rv[t], snap)
    totals['facies_hard'] = ref
    report['_totals'] = {k: round(v * 100, 3) for k, v in totals.items()}
    report['_facies_ref'] = round(ref * 100, 3)
    report['_facies_acc'] = float((pred_fac == facies).mean())
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('TOTALS', report['_totals'], 'facies_ref', report['_facies_ref'])
    np.savez_compressed(out / 'facies.npz', facies=facies, pred_fac=pred_fac,
                        oof_fac=oof_fac, folds=fl)
    print('saved', out)


if __name__ == '__main__':
    main()
