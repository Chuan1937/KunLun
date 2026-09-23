"""R68: stacked cost-sensitive gate + cross-target SW/POR + MAPE-style boosting.

Aims: (1) gate toward perfect (+2.7), (2) SW/POR nb_acc toward 0.35/0.50, (3) combined OOF>=85.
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

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}
# official cost: FN ~1.0, FP = score(reg,y)-score(snap,y) ~ 0.1-0.4
FNW = {'POR': 3.0, 'PERM': 2.0, 'SW': 8.0}
FPW = {'POR': 1.0, 'PERM': 1.0, 'SW': 0.3}


def keyed(bdf, rel, arrkey='new_reg'):
    a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
    arr = a[arrkey] if arrkey in a else a['sw_reg']
    x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
    x['ri'] = x.groupby('logId').cumcount()
    return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values


def load_s2d_parts(d, bdf):
    Lsw = lambda z: np.log(np.maximum(z, 0) + 1.0)
    Lpor = lambda z: np.log(np.maximum(z, 0) + 0.01)
    Lp = lambda z: np.log10(np.maximum(z, 1e-5))
    por_seeds = [np.clip(keyed(bdf, r), *VR['POR']) for r in [
        'experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
        'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']]
    sw_seeds = [np.clip(keyed(bdf, r), *VR['SW']) for r in [
        'experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
        'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz']]
    tm_seeds = [np.clip(keyed(bdf, r, 'sw_reg'), *VR['SW']) for r in [
        'experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
        'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']]
    pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    pt = pe['new_reg'][:len(bdf)].astype(float)
    if len(pt) != len(bdf):
        xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': pt})
        xp['ri'] = xp.groupby('logId').cumcount()
        pt = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
    pt = np.clip(pt, *VR['PERM'])
    por = np.exp(np.mean([Lpor(p) for p in por_seeds], 0)) - 0.01
    sw = np.exp(0.7 * np.mean([Lsw(x) for x in tm_seeds], 0)
                + 0.3 * np.mean([Lsw(x) for x in sw_seeds], 0)) - 1.0
    perm = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'].astype(float), *VR['PERM'])) + 0.6 * Lp(pt))
    return por, perm, sw


def main():
    out = PROJECT_ROOT / 'experiments/R68_stack_gate_xreg'
    out.mkdir(parents=True, exist_ok=True)
    print('load features...', flush=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    ys = {'POR': z['y_por'].astype(np.float64),
          'PERM': z['y_perm'].astype(np.float64),
          'SW': z['y_sw'].astype(np.float64)}
    folds_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds_df['logId'].astype(str), folds_df['fold'].astype(int)))
    wids = z['wids'].astype(str)
    folds = np.array([wf[w] for w in wids])

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()
    por0, perm0, sw0 = load_s2d_parts(d, bdf)
    preds0 = {'POR': por0, 'PERM': perm0, 'SW': sw0}

    from xgboost import XGBClassifier, XGBRegressor
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
        HAS_LGB = True
    except Exception:
        HAS_LGB = False

    report = {}
    totals = {k: 0.0 for k in ['s2d', 'new_reg', 'new_gate', 'combined', 'oracle_bnd']}

    for t in TARGETS:
        y = ys[t]
        g0 = d[f'{t}_gate'].astype(np.float64)
        v = valid_official(y, t) & np.isfinite(g0) & np.isfinite(preds0[t])
        Xv = X[v]
        yv = y[v]
        gv = g0[v]
        r0 = preds0[t][v]
        fl = folds[v]
        bnd = np.isclose(yv, BOUND[t])

        # cross-target meta features
        meta = [gv, r0]
        for t2 in TARGETS:
            meta.append(preds0[t2][v])
            meta.append(d[f'{t2}_gate'].astype(np.float64)[v])
        dist = np.abs(r0 - BOUND[t])
        if t == 'PERM':
            drel = np.abs(np.log10(np.maximum(r0, EPS) / BOUND[t]))
        else:
            drel = dist / (TAU[t] * (np.abs(BOUND[t]) + EPS))
        meta += [dist, drel]
        Xf = np.column_stack(meta).astype(np.float32)

        thr0, acc0 = search_threshold(gv, r0, yv, t)
        acc0 = float(off_acc(yv, np.where(gv >= thr0, BOUND[t], r0), t).mean())
        nb0 = float(off_acc(yv[~bnd], r0[~bnd], t).mean())
        acc_bnd = float(off_acc(yv, np.where(bnd, BOUND[t], r0), t).mean())
        totals['s2d'] += TW[t] * acc0
        totals['oracle_bnd'] += TW[t] * acc_bnd

        # ---- new regression: cross-target + optional LGBM MAPE-style ----
        oof_r = np.zeros(len(yv))
        oof_g = np.zeros(len(yv))
        oof_g_lgb = np.zeros(len(yv))
        for f in range(5):
            tr, vl = fl != f, fl == f
            rtr = tr & (~bnd)
            # sample weight ~ 1/(tau*|y|) clipped
            if t == 'PERM':
                swt = 1.0 / np.maximum(np.abs(np.log10(np.maximum(yv[rtr], EPS) + 1) - np.log10(np.maximum(r0[rtr], EPS))), 1e-3)
            else:
                swt = 1.0 / (TAU[t] * (np.abs(yv[rtr]) + EPS))
            swt = np.clip(swt, np.percentile(swt, 10), np.percentile(swt, 90))

            # predict in metric space residual-free: target = metric_z(y)
            if t == 'PERM':
                tgt = np.log10(np.maximum(yv[rtr], EPS))
            elif t == 'POR':
                tgt = np.log(np.maximum(yv[rtr], 0) + 0.01)
            else:
                tgt = np.log(np.maximum(yv[rtr], 0) + 1.0)

            m = XGBRegressor(
                n_estimators=600, max_depth=6, learning_rate=0.04,
                min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=5.0, tree_method='hist', max_bin=64,
                random_state=2026, n_jobs=8, objective='reg:absoluteerror',
            )
            m.fit(Xf[rtr], tgt, sample_weight=swt)
            p = m.predict(Xf[vl])
            if t == 'PERM':
                oof_r[vl] = np.clip(10 ** p, *VR['PERM'])
            elif t == 'POR':
                oof_r[vl] = np.clip(np.exp(p) - 0.01, *VR['POR'])
            else:
                oof_r[vl] = np.clip(np.exp(p) - 1.0, *VR['SW'])

            # stacked gate: two models
            pos = bnd[tr].mean()
            spw = float(FNW[t] / FPW[t] * (1 - pos) / max(pos, 1e-6))
            # cost-sensitive via sample_weight
            w_gate = np.where(bnd[tr], FNW[t], FPW[t]).astype(np.float32)
            clf = XGBClassifier(
                n_estimators=600, max_depth=6, learning_rate=0.05,
                min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=5.0, tree_method='hist', max_bin=64,
                random_state=2026 + f, n_jobs=8,
            )
            clf.fit(Xf[tr], bnd[tr].astype(int), sample_weight=w_gate)
            oof_g[vl] = clf.predict_proba(Xf[vl])[:, 1]

            if HAS_LGB:
                lc = LGBMClassifier(
                    n_estimators=700, learning_rate=0.04, num_leaves=64,
                    subsample=0.8, colsample_bytree=0.6, random_state=2026,
                    n_jobs=8, verbose=-1,
                )
                lc.fit(Xf[tr], bnd[tr].astype(int), sample_weight=w_gate)
                oof_g_lgb[vl] = lc.predict_proba(Xf[vl])[:, 1]

            print(f'  {t} fold{f}', flush=True)

        oof_r = np.clip(oof_r, *VR[t])
        thr_r = search_threshold(gv, oof_r, yv, t)[0]
        acc_r = float(off_acc(yv, np.where(gv >= thr_r, BOUND[t], oof_r), t).mean())
        nb_r = float(off_acc(yv[~bnd], oof_r[~bnd], t).mean())
        # better gate
        for name, gp in [('xgb', oof_g), ('lgb', oof_g_lgb), ('mix', 0.5 * gv + 0.5 * oof_g),
                         ('mix3', (gv + oof_g + oof_g_lgb) / 3 if HAS_LGB else 0.5 * gv + 0.5 * oof_g)]:
            if not np.isfinite(gp).any():
                continue
            th, ac = search_threshold(gp, oof_r, yv, t)
            ac = float(off_acc(yv, np.where(gp >= th, BOUND[t], oof_r), t).mean())
            if name == 'xgb':
                acc_g = ac
            print(f'  gate[{name}] + newreg = {ac:.4f}', flush=True)

        # best combo: search over gate mix and reg (old vs new)
        best = acc0
        for w_old_new in [0.0, 0.25, 0.5, 0.75, 1.0]:
            reg = w_old_new * r0 + (1 - w_old_new) * oof_r
            reg = np.clip(reg, *VR[t])
            for wg in [0.0, 0.25, 0.5, 0.75, 1.0]:
                gp = wg * gv + (1 - wg) * ((oof_g + oof_g_lgb) / 2 if HAS_LGB else oof_g)
                th, ac = search_threshold(gp, reg, yv, t)
                ac = float(off_acc(yv, np.where(gp >= th, BOUND[t], reg), t).mean())
                if ac > best:
                    best = ac
        nb_best = float(off_acc(yv[~bnd], oof_r[~bnd], t).mean())
        totals['new_reg'] += TW[t] * acc_r
        totals['combined'] += TW[t] * best
        totals['new_gate'] += TW[t] * acc_g

        report[t] = {
            's2d': acc0, 'nb_s2d': nb0, 'new_reg': acc_r, 'nb_new': nb_r,
            'new_gate_reg': acc_g, 'best': best, 'oracle_bnd': acc_bnd, 'nb_best': nb_best,
        }
        print(f'{t}: s2d={acc0:.4f}(nb={nb0:.4f}) newreg={acc_r:.4f}(nb={nb_r:.4f}) '
              f'best={best:.4f} oracle_bnd={acc_bnd:.4f}', flush=True)

        np.savez_compressed(out / f'{t}.npz', y=yv, folds=fl, gate=gv, r0=r0,
                            oof_r=oof_r, oof_g=oof_g, oof_g_lgb=oof_g_lgb)
        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
