"""R59: cross-target decision gate + residual regression.

Uses all three targets' gate/reg as features (lithology is shared).
Tests joint gate (POR+PERM+SW boundary evidence) and cross-target residuals.
"""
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

from oof_common import BOUND, VR, TARGETS, TW, search_threshold, off_acc, valid_official

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def Lsw(z):
    return np.log(np.maximum(z, 0) + 1.0)


def Lpor(z):
    return np.log(np.maximum(z, 0) + 0.01)


def Lp(z):
    return np.log10(np.maximum(z, 1e-5))


def search_snap(p, r, y, t):
    best_thr, best = 0.5, -1.0
    for thr in np.arange(0.01, 0.99, 0.01):
        acc = float(off_acc(y, np.where(p >= thr, BOUND[t], r), t).mean())
        if acc > best:
            best, best_thr = acc, thr
    for thr in np.arange(max(0.01, best_thr - 0.02), min(0.99, best_thr + 0.02), 0.002):
        acc = float(off_acc(y, np.where(p >= thr, BOUND[t], r), t).mean())
        if acc > best:
            best, best_thr = acc, thr
    return float(best), float(best_thr)


def eval_full(gate_p, reg, y, t):
    acc, thr = search_snap(gate_p, reg, y, t)
    bnd = np.isclose(y, BOUND[t])
    nb = ~bnd
    nb_acc = float(off_acc(y[nb], reg[nb], t).mean()) if nb.sum() else 0
    return {'acc': acc, 'thr': thr, 'nb': nb_acc, 'n': int(len(y))}


def assemble_s2d(d):
    root = PROJECT_ROOT
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()

    def keyed(rel, arrkey):
        a = np.load(root / rel, allow_pickle=True)
        arr = a[arrkey] if arrkey in a else a['sw_reg']
        x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
        x['ri'] = x.groupby('logId').cumcount()
        return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values

    POR_OOF = ['experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
               'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']
    SW_OOF = ['experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
              'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz']
    TM_OOF = ['experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
              'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']

    por_oof = np.exp(np.mean([Lpor(np.clip(keyed(r, 'new_reg'), *VR['POR'])) for r in POR_OOF], 0)) - 0.01
    sw_savg = np.mean([Lsw(np.clip(keyed(r, 'new_reg'), *VR['SW'])) for r in SW_OOF], 0)
    tm = np.mean([Lsw(np.clip(keyed(r, 'sw_reg'), *VR['SW'])) for r in TM_OOF], 0)
    sw_oof = np.exp(0.7 * tm + 0.3 * sw_savg) - 1.0
    pe = np.load(root / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    perm_tab = pe['new_reg'][:len(bdf)].astype(float)
    if len(perm_tab) != len(bdf):
        xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': perm_tab})
        xp['ri'] = xp.groupby('logId').cumcount()
        perm_tab = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
    perm_oof = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'], *VR['PERM'])) + 0.6 * Lp(np.clip(perm_tab, *VR['PERM'])))
    return por_oof, perm_oof, sw_oof


def main():
    out = PROJECT_ROOT / 'experiments/R59_cross_target'
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']

    print('S2d + features...', flush=True)
    por_s2d, perm_s2d, sw_s2d = assemble_s2d(d)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    col_med = np.nanmedian(X, axis=0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(col_med, inds[1])
    X[~np.isfinite(X)] = 0.0

    regs = {'POR': np.clip(por_s2d, *VR['POR']),
            'PERM': np.clip(perm_s2d, *VR['PERM']),
            'SW': np.clip(sw_s2d, *VR['SW'])}
    gates = {t: d[f'{t}_gate'].astype(np.float64) for t in TARGETS}
    ys = {t: d[f'{t}_y'].astype(np.float64) for t in TARGETS}

    # common validity mask
    valid = np.ones(len(X), dtype=bool)
    for t in TARGETS:
        valid &= valid_official(ys[t], t) & np.isfinite(gates[t]) & np.isfinite(regs[t])
    print('valid', valid.sum(), flush=True)

    fl = folds[valid]
    Xv = X[valid]

    # cross-target meta for every target (computed once)
    def tdist(r, t):
        dist = np.abs(r - BOUND[t])
        if t == 'PERM':
            dist_rel = np.abs(np.log10(np.maximum(r, EPS) / BOUND[t]))
        else:
            dist_rel = dist / (TAU[t] * (np.abs(BOUND[t]) + EPS))
        return dist, dist_rel

    meta_cols = []
    meta_names = []
    for t in TARGETS:
        g = gates[t][valid]
        r = regs[t][valid]
        dist, dist_rel = tdist(r, t)
        block = np.column_stack([
            g, logit(g), r, dist, dist_rel,
            (dist_rel < 0.5).astype(np.float32),
            (dist_rel < 1.0).astype(np.float32),
            (dist_rel < 2.0).astype(np.float32),
            (dist_rel < 5.0).astype(np.float32),
        ])
        meta_cols.append(block)
        meta_names += [f'{t}_g', f'{t}_logit', f'{t}_r', f'{t}_dist', f'{t}_drel',
                       f'{t}_d05', f'{t}_d1', f'{t}_d2', f'{t}_d5']
    # joint evidence
    g_por, g_perm, g_sw = (gates[t][valid] for t in TARGETS)
    joint = np.column_stack([
        g_por * g_perm, g_por * g_sw, g_perm * g_sw, g_por * g_perm * g_sw,
        g_por + g_perm + g_sw,
        (g_por > 0.3).astype(np.float32) + (g_perm > 0.3).astype(np.float32) + (g_sw > 0.3).astype(np.float32),
        np.maximum(g_por, np.maximum(g_perm, g_sw)),
        np.minimum(g_por, np.minimum(g_perm, g_sw)),
    ])
    meta_all = np.hstack(meta_cols + [joint]).astype(np.float32)
    Xfull = np.hstack([Xv, meta_all]).astype(np.float32)
    print('Xfull', Xfull.shape, flush=True)

    from xgboost import XGBClassifier, XGBRegressor

    report = {}
    totals = {k: 0.0 for k in ['s2d', 'joint_dec', 'joint_blend', 'xt_resid', 'xt_resid_dec']}

    for t in TARGETS:
        y = ys[t][valid]
        g = gates[t][valid]
        r = regs[t][valid]
        bnd = np.isclose(y, BOUND[t])
        s_snap = off_acc(y, np.full_like(y, BOUND[t]), t)
        s_reg = off_acc(y, r, t)
        snap_better = (s_snap > s_reg).astype(np.int32)

        m_s2d = eval_full(g, r, y, t)
        acc_bnd = float(off_acc(y, np.where(bnd, BOUND[t], r), t).mean())
        acc_dec = float(off_acc(y, np.where(snap_better == 1, BOUND[t], r), t).mean())
        totals['s2d'] += TW[t] * m_s2d['acc']
        report[t] = {'s2d': m_s2d, 'oracles': {'bnd': acc_bnd, 'dec': acc_dec},
                     'snap_better_frac': float(snap_better.mean())}

        oof_p = np.zeros(len(y))
        oof_resid = np.zeros(len(y))
        for f in range(5):
            tr, vl = fl != f, fl == f
            pos = snap_better[tr].mean()
            spw = float((1 - pos) / max(pos, 1e-6))
            clf = XGBClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                min_child_weight=60, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=5.0, tree_method='hist', max_bin=64,
                random_state=2026, n_jobs=8, scale_pos_weight=spw,
            )
            clf.fit(Xfull[tr], snap_better[tr])
            oof_p[vl] = clf.predict_proba(Xfull[vl])[:, 1]

            nb_tr = tr & (~bnd)
            if nb_tr.sum() > 100:
                if t == 'PERM':
                    target = Lp(np.clip(y[nb_tr], *VR[t])) - Lp(r[nb_tr])
                elif t == 'POR':
                    target = Lpor(np.clip(y[nb_tr], *VR[t])) - Lpor(r[nb_tr])
                else:
                    target = Lsw(np.clip(y[nb_tr], *VR[t])) - Lsw(r[nb_tr])
                reg = XGBRegressor(
                    n_estimators=400, max_depth=6, learning_rate=0.05,
                    min_child_weight=60, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=5.0, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:squarederror',
                )
                reg.fit(Xfull[nb_tr], target)
                pred = reg.predict(Xfull[vl])
                if t == 'PERM':
                    oof_resid[vl] = np.clip(10 ** (Lp(r[vl]) + pred), *VR[t]) - r[vl]
                elif t == 'POR':
                    oof_resid[vl] = np.clip(np.exp(Lpor(r[vl]) + pred) - 0.01, *VR[t]) - r[vl]
                else:
                    oof_resid[vl] = np.clip(np.exp(Lsw(r[vl]) + pred) - 1.0, *VR[t]) - r[vl]
            print(f'  {t} fold{f}', flush=True)

        m_dec = eval_full(oof_p, r, y, t)
        blend = 0.3 * g + 0.7 * oof_p
        m_bl = eval_full(blend, r, y, t)
        r2 = np.clip(r + oof_resid, *VR[t])
        nb0 = float(off_acc(y[~bnd], r[~bnd], t).mean()) if (~bnd).sum() else 0
        nb2 = float(off_acc(y[~bnd], r2[~bnd], t).mean()) if (~bnd).sum() else 0
        m_rd = eval_full(blend, r2, y, t)

        totals['joint_dec'] += TW[t] * m_dec['acc']
        totals['joint_blend'] += TW[t] * m_bl['acc']
        totals['xt_resid'] += TW[t] * eval_full(g, r2, y, t)['acc']
        totals['xt_resid_dec'] += TW[t] * m_rd['acc']

        report[t].update({
            'dec': m_dec, 'blend': m_bl,
            'xt_resid': {'acc': m_rd['acc'], 'nb_base': nb0, 'nb_resid': nb2},
        })
        print(f"{t}: s2d={m_s2d['acc']:.4f}(nb={nb0:.4f}) dec={m_dec['acc']:.4f} "
              f"blend={m_bl['acc']:.4f} resid_nb={nb2:.4f} resid_dec={m_rd['acc']:.4f} "
              f"oracle_bnd={acc_bnd:.4f} oracle_dec={acc_dec:.4f}", flush=True)

        np.savez_compressed(out / f'{t}_oof.npz', gate=g, reg=r, reg_resid=r2,
                            dec_p=oof_p, blend_p=blend, y=y, folds=fl,
                            snap_better=snap_better)
        report['_totals'] = {k: round(v * 100, 3) for k, v in totals.items()}
        json.dump(report, open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', report['_totals'])
    print('saved', out)


if __name__ == '__main__':
    main()
