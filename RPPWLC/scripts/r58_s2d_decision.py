"""R58: S2d ensemble OOF + full-feature decision-aware gate + residual SW/POR.

Goal: local OOF toward 82.6+ (online 85+).
1. Assemble S2d regression (POR=TabPFN avg, SW=0.7*TM+0.3*TabPFN, PERM=0.4*GBM+0.6*TabPFN)
2. Train full-feature (longctx 482 + meta) decision-aware snap model
3. Train residual LGBM for SW/POR on non-boundary points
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


def keyed(root, rel, arrkey, bdf):
    a = np.load(root / rel, allow_pickle=True)
    arr = a[arrkey] if arrkey in a else a['sw_reg']
    x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
    x['ri'] = x.groupby('logId').cumcount()
    return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values


def assemble_s2d(d):
    """Return por_oof, perm_oof, sw_oof aligned to d['logId']."""
    root = PROJECT_ROOT
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()

    POR_OOF = ['experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
               'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']
    SW_OOF = ['experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
              'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz']
    TM_OOF = ['experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
              'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']

    por_oof = np.exp(np.mean([Lpor(np.clip(keyed(root, r, 'new_reg', bdf), *VR['POR'])) for r in POR_OOF], 0)) - 0.01
    sw_savg = np.mean([Lsw(np.clip(keyed(root, r, 'new_reg', bdf), *VR['SW'])) for r in SW_OOF], 0)
    tm = np.mean([Lsw(np.clip(keyed(root, r, 'sw_reg', bdf), *VR['SW'])) for r in TM_OOF], 0)
    sw_oof = np.exp(0.7 * tm + 0.3 * sw_savg) - 1.0
    pe = np.load(root / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    perm_tab = pe['new_reg'][:len(bdf)].astype(float)
    # align perm_tab if lengths differ
    if len(perm_tab) != len(bdf):
        xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': perm_tab})
        xp['ri'] = xp.groupby('logId').cumcount()
        perm_tab = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
    perm_oof = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'], *VR['PERM'])) + 0.6 * Lp(np.clip(perm_tab, *VR['PERM'])))
    return por_oof, perm_oof, sw_oof


def make_meta(g, r, t):
    dist = np.abs(r - BOUND[t])
    if t == 'PERM':
        dist_rel = np.abs(np.log10(np.maximum(r, EPS) / BOUND[t]))
    else:
        dist_rel = dist / (TAU[t] * (np.abs(BOUND[t]) + EPS))
    return np.column_stack([
        g, logit(g), r, dist, dist_rel,
        np.sign(r - BOUND[t]),
        (dist_rel < 0.25).astype(np.float32),
        (dist_rel < 0.5).astype(np.float32),
        (dist_rel < 1.0).astype(np.float32),
        (dist_rel < 2.0).astype(np.float32),
        (dist_rel < 5.0).astype(np.float32),
        (dist_rel < 10.0).astype(np.float32),
        g * (dist_rel < 1.0),
        g * (dist_rel < 2.0),
        g * (dist_rel < 5.0),
    ]).astype(np.float32)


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
    """Return dict with acc (official), thr, nb (non-boundary ungated)."""
    acc, thr = search_snap(gate_p, reg, y, t)
    bnd = np.isclose(y, BOUND[t])
    nb = ~bnd
    nb_acc = float(off_acc(y[nb], reg[nb], t).mean()) if nb.sum() else 0
    return {'acc': acc, 'thr': thr, 'nb': nb_acc, 'n': int(len(y))}


def main():
    out = PROJECT_ROOT / 'experiments/R58_s2d_decision'
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    logId = d['logId'].astype(str)

    print('assembling S2d...', flush=True)
    por_s2d, perm_s2d, sw_s2d = assemble_s2d(d)
    print('loading longctx features...', flush=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X']  # (730268, 482)
    assert X.shape[0] == len(logId)

    # fill nan with column median for XGB
    X = X.astype(np.float32)
    col_med = np.nanmedian(X, axis=0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(col_med, inds[1])
    X[~np.isfinite(X)] = 0.0

    regs = {'POR': np.clip(por_s2d, *VR['POR']),
            'PERM': np.clip(perm_s2d, *VR['PERM']),
            'SW': np.clip(sw_s2d, *VR['SW'])}
    gates = {t: d[f'{t}_gate'].astype(np.float64) for t in TARGETS}
    ys = {t: d[f'{t}_y'].astype(np.float64) for t in TARGETS}

    from xgboost import XGBClassifier, XGBRegressor

    report = {'baseline_r23': {}, 's2d_same_gate': {}, 's2d_dec_model': {}, 's2d_dec_blend': {},
              's2d_resid_reg': {}, 'oracles': {}}
    totals = {k: 0.0 for k in ['r23', 's2d', 's2d_dec', 's2d_dec_blend', 's2d_resid_dec']}

    for t in TARGETS:
        y = ys[t]
        v = valid_official(y, t) & np.isfinite(gates[t]) & np.isfinite(regs[t])
        g = gates[t][v]
        r = regs[t][v]
        yt = y[v]
        fl = folds[v]
        Xv = X[v]
        bnd = np.isclose(yt, BOUND[t])
        s_snap = off_acc(yt, np.full_like(yt, BOUND[t]), t)
        s_reg = off_acc(yt, r, t)
        snap_better = (s_snap > s_reg).astype(np.int32)

        meta = make_meta(g, r, t)
        Xfull = np.hstack([Xv, meta]).astype(np.float32)

        # --- baseline R23 ---
        r23_reg = np.clip(d[f'{t}_reg'].astype(np.float64)[v], *VR[t])
        m_r23 = eval_full(g, r23_reg, yt, t)
        report['baseline_r23'][t] = m_r23
        totals['r23'] += TW[t] * m_r23['acc']

        # --- S2d with same gate ---
        m_s2d = eval_full(g, r, yt, t)
        report['s2d_same_gate'][t] = m_s2d
        totals['s2d'] += TW[t] * m_s2d['acc']

        # oracles
        acc_bnd = float(off_acc(yt, np.where(bnd, BOUND[t], r), t).mean())
        acc_dec = float(off_acc(yt, np.where(snap_better == 1, BOUND[t], r), t).mean())
        report['oracles'][t] = {'perfect_bnd': acc_bnd, 'decision': acc_dec,
                               'snap_better_frac': float(snap_better.mean())}

        # --- OOF decision model on full features ---
        oof_p = np.zeros(len(yt), dtype=np.float64)
        oof_resid = np.zeros(len(yt), dtype=np.float64)
        for f in range(5):
            tr, vl = fl != f, fl == f
            pos = snap_better[tr].mean()
            spw = float((1 - pos) / max(pos, 1e-6))
            clf = XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.06,
                min_child_weight=80, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=5.0, tree_method='hist', max_bin=64,
                random_state=2026, n_jobs=8, scale_pos_weight=spw,
            )
            clf.fit(Xfull[tr], snap_better[tr])
            oof_p[vl] = clf.predict_proba(Xfull[vl])[:, 1]

            # residual model on non-boundary
            nb_tr = tr & (~bnd)
            if nb_tr.sum() > 100:
                if t == 'PERM':
                    target = Lp(np.clip(yt[nb_tr], *VR[t])) - Lp(r[nb_tr])
                elif t == 'POR':
                    target = Lpor(np.clip(yt[nb_tr], *VR[t])) - Lpor(r[nb_tr])
                else:
                    target = Lsw(np.clip(yt[nb_tr], *VR[t])) - Lsw(r[nb_tr])
                reg = XGBRegressor(
                    n_estimators=300, max_depth=6, learning_rate=0.06,
                    min_child_weight=80, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=5.0, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:absoluteerror',
                )
                reg.fit(Xfull[nb_tr], target)
                pred_resid = reg.predict(Xfull[vl])
                if t == 'PERM':
                    oof_resid[vl] = np.clip(10 ** (Lp(r[vl]) + pred_resid), *VR[t]) - r[vl]
                elif t == 'POR':
                    oof_resid[vl] = np.clip(np.exp(Lpor(r[vl]) + pred_resid) - 0.01, *VR[t]) - r[vl]
                else:
                    oof_resid[vl] = np.clip(np.exp(Lsw(r[vl]) + pred_resid) - 1.0, *VR[t]) - r[vl]
            print(f'  {t} fold{f} done', flush=True)

        m_dec = eval_full(oof_p, r, yt, t)
        report['s2d_dec_model'][t] = m_dec
        totals['s2d_dec'] += TW[t] * m_dec['acc']

        blend = 0.35 * g + 0.65 * oof_p
        m_bl = eval_full(blend, r, yt, t)
        report['s2d_dec_blend'][t] = m_bl
        totals['s2d_dec_blend'] += TW[t] * m_bl['acc']

        # residual-improved reg + decision blend
        r2 = np.clip(r + oof_resid, *VR[t])
        m_rd = eval_full(blend, r2, yt, t)
        nb_resid = float(off_acc(yt[~bnd], r2[~bnd], t).mean()) if (~bnd).sum() else 0.0
        report['s2d_resid_reg'][t] = {**m_rd, 'nb_base': m_s2d['nb'], 'nb_resid': nb_resid}
        totals['s2d_resid_dec'] += TW[t] * m_rd['acc']

        print(f"{t}: r23={m_r23['acc']:.4f} s2d={m_s2d['acc']:.4f}(nb={m_s2d['nb']:.4f}) "
              f"dec={m_dec['acc']:.4f} blend={m_bl['acc']:.4f} resid_dec={m_rd['acc']:.4f}(nb={nb_resid:.4f}) "
              f"oracles bnd={acc_bnd:.4f} dec={acc_dec:.4f}", flush=True)

        np.savez_compressed(
            out / f'{t}_oof.npz',
            gate=g, reg=r, reg_resid=r2, dec_p=oof_p, blend_p=blend,
            y=yt, folds=fl, snap_better=snap_better,
        )
        json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
        print(f'  saved {t}', flush=True)

    report['_totals_x100'] = {k: round(v * 100, 3) for k, v in totals.items()}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('TOTALS', report['_totals_x100'])
    print('saved', out)


if __name__ == '__main__':
    main()
