"""R65: fast unified action selector (SNAP or one of 5 regs).

Lean features + fewer trees. Goal: local OOF >= 85.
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

from oof_common import BOUND, VR, TARGETS, TW, search_threshold, off_acc, valid_official

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


def keyed(bdf, rel, arrkey='new_reg'):
    a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
    arr = a[arrkey] if arrkey in a else a['sw_reg']
    x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
    x['ri'] = x.groupby('logId').cumcount()
    return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values


def load_cands(d, bdf, t):
    Lsw = lambda z: np.log(np.maximum(z, 0) + 1.0)
    Lpor = lambda z: np.log(np.maximum(z, 0) + 0.01)
    Lp = lambda z: np.log10(np.maximum(z, 1e-5))
    base = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    if t == 'POR':
        seeds = [np.clip(keyed(bdf, r), *VR['POR']) for r in [
            'experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
            'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']]
        s2d = np.exp(np.mean([Lpor(p) for p in seeds], 0)) - 0.01
        c = {'gbm': np.clip(d['POR_reg'].astype(float), *VR['POR']),
             'uf': np.clip(base['POR_reg_uf'].values.astype(float), *VR['POR']),
             'tm': np.clip(base['POR_reg_tm'].values.astype(float), *VR['POR']),
             'fus': np.clip(base['POR_reg_fus'].values.astype(float), *VR['POR']),
             's2d': s2d}
    elif t == 'SW':
        sws = [np.clip(keyed(bdf, r), *VR['SW']) for r in [
            'experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
            'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz']]
        tms = [np.clip(keyed(bdf, r, 'sw_reg'), *VR['SW']) for r in [
            'experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
            'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']]
        s2d = np.exp(0.7 * np.mean([Lsw(x) for x in tms], 0)
                     + 0.3 * np.mean([Lsw(x) for x in sws], 0)) - 1.0
        c = {'gbm': np.clip(d['SW_reg'].astype(float), *VR['SW']),
             'uf': np.clip(base['SW_reg_uf'].values.astype(float), *VR['SW']),
             'tm': np.clip(base['SW_reg_tm'].values.astype(float), *VR['SW']),
             'fus': np.clip(base['SW_reg_fus'].values.astype(float), *VR['SW']),
             's2d': s2d}
    else:
        pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
        pt = pe['new_reg'][:len(bdf)].astype(float)
        if len(pt) != len(bdf):
            xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': pt})
            xp['ri'] = xp.groupby('logId').cumcount()
            pt = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
        pt = np.clip(pt, *VR['PERM'])
        s2d = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'].astype(float), *VR['PERM'])) + 0.6 * Lp(pt))
        c = {'gbm': np.clip(d['PERM_reg'].astype(float), *VR['PERM']),
             'uf': np.clip(base['PERM_reg_uf'].values.astype(float), *VR['PERM']),
             'tm': np.clip(base['PERM_reg_tm'].values.astype(float), *VR['PERM']),
             'fus': np.clip(base['PERM_reg_fus'].values.astype(float), *VR['PERM']),
             's2d': s2d}
    return c


def build_features(g, C, names, t):
    cols = [g]
    for i in range(len(names)):
        r = C[i]
        dist = np.abs(r - BOUND[t])
        if t == 'PERM':
            drel = np.abs(np.log10(np.maximum(r, EPS) / BOUND[t]))
        else:
            drel = dist / (TAU[t] * (np.abs(BOUND[t]) + EPS))
        cols += [r, dist, drel]
    cols += [C.std(0), C.max(0) - C.min(0)]
    s2d_i = names.index('s2d')
    for i in range(len(names)):
        if i != s2d_i:
            cols += [C[i] - C[s2d_i]]
    return np.column_stack(cols).astype(np.float32)


def apply_action(pick, C, names, t):
    """pick: 0=SNAP, 1..M=model index-1."""
    pred = np.where(pick == 0, BOUND[t],
                    C[np.maximum(pick - 1, 0), np.arange(len(pick))])
    return pred


def main():
    out = PROJECT_ROOT / 'experiments/R65_fast_sel'
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()

    report = {}
    totals = {k: 0.0 for k in ['default', 'oracle_full', 'oracle_sel', 'argmax', 'cons']}

    for t in TARGETS:
        y = d[f'{t}_y'].astype(np.float64)
        g = d[f'{t}_gate'].astype(np.float64)
        v = valid_official(y, t) & np.isfinite(g)
        cands = load_cands(d, bdf, t)
        for k in cands:
            vv = np.isfinite(cands[k])
            if t == 'PERM':
                vv &= cands[k] > 0
            v &= vv
        yv, gv, fl = y[v], g[v], folds[v]
        names = list(cands.keys())
        C = np.stack([cands[k][v] for k in names], 0)
        M = len(names)
        S = np.zeros((M + 1, len(yv)), dtype=np.float64)
        S[0] = off_acc(yv, np.full_like(yv, BOUND[t]), t)
        for i in range(M):
            S[i + 1] = off_acc(yv, C[i], t)

        thr, _ = search_threshold(gv, C[names.index('s2d')], yv, t)
        snap = gv >= thr
        default_act = np.where(snap, 0, 1 + names.index('s2d'))
        acc_def = float(off_acc(yv, apply_action(default_act, C, names, t), t).mean())
        best_act = np.argmax(S, 0)
        acc_or_full = float(S[best_act, np.arange(len(yv))].mean())
        reg_pick = 1 + np.argmax(S[1:], 0)
        acc_or_sel = float(off_acc(yv, apply_action(np.where(snap, 0, reg_pick), C, names, t), t).mean())

        Xf = build_features(gv, C, names, t)
        print(f'{t}: M={M} Xf={Xf.shape} def={acc_def:.4f} or_sel={acc_or_sel:.4f} or_full={acc_or_full:.4f}', flush=True)

        Sp = np.zeros_like(S)
        for f in range(5):
            tr, vl = fl != f, fl == f
            for ai in range(M + 1):
                reg = XGBRegressor(
                    n_estimators=180, max_depth=4, learning_rate=0.06,
                    min_child_weight=100, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=6.0, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:absoluteerror',
                )
                reg.fit(Xf[tr], S[ai, tr])
                Sp[ai, vl] = reg.predict(Xf[vl])
            print(f'  fold{f}', flush=True)

        pick = np.argmax(Sp, 0)
        acc_u = float(off_acc(yv, apply_action(pick, C, names, t), t).mean())
        sp_def = Sp[default_act, np.arange(len(yv))]
        adv = Sp.max(0) - sp_def
        best_act_p = np.argmax(Sp, 0)

        print(f'  argmax={acc_u:.4f} ({acc_u-acc_def:+.4f})', flush=True)
        best = (acc_def, 'default')
        for margin in [0.0, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]:
            use = adv > margin
            pk = np.where(use, best_act_p, default_act)
            acc = float(off_acc(yv, apply_action(pk, C, names, t), t).mean())
            mark = ' *' if acc > best[0] else ''
            if acc > best[0]:
                best = (acc, f'cons{margin}')
            print(f'  margin={margin:.2f}: acc={acc:.4f} ({acc-acc_def:+.4f}) sw={use.mean():.3f}{mark}', flush=True)

        report[t] = {'default': acc_def, 'thr': thr, 'oracle_sel': acc_or_sel,
                     'oracle_full': acc_or_full, 'argmax': acc_u, 'best': best[0],
                     'best_cfg': best[1]}
        totals['default'] += TW[t] * acc_def
        totals['oracle_full'] += TW[t] * acc_or_full
        totals['oracle_sel'] += TW[t] * acc_or_sel
        totals['argmax'] += TW[t] * acc_u
        totals['cons'] += TW[t] * best[0]
        np.savez_compressed(out / f'{t}.npz', gate=gv, y=yv, folds=fl, thr=thr,
                            s2d=C[names.index('s2d')], pick=pick, sp=Sp)
        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
