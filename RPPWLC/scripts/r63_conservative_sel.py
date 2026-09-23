"""R63: conservative regression-model switching.

Default = S2d. Switch to another candidate only when predicted score advantage
exceeds a margin. Captures multi-model oracle without destroying easy points.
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
             'uf': base['POR_reg_uf'].values.astype(float),
             'tm': base['POR_reg_tm'].values.astype(float),
             'fus': base['POR_reg_fus'].values.astype(float),
             's2d': s2d}
        for i, p in enumerate(seeds):
            c[f's{i}'] = p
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
             'uf': base['SW_reg_uf'].values.astype(float),
             'tm': base['SW_reg_tm'].values.astype(float),
             'fus': base['SW_reg_fus'].values.astype(float),
             's2d': s2d}
        for i, p in enumerate(tms):
            c[f'tm{i}'] = p
    else:
        pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
        perm_tab = pe['new_reg'][:len(bdf)].astype(float)
        if len(perm_tab) != len(bdf):
            xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': perm_tab})
            xp['ri'] = xp.groupby('logId').cumcount()
            perm_tab = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
        s2d = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'].astype(float), *VR['PERM']))
                     + 0.6 * Lp(np.clip(perm_tab, *VR['PERM'])))
        c = {'gbm': np.clip(d['PERM_reg'].astype(float), *VR['PERM']),
             'uf': base['PERM_reg_uf'].values.astype(float),
             'tm': base['PERM_reg_tm'].values.astype(float),
             'fus': base['PERM_reg_fus'].values.astype(float),
             's2d': s2d}
    return c


def main():
    out = PROJECT_ROOT / 'experiments/R63_conservative_sel'
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()

    report = {}
    totals = {k: 0.0 for k in ['s2d', 'oracle_sel', 'cons_sel', 'cons_blend']}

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
        C = np.stack([np.clip(cands[k][v], *VR[t]) for k in names], 0)
        S = np.stack([off_acc(yv, C[i], t) for i in range(len(names))], 0)
        bnd = np.isclose(yv, BOUND[t])
        s2d_i = names.index('s2d')
        s2d = C[s2d_i]
        best_idx = np.argmax(S, 0)
        best_reg = C[best_idx, np.arange(len(yv))]

        thr, acc_s2d = search_threshold(gv, s2d, yv, t)
        acc_s2d = float(off_acc(yv, np.where(gv >= thr, BOUND[t], s2d), t).mean())
        acc_or = float(off_acc(yv, np.where(gv >= thr, BOUND[t], best_reg), t).mean())

        # features
        meta = [gv, s2d]
        for k in names:
            meta += [C[names.index(k)], np.abs(C[names.index(k)] - BOUND[t])]
        meta += [C.std(0), C.max(0) - C.min(0), S.max(0) - S[s2d_i]]
        Xf = np.column_stack(meta).astype(np.float32)
        # note: S.max-S[s2d] uses labels — NOT for training features!
        # remove that last feature from Xf
        Xf = Xf[:, :-1]

        # predict each candidate's score
        oof_sp = np.zeros_like(S)
        for f in range(5):
            tr, vl = fl != f, fl == f
            for mi in range(len(names)):
                reg = XGBRegressor(
                    n_estimators=300, max_depth=5, learning_rate=0.05,
                    min_child_weight=80, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=5, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:absoluteerror',
                )
                reg.fit(Xf[tr], S[mi, tr])
                oof_sp[mi, vl] = reg.predict(Xf[vl])
            print(f'  {t} fold{f}', flush=True)

        # conservative: start from s2d, switch to argmax only if advantage > margin
        pred_s = oof_sp[s2d_i]
        adv = oof_sp - pred_s[None, :]
        adv[s2d_i] = -1e9  # don't "switch" to self via argmax when all equal
        best_other = np.argmax(adv, 0)
        best_adv = adv[best_other, np.arange(len(yv))]

        print(f'{t}: s2d={acc_s2d:.4f} oracle_sel={acc_or:.4f}', flush=True)
        best = (acc_s2d, 1e9, 's2d')
        for margin in [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]:
            pick = np.where(best_adv > margin, best_other, s2d_i)
            reg_sel = C[pick, np.arange(len(yv))]
            acc = float(off_acc(yv, np.where(gv >= thr, BOUND[t], reg_sel), t).mean())
            sw_frac = float(np.mean(pick != s2d_i))
            mark = ' *' if acc > best[0] else ''
            if acc > best[0]:
                best = (acc, margin, 'cons')
            print(f'  margin={margin:.2f}: acc={acc:.4f} ({acc-acc_s2d:+.4f}) '
                  f'switch={sw_frac:.3f}{mark}', flush=True)

        # also try soft mixing with temperature on adv
        for temp in [0.05, 0.1, 0.2, 0.5]:
            w = np.exp(np.clip(adv / temp, -20, 0))
            w[s2d_i] = np.exp(np.clip(0.0, -20, 0))  # s2d weight = 1 at adv=0
            # actually include s2d in softmax over all
            w_all = np.exp(np.clip((oof_sp - oof_sp.max(0)) / temp, -20, 0))
            w_all /= w_all.sum(0, keepdims=True)
            soft = (w_all * C).sum(0)
            acc = float(off_acc(yv, np.where(gv >= thr, BOUND[t], soft), t).mean())
            mark = ' *' if acc > best[0] else ''
            if acc > best[0]:
                best = (acc, temp, f'soft{temp}')
            print(f'  soft T={temp}: acc={acc:.4f} ({acc-acc_s2d:+.4f}){mark}', flush=True)

        report[t] = {'s2d': acc_s2d, 'oracle_sel': acc_or, 'best': best[0],
                     'best_cfg': str(best[1:]) + best[2] if False else f'{best[2]}:{best[1]}'}
        totals['s2d'] += TW[t] * acc_s2d
        totals['oracle_sel'] += TW[t] * acc_or
        totals['cons_sel'] += TW[t] * best[0]
        totals['cons_blend'] += TW[t] * best[0]

        np.savez_compressed(out / f'{t}.npz', gate=gv, y=yv, folds=fl, thr=thr,
                            s2d=s2d, best_reg=best_reg, oof_sp=oof_sp)
        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
