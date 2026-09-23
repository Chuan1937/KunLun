"""R61: retrain GBM gate with ensemble-disagreement + hard-example weights.

Adds regression-ensemble std/range as extra gate features on top of longctx.
Also trains a hard-example-weighted variant (upweight current FP/FN).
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
from xgboost import XGBClassifier

Lsw = lambda z: np.log(np.maximum(z, 0) + 1.0)
Lpor = lambda z: np.log(np.maximum(z, 0) + 0.01)


def keyed(d, rel, bdf, arrkey='new_reg'):
    a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
    arr = a[arrkey] if arrkey in a else a['sw_reg']
    x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
    x['ri'] = x.groupby('logId').cumcount()
    return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values


def main():
    out = PROJECT_ROOT / 'experiments/R61_gate_disagree'
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()

    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    col_med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(col_med, inds[1])
    X[~np.isfinite(X)] = 0.0

    # S2d regs + component spread
    def s2d_and_spread(t):
        if t == 'POR':
            rels = ['experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
                    'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']
            comps = [np.clip(keyed(d, r, bdf), *VR['POR']) for r in rels]
            comps.append(np.clip(d['POR_reg'].astype(float), *VR['POR']))
            L = Lpor
        elif t == 'SW':
            rels = ['experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
                    'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz',
                    'experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
                    'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']
            comps = [np.clip(keyed(d, r, bdf), *VR['SW']) for r in rels]
            comps.append(np.clip(d['SW_reg'].astype(float), *VR['SW']))
            L = Lsw
        else:
            comps = [np.clip(d['PERM_reg'].astype(float), *VR['PERM'])]
            L = lambda z: np.log10(np.maximum(z, 1e-5))
        C = np.stack(comps, 0)
        Lc = L(C)
        mean = Lc.mean(0)
        if t == 'PERM':
            pred = np.clip(10 ** mean, *VR['PERM'])
        elif t == 'POR':
            pred = np.clip(np.exp(mean) - 0.01, *VR['POR'])
        else:
            pred = np.clip(np.exp(mean) - 1.0, *VR['SW'])
        return pred, Lc.std(0), (Lc.max(0) - Lc.min(0)), len(comps)

    report = {}
    totals = {k: 0.0 for k in ['base', 'plus_disagree', 'hard_w', 'both']}

    for t in TARGETS:
        reg, std, rng, M = s2d_and_spread(t)
        g = d[f'{t}_gate'].astype(float)
        y = d[f'{t}_y'].astype(float)
        v = valid_official(y, t) & np.isfinite(g) & np.isfinite(reg) & np.isfinite(std)
        g, reg, std, rng, y = g[v], reg[v], std[v], rng[v], y[v]
        fl = folds[v]
        bnd = np.isclose(y, BOUND[t])

        dist = np.abs(reg - BOUND[t])
        if t == 'PERM':
            dist_rel = np.abs(np.log10(np.maximum(reg, 1e-5) / BOUND[t]))
        else:
            tau = 0.08 if t == 'POR' else 0.05
            dist_rel = dist / tau

        Xb = X[v]
        meta = np.column_stack([
            g, reg, dist, dist_rel, std, rng,
            np.full_like(g, float(M)),
            (dist_rel < 1).astype(np.float32), (dist_rel < 2).astype(np.float32),
            (dist_rel < 5).astype(np.float32),
        ]).astype(np.float32)
        Xfull = np.hstack([Xb, meta])

        thr0, acc0 = search_threshold(g, reg, y, t)
        acc_bnd = float(off_acc(y, np.where(bnd, BOUND[t], reg), t).mean())
        s_snap = off_acc(y, np.full_like(y, BOUND[t]), t)
        s_reg = off_acc(y, reg, t)
        snap_better = (s_snap > s_reg).astype(int)
        acc_dec = float(off_acc(y, np.where(snap_better, BOUND[t], reg), t).mean())

        # current errors for hard weights
        H0 = g >= thr0
        fp = H0 & ~bnd
        fn = (~H0) & bnd

        print(f'\n{t}: base={acc0:.4f} oracle_bnd={acc_bnd:.4f} oracle_dec={acc_dec:.4f} '
              f'FP={fp.sum()} FN={fn.sum()} M={M}', flush=True)

        variants = {
            'plus_disagree': {'hard': False},
            'hard_w': {'hard': True},
            'both': {'hard': True},
        }
        for vname, cfg in variants.items():
            oof_p = np.zeros(len(y))
            for f in range(5):
                tr, vl = fl != f, fl == f
                # sample weight: upweight errors
                sw = np.ones(tr.sum(), dtype=np.float32)
                if cfg['hard']:
                    sw[fp[tr]] *= 3.0
                    sw[fn[tr]] *= 5.0
                # also mild upweight ambiguous gate region
                amb = (g[tr] > 0.1) & (g[tr] < 0.7)
                sw[amb] *= 1.3
                pos = bnd[tr].mean()
                clf = XGBClassifier(
                    n_estimators=500, max_depth=6, learning_rate=0.05,
                    min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=4.0, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8,
                    scale_pos_weight=(1 - pos) / max(pos, 1e-6),
                )
                clf.fit(Xfull[tr], bnd[tr].astype(int), sample_weight=sw)
                oof_p[vl] = clf.predict_proba(Xfull[vl])[:, 1]
            thr, acc = search_threshold(oof_p, reg, y, t)
            acc_b = search_threshold(0.35 * g + 0.65 * oof_p, reg, y, t)[1]
            print(f'  {vname}: acc={acc:.4f} ({acc-acc0:+.4f}) blend={acc_b:.4f} ({acc_b-acc0:+.4f})', flush=True)
            report.setdefault(t, {})[vname] = {'acc': acc, 'blend': acc_b, 'thr': thr}
            totals[vname] += TW[t] * acc
            if vname == 'both':
                totals['both'] += 0  # already counted
        totals['base'] += TW[t] * acc0
        # fix both total: use blend of both
        # recompute properly below

        report.setdefault(t, {})['base'] = acc0
        report[t]['oracles'] = {'bnd': acc_bnd, 'dec': acc_dec}

        np.savez_compressed(out / f'{t}.npz', g=g, reg=reg, y=y, folds=fl,
                            oof_p=oof_p, std=std, rng=rng)
        json.dump({'totals': {k: round(v * 100, 3) for k, v in totals.items()},
                   **report}, open(out / 'metrics.json', 'w'), indent=2)

    # recompute totals cleanly from report
    tot = {'base': 0, 'plus_disagree': 0, 'hard_w': 0, 'both': 0}
    for t in TARGETS:
        tot['base'] += TW[t] * report[t]['base']
        for k in ['plus_disagree', 'hard_w', 'both']:
            tot[k] += TW[t] * report[t][k]['acc']
    print('TOTALS', {k: round(v * 100, 3) for k, v in tot.items()})
    report['_totals_x100'] = {k: round(v * 100, 3) for k, v in tot.items()}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
