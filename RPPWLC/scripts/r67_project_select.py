"""R67: project-onto-candidates + pairwise ranking selector toward local OOF>=85.

A) Stack candidates (+gates) into y_hat, then snap y_hat to nearest candidate in metric space.
B) Pairwise logistic: P(A better than B) -> tournament / Copeland.
C) Fold-level / well-level best-model fallbacks.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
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
             'uf': np.clip(base['SW_reg_uf'].values.astype(float), *VR['SW']),
             'tm': np.clip(base['SW_reg_tm'].values.astype(float), *VR['SW']),
             'fus': np.clip(base['SW_reg_fus'].values.astype(float), *VR['SW']),
             's2d': s2d}
        for i, p in enumerate(tms):
            c[f'tm{i}'] = p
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
             's2d': s2d, 'tab': pt}
    return c


def metric_z(t, arr):
    if t == 'PERM':
        return np.log10(np.maximum(arr, EPS))
    if t == 'POR':
        return np.log(np.maximum(arr, 0) + 0.01)
    return np.log(np.maximum(arr, 0) + 1.0)


def inv_z(t, z):
    if t == 'PERM':
        return np.clip(10 ** z, *VR['PERM'])
    if t == 'POR':
        return np.clip(np.exp(z) - 0.01, *VR['POR'])
    return np.clip(np.exp(z) - 1.0, *VR['SW'])


def main():
    out = PROJECT_ROOT / 'experiments/R67_project_select'
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()
    logId = d['logId'].astype(str)

    report = {}
    totals = {k: 0.0 for k in ['s2d', 'oracle_sel', 'ridge_stack', 'project', 'pairwise', 'best']}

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
        lids = logId[v]
        names = list(cands.keys())
        C = np.stack([cands[k][v] for k in names], 0)
        M = len(names)
        S = np.stack([off_acc(yv, C[i], t) for i in range(M)], 0)
        s2d_i = names.index('s2d')
        thr, _ = search_threshold(gv, C[s2d_i], yv, t)
        snap = gv >= thr

        def gated(reg):
            return float(off_acc(yv, np.where(snap, BOUND[t], reg), t).mean())

        acc_s2d = gated(C[s2d_i])
        best_idx = np.argmax(S, 0)
        acc_or = gated(C[best_idx, np.arange(len(yv))])
        print(f'\n{t}: s2d={acc_s2d:.4f} oracle_sel={acc_or:.4f} M={M}', flush=True)

        # features for meta
        Xf = np.column_stack([
            C.T,
            gv,
            C.std(0),
            C.max(0) - C.min(0),
            np.abs(C[s2d_i] - BOUND[t]),
        ]).astype(np.float32)

        # A) ridge stack y in metric space then project to nearest candidate
        Z = np.stack([metric_z(t, C[i]) for i in range(M)], 0)
        z_y = metric_z(t, np.clip(yv, *VR[t]))
        oof_z = np.zeros(len(yv))
        for f in range(5):
            tr, vl = fl != f, fl == f
            # only nb points for reg quality? train on all valid for generality
            m = Ridge(alpha=10.0).fit(Z[:, tr].T, z_y[tr])
            oof_z[vl] = m.predict(Z[:, vl].T)
        y_hat = inv_z(t, oof_z)
        acc_hat = gated(y_hat)
        # project: nearest candidate in metric space to oof_z
        oof_stack = oof_z[None, :]
        dists = np.abs(Z - oof_stack)
        pick_near = np.argmin(dists, 0)
        y_proj = C[pick_near, np.arange(len(yv))]
        acc_proj = gated(y_proj)
        print(f'  ridge_stack={acc_hat:.4f} project={acc_proj:.4f}', flush=True)

        # B) pairwise logistic Copeland
        # train fold-safe pairwise models on a subsample for speed
        rng = np.random.RandomState(0)
        sub = rng.choice(len(yv), size=min(180000, len(yv)), replace=False)
        pairs = list(itertools.combinations(range(min(M, 8)), 2))  # limit pairs
        votes = np.zeros((M, len(yv)), dtype=np.float32)
        for f in range(5):
            tr, vl = fl != f, fl == f
            tr_s = tr[sub] if False else tr
            # subsample train
            tr_idx = np.where(tr)[0]
            if len(tr_idx) > 120000:
                tr_idx = rng.choice(tr_idx, 120000, replace=False)
            vl_idx = np.where(vl)[0]
            for a, b in pairs:
                Sa, Sb = S[a], S[b]
                ylab = (Sa[tr_idx] > Sb[tr_idx]).astype(int)
                if ylab.min() == ylab.max():
                    votes[a, vl_idx] += (ylab[0] == 1)
                    votes[b, vl_idx] += (ylab[0] == 0)
                    continue
                # features: preds a,b, diff, gate
                Xab_tr = np.column_stack([
                    C[a, tr_idx], C[b, tr_idx], C[a, tr_idx] - C[b, tr_idx],
                    np.abs(C[a, tr_idx] - C[b, tr_idx]),
                    gv[tr_idx],
                ])
                Xab_vl = np.column_stack([
                    C[a, vl_idx], C[b, vl_idx], C[a, vl_idx] - C[b, vl_idx],
                    np.abs(C[a, vl_idx] - C[b, vl_idx]),
                    gv[vl_idx],
                ])
                clf = LogisticRegression(max_iter=200, C=0.5)
                clf.fit(Xab_tr, ylab)
                p = clf.predict_proba(Xab_vl)[:, 1]
                votes[a, vl_idx] += p
                votes[b, vl_idx] += (1 - p)
        pick_pair = np.argmax(votes, 0)
        acc_pair = gated(C[pick_pair, np.arange(len(yv))])
        print(f'  pairwise_copeland={acc_pair:.4f}', flush=True)

        # C) XGB predict y then project
        oof_xy = np.zeros(len(yv))
        for f in range(5):
            tr, vl = fl != f, fl == f
            m = XGBRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                min_child_weight=80, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=8.0, tree_method='hist', max_bin=64,
                random_state=2026, n_jobs=8, objective='reg:absoluteerror',
            )
            m.fit(Xf[tr], yv[tr])
            oof_xy[vl] = np.clip(m.predict(Xf[vl]), *VR[t])
        acc_xy = gated(oof_xy)
        dists2 = np.abs(Z - metric_z(t, oof_xy)[None, :])
        pick2 = np.argmin(dists2, 0)
        acc_xy_proj = gated(C[pick2, np.arange(len(yv))])
        print(f'  xgb_y={acc_xy:.4f} xgb_proj={acc_xy_proj:.4f}', flush=True)

        # D) well-level best model (oracle on that well — diagnostic)
        well_pred = np.zeros(len(yv))
        for w in np.unique(lids):
            m = lids == w
            ws = S[:, m].mean(1)
            well_pred[m] = C[int(np.argmax(ws)), m]
        acc_well_or = gated(well_pred)

        best = max(acc_s2d, acc_hat, acc_proj, acc_pair, acc_xy, acc_xy_proj, acc_well_or)
        # conservative project: only project when nearest is not s2d and distance is small
        for dth in [0.05, 0.1, 0.2, 0.4, 0.8, 1.5]:
            mind = dists2.min(0)
            use = (pick2 != s2d_i) & (mind < dth)
            pr = np.where(use, C[pick2, np.arange(len(yv))], C[s2d_i])
            acc = gated(pr)
            mark = ' *' if acc > best else ''
            if acc > best:
                best = acc
            print(f'  cons_proj d<{dth}: {acc:.4f} ({acc-acc_s2d:+.4f}) use={use.mean():.3f}{mark}', flush=True)

        report[t] = {
            's2d': acc_s2d, 'oracle_sel': acc_or, 'ridge': acc_hat, 'project': acc_proj,
            'pairwise': acc_pair, 'xgb_y': acc_xy, 'xgb_proj': acc_xy_proj,
            'well_or': acc_well_or, 'best': best,
        }
        totals['s2d'] += TW[t] * acc_s2d
        totals['oracle_sel'] += TW[t] * acc_or
        totals['ridge_stack'] += TW[t] * acc_hat
        totals['project'] += TW[t] * max(acc_proj, acc_xy_proj)
        totals['pairwise'] += TW[t] * acc_pair
        totals['best'] += TW[t] * best

        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
