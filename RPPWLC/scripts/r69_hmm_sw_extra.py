"""R69: HMM/Viterbi gate decoding + SW rank/derivative regression.

HMM uses GBM gate as emission and data-driven transitions (thick units).
SW extras: well-rank prediction and derivative integration.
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


def viterbi(prior_bnd, log_emit_stay_same=2.5, log_emit_switch=-2.5):
    """2-state HMM: state 0=nb, 1=bnd. prior_bnd = P(bnd|x) per sample (independent).

    Transition: prefer staying in the same state (thick geological units).
    Emission: Bernoulli(prior_bnd) / Bernoulli(1-prior_bnd).
    Returns hard path (0/1).
    """
    n = len(prior_bnd)
    # log transitions
    # P(1|1)=P(0|0)=stay, P(1|0)=P(0|1)=1-stay
    stay = np.exp(log_emit_stay_same)  # not used directly
    # use log-space
    logA = np.array([[log_emit_stay_same, log_emit_switch],
                     [log_emit_switch, log_emit_stay_same]], dtype=np.float64)
    p = np.clip(prior_bnd, 1e-6, 1 - 1e-6)
    logB = np.stack([np.log(1 - p), np.log(p)], 0)  # [2, N]

    dp = np.zeros((2, n))
    ptr = np.zeros((2, n), dtype=np.int8)
    dp[:, 0] = logB[:, 0]
    for i in range(1, n):
        # dp[s,i] = logB[s,i] + max_s' dp[s',i-1] + logA[s',s]
        from_s0 = dp[0, i - 1] + logA[0, :]
        from_s1 = dp[1, i - 1] + logA[1, :]
        better = (from_s1 > from_s0).astype(np.int8)
        ptr[0, i] = better[0]
        ptr[1, i] = better[1]
        dp[0, i] = logB[0, i] + max(from_s0[0], from_s1[0])
        dp[1, i] = logB[1, i] + max(from_s0[1], from_s1[1])
    path = np.zeros(n, dtype=np.int8)
    path[-1] = 1 if dp[1, -1] > dp[0, -1] else 0
    for i in range(n - 2, -1, -1):
        path[i] = ptr[path[i + 1], i + 1]
    return path


def hmm_per_well(ids, gate_p, stay, switch):
    out = np.zeros(len(ids), dtype=np.int8)
    change = np.where(ids[1:] != ids[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(ids)]])
    for s, e in zip(starts, ends):
        out[s:e] = viterbi(gate_p[s:e], stay, switch)
    return out.astype(bool)


def main():
    out = PROJECT_ROOT / 'experiments/R69_hmm_sw_extra'
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    logId = d['logId'].astype(str)
    folds = d['folds']

    # always use R23 full-length arrays (aligned with longctx cache)
    def get_reg(t):
        return (np.clip(d[f'{t}_reg'].astype(float), *VR[t]),
                d[f'{t}_gate'].astype(float),
                d[f'{t}_y'].astype(float))

    report = {}
    totals = {k: 0.0 for k in ['base', 'hmm', 'hmm_grid', 'sw_rank', 'sw_deriv', 'final']}

    for t in TARGETS:
        r0, g0, y0 = get_reg(t)
        v = valid_official(y0, t) & np.isfinite(g0) & np.isfinite(r0)
        r0, g0, y0, fl = r0[v], g0[v], y0[v], folds[v]
        lids = logId[v]
        bnd = np.isclose(y0, BOUND[t])
        thr, acc0 = search_threshold(g0, r0, y0, t)
        acc0 = float(off_acc(y0, np.where(g0 >= thr, BOUND[t], r0), t).mean())
        snap0 = g0 >= thr

        print(f'\n{t}: base={acc0:.4f} thr={thr:.3f}', flush=True)
        best = acc0
        best_cfg = 'base'
        # grid search HMM transition strengths
        for stay, switch in [(2.0, -2.0), (3.0, -3.0), (4.0, -4.0),
                             (2.5, -1.5), (3.5, -2.5), (5.0, -3.0),
                             (1.5, -1.5), (1.0, -1.0), (6.0, -2.0)]:
            path = hmm_per_well(lids, g0, stay, switch)
            # combine with threshold: snap if HMM says bnd OR (use HMM alone)
            pred = np.where(path, BOUND[t], r0)
            acc = float(off_acc(y0, pred, t).mean())
            # also OR with original snap
            pred2 = np.where(path | snap0, BOUND[t], r0)
            acc2 = float(off_acc(y0, pred2, t).mean())
            mark = ''
            if acc > best:
                best, best_cfg, mark = acc, f'hmm({stay},{switch})', ' *'
            if acc2 > best:
                best, best_cfg, mark = acc2, f'hmm|snap({stay},{switch})', ' *'
            print(f'  stay={stay} sw={switch}: hmm={acc:.4f} or_snap={acc2:.4f}{mark}', flush=True)

        # also: soft HMM - average gate with smoothed version
        for alpha in [0.2, 0.4, 0.6]:
            path = hmm_per_well(lids, g0, 3.0, -2.5).astype(np.float32)
            gsoft = alpha * g0 + (1 - alpha) * path
            th, ac = search_threshold(gsoft, r0, y0, t)
            ac = float(off_acc(y0, np.where(gsoft >= th, BOUND[t], r0), t).mean())
            if ac > best:
                best, best_cfg = ac, f'soft{alpha}'
            print(f'  soft{alpha}: {ac:.4f}', flush=True)

        totals['base'] += TW[t] * acc0
        totals['hmm_grid'] += TW[t] * best

        # ---- SW extras ----
        if t == 'SW':
            z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
            X = z['X'].astype(np.float32)
            med = np.nanmedian(X, 0)
            inds = np.where(~np.isfinite(X))
            X[inds] = np.take(med, inds[1])
            X[~np.isfinite(X)] = 0.0
            # align: longctx is full set in same order as R23? wids should match
            Xv = X[v]
            # rank target: rank of y within well (nb only)
            y_rank = np.zeros(len(y0))
            y_deriv = np.zeros(len(y0))
            for w in np.unique(lids):
                m = lids == w
                yy = y0[m]
                order = yy.argsort().argsort()
                y_rank[m] = order / max(m.sum() - 1, 1)
            # derivative
            for w in np.unique(lids):
                m = lids == w
                y_deriv[m] = np.gradient(y0[m])

            oof_rank = np.zeros(len(y0))
            oof_d = np.zeros(len(y0))
            for f in range(5):
                tr, vl = fl != f, fl == f
                nb_tr = tr & (~bnd)
                m = XGBRegressor(
                    n_estimators=400, max_depth=5, learning_rate=0.05,
                    min_child_weight=60, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=5, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:absoluteerror',
                )
                m.fit(Xv[nb_tr], y_rank[nb_tr])
                oof_rank[vl] = m.predict(Xv[vl])
                m2 = XGBRegressor(
                    n_estimators=400, max_depth=5, learning_rate=0.05,
                    min_child_weight=60, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=5, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:absoluteerror',
                )
                m2.fit(Xv[nb_tr], y_deriv[nb_tr])
                oof_d[vl] = m2.predict(Xv[vl])
            # map rank back using predicted rank -> value via linear scale of r0 distribution
            # simpler: blend rank-implied value with r0
            # rank 0..1 -> min..max of r0 in well
            r_rank = np.zeros(len(y0))
            for w in np.unique(lids):
                m = lids == w
                lo, hi = r0[m].min(), r0[m].max()
                r_rank[m] = lo + np.clip(oof_rank[m], 0, 1) * (hi - lo)
            # derivative integrate around r0
            r_d = r0 + 0.5 * oof_d  # shrink derivative correction

            for name, reg in [('rank', np.clip(r_rank, *VR['SW'])),
                              ('deriv', np.clip(r_d, *VR['SW'])),
                              ('rank_mix', np.clip(0.5 * r_rank + 0.5 * r0, *VR['SW'])),
                              ('deriv_mix', np.clip(0.5 * r_d + 0.5 * r0, *VR['SW']))]:
                th, ac = search_threshold(g0, reg, y0, t)
                ac = float(off_acc(y0, np.where(g0 >= th, BOUND[t], reg), t).mean())
                nb = float(off_acc(y0[~bnd], reg[~bnd], t).mean())
                print(f'  SW {name}: acc={ac:.4f} nb={nb:.4f}', flush=True)
                if ac > best:
                    best, best_cfg = ac, name
                if name == 'rank_mix':
                    totals['sw_rank'] += TW[t] * ac
                if name == 'deriv_mix':
                    totals['sw_deriv'] += TW[t] * ac

        totals['final'] += TW[t] * best
        report[t] = {'base': acc0, 'best': best, 'cfg': best_cfg}
        print(f'  BEST {best_cfg}={best:.4f}', flush=True)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
              open(out / 'metrics.json', 'w'), indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
