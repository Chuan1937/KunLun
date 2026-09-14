"""R1310-R1312: official-score-driven selector (boundary vs continuous).

Method A: regression of the score difference  Delta_i = s(r_i,y_i) - s(b,y_i).
Method B: weighted classification of c_i = 1(Delta_i>0) with weights |Delta_i|.

Continuous candidate r = fused GBM+UFormer prediction. Criterion: the change in
the FINAL official score, not gate accuracy.

Quick screen only (leave-one-fold-out); per the plan this is used to decide
whether a strict nested validation is worth running.

Usage:
    python scripts/train_score_selector.py --out experiments/R1310_selector
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold

PARAMS = dict(max_depth=3, learning_rate=0.03, n_estimators=600,
              min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
              reg_alpha=0.1, reg_lambda=10, tree_method='hist',
              random_state=2026, n_jobs=8)
TAUS = [-0.05, -0.02, 0.0, 0.02, 0.05]


def load(out, feat):
    base = pd.read_parquet(PROJECT_ROOT / out / 'selector_base.parquet')
    d = np.load(PROJECT_ROOT / out / f'features_{feat}.npz', allow_pickle=True)
    return base, d['X'], list(d['names'])


def train_fold(method, Xtr, dtr, Xte):
    if method == 'reg':
        m = XGBRegressor(objective='reg:squarederror', **PARAMS)
        m.fit(Xtr, dtr)
        return m.predict(Xte)
    c = (dtr > 0).astype(int)
    w = np.abs(dtr)
    keep = w > 0
    m = XGBClassifier(objective='binary:logistic', **PARAMS)
    m.fit(Xtr[keep], c[keep], sample_weight=w[keep])
    return m.predict_proba(Xte)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/R1310_selector')
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    ap.add_argument('--feats', default='f1,f2')
    ap.add_argument('--methods', default='reg,cls')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for feat in args.feats.split(','):
        base, X, names = load(args.base_dir, feat)
        folds = base['fold'].values
        for method in args.methods.split(','):
            t0 = time.time()
            for t in TARGETS:
                y = base[f'{t}_y'].values
                v = base[f'{t}_valid'].values
                b = BOUND[t]
                r = base[f'{t}_reg_fus'].values
                gate = base[f'{t}_gate_fus'].values
                d = off_acc(y, r, t) - off_acc(y, np.full(len(y), b), t)
                d = np.where(v, d, np.nan)

                # baseline: fused gate with LOO threshold
                thr_fold = {}
                for f in sorted(np.unique(folds)):
                    fit = v & (folds != f)
                    thr_fold[f] = search_threshold(gate[fit], r[fit], y[fit], t)[0]
                thr_pt = np.array([thr_fold[f] for f in folds])
                base_pred = np.where(gate >= thr_pt, b, r)

                # selector: LOO by fold
                sel_cont = np.zeros(len(y), dtype=bool)
                score_hat = np.full(len(y), np.nan)
                for f in sorted(np.unique(folds)):
                    tr = v & (folds != f) & np.isfinite(d)
                    te = v & (folds == f)
                    sh = train_fold(method, X[tr], d[tr], X[te])
                    score_hat[te] = sh
                    sel_cont[te] = (sh > 0.0) if method == 'reg' else (sh > 0.5)
                sel_pred = np.where(sel_cont, r, b)

                def stats(pred, cont):
                    s = off_acc(y[v], pred[v], t)
                    sw = v & cont
                    n_sw = int(sw.sum())
                    dv = d[sw]
                    pos = dv[dv > 0]; neg = dv[dv < 0]
                    return {
                        'acc': float(s.mean()),
                        'switch_frac': float(n_sw / max(v.sum(), 1)),
                        'switch_true_gain_mean': float(np.nanmean(dv)) if n_sw else 0.0,
                        'n_pos_switch': int(len(pos)), 'sum_pos_gain': float(pos.sum()),
                        'n_neg_switch': int(len(neg)), 'sum_neg_gain': float(neg.sum()),
                    }

                st_base = stats(base_pred, gate >= thr_pt)
                st_sel = stats(sel_pred, sel_cont)
                # oracle tau diagnostic (uses eval labels, not submittable)
                best_tau, best_acc = None, -1
                for tau in TAUS:
                    p = np.where(score_hat > tau, r, b)
                    a = float(off_acc(y[v], p[v], t).mean())
                    if a > best_acc:
                        best_acc, best_tau = a, tau
                # per-well gain
                wells = base['logId'].values
                gw = []
                for wl in np.unique(wells):
                    wm = v & (wells == wl)
                    if wm.sum():
                        a0 = float(off_acc(y[wm], base_pred[wm], t).mean())
                        a1 = float(off_acc(y[wm], sel_pred[wm], t).mean())
                        gw.append(a1 - a0)

                res = {
                    'baseline': st_base, 'selector': st_sel,
                    'delta_total_points': None,
                    'best_tau_diag': best_tau, 'acc_at_best_tau_diag': best_acc,
                    'per_well_gain_mean': float(np.mean(gw)),
                    'per_well_gain_p10': float(np.percentile(gw, 10)),
                    'per_well_gain_worst': float(np.min(gw)),
                    'n_wells_better': int(np.sum(np.array(gw) > 0)),
                    'n_wells_worse': int(np.sum(np.array(gw) < 0)),
                }
                results.setdefault(f'{feat}_{method}', {})[t] = res
                print(f"[{feat}/{method}] {t}: base={st_base['acc']:.4f} "
                      f"sel={st_sel['acc']:.4f} ({st_sel['acc']-st_base['acc']:+.4f}) "
                      f"oracle_tau_acc={best_acc:.4f} sw={st_sel['switch_frac']:.3f} "
                      f"posgain={st_sel['sum_pos_gain']:+.2f} neggain={st_sel['sum_neg_gain']:+.2f} "
                      f"wells +{res['n_wells_better']}/-{res['n_wells_worse']}")
            print(f"  [{feat}/{method}] done in {time.time()-t0:.0f}s")

    # totals
    print("\n=== total (weighted x100) ===")
    summary = {}
    for key, per_t in results.items():
        bt = 100 * sum(TW[t] * per_t[t]['baseline']['acc'] for t in TARGETS)
        st = 100 * sum(TW[t] * per_t[t]['selector']['acc'] for t in TARGETS)
        ot = 100 * sum(TW[t] * per_t[t]['acc_at_best_tau_diag'] for t in TARGETS)
        summary[key] = {'baseline': bt, 'selector': st, 'delta': st - bt,
                        'oracle_tau': ot}
        print(f"  {key}: base={bt:.3f} sel={st:.3f} ({st-bt:+.3f}) oracle_tau={ot:.3f}")

    json.dump({'params': PARAMS, 'results': results, 'summary': summary},
              open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
