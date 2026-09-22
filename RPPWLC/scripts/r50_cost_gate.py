"""R50: cost-sensitive gate training.

Standard BCE treats FP and FN equally, but their official-score costs differ by
how far the regressor is from the boundary. Train XGBoost gate with sample
weights = cost of a wrong snap/keep decision under the official metric.

Also evaluates a simple post-decision: snap only when expected cost favours it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from gbm_submit import build_wells
from gbm_honest import clean_target, BOUND, VR, CLS, search_threshold
from src.preprocessing import load_config

TAU = {'POR': 0.08, 'SW': 0.05}
EPS = 1e-5


def score(t, a, y):
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.maximum(0.0, 1.0 - np.abs(np.log10(np.maximum(a, EPS) / np.maximum(y, EPS))))
    return np.maximum(0.0, 1.0 - np.abs(a - y) / (TAU[t] * (np.abs(y) + EPS)))


def main():
    out = PROJECT_ROOT / 'experiments/R50_cost_gate'
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    print('features...', flush=True)
    X, depth, wids, y, feat = build_wells(files, cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])

    report = {}
    for t in ['POR', 'PERM', 'SW']:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        oof_base = np.zeros(len(v))
        oof_cost = np.zeros(len(v))
        oof_reg = np.zeros(len(v))
        for f in range(5):
            tr = (folds != f) & valid
            vl = (folds == f) & valid
            # need reg prediction on train to set costs — use other-fold reg via simple inner split
            # cheaper: use target-derived cost (distance of y to boundary)
            # cost of snapping a true-continuous point = score(reg,y) - score(B,y) ≈ score(y,y)-score(B,y)
            # cost of keeping a true-boundary point = 1 - score(reg,B) ≈ 1
            # We approximate with y (available at train time).
            if t == 'PERM':
                cost_snap_if_nb = score(t, np.full_like(v, BOUND[t]), v)  # if we wrongly snap
                # benefit of correctly snapping boundary = 1 - score(v, B) if we kept v... use 1
                cost_keep_if_bnd = np.ones_like(v)
            else:
                cost_snap_if_nb = score(t, v, v) - score(t, np.full_like(v, BOUND[t]), v)  # 1 - score(B,y)
                cost_keep_if_bnd = 1.0 - score(t, np.full_like(v, BOUND[t]), v)  # 0 when y==B
                cost_keep_if_bnd = np.ones_like(v)  # boundary must snap for full point

            # sample weight for BCE: positive class (boundary) weight ~ cost of FN,
            # negative class weight ~ cost of FP
            w = np.where(bnd, cost_keep_if_bnd, np.maximum(cost_snap_if_nb, 0.05))
            w = np.where(valid, w, 0.0)

            clf0 = XGBClassifier(**CLS)
            clf0.fit(X[tr], bnd[tr].astype(int))
            oof_base[vl] = clf0.predict_proba(X[vl])[:, 1]

            clf1 = XGBClassifier(**CLS)
            clf1.fit(X[tr], bnd[tr].astype(int), sample_weight=w[tr])
            oof_cost[vl] = clf1.predict_proba(X[vl])[:, 1]

            # also store a simple reg = y for cost analysis (placeholder)
            oof_reg[vl] = v[vl]  # oracle reg for measuring gate ceiling only on this fold
            print(f'  {t} fold{f}', flush=True)

        # evaluate with oracle reg? No — use stored y as reg would leak.
        # For gate comparison we need a real reg. Reload from the true OOF file.
        report[t] = {
            'note': 'gate probabilities saved below; scored against R23 reg',
        }

    # Score both gates against the TRUE 82.62 reg OOF
    z = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    final = {}
    tot = {'base': 0.0, 'cost': 0.0, 'oracle': 0.0}
    TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
    for t in ['POR', 'PERM', 'SW']:
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        reg = z[f'{t}_reg'][valid]
        yv = v[valid]
        gate_b = oof_base[valid]
        gate_c = oof_cost[valid]
        thr_b, acc_b = search_threshold(gate_b, reg, yv, np.ones(len(yv), bool), t)
        thr_c, acc_c = search_threshold(gate_c, reg, yv, np.ones(len(yv), bool), t)
        acc_o = score(t, np.where(bnd[valid], BOUND[t], reg), yv).mean()
        final[t] = {
            'base_thr': thr_b, 'base_acc': acc_b,
            'cost_thr': thr_c, 'cost_acc': acc_c,
            'oracle_gate_acc': float(acc_o),
        }
        tot['base'] += TW[t] * acc_b
        tot['cost'] += TW[t] * acc_c
        tot['oracle'] += TW[t] * acc_o
        print(f"{t}: base={acc_b:.4f} cost={acc_c:.4f} oracle={acc_o:.4f}", flush=True)

    final['totals'] = {k: v * 100 for k, v in tot.items()}
    print('TOTALS', final['totals'])
    json.dump(final, open(out / 'metrics.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
