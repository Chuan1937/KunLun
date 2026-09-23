"""R57: decision-aware gate — learn WHEN to snap vs regress.

Labels: snap_better = score(BOUND, y) > score(reg, y)
This expands beyond true-boundary (SW has ~17k near-boundary points where snap wins).
Deployable features only (gate prob, reg pred, distance-to-boundary).
"""
import json
import sys
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, TARGETS, search_threshold, off_acc, valid_official, TW

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


def score(t, a, y):
    return off_acc(y, a, t)


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def eval_snap(pred_snap, r, y, t):
    pred = np.where(pred_snap, BOUND[t], r)
    return float(score(t, pred, y).mean())


def search_snap_threshold(p, r, y, t):
    best_thr, best = 0.5, -1.0
    for thr in np.arange(0.01, 0.99, 0.01):
        acc = eval_snap(p >= thr, r, y, t)
        if acc > best:
            best, best_thr = acc, thr
    for thr in np.arange(max(0.01, best_thr - 0.02), min(0.99, best_thr + 0.02), 0.002):
        acc = eval_snap(p >= thr, r, y, t)
        if acc > best:
            best, best_thr = acc, thr
    return best, float(best_thr)


def make_features(g, r, t):
    dist = np.abs(r - BOUND[t])
    if t == 'PERM':
        dist_rel = np.abs(np.log10(np.maximum(r, EPS) / BOUND[t]))
    else:
        dist_rel = dist / (TAU[t] * (np.abs(BOUND[t]) + EPS))
    X = np.column_stack([
        g,
        logit(g),
        r,
        dist,
        dist_rel,
        np.sign(r - BOUND[t]),
        (dist_rel < 0.25).astype(np.float32),
        (dist_rel < 0.5).astype(np.float32),
        (dist_rel < 1.0).astype(np.float32),
        (dist_rel < 2.0).astype(np.float32),
        (dist_rel < 5.0).astype(np.float32),
        g * (dist_rel < 1.0),
        g * (dist_rel < 2.0),
    ])
    return X.astype(np.float32)


def main():
    out = PROJECT_ROOT / 'experiments/R57_decision_gate'
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    report = {}

    totals = {'cur': 0.0, 'bnd_oracle': 0.0, 'dec_oracle': 0.0, 'dec_model': 0.0, 'blend': 0.0}

    for t in TARGETS:
        g_all = d[f'{t}_gate'].astype(np.float64)
        r_all = d[f'{t}_reg'].astype(np.float64)
        y_all = d[f'{t}_y'].astype(np.float64)
        v = valid_official(y_all, t) & np.isfinite(g_all) & np.isfinite(r_all)
        g = g_all[v]
        r = np.clip(r_all[v], *VR[t])
        y = y_all[v]
        fl = folds[v]

        s_snap = score(t, np.full_like(y, BOUND[t]), y)
        s_reg = score(t, r, y)
        snap_better = (s_snap > s_reg).astype(np.int32)
        bnd = np.isclose(y, BOUND[t])

        X = make_features(g, r, t)

        # current gate
        thr0, acc_cur = search_threshold(g, r, y, t)
        acc_bnd = eval_snap(bnd, r, y, t)
        acc_dec = eval_snap(snap_better == 1, r, y, t)

        # OOF decision model
        oof_p = np.zeros(len(y), dtype=np.float64)
        for f in range(5):
            tr, vl = fl != f, fl == f
            # class weight: snap_better is minority for non-boundary-heavy sets
            pos = snap_better[tr].mean()
            spw = float((1 - pos) / max(pos, 1e-6))
            clf = XGBClassifier(
                n_estimators=400, max_depth=5, learning_rate=0.05,
                min_child_weight=50, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=3.0, tree_method='hist', max_bin=128,
                random_state=2026, n_jobs=8, scale_pos_weight=spw,
            )
            clf.fit(X[tr], snap_better[tr])
            oof_p[vl] = clf.predict_proba(X[vl])[:, 1]
            print(f'  {t} fold{f} pos={pos:.3f} spw={spw:.2f}', flush=True)

        acc_model, thr_model = search_snap_threshold(oof_p, r, y, t)
        # blend with original gate
        oof_blend = 0.4 * g + 0.6 * oof_p
        acc_blend, thr_blend = search_snap_threshold(oof_blend, r, y, t)

        # captured fraction
        cap = (acc_model - acc_cur) / max(acc_dec - acc_cur, 1e-9)
        cap_b = (acc_blend - acc_cur) / max(acc_dec - acc_cur, 1e-9)

        report[t] = {
            'n': int(v.sum()),
            'bnd_frac': float(bnd.mean()),
            'snap_better_frac': float(snap_better.mean()),
            'acc_cur': acc_cur, 'thr_cur': thr0,
            'acc_bnd_oracle': acc_bnd,
            'acc_dec_oracle': acc_dec,
            'acc_dec_model': acc_model, 'thr_model': thr_model,
            'acc_blend': acc_blend, 'thr_blend': thr_blend,
            'captured_model': float(cap),
            'captured_blend': float(cap_b),
            'extra_snap': int(((snap_better == 1) & (~bnd)).sum()),
        }
        totals['cur'] += TW[t] * acc_cur
        totals['bnd_oracle'] += TW[t] * acc_bnd
        totals['dec_oracle'] += TW[t] * acc_dec
        totals['dec_model'] += TW[t] * acc_model
        totals['blend'] += TW[t] * acc_blend

        np.savez_compressed(
            out / f'{t}_oof.npz',
            gate=g, reg=r, y=y, folds=fl, snap_better=snap_better,
            dec_p=oof_p,
        )
        print(f"{t}: cur={acc_cur:.4f} bnd={acc_bnd:.4f} dec={acc_dec:.4f} "
              f"model={acc_model:.4f}(t={thr_model:.2f}) blend={acc_blend:.4f}(t={thr_blend:.2f}) "
              f"cap={cap*100:.1f}%", flush=True)

    report['_totals_x100'] = {k: v * 100 for k, v in totals.items()}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('TOTALS', {k: round(v * 100, 3) for k, v in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
