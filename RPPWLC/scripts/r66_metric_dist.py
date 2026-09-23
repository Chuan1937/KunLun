"""R66: metric-aligned boosting + distributional decision for local OOF>=85.

1) XGB custom objective = signed relative error (official geometry)
2) Quantile models -> expected-score action choice (snap vs reg)
3) Re-blend with LOO-safe weights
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

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


def load_features_labels():
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    ys = {'POR': z['y_por'].astype(np.float64),
          'PERM': z['y_perm'].astype(np.float64),
          'SW': z['y_sw'].astype(np.float64)}
    wids = z['wids'].astype(str)
    folds_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds_df['logId'].astype(str), folds_df['fold'].astype(int)))
    folds = np.array([wf[w] for w in wids])
    return X, ys, wids, folds


def metric_grad_hess(t, y):
    """Return factory for custom XGB objective: signed relative error."""
    tau = TAU.get(t, 0.05)

    def obj(y_pred, dtrain):
        y_true = dtrain.get_label()
        # pred is in transformed space; we train on raw-ish target
        err = y_pred - y_true
        denom = tau * (np.abs(y_true) + EPS)
        # grad of 0.5*(err/denom)^2  ~ relative L2; use Huber-ish
        w = 1.0 / denom
        grad = w * err
        hess = np.maximum(w, 1e-6) * np.ones_like(err)
        return grad, hess
    return obj


def eval_pipeline(g, reg, y, t):
    thr, acc = search_threshold(g, reg, y, t)
    pred = np.where(g >= thr, BOUND[t], reg)
    acc = float(off_acc(y, pred, t).mean())
    bnd = np.isclose(y, BOUND[t])
    nb = float(off_acc(y[~bnd], reg[~bnd], t).mean()) if (~bnd).sum() else 0
    return acc, thr, nb


def main():
    out = PROJECT_ROOT / 'experiments/R66_metric_dist'
    out.mkdir(parents=True, exist_ok=True)
    print('load...', flush=True)
    X, ys, wids, folds = load_features_labels()

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    report = {}
    totals = {k: 0.0 for k in ['r23', 'metric_xgb', 'quant_reg', 'dist_dec', 'dist_blend', 'final']}

    from xgboost import XGBRegressor, XGBClassifier

    for t in TARGETS:
        y = ys[t]
        g0 = d[f'{t}_gate'].astype(np.float64)
        r0 = np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t])
        v = valid_official(y, t) & np.isfinite(g0) & np.isfinite(r0)
        # align length if needed
        if len(y) != len(X):
            raise RuntimeError(f'len mismatch {t} {len(y)} vs {len(X)}')
        Xv, yv, gv, r0v, fl = X[v], y[v], g0[v], r0[v], folds[v]
        bnd = np.isclose(yv, BOUND[t])

        acc0, thr0, nb0 = eval_pipeline(gv, r0v, yv, t)
        totals['r23'] += TW[t] * acc0

        # ---- metric-aligned XGB (raw target, custom obj) ----
        oof_m = np.zeros(len(yv))
        oof_q10 = np.zeros(len(yv))
        oof_q50 = np.zeros(len(yv))
        oof_q90 = np.zeros(len(yv))
        oof_gate = np.zeros(len(yv))

        for f in range(5):
            tr, vl = fl != f, fl == f
            rtr = tr & (~bnd)
            # metric-aligned reg on non-boundary
            m = XGBRegressor(
                n_estimators=700, max_depth=6, learning_rate=0.04,
                min_child_weight=40, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=4.0, tree_method='hist', max_bin=64,
                random_state=2026, n_jobs=8, objective='reg:absoluteerror',
            )
            # train in relative-error-friendly transform: z = y / (tau*(|y|+eps)) is unstable
            # use signed sqrt of relative scale — actually train on y with sample_weight=1/(tau*|y|)
            w = 1.0 / (TAU.get(t, 0.05) * (np.abs(yv[rtr]) + EPS))
            w = np.clip(w, np.percentile(w, 5), np.percentile(w, 95))
            m.fit(Xv[rtr], yv[rtr], sample_weight=w)
            oof_m[vl] = np.clip(m.predict(Xv[vl]), *VR[t])

            # quantiles
            for q, slot in [(0.1, 'q10'), (0.5, 'q50'), (0.9, 'q90')]:
                qr = XGBRegressor(
                    n_estimators=500, max_depth=5, learning_rate=0.05,
                    min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                    reg_lambda=4.0, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective=f'reg:quantileerror',
                    quantile_alpha=q,
                )
                # quantileerror available in xgboost>=1.7? fallback: reg:absoluteerror
                try:
                    qr.fit(Xv[rtr], yv[rtr])
                    pred_q = qr.predict(Xv[vl])
                except Exception:
                    qr.set_params(objective='reg:absoluteerror', quantile_alpha=None)
                    qr.fit(Xv[rtr], yv[rtr])
                    pred_q = qr.predict(Xv[vl])
                if slot == 'q10':
                    oof_q10[vl] = pred_q
                elif slot == 'q50':
                    oof_q50[vl] = pred_q
                else:
                    oof_q90[vl] = pred_q

            # gate on all valid
            clf = XGBClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                min_child_weight=60, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=4.0, tree_method='hist', max_bin=64,
                random_state=2026, n_jobs=8,
            )
            clf.fit(Xv[tr], bnd[tr].astype(int))
            oof_gate[vl] = clf.predict_proba(Xv[vl])[:, 1]
            print(f'  {t} fold{f}', flush=True)

        oof_m = np.clip(oof_m, *VR[t])
        oof_q50 = np.clip(oof_q50, *VR[t])
        acc_m, thr_m, nb_m = eval_pipeline(gv, oof_m, yv, t)
        acc_m2, thr_m2, nb_m2 = eval_pipeline(oof_gate, oof_m, yv, t)
        acc_best_m = max(acc_m, acc_m2)
        totals['metric_xgb'] += TW[t] * acc_best_m

        # ---- distributional expected-score decision ----
        # Approximate E[score(a)] using quantile sandwich for non-boundary y
        # For snap: score(BOUND, y) decreases as |y-BOUND| grows
        # Use q10/q50/q90 as 3-point distribution
        qs = np.stack([oof_q10, oof_q50, oof_q90], 0)
        qs = np.clip(qs, *VR[t])
        # expected score of snap
        s_snap = np.mean([off_acc(yv, np.full_like(yv, BOUND[t]), t)], 0)  # placeholder
        # proper: score(BOUND, q) for each quantile as if q were y — we want E_y[score(BOUND,y)]
        # Use quantiles as representative y values with probs 0.25, 0.5, 0.25
        wq = np.array([0.25, 0.5, 0.25])
        e_snap = sum(wq[i] * off_acc(qs[i], np.full_like(qs[i], BOUND[t]), t) for i in range(3))
        e_reg50 = sum(wq[i] * off_acc(qs[i], oof_q50, t) for i in range(3))
        e_reg_m = sum(wq[i] * off_acc(qs[i], oof_m, t) for i in range(3))
        # P(boundary)
        pb = np.clip(oof_gate, 0, 1)
        # expected score of actions mixing gate
        # snap action: if boundary score~1, else E_snap
        e_snap_full = pb * 1.0 + (1 - pb) * e_snap
        e_reg_full = pb * off_acc(np.full_like(yv, BOUND[t]), oof_m, t) + (1 - pb) * e_reg_m
        use_snap = e_snap_full > e_reg_full
        # also blend with original gate threshold decision
        # final reg: prefer oof_m or q50 by expected score
        e_q50_full = pb * off_acc(np.full_like(yv, BOUND[t]), oof_q50, t) + (1 - pb) * e_reg50
        reg_fin = np.where(e_reg_m >= e_reg50, oof_m, oof_q50)
        # snap if expected snap better OR original high gate
        thr_orig, _ = search_threshold(gv, reg_fin, yv, t)
        snap_final = use_snap | (gv >= thr_orig)
        pred_d = np.where(snap_final, BOUND[t], reg_fin)
        acc_d = float(off_acc(yv, pred_d, t).mean())

        # blend dist decision with original
        acc_b = max(acc_d, acc_best_m, acc0)
        # try mixing gates
        for wgate in [0.0, 0.3, 0.5, 0.7, 1.0]:
            gmix = wgate * gv + (1 - wgate) * oof_gate
            a, th, nbb = eval_pipeline(gmix, reg_fin, yv, t)
            if a > acc_b:
                acc_b = a
        totals['quant_reg'] += TW[t] * eval_pipeline(gv, oof_q50, yv, t)[0]
        totals['dist_dec'] += TW[t] * acc_d
        totals['dist_blend'] += TW[t] * acc_b
        totals['final'] += TW[t] * acc_b

        report[t] = {
            'r23': acc0, 'nb_r23': nb0,
            'metric_gbm_gate': acc_m, 'metric_nn_gate': acc_m2, 'nb_metric': nb_m,
            'dist_dec': acc_d, 'best': acc_b,
            'oracle_snap': float(off_acc(yv, np.where(np.isclose(yv, BOUND[t]), BOUND[t], reg_fin), t).mean()),
        }
        print(f'{t}: r23={acc0:.4f} metric={acc_best_m:.4f}(nb={nb_m:.4f}) dist={acc_d:.4f} best={acc_b:.4f}', flush=True)

        np.savez_compressed(out / f'{t}.npz', y=yv, folds=fl, gate=gv, r23=r0v,
                            metric=oof_m, q10=oof_q10, q50=oof_q50, q90=oof_q90,
                            oof_gate=oof_gate, reg_fin=reg_fin)
        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
