"""R77: synthetic well generation + augmentation for f2 POR/SW toward local 85.

Generates physically-consistent (phi, perm, SW, curves) with noise matched to
train marginals, then trains XGB/GPU on real+synthetic f2 points.
"""
import json
import sys
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, off_acc, valid_official, search_threshold, TW


def make_synthetic(n, rng, stats):
    """Physics-ish synthetic samples in feature space similar to longctx subset."""
    # latent
    lith = rng.choice(3, size=n, p=[0.4, 0.35, 0.25])  # 0 sand, 1 shale, 2 carb
    phi = np.clip(rng.normal(12, 5, n) + lith * 2 - 2, 0.5, 28)
    # censored tight
    tight = rng.random(n) < 0.15
    phi_true = phi.copy()
    phi[tight] = 0.1
    # perm: ~ phi^3 / S
    logk = 2.5 * np.log(np.maximum(phi, 0.2) + 0.1) + rng.normal(0, 0.8, n) - 3
    perm = np.clip(10 ** logk, 0.001, 500)
    perm[tight] = 0.01
    # SW from pseudo-Archie
    Rt = np.exp(rng.normal(3.0, 1.2, n) - 0.05 * (phi - 10))
    sw = np.clip(80 + 15 * np.log1p(np.maximum(10 - phi, 0)) - 8 * np.log1p(Rt) + rng.normal(0, 12, n), 1, 99.8)
    sw[tight] = 99.9
    # curves linked to phi/lith
    GR = 40 + 25 * lith + rng.normal(0, 10, n) + 2 * (10 - phi)
    DEN = 2.65 - 0.0165 * phi + 0.05 * lith + rng.normal(0, 0.03, n)
    CNL = phi + 5 * (lith == 1) + rng.normal(0, 2, n)
    AC = 180 + 4 * phi + rng.normal(0, 15, n)
    PE = 2 + 1.5 * (lith == 2) + 0.8 * (lith == 1) + rng.normal(0, 0.3, n)
    log_RT = np.log(np.maximum(Rt, 1e-3))
    log_RXO = log_RT + rng.normal(0, 0.3, n)
    RT_RXO_ratio = log_RT - log_RXO
    phiN = np.clip(CNL, 0, 30)
    phiD = np.clip((2.65 - DEN) / 1.65 * 100, 0, 40)
    # assemble feature vector matching a compact schema
    F = np.column_stack([
        GR, DEN, CNL, AC, PE, log_RT, log_RXO, RT_RXO_ratio,
        phiN, phiD, phiD - phiN,
        np.full(n, 1.0),  # facies2 flag
    ]).astype(np.float32)
    y = {'POR': phi.astype(np.float64), 'PERM': perm.astype(np.float64), 'SW': sw.astype(np.float64)}
    return F, y


def real_compact(X, cols, r0_por, r0_sw, r0_perm, fa):
    """Match synthetic feature schema from longctx."""
    def col(name):
        return X[:, cols.index(name)] if name in cols else np.zeros(len(X), np.float32)
    phiN = col('phiN') * (100 if np.nanmax(col('phiN')) < 1.5 else 1)
    phiD = col('phiD_265') * (100 if np.nanmax(col('phiD_265')) < 1.5 else 1)
    return np.column_stack([
        col('GR'), col('DEN'), col('CNL'), col('AC'), col('PE'),
        col('log_RT'), col('log_RXO'), col('RT_RXO_ratio'),
        phiN, phiD, phiD - phiN,
        (fa == 2).astype(np.float32),
    ]).astype(np.float32)


def eval_nb(y, pred, t, mask):
    return float(off_acc(y[mask], pred[mask], t).mean())


def main():
    out = PROJECT_ROOT / 'experiments/R77_synth_aug'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(2026)

    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    cols = list(z['feat_cols'])
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    y_por = d['POR_y'].astype(np.float64)
    y_sw = d['SW_y'].astype(np.float64)
    y_perm = d['PERM_y'].astype(np.float64)
    r_por = np.clip(d['POR_reg'].astype(np.float64), *VR['POR'])
    r_sw = np.clip(d['SW_reg'].astype(np.float64), *VR['SW'])
    r_perm = np.clip(d['PERM_reg'].astype(np.float64), *VR['PERM'])

    bnd_por = np.isclose(y_por, BOUND['POR'])
    bnd_sw = np.isclose(y_sw, BOUND['SW'])
    facies = np.full(len(y_por), 2, np.int32)
    facies[bnd_por] = 0
    facies[bnd_sw & (~bnd_por)] = 1

    v = valid_official(y_por, 'POR') & np.isfinite(r_por)
    Xr = real_compact(X[v], cols, r_por[v], r_sw[v], r_perm[v], facies[v])
    fl = folds[v]
    fa = facies[v]
    report = {}

    for t, y, r0 in [('POR', y_por[v], r_por[v]), ('SW', y_sw[v], r_sw[v])]:
        bnd = np.isclose(y, BOUND[t])
        train_m = (fa == 2) & (~bnd) & np.isfinite(y)
        if t == 'POR':
            train_m |= (fa == 1) & (~bnd)
        m2 = (fa == 2) & (~bnd)

        # synthetic
        Xs, ys = make_synthetic(80000, rng, None)
        sy = ys[t]

        oof = np.zeros(len(y))
        oof_aug = np.zeros(len(y))
        for f in range(5):
            tr = train_m & (fl != f)
            vl = (fl == f) & m2
            if tr.sum() < 100:
                continue
            # real-only
            m = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.04,
                             min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                             reg_lambda=5, tree_method='hist', max_bin=64, n_jobs=8,
                             objective='reg:absoluteerror', random_state=f)
            m.fit(Xr[tr], y[tr])
            oof[vl] = np.clip(m.predict(Xr[vl]), *VR[t])
            # real + synthetic
            Xa = np.vstack([Xr[tr], Xs])
            ya = np.concatenate([y[tr], sy])
            m2m = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.04,
                               min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                               reg_lambda=5, tree_method='hist', max_bin=64, n_jobs=8,
                               objective='reg:absoluteerror', random_state=f)
            m2m.fit(Xa, ya)
            oof_aug[vl] = np.clip(m2m.predict(Xr[vl]), *VR[t])
            print(f'{t} fold{f}', flush=True)

        nb0 = eval_nb(y, r0, t, m2)
        nb1 = eval_nb(y, oof, t, m2)
        nb2 = eval_nb(y, oof_aug, t, m2)
        print(f'{t}: r23={nb0:.4f} xgb={nb1:.4f} +synth={nb2:.4f}', flush=True)
        best_w, best_nb = 1.0, nb0
        for w in [0.0, 0.3, 0.5, 0.7]:
            pred = np.clip(w * r0 + (1 - w) * oof_aug, *VR[t])
            nb = eval_nb(y, pred, t, m2)
            print(f'  w_r0={w}: {nb:.4f}', flush=True)
            if nb > best_nb:
                best_nb, best_w = nb, w
        report[t] = {'nb_r23': nb0, 'nb_xgb': nb1, 'nb_synth': nb2,
                     'nb_best': best_nb, 'best_w': best_w}

    # facies_hard total
    snap0 = fa == 0
    snap_sw = fa <= 1
    # rebuild best regs
    # use best blend for POR/SW
    # (recompute quickly with stored oof_aug - simplified: use report nb only)
    report['note'] = 'synthetic compact-schema experiment'
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
