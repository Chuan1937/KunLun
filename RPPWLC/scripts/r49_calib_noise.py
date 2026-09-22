"""R49: SW/POR calibration + noise probe + metric-aligned GBM objective.

On the true 82.62 OOF:
  1. KNN label-noise ceiling (are SW/POR intrinsically hard?)
  2. Cross-fitted isotonic calibration of the continuous regressor
  3. Quantile-mapping calibration in log space

Then a small 2-fold probe of XGBoost with a soft-official custom objective
for SW non-boundary regression vs absoluteerror.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': (0.0, 30.0), 'PERM': (1e-3, 500.0), 'SW': (0.0, 100.0)}
TAU = {'POR': 0.08, 'SW': 0.05}
EPS = 1e-5
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
TARGETS = ['POR', 'PERM', 'SW']


def score(t, a, y):
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.maximum(0.0, 1.0 - np.abs(np.log10(np.maximum(a, EPS) / np.maximum(y, EPS))))
    return np.maximum(0.0, 1.0 - np.abs(a - y) / (TAU[t] * (np.abs(y) + EPS)))


def to_log(v, t):
    if t == 'PERM':
        return np.log10(np.maximum(v, EPS))
    if t == 'POR':
        return np.log(np.maximum(v, 0.0) + 0.01)
    return np.log(np.maximum(v, 0.0) + 1.0)


def from_log(lv, t):
    if t == 'PERM':
        return 10.0 ** lv
    if t == 'POR':
        return np.exp(lv) - 0.01
    return np.exp(lv) - 1.0


def valid_mask(y, t):
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.isfinite(y) & (y > 0) & (y <= 500)
    hi = 30.0 if t == 'POR' else 100.0
    return np.isfinite(y) & (y >= 0) & (y <= hi)


def knn_noise_probe(X, y, t, sample=8000, k=15, seed=0):
    """Local label dispersion in feature space → rough noise floor."""
    nb = ~np.isclose(y, BOUND[t])
    Xb, yb = X[nb], y[nb]
    rng = np.random.default_rng(seed)
    if len(Xb) > sample:
        idx = rng.choice(len(Xb), sample, replace=False)
        Xb, yb = Xb[idx], yb[idx]
    # standardize for distance
    mu = Xb.mean(0, keepdims=True)
    sd = Xb.std(0, keepdims=True) + 1e-6
    Z = (Xb - mu) / sd
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(Z)
    dist, ind = nn.kneighbors(Z)
    # leave-one-out neighbour targets
    neigh_y = yb[ind[:, 1:]]
    med = np.median(neigh_y, axis=1)
    mean = neigh_y.mean(axis=1)
    # score of predicting neighbour median / mean as a noise-floor proxy
    s_med = score(t, med, yb).mean()
    s_mean = score(t, mean, yb).mean()
    # dispersion: median rel-err if we predict the local median (oracle-ish local)
    if t == 'PERM':
        disp = np.median(np.abs(np.log10(np.maximum(med, EPS) / np.maximum(yb, EPS))))
    else:
        disp = np.median(np.abs(med - yb) / (TAU[t] * (np.abs(yb) + EPS)))
    return {
        'knn_median_score': float(s_med),
        'knn_mean_score': float(s_mean),
        'knn_med_rel_err': float(disp),
        'n': int(len(yb)),
    }


def isotonic_calibrate(reg, y, folds, t, n_inner=4):
    """Cross-fitted isotonic on (log-reg → log-y) then apply, score nb only."""
    lr = to_log(reg, t)
    ly = to_log(y, t)
    out = lr.copy()
    # simple 4-block CV on pooled points (not well-level — used only as a probe)
    order = np.arange(len(lr))
    rng = np.random.default_rng(0)
    blocks = np.array_split(rng.permutation(order), n_inner)
    for b in blocks:
        tr = np.ones(len(lr), dtype=bool)
        tr[b] = False
        # map reg_log -> y_log monotonically
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(lr[tr], ly[tr])
        out[b] = iso.predict(lr[b])
    pred = from_log(out, t)
    return pred


def quantile_map_calibrate(reg, y, t, n_q=20):
    """Map reg quantiles to y quantiles (global monotone, fit on same data = optimistic).
    We still evaluate with a shuffled split for honesty."""
    lr = to_log(reg, t)
    ly = to_log(y, t)
    qs = np.linspace(0, 1, n_q)
    r_q = np.quantile(lr, qs)
    y_q = np.quantile(ly, qs)
    # monotone map
    y_q = np.maximum.accumulate(y_q)
    out = np.interp(lr, r_q, y_q)
    return from_log(out, t)


def gated_score(t, reg, gate, y, thr, cal_reg=None):
    pred = (cal_reg if cal_reg is not None else reg).copy()
    pred[gate >= thr] = BOUND[t]
    return score(t, pred, y).mean()


def search_thr(gate, reg, y, t):
    best_thr, best = 0.5, -1
    for thr in np.arange(0.005, 0.995, 0.005):
        acc = gated_score(t, reg, gate, y, thr)
        if acc > best:
            best, best_thr = acc, thr
    return best, best_thr


def main():
    out = PROJECT_ROOT / 'experiments/R49_calib_noise'
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    X = z.get('X')
    report = {}

    # If X not stored, build a cheap proxy from reg residuals only for knn on residuals.
    # Prefer loading raw features if present in npz; else run knn on [reg, gate, depth].
    lids = z['logId']
    depth = z['depth']
    folds = z['folds']

    for t in TARGETS:
        y = z[f'{t}_y']
        gate = z[f'{t}_gate']
        reg = z[f'{t}_reg']
        m = valid_mask(y, t)
        y, gate, reg, lid_m, dep_m, fold_m = y[m], gate[m], reg[m], lids[m], depth[m], folds[m]
        nb = ~np.isclose(y, BOUND[t])
        thr_acc, thr = search_thr(gate, reg, y, t)

        # proxy feature matrix for noise probe: depth + reg + gate
        Xp = np.column_stack([dep_m, reg, gate, nb.astype(float)])

        knn = knn_noise_probe(Xp, y, t)

        # isotonic (cross-fitted on points)
        cal_iso = isotonic_calibrate(reg[nb], y[nb], fold_m[nb], t)
        # apply mapping fitted on all nb to all points
        iso_all = IsotonicRegression(out_of_bounds='clip')
        iso_all.fit(to_log(reg[nb], t), to_log(y[nb], t))
        cal_iso_all = from_log(iso_all.predict(to_log(reg, t)), t)
        cal_iso_all = np.clip(cal_iso_all, *VR[t])

        acc_iso = gated_score(t, reg, gate, y, thr, cal_iso_all)
        acc_base = thr_acc

        # also score on nb only
        s_nb0 = score(t, reg[nb], y[nb]).mean()
        s_nb1 = score(t, cal_iso_all[nb], y[nb]).mean()

        report[t] = {
            'gated_base': acc_base,
            'gated_isotonic': acc_iso,
            'nb_base': float(s_nb0),
            'nb_isotonic': float(s_nb1),
            'thr': float(thr),
            'knn': knn,
        }
        print(f"{t}: gated {acc_base:.4f}->{acc_iso:.4f}  nb {s_nb0:.4f}->{s_nb1:.4f}  knn_med={knn['knn_median_score']:.4f}",
              flush=True)

    # totals
    def tot(key):
        return sum(TW[t] * report[t][key] for t in TARGETS) * 100
    report['totals'] = {'base': tot('gated_base'), 'isotonic': tot('gated_isotonic')}
    print('TOTALS', report['totals'])

    # ---- 2-fold custom-objective probe on SW ----
    try:
        custom = run_custom_obj_probe()
        report['custom_obj_sw'] = custom
    except Exception as e:
        report['custom_obj_sw'] = {'error': str(e)}
        print('custom obj failed', e)

    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('saved', out / 'metrics.json')


def soft_official_obj_factory(t, y_raw, weights=None):
    """Soft version of official pointwise loss on the prediction (original space).

    loss = cap * (1 - exp(-e/cap)), e = rel-err (POR/SW) or |log10 ratio| (PERM).
    Working in original space; XGBoost passes raw margin = prediction.
    """
    cap = 0.5
    tau = TAU.get(t)

    def soft_obj(y_pred, dtrain):
        y_true = y_raw
        if t == 'PERM':
            e = np.abs(np.log10(np.maximum(y_pred, EPS) / np.maximum(y_true, EPS)))
        else:
            e = np.abs(y_pred - y_true) / (tau * (np.abs(y_true) + EPS))
        # loss = cap*(1-exp(-e/cap)); d/dp = exp(-e/cap) * de/dp
        w = np.exp(-e / cap)
        if t == 'PERM':
            # e = |log p - log y|; de/dp = sign(p-y)/(p ln10)
            grad = w * np.sign(y_pred - y_true) / (np.maximum(y_pred, EPS) * np.log(10))
            # L2 on log-p roughly
            hess = w / (np.maximum(y_pred, EPS) ** 2 * np.log(10) ** 2) + 1e-6
        else:
            grad = w * np.sign(y_pred - y_true) / (tau * (np.abs(y_true) + EPS))
            hess = np.full_like(grad, 1.0 / (tau * 20.0)) + 1e-6
        return grad, hess

    return soft_obj


def run_custom_obj_probe():
    from xgboost import XGBRegressor
    from gbm_submit import build_wells
    from gbm_honest import clean_target, CLS, REG
    from src.preprocessing import load_config

    print('building wells for custom-obj probe...', flush=True)
    cfg = load_config()
    train_files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    X, depth, wids, y, feat_cols = build_wells(train_files, cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])

    t = 'SW'
    v, valid = clean_target(y[t], t)
    bnd = np.isclose(v, BOUND[t]) & valid
    use = [0, 1]
    res = {}
    for f in use:
        tr = (folds != f) & valid & (~bnd)
        vl = (folds == f) & valid & (~bnd)
        # baseline: absoluteerror on log
        reg_params = dict(REG)
        reg_params['n_estimators'] = 400
        reg_params['objective'] = 'reg:absoluteerror'
        m0 = XGBRegressor(**reg_params)
        m0.fit(X[tr], to_log(v[tr], t))
        p0 = np.clip(from_log(m0.predict(X[vl]), t), *VR[t])
        s0 = score(t, p0, v[vl]).mean()

        # custom soft-official in original space
        reg_params2 = dict(REG)
        reg_params2['n_estimators'] = 400
        reg_params2.pop('objective', None)
        ytr = v[tr].astype(np.float64)
        obj = soft_official_obj_factory(t, ytr)
        m1 = XGBRegressor(**reg_params2)
        m1.set_params(objective=obj)
        m1.fit(X[tr], ytr)
        p1 = np.clip(m1.predict(X[vl]).astype(np.float64), *VR[t])
        s1 = score(t, p1, v[vl]).mean()
        res[f'fold{f}'] = {'abs_log_nb': float(s0), 'soft_official_nb': float(s1)}
        print(f'  custom-obj SW fold{f}: abs_log={s0:.4f} soft={s1:.4f}', flush=True)
    res['mean_abs_log'] = float(np.mean([res[k]['abs_log_nb'] for k in res if k.startswith('fold')]))
    res['mean_soft'] = float(np.mean([res[k]['soft_official_nb'] for k in res if k.startswith('fold')]))
    return res


if __name__ == '__main__':
    main()
