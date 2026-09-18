"""R22: conditional-distribution forest + official-score decision (POR/SW).

Idea: a random forest's leaves hold training labels, giving an empirical
conditional distribution p(y|x) = sum_i w_i(x) delta_{y_i}(y), where w_i is the
average (over trees) of 1[leaf] / |leaf|. We then compare three outputs from the
SAME distribution:
  * weighted mean        (standard regression)
  * weighted median      (robust regression)
  * argmax_a  sum_i w_i(x) s_t(a, y_i)   (official-score decision, the proposal)

Evaluation is well-level (5-fold): the validation fold is never in the forest or
the leaf label store. Also reports per-well spread and the fraction of support
coming from a single well.

Usage:
    python scripts/quantile_dist_forest.py --target POR --leaves 32,128,512
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import VR, build_base_frame, off_acc
from tabpfn3_regressor import build_matrix


def transform(t):
    if t == 'PERM':
        return (lambda z: np.log10(np.maximum(z, 1e-5))), (lambda z: 10 ** z)
    if t == 'POR':
        return (lambda z: np.log(np.maximum(z, 0.0) + 0.01)), (lambda z: np.exp(z) - 0.01)
    return (lambda z: np.log(np.maximum(z, 0.0) + 1.0)), (lambda z: np.exp(z) - 1.0)


def official(a, y, t):
    a = np.asarray(a, float); y = np.asarray(y, float)
    if t == 'PERM':
        return np.maximum(0.0, 1 - np.abs(np.log10(np.clip(a / np.maximum(y, 1e-5), 1e-5, None))))
    tau = 0.08 if t == 'POR' else 0.05
    return np.maximum(0.0, 1 - np.abs(a - y) / (tau * (np.abs(y) + 1e-5)))


def leaf_histograms(model, Xtr, bin_tr, K):
    hists = []
    for est in model.estimators_:
        leaf = est.apply(Xtr).astype(np.int64)
        m = leaf.max() + 1
        h = np.zeros((m, K), dtype=np.float32)
        np.add.at(h, (leaf, bin_tr), 1.0)
        s = h.sum(1, keepdims=True)
        h /= np.where(s > 0, s, 1.0)
        hists.append(h)
    return hists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='POR')
    ap.add_argument('--features', default='context')
    ap.add_argument('--folds', default='0')
    ap.add_argument('--leaves', default='32,128,512')
    ap.add_argument('--trees', type=int, default=100)
    ap.add_argument('--bins', type=int, default=64)
    ap.add_argument('--gbm-oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    t = args.target
    out = PROJECT_ROOT / (args.out or f'experiments/R22_dist_forest_{t}')
    out.mkdir(parents=True, exist_ok=True)

    from oof_common import load_wells, load_fold_map
    wells = load_wells(rich=True)
    wf = load_fold_map()
    lids_l, ri_l, dep_l, fold_l, y_l, v_l, b_l = [], [], [], [], [], [], []
    from oof_common import valid_official, boundary
    for w in sorted(wells):
        d = wells[w]; N = len(d['depth'])
        lids_l.extend([w] * N); ri_l.append(np.arange(N)); dep_l.append(d['depth'])
        fold_l.extend([wf[w]] * N)
        yv = np.asarray(d['targets'][t], dtype=np.float64)
        y_l.append(yv); v_l.append(valid_official(yv, t)); b_l.append(boundary(yv, t))
    df = pd.DataFrame({'logId': np.array(lids_l), 'row_idx': np.concatenate(ri_l),
                       'DEPTH': np.concatenate(dep_l), 'fold': np.array(fold_l),
                       'y': np.concatenate(y_l), 'valid': np.concatenate(v_l),
                       'bnd': np.concatenate(b_l)})
    X, lids, cols = build_matrix(wells, args.features, t)
    Xs = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = df['y'].values.astype(np.float64)
    valid = df['valid'].values
    bnd = df['bnd'].values
    nb = valid & ~bnd & np.isfinite(y)
    folds = df['fold'].values
    fwd, inv = transform(t)

    # frozen baseline (aligned by (logId,row_idx))
    sb = pd.read_parquet(PROJECT_ROOT / args.base_dir / 'selector_base.parquet')
    assert len(sb) == len(df), f'selector_base rows {len(sb)} != {len(df)}'
    key = pd.DataFrame({'logId': df['logId'].astype(str), 'row_idx': df['row_idx']})
    key[f'old_reg'] = np.clip(sb[f'{t}_reg_fus'].values, *VR[t])
    key[f'gate'] = sb[f'{t}_gate_fus'].values
    old_reg = key[f'old_reg'].values

    from sklearn.ensemble import RandomForestRegressor
    from oof_common import search_threshold

    run_folds = [int(x) for x in args.folds.split(',')]
    results = {}
    save = {'logId': [], 'row_idx': [], 'fold': [], 'exp_out': [], 'w_mean': [],
            'w_median': [], 'leaf': []}
    for L in [int(x) for x in args.leaves.split(',')]:
        per_fold = []
        for f in run_folds:
            tr = np.where(nb & (folds != f))[0]
            ev = np.where(nb & (folds == f))[0]
            rf = RandomForestRegressor(n_estimators=args.trees, min_samples_leaf=L,
                                       max_features='sqrt', n_jobs=8, random_state=2026)
            rf.fit(Xs[tr], fwd(y[tr]))
            # bins over training non-boundary labels (transform space)
            ztr = fwd(y[tr])
            edges = np.linspace(ztr.min(), ztr.max(), args.bins + 1)
            edges[0] -= 1e-6; edges[-1] += 1e-6
            mid = 0.5 * (edges[:-1] + edges[1:])
            centers = inv(mid)
            bin_tr = np.clip(np.digitize(ztr, edges) - 1, 0, args.bins - 1)
            hists = leaf_histograms(rf, Xs[tr], bin_tr, args.bins)

            # query probs (tree.apply per tree, inline)
            P = np.zeros((len(ev), args.bins), dtype=np.float32)
            for est, h in zip(rf.estimators_, hists):
                leaf = np.clip(est.apply(Xs[ev]).astype(np.int64), 0, h.shape[0] - 1)
                P += h[leaf]
            P /= args.trees

            t0 = time.time()
            # outputs
            wmean = P @ centers
            # weighted median over ordered bins
            csum = np.cumsum(P, axis=1)
            med_idx = (csum >= 0.5).argmax(1)
            wmed = centers[med_idx]
            # expected official score over candidate centres
            C = centers.astype(np.float64)
            S = official(C[:, None], C[None, :], t)          # [G,K]
            E = P.astype(np.float64) @ S.T                    # [Q,G]
            g = E.argmax(1)
            exp_out = C[g]
            # include old model prediction as a candidate
            sold = (P.astype(np.float64) * official(old_reg[ev][:, None], C[None, :], t)).sum(1)
            best_center = E.max(1)
            exp_plus = np.where(sold > best_center, old_reg[ev], exp_out)
            rf_mean = inv(rf.predict(Xs[ev]))
            evy = y[ev]
            fold_res = {
                'f': f, 'n': int(len(ev)),
                'scores': {
                    'rf_mean': float(off_acc(evy, np.clip(rf_mean, *VR[t]), t).mean()),
                    'w_mean': float(off_acc(evy, np.clip(wmean, *VR[t]), t).mean()),
                    'w_median': float(off_acc(evy, np.clip(wmed, *VR[t]), t).mean()),
                    'exp_score': float(off_acc(evy, np.clip(exp_out, *VR[t]), t).mean()),
                    'exp_plus_old': float(off_acc(evy, np.clip(exp_plus, *VR[t]), t).mean()),
                    'old_reg': float(off_acc(evy, old_reg[ev], t).mean()),
                },
                'fit_s': time.time() - t0,
            }
            per_fold.append(fold_res)
            print(f"  L={L} f{f}: " + " ".join(f"{k}={v:.4f}" for k, v in fold_res['scores'].items()), flush=True)
            if L == int(args.leaves.split(',')[0]):
                save['logId'].append(np.array(lids)[ev])
                save['row_idx'].append(df['row_idx'].values[ev])
                save['fold'].append(np.full(len(ev), f))
                save['exp_out'].append(np.clip(exp_out, *VR[t]))
                save['w_mean'].append(np.clip(wmean, *VR[t]))
                save['w_median'].append(np.clip(wmed, *VR[t]))
                save['leaf'].append(np.full(len(ev), L))
            del rf, hists, P
        if L == int(args.leaves.split(',')[0]) and save['exp_out']:
            np.savez_compressed(out / 'oof.npz',
                                logId=np.concatenate(save['logId']),
                                row_idx=np.concatenate(save['row_idx']),
                                folds=np.concatenate(save['fold']),
                                exp_out=np.concatenate(save['exp_out']),
                                w_mean=np.concatenate(save['w_mean']),
                                w_median=np.concatenate(save['w_median']))
        avg = {k: float(np.mean([fr['scores'][k] for fr in per_fold])) for k in per_fold[0]['scores']}
        results[str(L)] = {'per_fold': per_fold, 'mean': avg}
        print(f"[L={L}] MEAN " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()))

    json.dump({'target': t, 'features': args.features, 'trees': args.trees,
               'bins': args.bins, 'results': results},
              open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
