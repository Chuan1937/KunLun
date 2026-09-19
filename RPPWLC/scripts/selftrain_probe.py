"""R42: transductive self-training probe (LightGBM) per target.

For each fold: train a regressor on the other folds' non-boundary points, then
pseudo-label the held-out fold's *inputs* (using its own predictions filtered by
the gate) and retrain. Evaluate gated official accuracy before/after with the
frozen gate -- a fair simulation of self-training on the unlabeled test wells.

Usage:
    python scripts/selftrain_probe.py --targets POR,PERM,SW
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')
import lightgbm as lgb
from gbm_honest import BOUND, VR, TARGETS, clean_target
from oof_common import off_acc, search_threshold


def get_X():
    z = np.load('/tmp/opencode/gate_X.npz', allow_pickle=True)
    return z['X'], {t: z[f'y_{t}'] for t in TARGETS}, z['folds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='POR,PERM,SW')
    ap.add_argument('--pw', type=float, default=0.3, help='pseudo-label weight')
    ap.add_argument('--out', default='experiments/R42_selftrain')
    args = ap.parse_args()
    X, y, folds = get_X()
    ref = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    out = PROJECT_ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    res = {}
    for t in args.targets.split(','):
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        gate = ref[f'{t}_gate'].astype(float)
        if t == 'PERM':
            fwd = lambda z: np.log10(np.maximum(z, 1e-5)); inv = lambda z: 10.0 ** z
        else:
            d = 0.01 if t == 'POR' else 1.0
            fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
            inv = lambda z, d=d: np.exp(z) - d

        def gated(reg):
            ths = []
            for f in np.unique(folds):
                fit = valid & (folds != f)
                ths.append(search_threshold(gate[fit], np.clip(reg[fit], *VR[t]), v[fit], t, step=0.02)[0])
            thr = np.median(ths)
            p = np.where(gate >= thr, BOUND[t], np.clip(reg, *VR[t]))
            return float(off_acc(v[valid], p[valid], t).mean())

        base_oof = np.full(len(X), np.nan); st_oof = np.full(len(X), np.nan)
        for f in np.unique(folds):
            tr = (folds != f) & valid & (~bnd); vl = (folds == f) & valid
            m = lgb.LGBMRegressor(objective='l1', n_estimators=800, learning_rate=0.05,
                                  num_leaves=63, min_child_samples=40, subsample=0.8,
                                  colsample_bytree=0.8, n_jobs=-1, verbose=-1)
            m.fit(X[tr], fwd(v[tr]))
            base_oof[vl] = np.clip(inv(m.predict(X[vl])), *VR[t])
            # pseudo-label held-out fold inputs where the gate strongly says non-boundary
            cand = vl & (gate < 0.05)
            if cand.sum() > 50:
                pl = np.clip(inv(m.predict(X[cand])), *VR[t])
                pl = pl[(pl > VR[t][0] + 1e-6) & (pl < VR[t][1])]
                idx = np.where(cand)[0]
                idx = idx[(np.clip(inv(m.predict(X[cand])), *VR[t]) > VR[t][0] + 1e-6) &
                          (np.clip(inv(m.predict(X[cand])), *VR[t]) < VR[t][1])]
                Xa = np.vstack([X[tr], X[idx]]); ya = np.concatenate([fwd(v[tr]), fwd(np.clip(inv(m.predict(X[idx])), *VR[t]))])
                wa = np.concatenate([np.ones(tr.sum()), np.full(len(idx), args.pw)])
                m2 = lgb.LGBMRegressor(objective='l1', n_estimators=800, learning_rate=0.05,
                                       num_leaves=63, min_child_samples=40, subsample=0.8,
                                       colsample_bytree=0.8, n_jobs=-1, verbose=-1)
                m2.fit(Xa, ya, sample_weight=wa)
                st_oof[vl] = np.clip(inv(m2.predict(X[vl])), *VR[t])
            else:
                st_oof[vl] = base_oof[vl]
        a0, a1 = gated(base_oof), gated(st_oof)
        res[t] = {'base': a0, 'selftrain': a1, 'delta': a1 - a0}
        np.savez_compressed(out / f'{t}_selftrain.npz', logId=ref['logId'], base=base_oof, st=st_oof)
        print(f"[{t}] base={a0:.4f} selftrain={a1:.4f} delta={a1-a0:+.4f}", flush=True)
    json.dump(res, open(out / 'metrics.json', 'w'), indent=2, default=float)


if __name__ == '__main__':
    main()
