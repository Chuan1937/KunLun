"""E_U2: expected-official-score decoding.

Instead of a fixed gate threshold, for each point choose the prediction a that
maximises E[s(a, Y) | x], where

    Y | x = boundary value b  with prob pi(x)   (pi = gate probability)
            lognormal around the reg prediction otherwise.

Candidates a range over the boundary value and quantiles of the continuous
distribution. Evaluated on a saved OOF file against threshold snapping.

Usage:
    python scripts/utility_decode.py --oof experiments/E600A_clean_gbm/oof.npz
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')

BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
TAU = {'POR': 0.08, 'SW': 0.05}
EPS = 1e-5
QS = np.array([-2, -1.5, -1, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])


def score(a, y, t):
    """Official single-point score, broadcasting a and y."""
    if t == 'PERM':
        return np.maximum(0.0, 1.0 - np.abs(np.log10(np.maximum(a, EPS) / np.maximum(y, EPS))))
    return np.maximum(0.0, 1.0 - np.abs(a - y) / (TAU[t] * (np.abs(y) + EPS)))


def to_log(v, t, delta):
    if t == 'PERM':
        return np.log10(np.maximum(v, EPS))
    return np.log(np.maximum(v, 0.0) + delta)


def from_log(lv, t, delta):
    if t == 'PERM':
        return 10.0 ** lv
    return np.exp(lv) - delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    d = np.load(PROJECT_ROOT / args.oof)
    folds = d['folds']
    delta = {'POR': 0.01, 'SW': 1.0}
    report = {}
    pooled = {}
    for t in ['POR', 'PERM', 'SW']:
        y = d[f'{t}_y'].astype(np.float64)
        gate = d[f'{t}_gate'].astype(np.float64)
        reg = np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t])
        m = np.isfinite(y) & np.isfinite(reg) & np.isfinite(gate)
        if t == 'PERM':
            m &= y > 0
        bnd = np.isclose(y, BOUND[t]) & m
        nb = m & ~bnd

        # residual sigma in log space (non-boundary), global
        dl = delta.get(t, 1.0)
        resid = to_log(y[nb], t, dl) - to_log(reg[nb], t, dl)
        sigma = float(np.std(resid))

        # threshold snapping baseline (in-sample threshold)
        best = (0.5, -1)
        for thr in np.arange(0.005, 0.996, 0.005):
            p = reg.copy(); p[gate >= thr] = BOUND[t]
            a = score(p[m], y[m], t).mean()
            if a > best[1]:
                best = (float(thr), float(a))
        thr, thr_acc = best

        # utility decoding
        rng = np.random.default_rng(2026)
        final = reg.copy()
        idx = np.where(m)[0]
        K = len(QS)
        for s in range(0, len(idx), 20000):
            ii = idx[s:s + 20000]
            n = len(ii)
            lr = to_log(reg[ii], t, dl)                     # [n]
            A = lr[:, None] + QS[None, :] * sigma           # [n,K]
            Aorig = from_log(A, t, dl)
            # candidates: boundary value + continuous quantiles
            Aall = np.concatenate([np.full((n, 1), BOUND[t]), Aorig], axis=1)
            ys = rng.normal(lr[:, None], sigma, size=(n, args.samples))
            Yorig = from_log(ys, t, dl)
            sc = score(Aall[:, :, None], Yorig[:, None, :], t)     # [n,K+1,M]
            U_cont = sc.mean(axis=2)                                # [n,K+1]
            U_b = score(Aall, BOUND[t], t)                          # [n,K+1]
            pi = gate[ii][:, None]
            U = pi * U_b + (1 - pi) * U_cont
            final[ii] = Aall[np.arange(n), np.argmax(U, axis=1)]
        final = np.clip(final, *VR[t])
        util_acc = float(score(final[m], y[m], t).mean())
        report[t] = {'sigma_log': sigma, 'threshold': thr, 'threshold_acc': thr_acc,
                     'utility_acc': util_acc,
                     'gain': util_acc - thr_acc,
                     'nonb_thr': float(score(reg[nb], y[nb], t).mean()) if False else None}
        pooled[t] = util_acc
        print(f"{t}: sigma={sigma:.4f} threshold={thr:.3f} acc={thr_acc:.4f} "
              f"utility_acc={util_acc:.4f} gain={util_acc-thr_acc:+.4f}")

    total_thr = sum(TW[t] * report[t]['threshold_acc'] for t in pooled) * 100
    total_util = sum(TW[t] * pooled[t] for t in pooled) * 100
    print(f"\npooled official: threshold={total_thr:.3f}  utility={total_util:.3f}  "
          f"gain={total_util-total_thr:+.3f}")
    if args.out:
        out = PROJECT_ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        json.dump(report, open(out / 'utility.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
