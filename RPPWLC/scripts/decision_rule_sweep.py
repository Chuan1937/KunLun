"""Metric-aligned decoding on GBM OOF.

Compares:
  A. global gate threshold snap (current)
  B. distance-aware threshold: snap only if gate >= thr(|reg-B| bin)
  C. expected-official-score decoding with (pi, reg, log-sigma)

Writes experiments/R48_decision/metrics.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': (0.0, 30.0), 'PERM': (1e-3, 500.0), 'SW': (0.0, 100.0)}
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
TAU = {'POR': 0.08, 'SW': 0.05}
EPS = 1e-5
TARGETS = ['POR', 'PERM', 'SW']


def score(t, a, y):
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.maximum(0.0, 1.0 - np.abs(np.log10(np.maximum(a, EPS) / np.maximum(y, EPS))))
    return np.maximum(0.0, 1.0 - np.abs(a - y) / (TAU[t] * (np.abs(y) + EPS)))


def valid_mask(y, t):
    y = np.asarray(y, dtype=np.float64)
    if t == 'PERM':
        return np.isfinite(y) & (y > 0) & (y <= 500)
    hi = 30.0 if t == 'POR' else 100.0
    return np.isfinite(y) & (y >= 0) & (y <= hi)


def search_global_thr(gate, reg, y, t):
    best_thr, best = 0.5, -1.0
    B = BOUND[t]
    for thr in np.arange(0.005, 0.995, 0.005):
        pred = reg.copy()
        pred[gate >= thr] = B
        acc = score(t, pred, y).mean()
        if acc > best:
            best, best_thr = acc, thr
    for thr in np.arange(max(0.005, best_thr - 0.03), min(0.995, best_thr + 0.03), 0.001):
        pred = reg.copy()
        pred[gate >= thr] = B
        acc = score(t, pred, y).mean()
        if acc > best:
            best, best_thr = acc, thr
    return float(best_thr), float(best)


def distance_aware_decode(gate, reg, y, t, n_bins=8):
    """Threshold as a function of score(reg, B) bins — the cheap 2D rule."""
    B = BOUND[t]
    s_reg_B = score(t, reg, np.full_like(reg, B))
    # bins on s_reg_B in [0,1]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_id = np.clip(np.digitize(s_reg_B, edges) - 1, 0, n_bins - 1)
    thr_map = {}
    pred = reg.copy()
    for b in range(n_bins):
        m = bin_id == b
        if m.sum() < 200:
            thr_map[b] = 0.5
            continue
        thr, _ = search_global_thr(gate[m], reg[m], y[m], t)
        thr_map[b] = thr
        pred[m & (gate >= thr)] = B
    acc = score(t, pred, y).mean()
    return acc, thr_map, pred


def exp_score_decode(gate, reg, y, t, n_sig=7, n_q=9):
    """Choose a in {B, quantiles of lognormal(reg, sigma)} maximizing E[s(a,Y)]."""
    B = BOUND[t]
    # log-space residual scale on points where we keep reg (proxy)
    if t == 'PERM':
        z = np.log10(np.maximum(reg, EPS))
        zy = np.log10(np.maximum(y, EPS))
        delta = 0.0
    elif t == 'POR':
        z = np.log(np.maximum(reg, 0) + 0.01)
        zy = np.log(np.maximum(y, 0) + 0.01)
        delta = 0.01
    else:
        z = np.log(np.maximum(reg, 0) + 1.0)
        zy = np.log(np.maximum(y, 0) + 1.0)
        delta = 1.0
    # rough sigma from residual spread (use MAD to be robust)
    resid = z - zy
    sigma = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-3

    qs = np.linspace(0.05, 0.95, n_q)
    from scipy.stats import norm
    zq = z[:, None] + (sigma * norm.ppf(qs)[None, :])
    if t == 'PERM':
        cands = np.concatenate([np.full((len(reg), 1), B), 10 ** zq], axis=1)
    elif t == 'POR':
        cands = np.concatenate([np.full((len(reg), 1), B), np.exp(zq) - delta], axis=1)
    else:
        cands = np.concatenate([np.full((len(reg), 1), B), np.exp(zq) - delta], axis=1)
    cands = np.clip(cands, VR[t][0], VR[t][1])

    # Y | x = B w.p. pi, else lognormal around reg
    # E[s(a,Y)] = pi*s(a,B) + (1-pi)*E_q[s(a, y_q)]
    pi = gate
    # sample-based expectation over quantiles of the continuous part
    s_to_B = score(t, cands, np.full_like(cands, B))  # (n, n_cand)
    # continuous expectation: treat quantile samples as equiprobable
    y_q = np.clip(cands[:, 1:], VR[t][0], VR[t][1])  # (n, n_q)
    s_to_q = score(t, cands[:, :, None], y_q[:, None, :]).mean(axis=2)  # (n, n_cand)
    exp_s = pi[:, None] * s_to_B + (1 - pi)[:, None] * s_to_q
    best = np.argmax(exp_s, axis=1)
    pred = cands[np.arange(len(reg)), best]
    acc = score(t, pred, y).mean()
    return acc, pred, float(sigma)


def loo_total(accs):
    return sum(TW[t] * accs[t] for t in TARGETS) * 100


def main():
    oof_path = PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz'
    out = PROJECT_ROOT / 'experiments/R48_decision'
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(oof_path, allow_pickle=True)
    report = {}
    accs_a, accs_b, accs_c = {}, {}, {}
    for t in TARGETS:
        y = z[f'{t}_y']
        gate = z[f'{t}_gate']
        reg = z[f'{t}_reg']
        m = valid_mask(y, t)
        y, gate, reg = y[m], gate[m], reg[m]
        thr_a, acc_a = search_global_thr(gate, reg, y, t)
        acc_b, thr_map, _ = distance_aware_decode(gate, reg, y, t)
        acc_c, _, sig = exp_score_decode(gate, reg, y, t)
        accs_a[t] = acc_a
        accs_b[t] = acc_b
        accs_c[t] = acc_c
        report[t] = {
            'n_valid': int(m.sum()),
            'global_thr': thr_a,
            'acc_global': acc_a,
            'acc_dist_aware': acc_b,
            'acc_exp_score': acc_c,
            'dist_aware_thr_map': {int(k): float(v) for k, v in thr_map.items()},
            'exp_sigma_log': sig,
        }
        print(f"{t}: global={acc_a:.4f} dist={acc_b:.4f} exp={acc_c:.4f}", flush=True)

    report['totals'] = {
        'global': loo_total(accs_a),
        'dist_aware': loo_total(accs_b),
        'exp_score': loo_total(accs_c),
    }
    print('TOTALS', report['totals'])
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('saved', out / 'metrics.json')


if __name__ == '__main__':
    main()
