"""R1220_alignment_probe: is there a consistent curve-vs-label depth shift?

Oracle diagnostic (uses training-well labels to measure the best lag). For each
well, curve and target, find the lag (in metres) that maximises |Pearson corr|
between the shifted input curve and the non-boundary labels. A permutation null
(shuffled labels within each well) is run too: a real depth shift requires the
real best-lag distribution to prefer lag 0 clearly MORE than the null. The null
alone can show spurious non-zero lags on smooth curves.

Usage:
    python scripts/alignment_probe.py --out experiments/R1220_alignment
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

from oof_common import TARGETS, build_base_frame

CURVES = ['GR', 'AC', 'DEN', 'CNL', 'RT', 'RXO']
LAGS_M = [-2.0, -1.0, -0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5, 1.0, 2.0]


def evaluate(df, wells, lids, permute, seed):
    rng = np.random.default_rng(seed)
    pairs = {}
    for c in CURVES:
        for t in TARGETS:
            best_lags, gains = [], []
            for w in sorted(wells):
                ch = wells[w]['channels'].get(c)
                if ch is None:
                    continue
                wm = lids == w
                dep = df['DEPTH'].values[wm]
                if len(dep) < 50:
                    continue
                dt = float(np.median(np.diff(dep)))
                if not np.isfinite(dt) or dt <= 0:
                    continue
                v = np.asarray(ch, dtype=np.float64)
                v = np.nan_to_num(v, nan=np.nanmedian(v) if np.isfinite(v).any() else 0.0)
                y = df[f'{t}_y'].values[wm].copy()
                if permute:
                    y = y[rng.permutation(len(y))]
                vm = df[f'{t}_valid'].values[wm] & ~df[f'{t}_bnd'].values[wm]
                if vm.sum() < 50 or np.nanstd(v) < 1e-8:
                    continue
                cs = []
                for lm in LAGS_M:
                    s = int(round(lm / dt))
                    if s == 0:
                        a, b = v, y
                    elif s > 0:
                        a, b = v[:-s], y[s:]
                    else:
                        a, b = v[-s:], y[:s]
                    m = vm if s == 0 else (vm[:len(a)] & vm[len(vm) - len(a):])
                    a2, b2 = a[m], b[m]
                    ok = np.isfinite(a2) & np.isfinite(b2)
                    if (ok.sum() < 30 or np.nanstd(a2[ok]) < 1e-8
                            or np.nanstd(b2[ok]) < 1e-8):
                        cs.append(np.nan); continue
                    cs.append(abs(np.corrcoef(a2[ok], b2[ok])[0, 1]))
                cs = np.array(cs)
                if not np.isfinite(cs).any():
                    continue
                k = int(np.nanargmax(cs))
                best_lags.append(LAGS_M[k])
                gains.append(cs[k] - cs[LAGS_M.index(0.0)])
            if not best_lags:
                continue
            bl = np.array(best_lags)
            pairs[f'{c}_{t}'] = {
                'n_wells': len(best_lags),
                'frac_best_lag_zero': float(np.mean(bl == 0.0)),
                'frac_best_lag_abs_ge_0.5m': float(np.mean(np.abs(bl) >= 0.5)),
                'median_abs_corr_gain_vs_zero': float(np.median(gains)),
                'lag_hist': {str(k): int(np.sum(bl == k)) for k in LAGS_M},
            }
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--out', default='experiments/R1220_alignment')
    ap.add_argument('--null-seeds', type=int, default=3)
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    df, wells = build_base_frame(args.oof)
    lids = df['logId'].values
    real = evaluate(df, wells, lids, False, 0)
    nulls = [evaluate(df, wells, lids, True, s) for s in range(1, args.null_seeds + 1)]

    pairs = {}
    for k in real:
        rf0 = real[k]['frac_best_lag_zero']
        nf0 = float(np.mean([n[k]['frac_best_lag_zero'] for n in nulls if k in n]))
        rg = real[k]['median_abs_corr_gain_vs_zero']
        ng = float(np.mean([n[k]['median_abs_corr_gain_vs_zero'] for n in nulls if k in n]))
        pairs[k] = {**real[k], 'null_frac_best_lag_zero': nf0,
                    'null_median_abs_corr_gain_vs_zero': ng,
                    'frac0_excess_over_null': rf0 - nf0,
                    'gain_excess_over_null': rg - ng}

    zeros_excess = [v['frac0_excess_over_null'] for v in pairs.values()]
    gains_excess = [v['gain_excess_over_null'] for v in pairs.values()]
    # real shift evidence requires real to prefer lag0 clearly more than the null
    evidence = [k for k, v in pairs.items()
                if v['frac0_excess_over_null'] > 0.15 and v['gain_excess_over_null'] > 0.02]
    report = {
        'method': 'oracle best-lag correlation + within-well label permutation null',
        'lags_m': LAGS_M, 'null_seeds': args.null_seeds, 'pairs': pairs,
        'verdict': {
            'median_frac0_excess_over_null': float(np.median(zeros_excess)),
            'max_gain_excess_over_null': float(np.max(gains_excess)),
            'pairs_with_shift_evidence': evidence,
            'consistent_shift_evidence': bool(len(evidence) > 0),
        },
    }
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2, default=float)

    print("pair           n  real@0  null@0  excess  gain_exc")
    for k, v in sorted(pairs.items()):
        print(f"  {k:12s} {v['n_wells']:3d}  {v['frac_best_lag_zero']:.2f}   "
              f"{v['null_frac_best_lag_zero']:.2f}   "
              f"{v['frac0_excess_over_null']:+.2f}  "
              f"{v['gain_excess_over_null']:+.4f}")
    print(f"\nverdict: {report['verdict']}")
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
