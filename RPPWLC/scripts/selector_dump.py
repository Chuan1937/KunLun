"""Dump selector artefacts (R1310 requirement) for the best quick-screen config.

Writes selector_predictions.parquet, per_well.csv and switch_analysis.csv for
method A (score-difference regression) with F1 features.

Usage:
    python scripts/selector_dump.py --base-dir experiments/R1300_selector \
        --out experiments/R1310_selector --feat f1
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, TARGETS, VR, off_acc, search_threshold
from train_score_selector import load, train_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    ap.add_argument('--out', default='experiments/R1310_selector')
    ap.add_argument('--feat', default='f1')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    base, X, names = load(args.base_dir, args.feat)
    folds = base['fold'].values
    lids = base['logId'].values
    rows_all = []
    pw_rows, sw_rows = [], []
    for t in TARGETS:
        y = base[f'{t}_y'].values
        v = base[f'{t}_valid'].values
        r = base[f'{t}_reg_fus'].values
        gate = base[f'{t}_gate_fus'].values
        b = BOUND[t]
        d = off_acc(y, r, t) - off_acc(y, np.full(len(y), b), t)
        d = np.where(v, d, np.nan)
        thr_fold = {f: search_threshold(gate[v & (folds != f)], r[v & (folds != f)],
                                        y[v & (folds != f)], t)[0]
                    for f in np.unique(folds)}
        thr_pt = np.array([thr_fold[f] for f in folds])
        base_pred = np.where(gate >= thr_pt, b, r)
        dhat = np.full(len(y), np.nan)
        sel_cont = np.zeros(len(y), dtype=bool)
        for f in np.unique(folds):
            tr = v & (folds != f) & np.isfinite(d)
            te = v & (folds == f)
            sh = train_fold('reg', X[tr], d[tr], X[te])
            dhat[te] = sh
            sel_cont[te] = sh > 0.0
        sel_pred = np.where(sel_cont, r, b)

        idx = np.where(v)[0]
        cand = np.stack([np.full(len(idx), b), r[idx]], 1)
        rows_all.append(pd.DataFrame({
            'logId': lids[idx], 'original_row_index': base['row_idx'].values[idx],
            'DEPTH': base['DEPTH'].values[idx], 'fold': folds[idx],
            'target': t, 'valid_label': True,
            'candidate_bound': b, 'candidate_continuous': r[idx],
            'baseline_prediction': base_pred[idx], 'predicted_gain': dhat[idx],
            'chosen_candidate': np.where(sel_cont[idx], 'continuous', 'bound'),
            'final_prediction': sel_pred[idx], 'true_gain': d[idx],
        }))
        for wl in np.unique(lids):
            wm = v & (lids == wl)
            if wm.sum():
                pw_rows.append({'logId': wl, 'target': t,
                                'baseline_acc': float(off_acc(y[wm], base_pred[wm], t).mean()),
                                'selector_acc': float(off_acc(y[wm], sel_pred[wm], t).mean()),
                                'delta': float(off_acc(y[wm], sel_pred[wm], t).mean()
                                               - off_acc(y[wm], base_pred[wm], t).mean())})
        sw = v & sel_cont
        dv = d[sw]
        sw_rows.append({
            'target': t, 'n_valid': int(v.sum()), 'switch_frac': float(sw.sum() / v.sum()),
            'switch_mean_true_gain': float(np.nanmean(dv)) if len(dv) else 0.0,
            'n_pos_switch': int((dv > 0).sum()), 'sum_pos_gain': float(dv[dv > 0].sum()),
            'n_neg_switch': int((dv < 0).sum()), 'sum_neg_gain': float(dv[dv < 0].sum()),
            'baseline_acc': float(off_acc(y[v], base_pred[v], t).mean()),
            'selector_acc': float(off_acc(y[v], sel_pred[v], t).mean()),
        })

    pd.concat(rows_all, ignore_index=True).to_parquet(
        out / 'selector_predictions.parquet', index=False)
    pd.DataFrame(pw_rows).to_csv(out / 'per_well.csv', index=False)
    pd.DataFrame(sw_rows).to_csv(out / 'switch_analysis.csv', index=False)
    print(f"dumped selector_predictions.parquet, per_well.csv, switch_analysis.csv -> {out}")
    print(pd.DataFrame(sw_rows).to_string(index=False))


if __name__ == '__main__':
    main()
