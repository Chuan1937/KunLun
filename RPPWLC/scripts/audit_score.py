"""P0 scoring/validation audit harness.

Independent official-metric implementation plus pooled/per-fold/per-well
diagnostics and counterfactuals on a saved OOF file. No masks that are not in
the official rule; missing (sentinel/NaN) labels are dropped and reported.

Usage:
    python scripts/audit_score.py --oof experiments/E600A_clean_gbm/oof.npz \
        --out experiments/E600A_clean_gbm/audit
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')

from src.preprocessing import prepare_all_wells, load_config

EPS = 1e-5
TARGETS = ['POR', 'PERM', 'SW']
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}


def official_acc(yt, yp, t):
    """Independent implementation of the official single-point score."""
    yt = yt.astype(np.float64)
    yp = yp.astype(np.float64)
    if t == 'PERM':
        ratio = np.clip(yp / np.maximum(yt, EPS), EPS, None)
        e = np.abs(np.log10(ratio))
    elif t == 'POR':
        e = np.abs(yp - yt) / (0.08 * (np.abs(yt) + EPS))
    else:
        e = np.abs(yp - yt) / (0.05 * (np.abs(yt) + EPS))
    return np.maximum(0.0, 1.0 - e)


def valid_mask(y, t):
    m = np.isfinite(y)
    if t == 'PERM':
        m &= y > 0
    return m


def threshold_search(gate, reg, y, m, t):
    best = (0.5, -1.0)
    for thr in np.arange(0.005, 0.996, 0.005):
        p = reg.copy()
        p[gate >= thr] = BOUND[t]
        a = official_acc(y[m], p[m], t).mean()
        if a > best[1]:
            best = (float(thr), float(a))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rich', action='store_true', default=True)
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    cfg['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / cfg['train_dir'], config=cfg,
                              has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    lids, deps = [], []
    for w in sorted(wells):
        N = len(wells[w]['depth'])
        lids.extend([w] * N)
        deps.append(wells[w]['depth'])
    lids = np.array(lids)
    deps = np.concatenate(deps)

    d = np.load(PROJECT_ROOT / args.oof)
    folds = d['folds']
    df = pd.DataFrame({'logId': lids, 'DEPTH': deps, 'fold': folds})
    for t in TARGETS:
        df[f'{t}_true'] = d[f'{t}_y']
        df[f'{t}_gate'] = d[f'{t}_gate']
        df[f'{t}_reg'] = d[f'{t}_reg']

    report = {'n_rows': int(len(df)), 'n_wells': int(df['logId'].nunique())}
    pooled = {}
    for t in TARGETS:
        y = df[f'{t}_true'].values
        gate = df[f'{t}_gate'].values
        reg = df[f'{t}_reg'].values
        # official valid = label present; local metric additionally used ranges
        m_valid = valid_mask(y, t)
        m = m_valid & np.isfinite(gate) & np.isfinite(reg)
        # missing-label accounting
        miss = ~np.isfinite(y)
        outrange = np.isfinite(y) & ~m_valid
        missing_pred = int((m_valid & ~m).sum())
        thr, insample = threshold_search(gate, reg, y, m, t)
        final = np.clip(reg.copy(), *VR[t])
        final[gate >= thr] = BOUND[t]
        acc_all = official_acc(y[m], final[m], t)
        pooled[t] = float(acc_all.mean())
        bnd = np.isclose(y, BOUND[t]) & m
        nb = m & ~bnd
        gate_auc = roc_auc_score(bnd[m].astype(int), gate[m])
        report[t] = {
            'missing_labels': int(miss.sum()),
            'out_of_range_labels': int(outrange.sum()),
            'valid_official': int(m_valid.sum()),
            'valid_with_prediction': int(m.sum()),
            'valid_missing_prediction': missing_pred,
            'boundary_frac': float(bnd[m].mean()),
            'threshold_insample': thr,
            'acc_mean': pooled[t],
            'acc_boundary': float(acc_all[bnd[m]].mean()),
            'acc_nonboundary': float(acc_all[nb[m]].mean()),
            'zero_frac': float((acc_all <= 0).mean()),
            'gate_auroc': float(gate_auc),
            'gate_recall': float((gate[bnd] >= thr).mean()),
            'gate_precision': float(bnd[gate >= thr].mean()),
            # counterfactuals (diagnostic only, NOT submittable)
            'cf_perfect_gate_acc': float((official_acc(
                y[m], np.where(bnd[m], BOUND[t], final[m]), t)).mean()),
            'cf_perfect_reg_acc': float((official_acc(
                y[m], np.where(gate[m] >= thr, BOUND[t], y[m]), t)).mean()),
        }
        # per-fold
        per_fold = []
        for f in sorted(set(folds)):
            fm = m & (folds == f)
            per_fold.append(float(official_acc(y[fm], final[fm], t).mean()))
        report[t]['per_fold'] = per_fold
        # per-well (macro)
        accs = []
        for lid in np.unique(lids):
            wm = m & (lids == lid)
            if wm.sum() > 0:
                accs.append(float(official_acc(y[wm], final[wm], t).mean()))
        report[t]['per_well_macro'] = float(np.mean(accs))
        report[t]['per_well_worst'] = float(np.min(accs))

    total = sum(TW[t] * pooled[t] for t in TARGETS) * 100
    report['pooled_total'] = total
    report['per_target_pooled'] = pooled
    print(json.dumps({k: v for k, v in report.items()
                      if k not in TARGETS}, indent=2))
    for t in TARGETS:
        print(t, json.dumps(report[t], indent=2))

    df.to_parquet(out / 'oof.parquet', index=False)
    json.dump(report, open(out / 'audit.json', 'w'), indent=2)
    print(f"\nsaved {out/'oof.parquet'} and audit.json")


if __name__ == '__main__':
    main()
