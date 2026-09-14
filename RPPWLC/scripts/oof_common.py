"""Shared utilities for the R12xx diagnostic pipeline (phases A/B/C).

Canonical data contract:
  unique key = (logId, row_idx) where row_idx is the 0-based position inside the
  original well file (wells loaded in sorted order, rows preserved).
  DEPTH is carried along but never used alone as a key (duplicate depths exist).

Official validity follows src/metric.py (the repo's official implementation):
  POR : finite & 0 <= y <= 30
  PERM: finite & 0 <  y <= 500
  SW  : finite & 0 <= y <= 100
Invalid labels are excluded from the primary pooled score but counted and
reported separately (missing / out-of-range / zero-PERM).
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TARGETS = ['POR', 'PERM', 'SW']
TW = {'POR': 0.30, 'PERM': 0.35, 'SW': 0.35}
BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0.0, 30.0], 'PERM': [1e-3, 500.0], 'SW': [0.0, 100.0]}
EPS = 1e-5
BASE_CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT',
               'DEVI', 'BIT']


def off_acc(yt, yp, t):
    """Vectorized official single-point score (>=0)."""
    yt = np.asarray(yt, dtype=np.float64)
    yp = np.asarray(yp, dtype=np.float64)
    if t == 'PERM':
        e = np.abs(np.log10(np.clip(yp / np.maximum(yt, EPS), EPS, None)))
    elif t == 'POR':
        e = np.abs(yp - yt) / (0.08 * (np.abs(yt) + EPS))
    else:
        e = np.abs(yp - yt) / (0.05 * (np.abs(yt) + EPS))
    return np.maximum(0.0, 1.0 - e)


def valid_official(y, t):
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(y) & (y >= VR[t][0]) & (y <= VR[t][1])
    if t == 'PERM':
        m = np.isfinite(y) & (y > 0) & (y <= VR[t][1])
    return m


def boundary(y, t):
    return np.isclose(np.asarray(y, dtype=np.float64), BOUND[t], atol=1e-6)


def load_fold_map():
    df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    return dict(zip(df['logId'], df['fold'].astype(int)))


def load_wells(rich=True, cache_name=None):
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.preprocessing import prepare_all_wells, load_config
    cfg = load_config()
    if rich:
        cfg['rich_features'] = True
    cname = cache_name or ('train_wells_rich' if rich else 'train_wells_v2')
    return prepare_all_wells(PROJECT_ROOT / cfg['train_dir'], config=cfg,
                             has_targets=True,
                             cache_dir=PROJECT_ROOT / 'cache' / cname)


def build_base_frame(oof_path, rich=True, cache_name=None):
    """Return a per-point DataFrame with key, fold, raw labels, validity, preds."""
    wells = load_wells(rich=rich, cache_name=cache_name)
    wf = load_fold_map()
    lids, row_idx, deps, folds = [], [], [], []
    raw = {t: [] for t in TARGETS}
    for w in sorted(wells):
        d = wells[w]
        N = len(d['depth'])
        lids.extend([w] * N)
        row_idx.append(np.arange(N))
        deps.append(np.asarray(d['depth']))
        folds.extend([wf[w]] * N)
        for t in TARGETS:
            raw[t].append(np.asarray(d['targets'][t], dtype=np.float64))
    df = pd.DataFrame({
        'logId': np.array(lids),
        'row_idx': np.concatenate(row_idx).astype(np.int64),
        'DEPTH': np.concatenate(deps).astype(np.float64),
        'fold': np.array(folds, dtype=np.int64),
    })
    for t in TARGETS:
        df[f'{t}_y'] = np.concatenate(raw[t])
        df[f'{t}_valid'] = valid_official(df[f'{t}_y'].values, t)
        df[f'{t}_bnd'] = boundary(df[f'{t}_y'].values, t)
        df[f'{t}_missing'] = ~np.isfinite(df[f'{t}_y'].values)

    d = np.load(PROJECT_ROOT / oof_path, allow_pickle=True)
    assert len(d['folds']) == len(df), f"row mismatch {len(d['folds'])} vs {len(df)}"
    for t in TARGETS:
        df[f'{t}_gate'] = d[f'{t}_gate'].astype(np.float64)
        df[f'{t}_reg'] = d[f'{t}_reg'].astype(np.float64)
        # agreement check between stored y and reconstructed raw labels
        dy = d[f'{t}_y'].astype(np.float64)
        both = np.isfinite(dy) & np.isfinite(df[f'{t}_y'].values)
        if both.any():
            assert np.allclose(dy[both], df[f'{t}_y'].values[both], atol=1e-4), \
                f"{t}: stored OOF labels disagree with reconstructed raw labels"
    return df, wells


def search_threshold(gate, reg, y, t, lo=0.005, hi=0.995, step=0.005):
    """Best gate threshold maximizing official score with boundary snapping."""
    gate = np.asarray(gate); reg = np.asarray(reg)
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(lo, hi, step):
        p = reg.copy()
        p[gate >= thr] = BOUND[t]
        a = float(off_acc(y, p, t).mean())
        if a > best_acc:
            best_acc, best_thr = a, float(thr)
    return best_thr, best_acc


def loo_thresholds(df, t, folds=None):
    """Per-fold thresholds fitted on the other folds (honest protocol).

    Returns (threshold_array_per_point, dict fold->thr). Points outside the
    folds present get the pooled threshold."""
    folds = df['fold'].values if folds is None else folds
    gate = df[f'{t}_gate'].values
    reg = df[f'{t}_reg'].values
    y = df[f'{t}_y'].values
    v = df[f'{t}_valid'].values
    thrs = {}
    for f in sorted(np.unique(folds)):
        fit = v & (folds != f)
        thrs[int(f)] = search_threshold(gate[fit], reg[fit], y[fit], t)[0]
    thr_pt = np.array([thrs[f] for f in folds], dtype=np.float64)
    return thr_pt, thrs


def apply_threshold(df, t, thr_pt):
    gate = df[f'{t}_gate'].values
    reg = df[f'{t}_reg'].values
    pred = reg.copy()
    pred[gate >= thr_pt] = BOUND[t]
    return pred


def pooled_report(df, t, pred, valid=None):
    v = df[f'{t}_valid'].values if valid is None else valid
    y = df[f'{t}_y'].values
    s = off_acc(y[v], pred[v], t)
    return float(s.mean())


def total_from_pooled(per_target):
    return float(sum(TW[t] * per_target[t] for t in TARGETS) * 100)
