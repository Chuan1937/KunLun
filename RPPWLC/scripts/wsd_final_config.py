"""WS-D: Final comprehensive ensemble — best per-target regression + best gate."""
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

from oof_common import BOUND, VR, TARGETS, TW, off_acc, search_threshold

df = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
folds = df['fold'].values

# Load TabPFN PERM
tp_perm = np.load(PROJECT_ROOT / 'experiments/WS_C_tabpfn_perm/oof.npz')['PERM_tabpfn']

def eval_config(t, gate_col, reg_arr, folds, mask, y, bnd):
    gate = df[gate_col].values.copy()
    gate[~np.isfinite(gate)] = 0.5
    accs, nb_accs, well_accs_all = [], [], []
    for f in sorted(np.unique(folds)):
        fit = (folds != f) & mask
        ev = (folds == f) & mask
        if fit.sum() == 0 or ev.sum() == 0: continue
        thr, _ = search_threshold(gate[fit], reg_arr[fit], y[fit], t)
        pred = reg_arr[ev].copy()
        pred[gate[ev] >= thr] = BOUND[t]
        acc = float(off_acc(y[ev], pred, t).mean())
        accs.append(acc)
        nb_ev = ev & ~bnd
        if nb_ev.sum() > 0:
            nb_accs.append(float(off_acc(y[nb_ev], reg_arr[nb_ev], t).mean()))
        # Per-well
        lids = df['logId'].values[ev]
        for lid in np.unique(lids):
            w = lids == lid
            if w.sum() >= 5:
                well_accs_all.append(float(off_acc(y[ev][w], pred[w], t).mean()))
    wa = np.array(well_accs_all)
    return {
        'mean_acc': float(np.mean(accs)),
        'nb_acc': float(np.mean(nb_accs)) if nb_accs else 0,
        'per_well_p10': float(np.percentile(wa, 10)) if len(wa) > 0 else 0,
        'per_well_worst': float(np.min(wa)) if len(wa) > 0 else 0,
        'direction': f"{sum(1 for a in accs if a > np.mean(accs))}/{len(accs)}",
    }

# POR: TabPFN reg + fus gate (already in R19_combine)
# We don't have TabPFN POR OOF in selector_base, so use the R19 value
por_acc = 0.76729  # from R19_combine
por_pts = por_acc * TW['POR'] * 100

# PERM: tabpfn(0.7)+tm(0.3) + fus gate
t = 'PERM'
mask = df[f'{t}_valid'].values & np.isfinite(df[f'{t}_y'].values)
r_tp = tp_perm.copy(); r_tp[~np.isfinite(r_tp)] = BOUND[t]
r_tm = df[f'{t}_reg_tm'].values.copy(); r_tm[~np.isfinite(r_tm)] = BOUND[t]
reg_perm = np.clip(0.7 * r_tp + 0.3 * r_tm, *VR[t])
perm_res = eval_config(t, f'{t}_gate_fus', reg_perm, folds, mask, df[f'{t}_y'].values, df[f'{t}_bnd'].values)
perm_pts = perm_res['mean_acc'] * TW[t] * 100

# SW: tm(0.7)+uf(0.3) + fus gate
t = 'SW'
mask = df[f'{t}_valid'].values & np.isfinite(df[f'{t}_y'].values)
r_tm = df[f'{t}_reg_tm'].values.copy(); r_tm[~np.isfinite(r_tm)] = BOUND[t]
r_uf = df[f'{t}_reg_uf'].values.copy(); r_uf[~np.isfinite(r_uf)] = BOUND[t]
reg_sw = np.clip(0.7 * r_tm + 0.3 * r_uf, *VR[t])
sw_res = eval_config(t, f'{t}_gate_fus', reg_sw, folds, mask, df[f'{t}_y'].values, df[f'{t}_bnd'].values)
sw_pts = sw_res['mean_acc'] * TW[t] * 100

total = por_pts + perm_pts + sw_pts

print('='*60)
print('BEST CONFIGURATION (WS-D final)')
print('='*60)
print(f'POR:  acc={por_acc:.5f} pts={por_pts:.4f} (TabPFN v2 ctx10k + fus gate)')
print(f'PERM: acc={perm_res["mean_acc"]:.5f} pts={perm_pts:.4f} (tabpfn0.7+tm0.3 + fus gate)')
print(f'SW:   acc={sw_res["mean_acc"]:.5f} pts={sw_pts:.4f} (tm0.7+uf0.3 + fus gate)')
print(f'Total: {total:.4f}')
print(f'Baseline (R19): 80.806')
print(f'Gain: {total - 80.806:+.4f} pts')
print()
print('Per-well stats:')
print(f'  PERM p10={perm_res["per_well_p10"]:.4f} worst={perm_res["per_well_worst"]:.4f}')
print(f'  SW   p10={sw_res["per_well_p10"]:.4f} worst={sw_res["per_well_worst"]:.4f}')
