"""Stage 0 for the NN_Generalization series: freeze baseline and audit schema.

Emits (into experiments/NN_Generalization/):
  baseline_manifest.json  frozen current best submission + online score + hashes
  folds.json              per-well fold assignment (well-level 5-fold)
  feature_schema.json     ordered channel layout with group boundaries
  baseline_per_well.csv   per-well SW non-boundary score of the current best NN

The current best NN = R1413_sw_D (Time-MoE, task=sw_only, aug=off, seed=2026,
window=1024, 60 epochs, full 5-fold OOF at experiments/R1413_sw_D/sw_oof.npz).
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from src.preprocessing import get_feature_channel_names          # noqa: E402
from oof_common import BOUND, VR, off_acc, load_fold_map, load_wells  # noqa: E402

OUT = PROJECT_ROOT / 'experiments' / 'NN_Generalization'
OUT.mkdir(parents=True, exist_ok=True)
BASE = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_folds():
    f = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wells = f['logId'].tolist()
    fold_of = dict(zip(f['logId'], f['fold'].astype(int)))
    sizes = f['fold'].value_counts().sort_index().to_dict()
    out = {
        'protocol': 'well-level 5-fold GroupKFold on LogId',
        'n_wells': len(wells),
        'fold_sizes': {int(k): int(v) for k, v in sizes.items()},
        'fold_of': {w: fold_of[w] for w in sorted(wells)},
        'dev_fold': 2,
        'confirm_fold': 3,
        'already_used_folds': [0, 1, 4],
        'note': ('R1410-R1413 controlled aug study used fold0 (and fold1 for '
                 'multitask/sw_only confirm); fold4 was touched by R1413 5-fold '
                 'OOF. Dev=2 and confirm=3 are therefore reserved for this series.'),
    }
    json.dump(out, open(OUT / 'folds.json', 'w'), indent=2)
    return out


def write_schema():
    names = get_feature_channel_names(rich=True)
    groups = {
        'base_raw': BASE,
        'derived': ['log_RT', 'log_RXO', 'log_RT_RXO_ratio', 'CAL_minus_BIT', 'DEN_x_CNL'],
        'angular': ['AZIM_sin', 'AZIM_cos', 'DEVI_sin', 'DEVI_cos'],
        'depth': ['depth_norm', 'depth_from_top'],
        'wz_per_well': [f'{c}_wz' for c in BASE],
        'missing_mask': [f'{c}_mask' for c in BASE],
    }
    used = set(sum(groups.values(), []))
    context = [n for n in names if n not in used and not n.startswith('ft_')]
    rich = [n for n in names if n.startswith('ft_')]
    groups['context_rolling'] = context
    groups['rich_engineered'] = rich

    idx = {g: [names.index(n) for n in v] for g, v in groups.items()}
    # channels perturbed by the current legacy augmentation (train.get_physical_indices)
    phys_names = set(BASE) | set(groups['derived']) | set(groups['wz_per_well'])
    out = {
        'total_channels': len(names),
        'config_in_channels_field': 353,
        'actual_in_channels': len(names),
        'note_in_channels': ('configs/e700m.yaml declares 353 but train_sw.py '
                             'overrides to len(channel_names)=370'),
        'group_counts': {g: len(v) for g, v in groups.items()},
        'group_indices': {g: idx[g] for g in groups},
        'legacy_augmented_indices': sorted(names.index(n) for n in phys_names),
        'legacy_augmented_count': len(phys_names),
        'channel_names': names,
    }
    json.dump(out, open(OUT / 'feature_schema.json', 'w'), indent=2)
    return out


def write_manifest():
    subs = {
        'champion_03': PROJECT_ROOT / 'outputs/submissions/03_s2d_cons_sel_est83.3',
        'robust_02': PROJECT_ROOT / 'outputs/submissions/02_s2d_seedavg_est83.3',
        'baseline_01_pure_gbm': PROJECT_ROOT / 'outputs/submissions/01_baseline_82.62',
        'r19_82_24': PROJECT_ROOT / 'outputs/submissions/03_r19_82.24',
    }
    online = {'champion_03': 82.3, 'robust_02': 82.19, 'baseline_01_pure_gbm': 82.62,
              'r19_82_24': 82.24}
    local = {'champion_03': 80.94, 'robust_02': 80.86}
    entry = {}
    for k, d in subs.items():
        z = d / 'result.zip'
        j = d / 'result.json'
        e = {'dir': str(d.relative_to(PROJECT_ROOT)), 'online_score': online[k],
             'local_welllevel_oof': local.get(k)}
        if z.exists():
            e['result_zip_sha256'] = sha256(z)
            e['result_zip_bytes'] = z.stat().st_size
        if j.exists():
            e['result_json_sha256'] = sha256(j)
            e['result_json_bytes'] = j.stat().st_size
        entry[k] = e
    out = {
        'frozen_at': '2026-09-24',
        'current_best_online': 82.3,
        'current_best_local_welllevel': 80.94,
        'protocol': 'D6 well-level GroupKFold(LogId), LOO thresholds, src/metric.py',
        'champion_recipe': 'outputs/BEST_METHOD.md (S2d + boundary snap)',
        'submissions': entry,
        'best_nn': {
            'name': 'R1413_sw_D (Time-MoE, sw_only, aug=off, seed=2026, window=1024, 60 ep)',
            'oof': 'experiments/R1413_sw_D/sw_oof.npz',
            'fold_val_sw_nb': {'0': 0.1902, '1': 0.2052, '2': 0.1909,
                               '3': 0.1787, '4': 0.1707},
            'mean_val_sw_nb': 0.18714,
            'role': 'single NN used to judge whether training changes help',
        },
        'frozen_inputs': {
            'folds': 'folds/folds.csv',
            'cleaning': 'configs/data.yaml',
            'rich_stats': 'configs/rich_feat_stats.npz',
            'cache': 'cache/train_wells_rich (CACHE_VERSION=6)',
        },
    }
    json.dump(out, open(OUT / 'baseline_manifest.json', 'w'), indent=2)
    return out


def write_per_well():
    wells = load_wells(rich=True)
    wf = load_fold_map()
    d = np.load(PROJECT_ROOT / 'experiments/R1413_sw_D/sw_oof.npz', allow_pickle=True)
    pred = d['sw_reg'].astype(np.float64)
    # sw_dump.py builds OOF as fold-major: for f in 0..4: wells sorted, fold==f
    ordered = [w for f in range(5) for w in sorted(wells) if wf[w] == f]
    lids_dump = d['logId'].astype(str)
    assert lids_dump.tolist() == [w for w in ordered for _ in range(len(wells[w]['depth']))], \
        'OOF row order mismatch'
    rows = []
    pos = 0
    for w in ordered:
        wd = wells[w]
        n = len(wd['depth'])
        y = np.asarray(wd['targets']['SW'], dtype=np.float64)
        v = np.asarray(wd['valid']['SW'], dtype=bool)
        b = np.asarray(wd['boundaries']['SW'], dtype=bool)
        p = pred[pos:pos + n]
        pos += n
        nb = v & ~b & np.isfinite(p)
        rows.append({
            'logId': w, 'fold': int(wf[w]), 'n_points': int(n),
            'n_sw_nb': int(nb.sum()),
            'sw_nb_acc': float(off_acc(y[nb], p[nb], 'SW').mean()) if nb.any() else np.nan,
            'sw_boundary_ratio': float(b.mean()),
            'sw_valid_ratio': float(v.mean()),
        })
    assert pos == len(pred), f'row mismatch {pos} vs {len(pred)}'
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'baseline_per_well.csv', index=False)
    return df


if __name__ == '__main__':
    folds = write_folds()
    schema = write_schema()
    man = write_manifest()
    pw = write_per_well()
    print('folds:', folds['fold_sizes'], 'dev', folds['dev_fold'], 'confirm', folds['confirm_fold'])
    print('schema total:', schema['total_channels'], schema['group_counts'])
    print('legacy augmented channels:', schema['legacy_augmented_count'])
    print('manifest submissions:', {k: v.get('online_score') for k, v in man['submissions'].items()})
    print('per-well rows:', len(pw), 'mean sw_nb_acc:', round(pw['sw_nb_acc'].mean(), 4))
    print('per-well sw_nb_acc by fold:')
    print(pw.groupby('fold')['sw_nb_acc'].mean().round(4).to_dict())
    print('saved to', OUT)
