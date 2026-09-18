"""Dump SW continuous predictions from the SW-only Time-MoE (arm D).

OOF: per-fold model predicts its own validation wells. Test: 5-fold ensemble
averaged in log space. Everything returned in raw SW units.

Usage:
    python scripts/sw_dump.py --exp R1413_sw_D --out experiments/R1413_sw_D
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')

import train as T
from src.preprocessing import prepare_all_wells, load_config
from src.inference import infer_well


def inv_sw(z, stats):
    return np.exp(z * stats['sw']['sigma'] + stats['sw']['mu']) - stats.get('sw_delta', 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='R1413_sw_D')
    ap.add_argument('--out', default='experiments/R1413_sw_D')
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--oof-only', action='store_true')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    exp = PROJECT_ROOT / 'experiments' / args.exp

    cfg = load_config()
    cfg['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / cfg['train_dir'], config=cfg,
                              has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    folds_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds_df['logId'], folds_df['fold']))
    fold_list = [int(x) for x in args.folds.split(',')]

    # ---- OOF ----
    lids, deps, fl, regs = [], [], [], []
    test_acc = []
    for f in fold_list:
        ck = torch.load(exp / f'fold{f}_best.pt', map_location=device, weights_only=False)
        model = T.load_model(ck['config'], device)
        model.load_state_dict(ck['model_state_dict']); model.eval()
        stats = ck['target_stats']; chnames = ck['channel_names']
        for lid, wd in wells.items():
            if wf.get(lid) != f:
                continue
            o = infer_well(model, wd, chnames, window=ck['config']['training']['window'],
                           stride=ck['config']['training']['stride'], device=device)
            lids.append(np.array([lid] * len(wd['depth'])))
            deps.append(wd['depth']); fl.append(np.full(len(wd['depth']), f))
            regs.append(inv_sw(o['reg_sw'], stats))
        del model; torch.cuda.empty_cache()
        print(f"fold{f} OOF done")
    np.savez_compressed(exp / 'sw_oof.npz', logId=np.concatenate(lids),
                        depth=np.concatenate(deps), folds=np.concatenate(fl),
                        sw_reg=np.concatenate(regs))

    if args.oof_only:
        print('oof-only: skipping test inference'); return
    # ---- TEST: average fold models in log space ----
    tc = cfg['test_dir']
    test_wells = prepare_all_wells(PROJECT_ROOT / tc, config=cfg,
                                   has_targets=False,
                                   cache_dir=PROJECT_ROOT / 'cache' / 'test_wells_rich')
    acc = {}
    for lid in test_wells:
        acc[lid] = []
    for f in fold_list:
        ck = torch.load(exp / f'fold{f}_best.pt', map_location=device, weights_only=False)
        model = T.load_model(ck['config'], device)
        model.load_state_dict(ck['model_state_dict']); model.eval()
        stats = ck['target_stats']; chnames = ck['channel_names']
        for lid, wd in test_wells.items():
            o = infer_well(model, wd, chnames, window=ck['config']['training']['window'],
                           stride=ck['config']['training']['stride'], device=device)
            acc[lid].append(np.log(np.maximum(inv_sw(o['reg_sw'], stats), 0) + 1.0))
        del model; torch.cuda.empty_cache()
        print(f"fold{f} test done")
    tl, td, tr = [], [], []
    for lid in sorted(test_wells):
        m = np.mean(np.stack(acc[lid], 0), 0)
        tl.append(np.array([lid] * len(m))); td.append(test_wells[lid]['depth'])
        tr.append(np.exp(m) - 1.0)
    np.savez_compressed(exp / 'sw_test.npz', logId=np.concatenate(tl),
                        depth=np.concatenate(td), sw_reg=np.concatenate(tr))
    print(f"saved sw_oof.npz and sw_test.npz in {exp}")


if __name__ == '__main__':
    main()
