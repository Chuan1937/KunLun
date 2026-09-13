"""Dump raw OOF predictions (gate probs + regression, original space) from NN checkpoints.

Usage:
    python scripts/nn_oof_dump.py --exp E400B_context_segrefine --folds 0,1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import train as T
from src.preprocessing import prepare_all_wells, load_config
from src.inference import infer_well
from src.postprocess import inverse_transform_preds

TARGETS = ['POR', 'PERM', 'SW']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--folds', default='0,1,2,3,4')
    args = ap.parse_args()

    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    exp_dir = PROJECT_ROOT / 'experiments' / args.exp
    fold_list = [int(x) for x in args.folds.split(',')]
    first = torch.load(exp_dir / f'fold{fold_list[0]}_best.pt', map_location='cpu',
                       weights_only=False)
    is_rich = bool(first['config'].get('rich_features'))

    data_config = load_config()
    if is_rich:
        data_config['rich_features'] = True
    cache_dir = PROJECT_ROOT / 'cache' / (
        'train_wells_rich' if is_rich else 'train_wells_v2')
    wells = prepare_all_wells(PROJECT_ROOT / data_config['train_dir'],
                              config=data_config, has_targets=True,
                              cache_dir=cache_dir)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))

    store = {f'{t}_{k}': [] for t in TARGETS for k in ['gate', 'reg', 'y']}
    row_fold = []
    row_lid = []
    row_depth = []

    for fold in fold_list:
        ckpt = torch.load(exp_dir / f'fold{fold}_best.pt', map_location=device,
                          weights_only=False)
        cfg = ckpt['config']
        stats = ckpt['target_stats']
        channel_names = ckpt.get('channel_names', T.get_channel_names(is_rich))
        model = T.load_model(cfg, device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        val_wells = {k: v for k, v in wells.items() if wf.get(k) == fold}
        for lid, wd in val_wells.items():
            out = infer_well(model, wd, channel_names,
                             window=cfg['training']['window'],
                             stride=cfg['training']['stride'], device=device)
            inv = inverse_transform_preds(out, stats)
            N = len(wd['depth'])
            row_fold.append(np.full(N, fold))
            row_lid.extend([lid] * N)
            row_depth.append(wd['depth'])
            for t in TARGETS:
                store[f'{t}_gate'].append(out[f'gate_{t.lower()}'])
                store[f'{t}_reg'].append(inv[f'reg_{t.lower()}'])
                store[f'{t}_y'].append(wd['targets'][t])
        del model
        torch.cuda.empty_cache()
        print(f"fold{fold} done")

    result = {k: np.concatenate(v) for k, v in store.items()}
    result['folds'] = np.concatenate(row_fold)
    result['logId'] = np.array(row_lid)
    result['depth'] = np.concatenate(row_depth)
    np.savez_compressed(exp_dir / 'nn_oof.npz', **result)
    print(f"saved {exp_dir / 'nn_oof.npz'} rows={len(result['POR_y'])}")


if __name__ == '__main__':
    main()
