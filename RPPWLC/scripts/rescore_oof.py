"""Re-score existing fold checkpoints with the updated threshold search.

Loads experiments/<exp>/fold{k}_best.pt, runs full-well inference on each fold's
validation wells, re-optimizes gate thresholds (search now starts at 0.005) and
reports per-fold / mean Total_Score. No retraining.

Usage:
    python scripts/rescore_oof.py --exp E205A_welllog_uformer
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import train as T
from src.preprocessing import prepare_all_wells, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True, help='Experiment directory name')
    ap.add_argument('--folds', type=str, default='0,1,2,3,4')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    exp_dir = PROJECT_ROOT / 'experiments' / args.exp
    fold_list = [int(x) for x in args.folds.split(',')]
    first_ckpt = torch.load(exp_dir / f'fold{fold_list[0]}_best.pt',
                            map_location='cpu', weights_only=False)
    is_rich = bool(first_ckpt['config'].get('rich_features'))

    data_config = load_config()
    if is_rich:
        data_config['rich_features'] = True
    cache_dir = PROJECT_ROOT / 'cache' / (
        'train_wells_rich' if is_rich else 'train_wells_v2')
    wells = prepare_all_wells(PROJECT_ROOT / data_config['train_dir'],
                              config=data_config, has_targets=True,
                              cache_dir=cache_dir)
    folds_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    well_fold_map = dict(zip(folds_df['logId'], folds_df['fold']))

    scores = []
    for fold in fold_list:
        ckpt_path = exp_dir / f'fold{fold}_best.pt'
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt['config']
        stats = ckpt['target_stats']
        thresholds = ckpt.get('thresholds', {'POR': 0.5, 'PERM': 0.5, 'SW': 0.5})
        channel_names = ckpt.get('channel_names', T.get_channel_names(is_rich))

        model = T.load_model(cfg, device)
        model.load_state_dict(ckpt['model_state_dict'])
        val_wells = {k: v for k, v in wells.items() if well_fold_map.get(k) == fold}

        metrics, new_thr = T.validate_full_well(
            model, val_wells, channel_names, cfg, device, stats, thresholds)
        print(f"[{args.exp}] fold{fold}: Total={metrics['Total_Score']:.4f} "
              f"(POR={metrics['Acc_POR']:.4f} PERM={metrics['Acc_PERM']:.4f} "
              f"SW={metrics['Acc_SW']:.4f}) old_thr={thresholds} new_thr={new_thr}")
        scores.append(metrics['Total_Score'])

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[{args.exp}] MEAN over {len(scores)} folds = "
          f"{np.mean(scores):.4f} +/- {np.std(scores):.4f}")


if __name__ == '__main__':
    main()
