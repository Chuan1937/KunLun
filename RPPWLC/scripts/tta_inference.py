"""Test-Time Augmentation with existing E501T (UFormer) checkpoints.

Loads trained E501T models, runs inference with multiple noise perturbations,
and averages predictions to reduce variance on non-boundary points.

Usage:
    cd RPPWLC && python scripts/tta_inference.py [--n-aug 5] [--noise-std 0.02]
"""
import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, TARGETS, TW, VR, off_acc, search_threshold, load_fold_map
from src.preprocessing import prepare_all_wells, load_config, get_feature_channel_names
from src.inference import infer_well
from src.postprocess import inverse_transform_preds


def load_model_from_ckpt(ckpt_path, device):
    """Load model from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt['config']
    
    import inspect
    name = cfg['model']['name']
    if name == 'welllog_uformer':
        from src.models.welllog_uformer import WellLogUFormer
        valid_params = set(inspect.signature(WellLogUFormer.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in cfg['model'].items() if k in valid_params}
        model = WellLogUFormer(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}")
    
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model, cfg, ckpt.get('channel_names'), ckpt.get('target_stats')


@torch.no_grad()
def infer_well_tta(model, well_data, channel_names, n_aug=5, noise_std=0.02,
                   window=1024, stride=256, device='cuda'):
    """Run inference with test-time augmentation.
    
    For each augmentation: add Gaussian noise to input features, run inference.
    Average all predictions.
    """
    base_output = infer_well(model, well_data, channel_names,
                             window=window, stride=stride, device=device)
    
    all_gates = {k: [base_output[k]] for k in ['gate_por', 'gate_perm', 'gate_sw']}
    all_regs = {k: [base_output[k]] for k in ['reg_por', 'reg_perm', 'reg_sw']}
    
    for aug_i in range(n_aug):
        # Perturb well data
        aug_well = {}
        for key, val in well_data.items():
            if key == 'channels':
                aug_channels = {}
                for ch_name, ch_data in val.items():
                    if '_mask' not in ch_name and ch_name not in ['depth_norm', 'depth_from_top']:
                        noise = np.random.normal(0, noise_std, ch_data.shape).astype(np.float32)
                        ch_std = max(np.nanstd(ch_data[ch_data != -99999.0]), 1e-6)
                        aug_channels[ch_name] = ch_data + noise * ch_std
                    else:
                        aug_channels[ch_name] = ch_data
                aug_well[key] = aug_channels
            else:
                aug_well[key] = val
        
        output = infer_well(model, aug_well, channel_names,
                           window=window, stride=stride, device=device)
        for k in all_gates:
            all_gates[k].append(output[k])
        for k in all_regs:
            all_regs[k].append(output[k])
    
    # Average predictions
    result = {}
    for k in all_gates:
        result[k] = np.mean(all_gates[k], axis=0)
    for k in all_regs:
        result[k] = np.mean(all_regs[k], axis=0)
    
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='E501T_rich_norm_uformer')
    ap.add_argument('--n-aug', type=int, default=5)
    ap.add_argument('--noise-std', type=float, default=0.02)
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    
    exp_dir = PROJECT_ROOT / 'experiments' / args.exp
    out_dir = PROJECT_ROOT / (args.out or f'experiments/{args.exp}_tta{args.n_aug}')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    run_folds = [int(x) for x in args.folds.split(',')]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"TTA: {args.n_aug} augmentations, noise_std={args.noise_std}")
    
    # Load wells
    data_config = load_config()
    data_config['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / data_config['train_dir'],
                              config=data_config, has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    well_fold_map = load_fold_map()
    
    # Collect OOF predictions
    oof = {t: {'gate': {}, 'reg': {}, 'y': {}, 'valid': {}, 'bnd': {}} for t in TARGETS}
    
    for fold in run_folds:
        ckpt_path = exp_dir / f'fold{fold}_best.pt'
        if not ckpt_path.exists():
            print(f"Fold {fold}: checkpoint not found, skipping")
            continue
        
        model, cfg, channel_names, stats = load_model_from_ckpt(ckpt_path, device)
        val_wells = {k: v for k, v in wells.items() if well_fold_map.get(k) == fold}
        
        print(f"\nFold {fold}: {len(val_wells)} val wells, TTA={args.n_aug}")
        
        for log_id, well_data in val_wells.items():
            t0 = time.time()
            output = infer_well_tta(model, well_data, channel_names,
                                   n_aug=args.n_aug, noise_std=args.noise_std,
                                   window=cfg['training']['window'],
                                   stride=cfg['training']['stride'],
                                   device=device)
            # Inverse transform from standardized log-space to original scale
            if stats:
                output = inverse_transform_preds(output, stats)
            dt = time.time() - t0
            
            N = len(well_data['depth'])
            for t in TARGETS:
                key_g = f'gate_{t.lower()}'
                key_r = f'reg_{t.lower()}'
                oof[t]['gate'][log_id] = output[key_g]
                oof[t]['reg'][log_id] = output[key_r]
                if 'targets' in well_data and t in well_data['targets']:
                    oof[t]['y'][log_id] = well_data['targets'][t]
                    oof[t]['valid'][log_id] = well_data['valid'][t]
                    oof[t]['bnd'][log_id] = well_data['boundaries'][t]
            
            print(f"  {log_id[:12]}: {dt:.1f}s")
        
        del model; gc.collect(); torch.cuda.empty_cache()
    
    # Build flat arrays
    all_lids = sorted(oof[TARGETS[0]]['gate'].keys())
    arrays = {}
    for t in TARGETS:
        for field in ['gate', 'reg', 'y', 'valid', 'bnd']:
            vals = []
            for lid in all_lids:
                if lid in oof[t][field]:
                    vals.append(oof[t][field][lid])
                else:
                    vals.append(np.zeros(0))
            arrays[f'{t}_{field}'] = np.concatenate(vals)
    
    folds_arr = []
    for lid in all_lids:
        N = len(oof[TARGETS[0]]['gate'][lid])
        folds_arr.extend([well_fold_map[lid]] * N)
    arrays['folds'] = np.array(folds_arr)
    
    # Evaluate
    print(f"\n{'='*60}")
    print(f"TTA Results (n_aug={args.n_aug}, noise={args.noise_std})")
    print(f"{'='*60}")
    
    total_tta = 0
    for t in TARGETS:
        y = arrays[f'{t}_y'].astype(np.float64)
        v = arrays[f'{t}_valid'].astype(bool)
        bnd = arrays[f'{t}_bnd'].astype(bool)
        nb = v & ~bnd & np.isfinite(y)
        gate = arrays[f'{t}_gate']
        reg = np.clip(arrays[f'{t}_reg'], *VR[t])
        folds = arrays['folds']
        
        thrs = {}
        for f in sorted(np.unique(folds)):
            fit = v & (folds != f)
            thrs[int(f)], _ = search_threshold(gate[fit], reg[fit], y[fit], t)
        thr_pt = np.array([thrs[int(f)] for f in folds])
        pred = np.where(gate >= thr_pt, BOUND[t], reg)
        
        full_acc = float(off_acc(y[v], pred[v], t).mean())
        nb_acc = float(off_acc(y[nb], reg[nb], t).mean())
        contrib = TW[t] * full_acc * 100
        total_tta += contrib
        
        print(f"{t}: full={full_acc:.4f} nb={nb_acc:.4f} contrib={contrib:.2f}")
    
    print(f"\nTTA Total: {total_tta:.3f}")
    print(f"Fus baseline: 80.508")
    print(f"Delta: {total_tta-80.508:+.3f}")
    
    # Save
    np.savez_compressed(out_dir / 'tta_oof.npz', **arrays)
    json.dump({'total': total_tta, 'n_aug': args.n_aug, 'noise_std': args.noise_std},
              open(out_dir / 'metrics.json', 'w'), indent=2)
    print(f"Saved to {out_dir}")


if __name__ == '__main__':
    main()
