"""
Main training script for RPPWLC neural network models (E200+).
Key fixes over E10x:
- Target standardization in log/log10 space
- Valid-masked gate BCE
- Physical-only augmentation
- BF16 forward, FP32 loss (no GradScaler)
- Curriculum: gate-only for first N epochs
- Threshold search during validation
"""
import argparse
import json
import gc
import os
import sys
import time
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from src.preprocessing import prepare_all_wells, load_config, get_feature_channel_names
from src.dataset import WellLogDataset, collate_fn
from src.losses import MultiTaskLoss
from src.metric import compute_metrics
from src.inference import infer_well
from src.postprocess import optimize_thresholds, apply_postprocess, inverse_transform_preds


def load_model(config, device):
    """Instantiate model based on config."""
    import inspect
    name = config['model']['name']
    all_kwargs = {k: v for k, v in config['model'].items() if k != 'name'}

    if name == 'tcn':
        from src.models.tcn import TCNModel
        valid = set(inspect.signature(TCNModel.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in all_kwargs.items() if k in valid}
        model = TCNModel(**kwargs)
    elif name == 'resunet1d':
        from src.models.resunet1d import ResUNet1D
        valid = set(inspect.signature(ResUNet1D.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in all_kwargs.items() if k in valid}
        model = ResUNet1D(**kwargs)
    elif name == 'resunet_transformer':
        from src.models.resunet_transformer import ResUNetTransformer
        valid = set(inspect.signature(ResUNetTransformer.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in all_kwargs.items() if k in valid}
        model = ResUNetTransformer(**kwargs)
    elif name == 'tcn_bigru':
        from src.models.tcn_bigru import TCNBiGRUModel
        valid = set(inspect.signature(TCNBiGRUModel.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in all_kwargs.items() if k in valid}
        model = TCNBiGRUModel(**kwargs)
    elif name == 'welllog_uformer':
        from src.models.welllog_uformer import WellLogUFormer
        valid = set(inspect.signature(WellLogUFormer.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in all_kwargs.items() if k in valid}
        model = WellLogUFormer(**kwargs)
    elif name == 'petroh':
        from src.models.petroh_net import PetroHNet
        valid = set(inspect.signature(PetroHNet.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in all_kwargs.items() if k in valid}
        model = PetroHNet(**kwargs)
    elif name == 'time_moe':
        from src.models.time_moe_net import PetroTimeMoE
        valid = set(inspect.signature(PetroTimeMoE.__init__).parameters.keys()) - {'self'}
        kwargs = {k: v for k, v in all_kwargs.items() if k in valid}
        model = PetroTimeMoE(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}")

    return model.to(device)


class EMA:
    """Exponential Moving Average of model parameters."""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters()}

    def update(self, model):
        for n, p in model.named_parameters():
            self.shadow[n] = self.decay * self.shadow[n] + (1 - self.decay) * p.data

    def apply(self, model):
        self.backup = {n: p.data.clone() for n, p in model.named_parameters()}
        for n, p in model.named_parameters():
            p.data = self.shadow[n]

    def restore(self, model):
        for n, p in model.named_parameters():
            p.data = self.backup[n]


def get_channel_names(rich=False):
    """Get ordered list of input channel names (shared with preprocessing)."""
    return get_feature_channel_names(rich=rich)


def get_physical_indices(channel_names):
    """Get indices of channels that should be augmented (physical measurements)."""
    base = {'GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT'}
    derived = {'log_RT', 'log_RXO', 'log_RT_RXO_ratio', 'CAL_minus_BIT', 'DEN_x_CNL'}
    wz = {f'{c}_wz' for c in base}
    physical_names = base | derived | wz
    return [i for i, name in enumerate(channel_names) if name in physical_names]


def compute_target_stats(wells, well_fold_map, fold_idx, config):
    """Compute target standardization stats from training wells only."""
    boundaries = config.get('boundaries', {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9})
    valid_ranges = config.get('valid_ranges', {
        'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]
    })
    por_delta = config.get('por_delta', 0.01)
    sw_delta = config.get('sw_delta', 1.0)

    all_por, all_perm, all_sw = [], [], []

    for log_id, data in wells.items():
        if well_fold_map.get(log_id) == fold_idx:
            continue  # skip val wells
        if 'targets' not in data or 'valid' not in data:
            continue

        targets = data['targets']
        bnd = data['boundaries']
        val = data['valid']

        # POR: non-boundary, valid
        if 'POR' in targets and 'POR' in val:
            por = targets['POR']
            mask = (bnd['POR'] < 0.5) & (val['POR'] > 0.5)
            if mask.any():
                all_por.append(np.log(np.clip(por[mask], 1e-6, None) + por_delta))

        # PERM: non-boundary, valid
        if 'PERM' in targets and 'PERM' in val:
            perm = targets['PERM']
            mask = (bnd['PERM'] < 0.5) & (val['PERM'] > 0.5)
            if mask.any():
                all_perm.append(np.log10(np.clip(perm[mask], 1e-6, None)))

        # SW: non-boundary, valid
        if 'SW' in targets and 'SW' in val:
            sw = targets['SW']
            mask = (bnd['SW'] < 0.5) & (val['SW'] > 0.5)
            if mask.any():
                all_sw.append(np.log(np.clip(sw[mask], 1e-6, None) + sw_delta))

    stats = {}
    for name, vals in [('por', all_por), ('perm', all_perm), ('sw', all_sw)]:
        if vals:
            v = np.concatenate(vals)
            stats[name] = {'mu': float(np.mean(v)), 'sigma': float(max(np.std(v), 1e-6))}
        else:
            stats[name] = {'mu': 0.0, 'sigma': 1.0}

    stats['por_delta'] = por_delta
    stats['sw_delta'] = sw_delta

    print(f"  Target stats:")
    print(f"    POR:  mu={stats['por']['mu']:.4f} sigma={stats['por']['sigma']:.4f} (n={sum(len(v) for v in all_por)})")
    print(f"    PERM: mu={stats['perm']['mu']:.4f} sigma={stats['perm']['sigma']:.4f} (n={sum(len(v) for v in all_perm)})")
    print(f"    SW:   mu={stats['sw']['mu']:.4f} sigma={stats['sw']['sigma']:.4f} (n={sum(len(v) for v in all_sw)})")

    return stats


def validate_full_well(model, wells_val, channel_names, cfg, device, stats, thresholds):
    """Run full-well sliding window inference on validation wells."""
    model.eval()
    all_por_true, all_perm_true, all_sw_true = [], [], []
    all_por_pred, all_perm_pred, all_sw_pred = [], [], []

    # Collect raw OOF for threshold search
    oof_gate_por, oof_gate_perm, oof_gate_sw = [], [], []
    oof_reg_por, oof_reg_perm, oof_reg_sw = [], [], []
    oof_true_por, oof_true_perm, oof_true_sw = [], [], []

    for log_id, well_data in tqdm(wells_val.items(), desc="Validating", ncols=80, leave=False):
        outputs = infer_well(model, well_data, channel_names,
                            window=cfg['training']['window'],
                            stride=cfg['training']['stride'],
                            device=device)

        if 'targets' not in well_data:
            continue
        targets = well_data['targets']

        # Apply postprocess with inverse transform
        final = apply_postprocess(outputs, thresholds, stats)

        # Collect raw OOF for threshold search
        N = len(well_data['depth'])
        oof_gate_por.append(outputs['gate_por'])
        oof_gate_perm.append(outputs['gate_perm'])
        oof_gate_sw.append(outputs['gate_sw'])
        oof_reg_por.append(outputs['reg_por'])
        oof_reg_perm.append(outputs['reg_perm'])
        oof_reg_sw.append(outputs['reg_sw'])

        for tgt in ['POR', 'PERM', 'SW']:
            true_vals = targets.get(tgt, None)
            pred_vals = final.get(tgt, None)
            if true_vals is not None and pred_vals is not None:
                if tgt == 'POR':
                    all_por_true.append(true_vals)
                    all_por_pred.append(pred_vals)
                    oof_true_por.append(true_vals)
                elif tgt == 'PERM':
                    all_perm_true.append(true_vals)
                    all_perm_pred.append(pred_vals)
                    oof_true_perm.append(true_vals)
                elif tgt == 'SW':
                    all_sw_true.append(true_vals)
                    all_sw_pred.append(pred_vals)
                    oof_true_sw.append(true_vals)

    if not all_por_true:
        return {'Total_Score': 0, 'Acc_POR': 0, 'Acc_PERM': 0, 'Acc_SW': 0}, thresholds

    metrics = compute_metrics(
        np.concatenate(all_por_true), np.concatenate(all_por_pred),
        np.concatenate(all_perm_true), np.concatenate(all_perm_pred),
        np.concatenate(all_sw_true), np.concatenate(all_sw_pred))

    # Threshold search on OOF
    if len(oof_true_por) > 0 and len(oof_true_perm) > 0:
        oof_preds_raw = {
            'gate_por': np.concatenate(oof_gate_por),
            'gate_perm': np.concatenate(oof_gate_perm),
            'gate_sw': np.concatenate(oof_gate_sw),
            'reg_por': np.concatenate(oof_reg_por),
            'reg_perm': np.concatenate(oof_reg_perm),
            'reg_sw': np.concatenate(oof_reg_sw),
        }
        oof_targets = {
            'POR': np.concatenate(oof_true_por),
            'PERM': np.concatenate(oof_true_perm),
            'SW': np.concatenate(oof_true_sw),
        }
        oof_boundaries = {}  # not needed for threshold search
        new_thresholds = optimize_thresholds(oof_preds_raw, oof_targets, oof_boundaries, stats)

        # Re-score with optimized thresholds
        final_opt = apply_postprocess(oof_preds_raw, new_thresholds, stats)
        metrics_opt = compute_metrics(
            oof_targets['POR'], final_opt['POR'],
            oof_targets['PERM'], final_opt['PERM'],
            oof_targets['SW'], final_opt['SW'])

        if metrics_opt['Total_Score'] > metrics['Total_Score']:
            metrics = metrics_opt
            thresholds = new_thresholds

    return metrics, thresholds


def train_fold(fold_idx, config, wells_all, well_fold_map, device, data_config):
    """Train one fold."""
    cfg = config
    tc = cfg['training']
    model_name = cfg['model']['name']
    # Derive experiment name from config file or use model name
    exp_name = cfg.get('experiment', f"E200_{model_name}")
    exp_dir = PROJECT_ROOT / 'experiments' / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Split wells
    train_wells = {k: v for k, v in wells_all.items() if well_fold_map.get(k) != fold_idx}
    val_wells = {k: v for k, v in wells_all.items() if well_fold_map.get(k) == fold_idx}

    print(f"\n{'='*60}")
    print(f"Fold {fold_idx}: {len(train_wells)} train wells, {len(val_wells)} val wells")
    print(f"{'='*60}")

    channel_names = get_channel_names(data_config.get('rich_features', False))
    in_channels = len(channel_names)
    cfg['model']['in_channels'] = in_channels

    # Compute target stats from training wells
    print("  Computing target stats...")
    target_stats = compute_target_stats(train_wells, well_fold_map, fold_idx, data_config)

    # Physical channel indices for augmentation
    physical_indices = get_physical_indices(channel_names)
    print(f"  Channels: {in_channels} total, {len(physical_indices)} physical")

    # Dataset
    aug_cfg = {
        'noise_std': tc.get('aug_noise_std', 0.01),
        'scale_range': tc.get('aug_scale_range', [0.98, 1.02]),
        'channel_dropout': tc.get('aug_channel_dropout', 2),
        'mask_prob': tc.get('aug_mask_prob', 0.05),
    }
    train_ds = WellLogDataset(train_wells, channel_names,
                              window=tc['window'],
                              crops_per_epoch=tc.get('crops_per_epoch', 2500),
                              augment=True, aug_config=aug_cfg,
                              physical_indices=physical_indices)
    train_loader = DataLoader(train_ds, batch_size=tc['batch_size'],
                              shuffle=True, num_workers=tc.get('num_workers', 4),
                              collate_fn=collate_fn, pin_memory=True, drop_last=True)

    # Model
    model = load_model(cfg, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: {model_name} ({n_params/1e6:.1f}M params)")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc['lr'],
                                   weight_decay=tc['weight_decay'])
    total_steps = tc['max_epochs'] * len(train_loader)
    warmup_steps = int(total_steps * tc.get('warmup_ratio', 0.05))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # EMA
    ema = EMA(model, decay=tc.get('ema_decay', 0.999))

    # Curriculum
    gate_only_epochs = tc.get('curriculum_gate_epochs', 0)

    # Training loop
    best_score = -1
    best_epoch = 0
    patience = tc.get('early_stopping', 8)
    patience_counter = 0
    current_thresholds = {'POR': 0.5, 'PERM': 0.5, 'SW': 0.5}

    for epoch in range(tc['max_epochs']):
        # Create loss with curriculum
        gate_only = epoch < gate_only_epochs
        lw = tc.get('loss_weights', {})
        criterion = MultiTaskLoss(
            target_stats=target_stats,
            w_por=lw.get('POR_reg', 0.30),
            w_perm=lw.get('PERM_reg', 0.35),
            w_sw=lw.get('SW_reg', 0.35),
            w_gate=lw.get('gate', 0.50),
            w_joint=lw.get('joint', 0.10),
            gate_only=gate_only,
            focal_gate=tc.get('focal_gate', False),
            focal_gamma=tc.get('focal_gamma', 2.0),
            reg_beta=tc.get('reg_beta', 0.5),
            reg_loss=tc.get('reg_loss', 'smooth_l1'),
            cap=tc.get('reg_cap', 1.0),
        ).to(device)

        model.train()
        epoch_loss = 0
        n_batches = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}{'[gate]' if gate_only else ''}", ncols=80, leave=False)
        for batch in pbar:
            x = batch['x'].to(device)
            targets = {k: v.to(device) for k, v in batch['targets'].items()}
            boundaries = {k: v.to(device) for k, v in batch['boundaries'].items()}
            valid = {k: v.to(device) for k, v in batch['valid'].items()}

            optimizer.zero_grad()
            # BF16 forward, FP32 loss
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                preds = model(x)

            loss, loss_dict = criterion(preds, targets, boundaries, valid)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get('gradient_clip', 1.0))
            optimizer.step()
            scheduler.step()

            ema.update(model)
            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        avg_loss = epoch_loss / max(n_batches, 1)
        dt = time.time() - t0
        print(f"  Epoch {epoch}: loss={avg_loss:.4f} time={dt:.0f}s")

        # Validate every 2 epochs
        if epoch % 2 == 0 or epoch == tc['max_epochs'] - 1:
            ema.apply(model)
            metrics, updated_thresholds = validate_full_well(
                model, val_wells, channel_names, cfg, device, target_stats, current_thresholds)
            ema.restore(model)

            score = metrics['Total_Score']
            print(f"  Val: Acc_POR={metrics['Acc_POR']:.4f} Acc_PERM={metrics['Acc_PERM']:.4f} "
                  f"Acc_SW={metrics['Acc_SW']:.4f} Total={score:.4f}")
            print(f"  Thresholds: {updated_thresholds}")

            if score > best_score:
                best_score = score
                best_epoch = epoch
                patience_counter = 0
                current_thresholds = updated_thresholds

                # Save best checkpoint with stats and thresholds
                ema.apply(model)
                ckpt_path = exp_dir / f'fold{fold_idx}_best.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'score': score,
                    'metrics': metrics,
                    'config': cfg,
                    'target_stats': target_stats,
                    'thresholds': updated_thresholds,
                    'channel_names': channel_names,
                }, ckpt_path)
                ema.restore(model)
                print(f"  Best model saved (score={score:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch} (best={best_score:.4f} at epoch {best_epoch})")
                    break

    # Save final metrics
    final_metrics = {
        'fold': fold_idx,
        'best_score': best_score,
        'best_epoch': best_epoch,
        'total_epochs': epoch + 1,
        'model': model_name,
        'experiment': exp_name,
        'thresholds': current_thresholds,
        'target_stats': {k: v for k, v in target_stats.items() if k in ['por', 'perm', 'sw']},
    }
    with open(exp_dir / f'fold{fold_idx}_metrics.json', 'w') as f:
        json.dump(final_metrics, f, indent=2)

    # Save thresholds separately
    with open(exp_dir / 'gate_thresholds.json', 'w') as f:
        json.dump(current_thresholds, f, indent=2)

    gc.collect()
    torch.cuda.empty_cache()
    return best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--fold', type=int, default=-1, help='Fold index (-1 = all folds)')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--rich', action='store_true', help='Use the full engineered feature set')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data config
    data_config = load_config()
    if args.rich or config.get('rich_features'):
        data_config['rich_features'] = True

    # Prepare wells (with new preprocessing)
    cache_dir = PROJECT_ROOT / 'cache' / (
        'train_wells_rich' if data_config.get('rich_features') else 'train_wells_v2')
    print("Loading and preparing wells...")
    wells = prepare_all_wells(PROJECT_ROOT / data_config['train_dir'],
                              config=data_config, has_targets=True,
                              cache_dir=cache_dir)
    print(f"  Loaded {len(wells)} wells")

    # Load folds
    folds_path = PROJECT_ROOT / 'folds' / 'folds.csv'
    if not folds_path.exists():
        print("Creating folds...")
        from scripts.make_folds import create_folds
        create_folds(wells, folds_path)

    import pandas as pd
    folds_df = pd.read_csv(folds_path)
    well_fold_map = dict(zip(folds_df['logId'], folds_df['fold']))

    # Train
    folds = range(5) if args.fold < 0 else [args.fold]
    scores = []
    for fold in folds:
        score = train_fold(fold, config, wells, well_fold_map, device, data_config)
        scores.append(score)

    print(f"\n{'='*60}")
    print(f"Results: {[f'{s:.4f}' for s in scores]}")
    print(f"Mean: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
