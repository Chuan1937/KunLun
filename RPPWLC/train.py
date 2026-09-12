"""
Main training script for RPPWLC neural network models.
Usage:
    python train.py --config configs/tcn.yaml --fold 0
    python train.py --config configs/resunet.yaml --fold 0
    python train.py --config configs/resunet_transformer.yaml --fold 0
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
from src.preprocessing import prepare_all_wells, load_config
from src.dataset import WellLogDataset, collate_fn
from src.losses import MultiTaskLoss
from src.metric import compute_metrics
from src.inference import infer_well
from src.postprocess import optimize_thresholds, apply_postprocess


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


def get_channel_names():
    """Get ordered list of input channel names."""
    base = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
    derived = ['log_RT', 'log_RXO', 'log_RT_RXO_ratio', 'CAL_minus_BIT', 'DEN_x_CNL']
    angular = ['AZIM_sin', 'AZIM_cos', 'DEVI_sin', 'DEVI_cos']
    depth = ['depth_norm', 'depth_from_top']
    wz = [f'{c}_wz' for c in base]
    masks = [f'{c}_mask' for c in base]
    return base + derived + angular + depth + wz + masks


def validate_full_well(model, wells_val, channel_names, cfg, device):
    """Run full-well sliding window inference on validation wells."""
    model.eval()
    all_por_true, all_perm_true, all_sw_true = [], [], []
    all_por_pred, all_perm_pred, all_sw_pred = [], [], []

    for log_id, well_data in tqdm(wells_val.items(), desc="Validating", ncols=80, leave=False):
        outputs = infer_well(model, well_data, channel_names,
                            window=cfg['training']['window'],
                            stride=cfg['training']['stride'],
                            device=device)

        # Get targets
        if 'targets' not in well_data:
            continue
        targets = well_data['targets']
        boundaries = well_data['boundaries']

        # For now, use gate threshold 0.5 (will optimize later)
        thresh = {'POR': 0.5, 'PERM': 0.5, 'SW': 0.5}
        final = apply_postprocess(outputs, thresh)

        for tgt in ['POR', 'PERM', 'SW']:
            true_vals = targets.get(tgt, None)
            pred_vals = final.get(tgt, None)
            if true_vals is not None and pred_vals is not None:
                if tgt == 'POR':
                    all_por_true.append(true_vals)
                    all_por_pred.append(pred_vals)
                elif tgt == 'PERM':
                    all_perm_true.append(true_vals)
                    all_perm_pred.append(pred_vals)
                elif tgt == 'SW':
                    all_sw_true.append(true_vals)
                    all_sw_pred.append(pred_vals)

    if not all_por_true:
        return {'Total_Score': 0, 'Acc_POR': 0, 'Acc_PERM': 0, 'Acc_SW': 0}

    metrics = compute_metrics(
        np.concatenate(all_por_true), np.concatenate(all_por_pred),
        np.concatenate(all_perm_true), np.concatenate(all_perm_pred),
        np.concatenate(all_sw_true), np.concatenate(all_sw_pred))
    return metrics


def train_fold(fold_idx, config, wells_all, well_fold_map, device):
    """Train one fold."""
    cfg = config
    tc = cfg['training']
    model_name = cfg['model']['name']
    exp_dir = PROJECT_ROOT / 'experiments' / f'E10{0 if model_name=="tcn" else (1 if model_name=="resunet1d" else 2)}_{model_name}'
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Split wells
    train_wells = {k: v for k, v in wells_all.items() if well_fold_map.get(k) != fold_idx}
    val_wells = {k: v for k, v in wells_all.items() if well_fold_map.get(k) == fold_idx}

    print(f"\n{'='*60}")
    print(f"Fold {fold_idx}: {len(train_wells)} train wells, {len(val_wells)} val wells")
    print(f"{'='*60}")

    channel_names = get_channel_names()
    in_channels = len(channel_names)
    cfg['model']['in_channels'] = in_channels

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
                              augment=True, aug_config=aug_cfg)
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
    # Scheduler: warmup + cosine
    total_steps = tc['max_epochs'] * len(train_loader)
    warmup_steps = int(total_steps * tc.get('warmup_ratio', 0.05))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Loss
    lw = tc.get('loss_weights', {})
    criterion = MultiTaskLoss(
        w_por=lw.get('POR_reg', 0.30),
        w_perm=lw.get('PERM_reg', 0.35),
        w_sw=lw.get('SW_reg', 0.35),
        w_gate=lw.get('gate', 0.50),
        w_joint=lw.get('joint', 0.10),
    )

    # EMA
    ema = EMA(model, decay=tc.get('ema_decay', 0.999))

    # AMP
    scaler = torch.amp.GradScaler('cuda')
    use_amp = True

    # Training loop
    best_score = -1
    best_epoch = 0
    patience = tc.get('early_stopping', 8)
    patience_counter = 0

    for epoch in range(tc['max_epochs']):
        model.train()
        epoch_loss = 0
        n_batches = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", ncols=80, leave=False)
        for batch in pbar:
            x = batch['x'].to(device)
            targets = {k: v.to(device) for k, v in batch['targets'].items()}
            boundaries = {k: v.to(device) for k, v in batch['boundaries'].items()}

            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                preds = model(x)
                loss, loss_dict = criterion(preds, targets, boundaries)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get('gradient_clip', 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ema.update(model)
            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        avg_loss = epoch_loss / max(n_batches, 1)
        dt = time.time() - t0
        print(f"  Epoch {epoch}: loss={avg_loss:.4f} time={dt:.0f}s")

        # Validate every 2 epochs (full well inference is expensive)
        if epoch % 2 == 0 or epoch == tc['max_epochs'] - 1:
            # Use EMA weights for validation
            ema.apply(model)
            metrics = validate_full_well(model, val_wells, channel_names, cfg, device)
            ema.restore(model)

            score = metrics['Total_Score']
            print(f"  Val: Acc_POR={metrics['Acc_POR']:.4f} Acc_PERM={metrics['Acc_PERM']:.4f} "
                  f"Acc_SW={metrics['Acc_SW']:.4f} Total={score:.4f}")

            if score > best_score:
                best_score = score
                best_epoch = epoch
                patience_counter = 0
                # Save best checkpoint (EMA weights)
                ema.apply(model)
                ckpt_path = exp_dir / f'fold{fold_idx}_best.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'score': score,
                    'metrics': metrics,
                    'config': cfg,
                }, ckpt_path)
                ema.restore(model)
                print(f"  ✓ Best model saved (score={score:.4f})")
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
    }
    with open(exp_dir / f'fold{fold_idx}_metrics.json', 'w') as f:
        json.dump(final_metrics, f, indent=2)

    gc.collect()
    torch.cuda.empty_cache()
    return best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--fold', type=int, default=-1, help='Fold index (-1 = all folds)')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Seed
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

    # Prepare wells
    cache_dir = PROJECT_ROOT / 'cache' / 'train_wells'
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
        score = train_fold(fold, config, wells, well_fold_map, device)
        scores.append(score)

    print(f"\n{'='*60}")
    print(f"Results: {[f'{s:.4f}' for s in scores]}")
    print(f"Mean: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
