"""R14xx A/B/C/D: controlled SW continuous-regression study (fixed Time-MoE).

Two factors, one development fold:
  task: multitask (POR/PERM/SW gate+reg)  vs  sw_only (SW non-boundary reg only)
  aug : original augmentation             vs  all augmentation off

All four runs share seed, budget, split, window and base loss. Checkpoints are
selected by the SAME metric: the official SW score on TRUE non-boundary valid
points (ungated continuous prediction). The frozen old gate is applied only for
the full-total reporting, never during selection.

Usage:
    python scripts/train_sw.py --task sw_only --aug off --fold 0 --exp R1410_sw_D
"""
import argparse
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

import yaml
from src.preprocessing import prepare_all_wells, load_config
from src.dataset import WellLogDataset, collate_fn
from src.losses import MultiTaskLoss
from src.inference import infer_well
from oof_common import BOUND, TW, VR, off_acc, search_threshold
from train import (EMA, compute_target_stats, get_channel_names,
                   get_physical_indices, load_model)

AUG_ON = {'noise_std': 0.01, 'scale_range': [0.98, 1.02],
          'channel_dropout': 2, 'mask_prob': 0.05}
AUG_OFF = {'noise_std': 0.0, 'scale_range': [1.0, 1.0],
           'channel_dropout': 0, 'mask_prob': 0.0}
CORE_CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT',
               'DEVI', 'BIT']


def get_raw_channel_names():
    """raw curves + observation masks + depth (24 channels), no derived copies."""
    return CORE_CURVES + [f'{c}_mask' for c in CORE_CURVES] + \
        ['depth_norm', 'depth_from_top']


def get_core_channel_names():
    """Pointwise-consistent core input: base + derived + angular + depth + mask.

    Excludes wz / rolling-context / rich ``ft_*`` so that every channel is a
    pointwise function of the base curves (or independent), making augmentation
    exactly consistent. 33 channels.
    """
    base = CORE_CURVES
    derived = ['log_RT', 'log_RXO', 'log_RT_RXO_ratio', 'CAL_minus_BIT', 'DEN_x_CNL']
    angular = ['AZIM_sin', 'AZIM_cos', 'DEVI_sin', 'DEVI_cos']
    depth = ['depth_norm', 'depth_from_top']
    masks = [f'{c}_mask' for c in CORE_CURVES]
    return base + derived + angular + depth + masks


def compute_noise_scale(train_wells, base_names, frac):
    """Per-curve robust noise scale (IQR/1.349) estimated on training wells."""
    out = {}
    for c in base_names:
        vals = [wd['channels'][c] for wd in train_wells.values()
                if c in wd['channels']]
        if not vals:
            continue
        v = np.concatenate([np.asarray(x, dtype=np.float64) for x in vals])
        q1, q3 = np.percentile(v, [25, 75])
        rs = (q3 - q1) / 1.349
        out[c] = float(frac * rs) if rs > 0 else 0.0
    return out
FROZEN_GATE_THR = {'POR': None, 'PERM': None, 'SW': None}


def inv(target, z, stats):
    if target == 'PERM':
        return 10 ** (z * stats['perm']['sigma'] + stats['perm']['mu'])
    if target == 'POR':
        return np.exp(z * stats['por']['sigma'] + stats['por']['mu']) - stats.get('por_delta', 0.01)
    return np.exp(z * stats['sw']['sigma'] + stats['sw']['mu']) - stats.get('sw_delta', 1.0)


def infer_reg_sw(model, wells, channel_names, cfg, device, stats):
    """Full-well inference -> raw SW regression, concatenated in wells order."""
    out = []
    for lid, wd in wells.items():
        o = infer_well(model, wd, channel_names, window=cfg['training']['window'],
                       stride=cfg['training']['stride'], device=device)
        out.append(inv('SW', o['reg_sw'], stats))
    return np.concatenate(out)


def sw_masks(wells):
    y, v, b = [], [], []
    for lid, wd in wells.items():
        y.append(wd['targets']['SW'])
        v.append(wd['valid']['SW'])
        b.append(wd['boundaries']['SW'])
    return (np.concatenate(y).astype(np.float64),
            np.concatenate(v).astype(bool), np.concatenate(b).astype(bool))


def sw_nb_score(y, v, b, pred):
    nb = v & ~b & np.isfinite(pred)
    return float(off_acc(y[nb], pred[nb], 'SW').mean()), nb.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['multitask', 'sw_only'], default='sw_only')
    ap.add_argument('--aug', choices=['on', 'off', 'missing', 'noise'], default='off')
    ap.add_argument('--feature-subset', choices=['rich', 'mid', 'core', 'raw'],
                    default='rich')
    ap.add_argument('--noise-frac', type=float, default=0.02)
    ap.add_argument('--encoder-lr-scale', type=float, default=1.0,
                    help='lr multiplier for pretrained encoder params when --init-ckpt is set')
    ap.add_argument('--deterministic', action='store_true',
                    help='deterministic cudnn + seeded data workers (repeatable runs)')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--config', default='configs/e700m.yaml')
    ap.add_argument('--exp', default='R1410_sw')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--epochs', type=int, default=0, help='override max_epochs')
    ap.add_argument('--crops', type=int, default=0, help='override crops_per_epoch')
    ap.add_argument('--batch', type=int, default=0, help='override batch_size')
    ap.add_argument('--init-ckpt', default='', help='SSL trunk checkpoint to initialize from')
    ap.add_argument('--val-every', type=int, default=2)
    ap.add_argument('--window', type=int, default=0, help='override training window')
    ap.add_argument('--progress', action='store_true')
    ap.add_argument('--max-train-wells', type=int, default=16)
    ap.add_argument('--base-dir', default='experiments/R1300_selector')
    args = ap.parse_args()

    with open(PROJECT_ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    tc = cfg['training']
    if args.epochs:
        tc['max_epochs'] = args.epochs
    if args.crops:
        tc['crops_per_epoch'] = args.crops
    if args.batch:
        tc['batch_size'] = args.batch
    if args.window:
        tc['window'] = args.window
    if args.task == 'sw_only':
        tc['curriculum_gate_epochs'] = 0
        tc['loss_weights'] = {'POR_reg': 0.0, 'PERM_reg': 0.0, 'SW_reg': 1.0,
                              'gate': 0.0, 'joint': 0.0}
    if args.aug == 'on':
        augment, aug_mode, aug = True, 'legacy', dict(AUG_ON)
    elif args.aug == 'off':
        augment, aug_mode, aug = False, 'legacy', dict(AUG_OFF)
    else:  # missing / noise -> consistent modes
        augment, aug_mode, aug = True, args.aug, dict(AUG_OFF)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = not args.deterministic
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=(not args.deterministic))

    def _worker_init(worker_id):
        s = (torch.initial_seed() + worker_id) % (2 ** 32)
        np.random.seed(s)
        random.seed(s)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_config = load_config()
    if cfg.get('rich_features') or True:
        data_config['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / data_config['train_dir'],
                              config=data_config, has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    folds_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds_df['logId'], folds_df['fold']))
    train_wells = {k: v for k, v in wells.items() if wf.get(k) != args.fold}
    val_wells = {k: v for k, v in wells.items() if wf.get(k) == args.fold}

    if args.feature_subset == 'core':
        channel_names = get_core_channel_names()
    elif args.feature_subset == 'raw':
        channel_names = get_raw_channel_names()
    elif args.feature_subset == 'mid':
        channel_names = get_channel_names(False)   # base+derived+angular+depth+wz+mask+context
    else:
        channel_names = get_channel_names(True)
    cfg['model']['in_channels'] = len(channel_names)
    stats = compute_target_stats(train_wells, wf, args.fold, data_config)
    phys = get_physical_indices(channel_names)
    base_names = [c for c in CORE_CURVES if c in channel_names]
    noise_scale = (compute_noise_scale(train_wells, base_names, args.noise_frac)
                   if args.aug == 'noise' else {})
    print(f'channels={len(channel_names)} subset={args.feature_subset} '
          f'aug={args.aug}({aug_mode}) noise_frac={args.noise_frac}')

    train_ds = WellLogDataset(train_wells, channel_names, window=tc['window'],
                              crops_per_epoch=tc.get('crops_per_epoch', 3000),
                              augment=augment, aug_config=aug,
                              physical_indices=phys, aug_mode=aug_mode,
                              sample_interval=data_config.get('sample_interval', 0.1),
                              phys_ranges=data_config.get('physical_ranges', {}),
                              noise_scale=noise_scale)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=tc['batch_size'], shuffle=True,
                              num_workers=tc.get('num_workers', 4),
                              collate_fn=collate_fn, pin_memory=True, drop_last=True,
                              worker_init_fn=_worker_init if args.deterministic else None,
                              generator=g if args.deterministic else None)

    # count SW non-boundary points that contribute to the loss
    ty, tv, tb = sw_masks(train_wells)
    n_sw_loss_pts = int((tv & ~tb).sum())

    # frozen arrays for the val fold (from R1300 base table)
    sb = pd.read_parquet(PROJECT_ROOT / args.base_dir / 'selector_base.parquet')
    sv = sb[sb['logId'].isin(val_wells)].reset_index(drop=True)
    exp_lids = np.concatenate([np.array([w] * len(val_wells[w]['depth']))
                               for w in val_wells])
    assert (sv['logId'].astype(str).values == exp_lids).all(), "val order mismatch"
    # fixed frozen thresholds from training wells (same for all four runs)
    trm = sb[~sb['logId'].isin(val_wells)]
    thr = {}
    for t in ['POR', 'PERM', 'SW']:
        mm = (trm[f'{t}_valid'].values
              & np.isfinite(trm[f'{t}_gate_fus'].values)
              & np.isfinite(trm[f'{t}_reg_fus'].values))
        thr[t] = search_threshold(
            trm[f'{t}_gate_fus'].values[mm], trm[f'{t}_reg_fus'].values[mm],
            trm[f'{t}_y'].values[mm], t)[0]
    print(f"frozen thresholds (from train wells): {thr}")

    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)

    if args.deterministic:
        cfg['model']['det_upsample'] = True
    model = load_model(cfg, device)
    if args.init_ckpt:
        sd = torch.load(args.init_ckpt, map_location=device, weights_only=False)['model_state_dict']
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f'  init from {args.init_ckpt}: missing={len(missing)} unexpected={len(unexpected)}')
    if args.init_ckpt and args.encoder_lr_scale != 1.0:
        enc, head_p = [], []
        for n, p in model.named_parameters():
            (head_p if (n.startswith('head.') or n.startswith('dist_head.')) else enc).append(p)
        optimizer = torch.optim.AdamW([
            {'params': enc, 'lr': tc['lr'] * args.encoder_lr_scale},
            {'params': head_p, 'lr': tc['lr']}],
            lr=tc['lr'], weight_decay=tc['weight_decay'])
        print(f'  param groups: encoder={len(enc)} lr_scale={args.encoder_lr_scale}, '
              f'head={len(head_p)}')
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=tc['lr'],
                                      weight_decay=tc['weight_decay'])
    total_steps = tc['max_epochs'] * len(train_loader)
    warmup = int(total_steps * tc.get('warmup_ratio', 0.05))

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = EMA(model, decay=tc.get('ema_decay', 0.999))
    lw = tc['loss_weights']
    criterion = MultiTaskLoss(target_stats=stats, w_por=lw.get('POR_reg', 0),
                              w_perm=lw.get('PERM_reg', 0), w_sw=lw.get('SW_reg', 1),
                              w_gate=lw.get('gate', 0), w_joint=lw.get('joint', 0),
                              gate_only=False, focal_gate=tc.get('focal_gate', True),
                              focal_gamma=tc.get('focal_gamma', 2.0),
                              reg_beta=tc.get('reg_beta', 0.05),
                              reg_loss='smooth_l1').to(device)

    vy, vv, vb = sw_masks(val_wells)
    vy_tr, vv_tr, vb_tr = sw_masks(train_wells)
    ckpt_log = []
    best = {'score': -1, 'epoch': -1}
    patience = tc.get('early_stopping', 10) // max(1, args.val_every)
    patience_counter = 0

    for epoch in range(tc['max_epochs']):
        criterion.gate_only = (args.task == 'multitask'
                               and epoch < tc.get('curriculum_gate_epochs', 0))
        model.train(); el = 0; nb = 0; t0 = time.time()
        pbar = tqdm(train_loader, desc=f"{args.exp} ep{epoch}", ncols=80, leave=False, disable=not args.progress)
        for batch in pbar:
            x = batch['x'].to(device)
            targets = {k: v.to(device) for k, v in batch['targets'].items()}
            boundaries = {k: v.to(device) for k, v in batch['boundaries'].items()}
            valid = {k: v.to(device) for k, v in batch['valid'].items()}
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                preds = model(x)
            loss, _ = criterion(preds, targets, boundaries, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get('gradient_clip', 1.0))
            optimizer.step(); scheduler.step(); ema.update(model)
            el += loss.item(); nb += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        print(f"  ep{epoch}: loss={el/max(nb,1):.4f} {time.time()-t0:.0f}s", flush=True)

        if (epoch % args.val_every == 0) or (epoch == tc['max_epochs'] - 1):
            ema.apply(model)
            pv = infer_reg_sw(model, val_wells, channel_names, cfg, device, stats)
            s_nb, _ = sw_nb_score(vy, vv, vb, pv)
            ema.restore(model)
            ckpt_log.append({'epoch': epoch, 'val_sw_nb': s_nb})
            print(f"    val SW non-boundary={s_nb:.4f}", flush=True)
            if s_nb > best['score']:
                best = {'score': s_nb, 'epoch': epoch}
                patience_counter = 0
                ema.apply(model)
                torch.save({'model_state_dict': model.state_dict(), 'config': cfg,
                            'target_stats': stats, 'channel_names': channel_names,
                            'epoch': epoch, 'val_sw_nb': s_nb},
                           out / f'fold{args.fold}_best.pt')
                ema.restore(model)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  early stop at ep{epoch} (best {best['score']:.4f} "
                          f"@ep{best['epoch']})", flush=True)
                    break

    # ---- final evaluation with the best checkpoint ----
    ck = torch.load(out / f'fold{args.fold}_best.pt', map_location=device,
                    weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    pv = infer_reg_sw(model, val_wells, channel_names, cfg, device, stats)
    s_val_nb, n_val_nb = sw_nb_score(vy, vv, vb, pv)

    # clean train fit on a subset of training wells
    tr_sub = {k: train_wells[k] for k in list(sorted(train_wells))[:args.max_train_wells]}
    pt = infer_reg_sw(model, tr_sub, channel_names, cfg, device, stats)
    ty_s, tv_s, tb_s = sw_masks(tr_sub)
    s_tr_nb, _ = sw_nb_score(ty_s, tv_s, tb_s, pt)

    # frozen-gate full total on the val fold
    new_sw = np.clip(pv, *VR['SW'])
    frozen_sw = np.where(sv['SW_gate_fus'].values >= thr['SW'], BOUND['SW'], new_sw)
    frozen_por = np.where(sv['POR_gate_fus'].values >= thr['POR'], BOUND['POR'],
                          sv['POR_reg_fus'].values)
    frozen_perm = np.where(sv['PERM_gate_fus'].values >= thr['PERM'], BOUND['PERM'],
                           sv['PERM_reg_fus'].values)
    acc = {}
    for t, pred in [('POR', frozen_por), ('PERM', frozen_perm), ('SW', frozen_sw)]:
        yv = sv[f'{t}_y'].values; vvm = sv[f'{t}_valid'].values
        acc[t] = float(off_acc(yv[vvm], pred[vvm], t).mean())
    full_total = 100 * sum(TW[t] * acc[t] for t in ['POR', 'PERM', 'SW'])
    # frozen-reference full total (no new SW model; fusion SW reg + frozen gate)
    fz_sw = np.where(sv['SW_gate_fus'].values >= thr['SW'], BOUND['SW'],
                     sv['SW_reg_fus'].values)
    accf = {'POR': acc['POR'], 'PERM': acc['PERM'],
            'SW': float(off_acc(vy[vv], fz_sw[vv], 'SW').mean())}
    frozen_full_total = 100 * sum(TW[t] * accf[t] for t in ['POR', 'PERM', 'SW'])

    # per-well SW non-boundary deltas vs frozen fused reg
    frozen_nb_reg = np.where(sv['SW_gate_fus'].values >= thr['SW'], BOUND['SW'],
                             sv['SW_reg_fus'].values)
    pw = []
    pos = 0
    for lid in sorted(val_wells):
        N = len(val_wells[lid]['depth'])
        sl = slice(pos, pos + N); pos += N
        m = vv[sl] & ~vb[sl] & np.isfinite(pv[sl])
        if m.sum():
            a_new = float(off_acc(vy[sl][m], new_sw[sl][m], 'SW').mean())
            a_frz = float(off_acc(vy[sl][m], sv['SW_reg_fus'].values[sl][m], 'SW').mean())
            pw.append({'logId': lid, 'n_nb': int(m.sum()),
                       'new_nb': a_new, 'frozen_reg_nb': a_frz, 'delta': a_new - a_frz})
    pd.DataFrame(pw).to_csv(out / 'per_well.csv', index=False)

    metrics = {
        'experiment': args.exp, 'task': args.task, 'aug': args.aug,
        'aug_mode': aug_mode, 'feature_subset': args.feature_subset,
        'n_channels': len(channel_names), 'noise_frac': args.noise_frac,
        'deterministic': bool(args.deterministic), 'init_ckpt': args.init_ckpt,
        'encoder_lr_scale': args.encoder_lr_scale,
        'fold': args.fold, 'seed': args.seed, 'epochs': tc['max_epochs'],
        'window': tc['window'], 'crops_per_epoch': tc.get('crops_per_epoch'),
        'n_sw_loss_points': n_sw_loss_pts, 'n_sw_val_nb': int(n_val_nb),
        'best_epoch': best['epoch'], 'best_val_sw_nb': best['score'],
        'val_sw_nb': s_val_nb, 'train_sw_nb_subset': s_tr_nb,
        'n_train_subset_wells': args.max_train_wells,
        'val_sw_nb_gated_frozen_gate': float(off_acc(
            vy[vv & ~vb], frozen_sw[vv & ~vb], 'SW').mean()),
        'frozen_thresholds': thr, 'full_total_frozen_gate': full_total,
        'frozen_full_total_reference': frozen_full_total,
        'full_total_delta': full_total - frozen_full_total,
        'acc': acc, 'per_well_mean_delta': float(np.mean([r['delta'] for r in pw])),
        'per_well_positive': int(sum(r['delta'] > 0 for r in pw)),
        'per_well_negative': int(sum(r['delta'] < 0 for r in pw)),
        'checkpoints': ckpt_log,
    }
    json.dump(metrics, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps({k: v for k, v in metrics.items() if k != 'checkpoints'}, indent=2))
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
