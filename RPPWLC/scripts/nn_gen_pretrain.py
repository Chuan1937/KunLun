"""Stage 2: same-domain masked-reconstruction pretraining (P1).

Pretrains a Time-MoE encoder on **inner-train wells only** (outer-train wells
minus an inner-val split) using a raw-curves + observation-mask + depth input, so
the reconstruction target cannot be read off a redundant derived channel.

Occlusion: cross-channel long gaps + contiguous spans (~20-40%).
Loss: Huber on (recon-target)/s_c at artificially-occluded & originally-observed
positions; per-channel mean, then mean over channels with supervision.
Compared against train-fill and linear-interpolation baselines on inner-val.

Saves experiments/NN_Generalization/pretrain/<name>.pt (full model state_dict).

Usage:
    python scripts/nn_gen_pretrain.py --fold 2 --epochs 30 --seed 2026
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

import yaml
from src.preprocessing import prepare_all_wells, load_config
from src.dataset import MaskedReconDataset, collate_recon
from src.inference import infer_well  # noqa: F401  (kept for parity/imports)
import train as T

RAW_CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT',
              'DEVI', 'BIT']


def get_raw_channel_names():
    """raw curves + their observation masks + depth (24 channels)."""
    base = RAW_CURVES
    return base + [f'{c}_mask' for c in base] + ['depth_norm', 'depth_from_top']


def huber(res, delta=1.0):
    d = res.abs()
    return torch.where(d < delta, 0.5 * d * d, delta * (d - 0.5 * delta))


def recon_loss(pred, target, mask, scale, delta=1.0):
    """pred/target [B,C,L], mask [B,C,L] bool, scale [C]."""
    target = target.to(pred.device); mask = mask.to(pred.device)
    s = scale.to(pred.device).view(1, -1, 1).clamp_min(1e-6)
    res = (pred - target) / s
    h = huber(res, delta)
    m = mask.float()
    num = (h * m).sum(dim=(0, 2))
    den = m.sum(dim=(0, 2)) + 1e-6
    per_chan = num / den
    present = m.sum(dim=(0, 2)) > 0
    if present.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return per_chan[present].mean()


def eval_recon(model, loader, scale, device, n_batches=None):
    model.eval()
    tot = 0.0; nb = 0
    with torch.no_grad():
        for i, b in enumerate(loader):
            if n_batches is not None and i >= n_batches:
                break
            x = b['x'].to(device)
            tgt = b['recon_target'].to(device)
            m = b['recon_mask'].to(device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                out = model(x)
            tot += float(recon_loss(out['recon'].float(), tgt, m, scale))
            nb += 1
    return tot / max(nb, 1)


def baseline_scores(loader, scale, device, n_batches):
    """Train-fill and linear-interpolation reconstruction error on the same set."""
    import numpy as np
    fill_tot = interp_tot = 0.0; nb = 0
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        x = b['x'].numpy(); tgt = b['recon_target'].numpy()
        m = b['recon_mask'].numpy()
        B, C, L = tgt.shape
        # train-fill baseline: well median is unknown here, use window median of
        # the (already fill-imputed) input base channel = constant per window
        # -> we approximate with the median of observed input values.
        fill_tot += float(recon_loss(torch.tensor(tgt), torch.tensor(
            np.repeat(np.median(x[:, :C], axis=2, keepdims=True), L, axis=2)),
            torch.tensor(m), scale))
        # linear interpolation across occluded positions
        pred = tgt.copy()
        for bi in range(B):
            for c in range(C):
                oc = m[bi, c]
                if not oc.any():
                    continue
                obs = ~oc
                if obs.sum() < 2:
                    pred[bi, c, oc] = x[bi, c, oc]
                else:
                    idx = np.arange(L)
                    pred[bi, c, oc] = np.interp(idx[oc], idx[obs], tgt[bi, c, obs])
        interp_tot += float(recon_loss(torch.tensor(pred), torch.tensor(tgt),
                                       torch.tensor(m), scale))
        nb += 1
    return fill_tot / max(nb, 1), interp_tot / max(nb, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--crops', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2.0e-4)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--inner-val-frac', type=float, default=0.2)
    ap.add_argument('--name', default='')
    ap.add_argument('--config', default='configs/e700m.yaml')
    ap.add_argument('--val-every', type=int, default=5)
    args = ap.parse_args()

    name = args.name or f'P1_recon_f{args.fold}_s{args.seed}'
    out = PROJECT_ROOT / 'experiments' / 'NN_Generalization' / 'pretrain'
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(PROJECT_ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    data_config = load_config()
    data_config['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / data_config['train_dir'],
                              config=data_config, has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    import pandas as pd
    folds = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds['logId'], folds['fold']))
    outer_train = sorted(w for w in wells if wf.get(w) != args.fold)

    # well-level inner split: every ceil(1/frac)-th well -> inner-val
    step = max(1, int(round(1.0 / args.inner_val_frac)))
    inner_val = [w for i, w in enumerate(outer_train) if i % step == 0]
    inner_train = [w for w in outer_train if w not in set(inner_val)]
    print(f'inner_train={len(inner_train)} inner_val={len(inner_val)} '
          f'(outer fold {args.fold} untouched)')

    raw_names = get_raw_channel_names()
    recon_names = list(RAW_CURVES)
    tr_wells = {w: wells[w] for w in inner_train}
    va_wells = {w: wells[w] for w in inner_val}

    scale = {}
    for c in recon_names:
        v = np.concatenate([np.asarray(wells[w]['channels'][c], dtype=np.float64)
                            for w in inner_train])
        q1, q3 = np.percentile(v, [25, 75])
        # robust std, floored at a fraction of the plain std so a nearly constant
        # channel (e.g. BIT) cannot dominate the per-channel-averaged loss
        scale[c] = float(max((q3 - q1) / 1.349, 0.25 * np.std(v), 1e-3))
    scale_t = torch.tensor([scale[c] for c in recon_names], device=device)

    tr_ds = MaskedReconDataset(tr_wells, raw_names, recon_names,
                               window=args.window, crops_per_epoch=args.crops,
                               sample_interval=data_config.get('sample_interval', 0.1))
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           num_workers=4, collate_fn=collate_recon, drop_last=True,
                           pin_memory=True)
    va_crops = max(1, len(va_wells)) * 3
    va_ds = MaskedReconDataset(va_wells, raw_names, recon_names,
                               window=args.window, crops_per_epoch=va_crops,
                               sample_interval=data_config.get('sample_interval', 0.1))
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=False,
                           num_workers=2, collate_fn=collate_recon, drop_last=False)

    mcfg = dict(cfg['model'])
    mcfg.update(name='time_moe', in_channels=len(raw_names),
                recon_out=len(recon_names), heads=False)
    model = T.load_model({'model': mcfg}, device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f'model params={nparam/1e6:.2f}M recon_out={len(recon_names)}')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(tr_loader)
    warmup = int(steps * 0.05)

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        p = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    log = []; best = {'val': 1e9, 'epoch': -1}
    t00 = time.time()
    for ep in range(args.epochs):
        model.train(); el = 0; nb = 0; t0 = time.time()
        for b in tr_loader:
            x = b['x'].to(device); tgt = b['recon_target'].to(device)
            m = b['recon_mask'].to(device)
            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                o = model(x)
            loss = recon_loss(o['recon'].float(), tgt, m, scale_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            el += float(loss); nb += 1
        print(f'  ep{ep}: recon={el/max(nb,1):.4f} {time.time()-t0:.0f}s', flush=True)
        if (ep % args.val_every == 0) or (ep == args.epochs - 1):
            random_state = np.random.get_state()
            v = eval_recon(model, va_loader, scale_t, device)
            log.append({'epoch': ep, 'recon_train': el / max(nb, 1), 'recon_val': v})
            print(f'    val recon={v:.4f}', flush=True)
            if v < best['val']:
                best = {'val': v, 'epoch': ep}
                torch.save({'model_state_dict': model.state_dict(), 'config': mcfg,
                            'channel_names': raw_names, 'recon_names': recon_names,
                            'scale': scale, 'epoch': ep, 'val_recon': v}, out / f'{name}.pt')
            np.random.set_state(random_state)
        # reseed so val occlusion windows are comparable across epochs
        torch.manual_seed(args.seed + ep + 1)

    # baselines on inner-val
    rng = np.random.get_state()
    fill_b, interp_b = baseline_scores(va_loader, scale_t, device, n_batches=len(va_loader))
    np.random.set_state(rng)
    metrics = {'name': name, 'fold': args.fold, 'seed': args.seed,
               'epochs': args.epochs, 'window': args.window, 'crops': args.crops,
               'n_channels': len(raw_names), 'n_params': int(nparam),
               'inner_train': len(inner_train), 'inner_val': len(inner_val),
               'best_val_recon': best['val'], 'best_epoch': best['epoch'],
               'fill_baseline': fill_b, 'interp_baseline': interp_b,
               'improve_vs_interp': interp_b - best['val'],
               'log': log, 'minutes': round((time.time() - t00) / 60, 1)}
    json.dump(metrics, open(out / f'{name}.json', 'w'), indent=2, default=float)
    print(json.dumps({k: v for k, v in metrics.items() if k != 'log'}, indent=2))
    print('saved', out / f'{name}.pt')


if __name__ == '__main__':
    main()
