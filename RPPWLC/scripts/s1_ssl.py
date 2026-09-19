"""S1: self-supervised masked-curve pretraining on ALL wells (80 train + 10 test).

Reconstructs masked depth spans of the input channels with the Time-MoE trunk.
The resulting trunk is saved as a PetroTimeMoE state_dict so train_sw.py can
fine-tune POR/SW from it (--init-ckpt).

Usage:
    python scripts/s1_ssl.py --epochs 20 --crops 2000 --out experiments/R31_ssl
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')
import os
os.environ.setdefault('PYTHONWARNINGS','ignore')

import yaml
from src.preprocessing import prepare_all_wells, load_config, get_feature_channel_names
from train import load_model


def trunk_forward(base, x):
    L = x.shape[-1]
    h = base.stem(x)
    tokens = base.patch_embed(h).transpose(1, 2)
    for layer in base.layers:
        tokens = layer(tokens)
    tokens = base.norm(tokens).transpose(1, 2)
    up = F.interpolate(tokens, size=L, mode='linear', align_corners=False)
    h = base.up(up) + h
    h = h + base.local(h)
    return h


class SSLWellDataset(Dataset):
    def __init__(self, wells, channel_names, window=1024, crops=2000,
                 mask_frac=0.3, n_spans=3):
        self.wmap = wells
        self.well_ids = [w for w in wells if len(wells[w]['depth']) >= window]
        self.ch = channel_names
        self.window = window
        self.crops = crops
        self.mask_frac = mask_frac
        self.n_spans = n_spans

    def __len__(self):
        return self.crops

    def __getitem__(self, _):
        w = self.well_ids[np.random.randint(len(self.well_ids))]
        d = self.wmap[w]
        n = len(d['depth']); start = np.random.randint(0, n - self.window)
        end = start + self.window
        xs = []
        for c in self.ch:
            a = d['channels'].get(c)
            xs.append(a[start:end] if a is not None else np.zeros(self.window, np.float32))
        x = np.stack(xs, 0).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        m = np.zeros(self.window, np.float32)
        for _ in range(self.n_spans):
            ln = int(self.window * self.mask_frac / self.n_spans)
            s = np.random.randint(0, self.window - ln)
            m[s:s + ln] = 1.0
        xm = x * (1 - m)[None, :]
        return torch.from_numpy(xm), torch.from_numpy(x), torch.from_numpy(m)


class SSLModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        C = base.stem[0].in_channels
        H = base.stem[0].out_channels
        self.recon = nn.Conv1d(H, C, 1)

    def forward(self, xm):
        return self.recon(trunk_forward(self.base, xm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/e700m.yaml')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--crops', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=777)
    ap.add_argument('--out', default='experiments/R31_ssl')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(PROJECT_ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    cfg['training']['window'] = 1024
    cfg['model']['dist_bins'] = 0
    dcfg = load_config(); dcfg['rich_features'] = True
    ch = get_feature_channel_names(rich=True)
    cfg['model']['in_channels'] = len(ch)
    tr = prepare_all_wells(PROJECT_ROOT / dcfg['train_dir'], config=dcfg, has_targets=True,
                           cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    te = prepare_all_wells(PROJECT_ROOT / dcfg['test_dir'], config=dcfg, has_targets=False,
                           cache_dir=PROJECT_ROOT / 'cache' / 'test_wells_rich')
    allw = {**tr, **te}
    print(f"SSL wells: {len(tr)} train + {len(te)} test = {len(allw)}; channels={len(ch)}")

    ds = SSLWellDataset(allw, ch, window=1024, crops=args.crops)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)
    base = load_model(cfg, dev)
    model = SSLModel(base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    for ep in range(args.epochs):
        model.train(); tot = 0; t0 = time.time()
        for xm, x, m in dl:
            xm, x, m = xm.to(dev), x.to(dev), m.to(dev)
            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                rec = model(xm)
            mm = m[:, None, :]
            loss = ((rec - x) ** 2 * mm).sum() / (mm.sum() * rec.shape[1]).clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        print(f"  ssl ep{ep}: maskMSE={tot/len(dl):.4f} {time.time()-t0:.0f}s", flush=True)
        torch.save({'model_state_dict': base.state_dict(), 'config': cfg,
                    'channel_names': ch, 'ssl_epoch': ep},
                   out / 'ssl_trunk.pt')
    json.dump({'wells': len(allw), 'channels': len(ch), 'epochs': args.epochs,
               'crops': args.crops}, open(out / 'metrics.json', 'w'), indent=2)
    print(f"saved {out/'ssl_trunk.pt'}")


if __name__ == '__main__':
    main()
