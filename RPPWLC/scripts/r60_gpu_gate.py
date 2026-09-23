"""R60: GPU sequence gate model (U-Net1D) for middle-lithology FP/FN.

Trains gate-only on raw curve sequences with cost-sensitive BCE.
Official metric FN cost >> FP cost, so positive (boundary) class is upweighted.

Usage:
  python scripts/r60_gpu_gate.py --fold 0 --exp R60_gate --epochs 30
  python scripts/r60_gpu_gate.py --all-folds --exp R60_gate
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, TARGETS, TW, search_threshold, off_acc, valid_official

# Raw curves for sequence structure (middle-lithology lives in spatial pattern)
BASE_CH = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
# FN/FP cost ratio from R23 decomposition (official metric)
POS_WEIGHT = {'POR': 4.3, 'PERM': 2.0, 'SW': 11.8}


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k=5, d=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=d * (k // 2), dilation=d),
            nn.GroupNorm(8, c_out),
            nn.GELU(),
            nn.Conv1d(c_out, c_out, k, padding=d * (k // 2), dilation=d),
            nn.GroupNorm(8, c_out),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class GateUNet(nn.Module):
    """1D U-Net for per-sample boundary probability. Large receptive field."""

    def __init__(self, in_ch, n_targets=3, width=48):
        super().__init__()
        w = width
        self.enc1 = ConvBlock(in_ch, w)
        self.enc2 = ConvBlock(w, w * 2)
        self.enc3 = ConvBlock(w * 2, w * 4)
        self.enc4 = ConvBlock(w * 4, w * 4)
        self.bot = nn.Sequential(
            ConvBlock(w * 4, w * 4, k=7, d=2),
            ConvBlock(w * 4, w * 4, k=7, d=4),
            ConvBlock(w * 4, w * 4, k=7, d=8),
        )
        self.dec3 = ConvBlock(w * 8, w * 2)
        self.dec2 = ConvBlock(w * 4, w)
        self.dec1 = ConvBlock(w * 2, w)
        self.head = nn.Conv1d(w, n_targets, 1)
        self.pool = nn.MaxPool1d(2)
        self.up = nn.Upsample(scale_factor=2, mode='linear', align_corners=False)

    def forward(self, x):
        e1 = self.enc1(x)                          # N
        e2 = self.enc2(self.pool(e1))              # N/2
        e3 = self.enc3(self.pool(e2))              # N/4
        e4 = self.enc4(self.pool(e3))              # N/8
        b = self.bot(e4)                           # N/8
        d3 = self.dec3(torch.cat([self.up(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], 1))
        return self.head(d1)  # [B, T, N]


class WellSeqDataset(Dataset):
    def __init__(self, wells, window=1024, crops=800, target='POR', seed=0):
        self.wells = wells
        self.window = window
        self.crops = crops
        self.target = target
        self.rng = np.random.RandomState(seed)
        self.idx = [i for i, w in enumerate(wells) if w['X'].shape[0] >= window]

    def __len__(self):
        return self.crops

    def __getitem__(self, _):
        i = self.idx[self.rng.randint(len(self.idx))]
        w = self.wells[i]
        n = w['X'].shape[0]
        s = self.rng.randint(0, n - self.window + 1)
        e = s + self.window
        x = w['X'][s:e].T.copy()  # [C, T]
        bnd = w['bnd'][self.target][s:e].astype(np.float32)
        val = w['val'][self.target][s:e].astype(np.float32)
        return (torch.from_numpy(x), torch.from_numpy(bnd), torch.from_numpy(val))


def collate(batch):
    x = torch.stack([b[0] for b in batch])
    b = torch.stack([b[1] for b in batch])
    v = torch.stack([b[2] for b in batch])
    return x, b, v


def load_wells():
    cache = PROJECT_ROOT / 'cache' / 'train_wells_rich'
    folds_df = __import__('pandas').read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds_df['logId'].astype(str), folds_df['fold'].astype(int)))
    wells = []
    for fp in sorted(cache.glob('*.npz')):
        z = np.load(fp, allow_pickle=True)
        lid = fp.stem
        chs = []
        masks = []
        for c in BASE_CH:
            chs.append(np.nan_to_num(z[f'ch_{c}'].astype(np.float32), nan=0.0))
            key = f'ch_{c}_mask'
            if key in z:
                masks.append(z[key].astype(np.float32))
        X = np.stack(chs + masks, 1)  # [N, C]
        # standardize per well
        mu = X.mean(0, keepdims=True)
        sd = X.std(0, keepdims=True) + 1e-5
        X = (X - mu) / sd
        bnd = {t: z[f'bnd_{t}'].astype(np.float32) for t in TARGETS}
        val = {t: z[f'val_{t}'].astype(np.float32) for t in TARGETS}
        wells.append({'id': lid, 'X': X, 'bnd': bnd, 'val': val, 'fold': wf[lid],
                      'n': len(X)})
    return wells


@torch.no_grad()
def infer_well(model, X, device, window=1024, stride=512):
    model.eval()
    n = X.shape[0]
    C = X.shape[1]
    out = np.zeros((n, 3), dtype=np.float32)
    wsum = np.zeros((n, 1), dtype=np.float32)
    hann = np.hanning(window).astype(np.float32)
    hann = np.clip(hann, 0.05, None)
    for s in range(0, max(1, n - window + 1), stride):
        e = min(s + window, n)
        x = X[s:e]
        if len(x) < window:
            pad = np.zeros((window - len(x), C), dtype=np.float32)
            x = np.concatenate([x, pad], 0)
            L = e - s
        else:
            L = window
        xt = torch.from_numpy(x.T.copy()).unsqueeze(0).to(device)
        p = torch.sigmoid(model(xt))[0].cpu().numpy().T  # [T, 3]
        w = hann[:L, None]
        out[s:s + L] += p[:L] * w
        wsum[s:s + L] += w
    if n > (window // 2):
        s = max(0, n - window)
        x = X[s:n]
        L = len(x)
        if L < window:
            x = np.concatenate([x, np.zeros((window - L, C), np.float32)], 0)
        xt = torch.from_numpy(x.T.copy()).unsqueeze(0).to(device)
        p = torch.sigmoid(model(xt))[0].cpu().numpy().T
        w = hann[:L, None]
        out[s:s + L] += p[:L] * w
        wsum[s:s + L] += w
    out = out / np.maximum(wsum, 1e-5)
    return out


def eval_gate_nn(preds, reg, y, folds, t):
    """preds: dict lid -> [N] boundary prob. reg/y aligned flat arrays via wells order."""
    # flatten in wells order
    return None  # filled in main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--all-folds', action='store_true')
    ap.add_argument('--exp', default='R60_gate')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--crops', type=int, default=600)
    ap.add_argument('--lr', type=float, default=8e-4)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--width', type=int, default=48)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)
    folds_run = list(range(5)) if args.all_folds else [args.fold]

    print('loading wells...', flush=True)
    wells = load_wells()
    in_ch = wells[0]['X'].shape[1]
    print(f'wells={len(wells)} in_ch={in_ch} device={device}', flush=True)

    # load R23 reg/y for evaluation (same well order as sorted cache)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    oof_log = d['logId'].astype(str)
    # build per-well slices
    w_of = {}
    pos = 0
    for lid in sorted(set(oof_log)):
        n = int((oof_log == lid).sum())
        w_of[lid] = (pos, pos + n)
        pos += n

    report = {'folds': {}, 'targets': {}}
    # store nn gate oof per fold
    nn_gate = {t: np.full(len(oof_log), np.nan) for t in TARGETS}

    for fold in folds_run:
        tr_w = [w for w in wells if w['fold'] != fold]
        vl_w = [w for w in wells if w['fold'] == fold]
        print(f'fold{fold}: train {len(tr_w)} val {len(vl_w)}', flush=True)

        models = {}
        for t in TARGETS:
            torch.manual_seed(args.seed + fold)
            np.random.seed(args.seed + fold)
            model = GateUNet(in_ch, n_targets=3, width=args.width).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

            ds = WellSeqDataset(tr_w, window=args.window, crops=args.crops * args.epochs,
                                target=t, seed=args.seed + fold)
            dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                            num_workers=2, collate_fn=collate, drop_last=True)

            pw = POS_WEIGHT[t]
            best_loss, best_path = 1e9, out / f'fold{fold}_{t}_best.pt'
            t0 = time.time()
            model.train()
            for ep in range(args.epochs):
                ep_loss = 0.0
                nb = 0
                for x, bnd, val in dl:
                    x, bnd, val = x.to(device), bnd.to(device), val.to(device)
                    logits = model(x)[:, TARGETS.index(t), :]
                    # cost-sensitive BCE on valid samples
                    loss_map = F.binary_cross_entropy_with_logits(
                        logits, bnd, reduction='none')
                    # upweight positive (boundary) class = FN cost
                    w = torch.where(bnd > 0.5, torch.full_like(bnd, pw),
                                    torch.ones_like(bnd))
                    loss = (loss_map * w * val).sum() / (val.sum() + 1e-5)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    ep_loss += float(loss.detach())
                    nb += 1
                ep_loss /= max(nb, 1)
                if ep_loss < best_loss:
                    best_loss = ep_loss
                    torch.save(model.state_dict(), best_path)
                if (ep + 1) % 5 == 0:
                    print(f'  {t} ep{ep+1} loss={ep_loss:.4f} best={best_loss:.4f} '
                          f'{(time.time()-t0)/60:.1f}m', flush=True)

            model.load_state_dict(torch.load(best_path, map_location=device))
            models[t] = model

        # infer validation wells
        for w in vl_w:
            for t in TARGETS:
                p = infer_well(models[t], w['X'], device, window=args.window,
                               stride=args.window // 2)[:, 0]
                s, e = w_of[w['id']]
                nn_gate[t][s:e] = p
            print(f'  inferred {w["id"][:8]} n={w["n"]}', flush=True)

        # eval this fold with S2d-like regs from R58/59 if available else R23
        fold_metrics = {}
        for t in TARGETS:
            s, e = w_of[vl_w[0]['id']]
            # gather all val slices
            idxs = []
            for w in vl_w:
                a, b = w_of[w['id']]
                idxs.append(np.arange(a, b))
            idx = np.concatenate(idxs)
            g_nn = nn_gate[t][idx]
            g_gbm = d[f'{t}_gate'].astype(float)[idx]
            r = np.clip(d[f'{t}_reg'].astype(float)[idx], *VR[t])
            y = d[f'{t}_y'].astype(float)[idx]
            v = valid_official(y, t) & np.isfinite(g_nn) & np.isfinite(r) & np.isfinite(g_gbm)
            g_nn, g_gbm, r, y = g_nn[v], g_gbm[v], r[v], y[v]
            for name, g in [('nn', g_nn), ('gbm', g_gbm),
                            ('blend', 0.5 * g_nn + 0.5 * g_gbm)]:
                thr, acc = search_threshold(g, r, y, t)
                bnd = np.isclose(y, BOUND[t])
                nb = float(off_acc(y[~bnd], r[~bnd], t).mean()) if (~bnd).sum() else 0
                print(f'  fold{fold} {t} {name}: acc={acc:.4f} thr={thr:.3f} nb={nb:.4f}', flush=True)
                fold_metrics[f'{t}_{name}'] = {'acc': acc, 'thr': thr, 'nb': nb}
        report['folds'][str(fold)] = fold_metrics
        np.savez_compressed(out / f'fold{fold}_nn_gate.npz',
                            **{f'{t}_gate': nn_gate[t] for t in TARGETS},
                            logId=oof_log)
        json.dump(report, open(out / 'metrics.json', 'w'), indent=2)

    print('saved', out)


if __name__ == '__main__':
    main()
