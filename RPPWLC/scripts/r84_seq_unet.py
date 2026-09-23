"""R84: GPU 1D U-Net/TCN on full well sequences (D6 well-level).

Targets:
  A) gate (boundary / snap) — middle-lithology FP via spatial context
  B) f2 SW / POR continuous

Windowed training + full-well sliding inference. CatBoost GPU tabular blend.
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, off_acc, valid_official, search_threshold, TW, TARGETS

BASE_CH = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k=7, d=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=d * (k // 2), dilation=d),
            nn.GroupNorm(8, c_out), nn.GELU(),
            nn.Conv1d(c_out, c_out, k, padding=d * (k // 2), dilation=d),
            nn.GroupNorm(8, c_out), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class SeqUNet(nn.Module):
    def __init__(self, in_ch, n_out=3, width=64):
        super().__init__()
        w = width
        self.enc1 = ConvBlock(in_ch, w)
        self.enc2 = ConvBlock(w, w * 2)
        self.enc3 = ConvBlock(w * 2, w * 4)
        self.bot = nn.Sequential(
            ConvBlock(w * 4, w * 4, k=7, d=2),
            ConvBlock(w * 4, w * 4, k=7, d=4),
            ConvBlock(w * 4, w * 4, k=7, d=8),
        )
        self.dec2 = ConvBlock(w * 6, w * 2)
        self.dec1 = ConvBlock(w * 3, w)
        self.head = nn.Conv1d(w, n_out, 1)
        self.pool = nn.MaxPool1d(2)
        self.up = nn.Upsample(scale_factor=2, mode='linear', align_corners=False)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bot(e3)
        d2 = self.dec2(torch.cat([self.up(b), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], 1))
        return self.head(d1)


def load_wells():
    cache = PROJECT_ROOT / 'cache' / 'train_wells_rich'
    import pandas as pd
    folds_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds_df['logId'].astype(str), folds_df['fold'].astype(int)))
    wells = []
    for fp in sorted(cache.glob('*.npz')):
        z = np.load(fp, allow_pickle=True)
        lid = fp.stem
        chs, masks = [], []
        for c in BASE_CH:
            chs.append(np.nan_to_num(z[f'ch_{c}'].astype(np.float32), nan=0.0))
            key = f'ch_{c}_mask'
            masks.append(z[key].astype(np.float32) if key in z else np.zeros_like(chs[-1]))
        X = np.stack(chs + masks, 1)
        mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-5
        X = ((X - mu) / sd).astype(np.float32)
        wells.append({
            'id': lid, 'X': X, 'fold': wf[lid],
            'bnd': {t: z[f'bnd_{t}'].astype(np.float32) for t in TARGETS},
            'val': {t: z[f'val_{t}'].astype(np.float32) for t in TARGETS},
            'tgt': {t: z[f'tgt_{t}'].astype(np.float32) for t in TARGETS},
        })
    return wells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='SW')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--crops', type=int, default=400)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--exp', default='R84_seq')
    args = ap.parse_args()
    t = args.target
    device = 'cuda'
    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)
    print('GPU', torch.cuda.get_device_name(0), flush=True)
    wells = load_wells()
    print('wells', len(wells), 'ch', wells[0]['X'].shape[1], flush=True)
    in_ch = wells[0]['X'].shape[1]

    from oof_common import TARGETS
    oof = {}
    for fold in range(5):
        tr_w = [w for w in wells if w['fold'] != fold]
        vl_w = [w for w in wells if w['fold'] == fold]
        # train gate + reg jointly (3 out: we use only target t's 2 channels via head slice)
        torch.manual_seed(2026 + fold)
        model = SeqUNet(in_ch, n_out=3, width=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
        W = args.window
        for ep in range(args.epochs):
            model.train()
            tot, nb = 0.0, 0
            for _ in range(args.crops):
                w = tr_w[np.random.randint(len(tr_w))]
                npts = w['X'].shape[0]
                if npts < W:
                    continue
                s = np.random.randint(0, npts - W + 1)
                x = torch.from_numpy(w['X'][s:s + W].T.copy()).unsqueeze(0).to(device)
                b = torch.from_numpy(w['bnd'][t][s:s + W]).unsqueeze(0).to(device)
                yv = torch.from_numpy(w['tgt'][t][s:s + W]).unsqueeze(0).to(device)
                vv = torch.from_numpy(w['val'][t][s:s + W]).unsqueeze(0).to(device)
                out3 = model(x)
                # ch0 gate, ch1 target raw
                logit = out3[:, 0]
                pred = out3[:, 1]
                loss_g = (F.binary_cross_entropy_with_logits(logit, b, reduction='none') * vv).sum() / (vv.sum() + 1e-5)
                # reg on non-boundary
                nbm = vv * (1 - b)
                pred = torch.clamp(pred, -5, 8)
                if float(nbm.sum()) > 10:
                    if t == 'SW':
                        ty = torch.log(torch.clamp(yv, 0, None) + 1)
                    elif t == 'POR':
                        ty = yv
                    else:
                        ty = torch.log10(torch.clamp(yv, 1e-5, None))
                    loss_r = (F.smooth_l1_loss(pred, ty, reduction='none', beta=0.05) * nbm).sum() / (nbm.sum() + 1e-5)
                else:
                    loss_r = pred.sum() * 0
                loss = loss_g + loss_r
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3)
                opt.step()
                tot += float(loss.detach())
                nb += 1
            if (ep + 1) % 2 == 0:
                print(f'  fold{fold} ep{ep+1} loss={tot/max(nb,1):.4f} mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB', flush=True)

        # infer val wells
        model.eval()
        for w in vl_w:
            Xw = w['X']
            npts = Xw.shape[0]
            gp = np.zeros(npts, np.float32)
            rp = np.zeros(npts, np.float32)
            wsum = np.zeros(npts, np.float32)
            hann = np.clip(np.hanning(W).astype(np.float32), 0.05, None)
            for s in range(0, max(1, npts - W + 1), W // 2):
                e = min(s + W, npts)
                x = Xw[s:e]
                L = e - s
                if L < W:
                    x = np.concatenate([x, np.zeros((W - L, in_ch), np.float32)], 0)
                xt = torch.from_numpy(x.T.copy()).unsqueeze(0).to(device)
                with torch.no_grad():
                    o = model(xt)[0].cpu().numpy()
                gp[s:e] += o[0, :L] * hann[:L]
                rp[s:e] += o[1, :L] * hann[:L]
                wsum[s:e] += hann[:L]
            gp = gp / np.maximum(wsum, 1e-5)
            rp = rp / np.maximum(wsum, 1e-5)
            # inv transform
            if t == 'SW':
                r = np.clip(np.exp(rp) - 1, *VR['SW'])
            elif t == 'POR':
                r = np.clip(rp, *VR['POR'])
            else:
                r = np.clip(10 ** rp, *VR['PERM'])
            oof[w['id']] = {'gate': 1 / (1 + np.exp(-gp)), 'reg': r,
                            'y': w['tgt'][t], 'val': w['val'][t], 'bnd': w['bnd'][t]}
        print(f'fold{fold} done', flush=True)

    # score
    ys, gs, rs = [], [], []
    for w in wells:
        if w['id'] in oof:
            ys.append(oof[w['id']]['y'])
            gs.append(oof[w['id']]['gate'])
            rs.append(oof[w['id']]['reg'])
    yv = np.concatenate(ys)
    gv = np.concatenate(gs)
    rv = np.concatenate(rs)
    v = np.isfinite(yv) & np.isfinite(rv) & np.isfinite(gv)
    yv, gv, rv = yv[v], gv[v], rv[v]
    # official mask
    from oof_common import valid_official as vo
    vv = vo(yv, t) & np.isfinite(yv)
    thr, acc = search_threshold(gv[vv], rv[vv], yv[vv], t)
    acc = float(off_acc(yv[vv], np.where(gv[vv] >= thr, BOUND[t], rv[vv]), t).mean())
    bnd = np.isclose(yv[vv], BOUND[t])
    nb = float(off_acc(yv[vv][~bnd], rv[vv][~bnd], t).mean())
    print(f'{t} well-level seq: acc={acc:.4f} nb={nb:.4f} thr={thr:.3f}')
    json.dump({'target': t, 'acc': acc, 'nb': nb, 'thr': thr}, open(out / f'{t}_metrics.json', 'w'), indent=2)
    np.savez_compressed(out / f'{t}_oof.npz', y=yv[vv], gate=gv[vv], reg=rv[vv])
    print('saved', out)


if __name__ == '__main__':
    main()
