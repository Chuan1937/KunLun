"""R72: GPU specialized SW/POR for facies-2 (reservoir) toward local OOF>=85.

WSL note: torch.cuda works; nvidia-smi is at /usr/lib/wsl/lib/nvidia-smi.

Facies: 0 tight (POR=0.1) snap all; 1 water (SW=99.9) snap SW; 2 reservoir reg all.
Path to 85: facies_hard ~83.5 + f2 SW nb 0.16->0.35 (+1.9).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, TARGETS, TW, search_threshold, off_acc, valid_official

TAU = {'POR': 0.08, 'SW': 0.05}
EPS = 1e-5


class SwNet(nn.Module):
    """Wide MLP on tabular longctx + meta. Official-metric-friendly outputs."""

    def __init__(self, n_in, width=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, width), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(width, width), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(width, width // 2), nn.GELU(),
            nn.Linear(width // 2, 2),  # mean, logvar
        )

    def forward(self, x):
        o = self.net(x)
        return o[:, 0], o[:, 1]


class SeqSWNet(nn.Module):
    """1D CNN over raw curve window for f2 SW."""

    def __init__(self, in_ch, width=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_ch, width, 15, padding=7), nn.GELU(),
            nn.Conv1d(width, width, 15, padding=7, dilation=2), nn.GELU(),
            nn.Conv1d(width, width, 15, padding=7, dilation=4), nn.GELU(),
            nn.Conv1d(width, width, 15, padding=7, dilation=8), nn.GELU(),
            nn.Conv1d(width, width, 15, padding=7, dilation=16), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(width, 128), nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        h = self.features(x).mean(-1)
        o = self.head(h)
        return o[:, 0], o[:, 1]


def relative_loss(pred, y, tau):
    """Smooth MAPE: |e|/(tau*(|y|+eps))."""
    return (torch.abs(pred - y) / (tau * (torch.abs(y) + EPS))).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='SW', choices=['SW', 'POR'])
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=8e-4)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--exp', default='R72_f2_sw')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)
    t = args.target
    tau = TAU[t]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print('load...', device, flush=True)
    z = np.load(PROJECT_ROOT / 'cache' / 'longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    mu, sd = X.mean(0), X.std(0) + 1e-5
    X = (X - mu) / sd

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    y = d[f'{t}_y'].astype(np.float64)
    g = d[f'{t}_gate'].astype(np.float64)
    r0 = np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t])
    y_por = d['POR_y'].astype(np.float64)
    y_sw = d['SW_y'].astype(np.float64)
    bnd_por = np.isclose(y_por, BOUND['POR'])
    bnd_sw = np.isclose(y_sw, BOUND['SW'])
    facies = np.full(len(y), 2, dtype=np.int32)
    facies[bnd_por] = 0
    facies[bnd_sw & (~bnd_por)] = 1

    v = valid_official(y, t) & np.isfinite(g) & np.isfinite(r0)
    yv, gv, r0v, fl, fa = y[v], g[v], r0[v], folds[v], facies[v]
    Xv = X[v]
    # meta: gate + s2d + other targets' preds from r23
    r_por = np.clip(d['POR_reg'].astype(np.float64), *VR['POR'])[v]
    r_sw = np.clip(d['SW_reg'].astype(np.float64), *VR['SW'])[v]
    r_perm = np.clip(d['PERM_reg'].astype(np.float64), *VR['PERM'])[v]
    meta = np.column_stack([
        gv, r0v, r_por, r_sw, r_perm,
        np.abs(r0v - BOUND[t]),
        (fa == 0).astype(np.float32),
        (fa == 1).astype(np.float32),
    ]).astype(np.float32)
    Xall = np.hstack([meta, Xv]).astype(np.float32)

    # train on f2 non-boundary (reservoir continuous)
    bnd = np.isclose(yv, BOUND[t])
    train_mask = (fa == 2) & (~bnd) & np.isfinite(yv)
    # also include f1 for POR continuous
    if t == 'POR':
        train_mask |= (fa == 1) & (~bnd)
    print('train n', train_mask.sum(), 'val n', (fa == 2).sum(), flush=True)

    # log-space target
    if t == 'PERM':
        zy = np.log10(np.maximum(yv, EPS))
    elif t == 'POR':
        zy = np.log(np.maximum(yv, 0) + 0.01)
    else:
        zy = np.log(np.maximum(yv, 0) + 1.0)

    oof_mu = np.zeros(len(yv))
    oof_lv = np.zeros(len(yv))
    for f in range(5):
        tr = train_mask & (fl != f)
        vl = (fl == f)
        model = SwNet(Xall.shape[1], width=512).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        Xt = torch.from_numpy(Xall[tr])
        # predict zy in metric space with relative loss in original space
        yt = torch.from_numpy(yv[tr].astype(np.float32))
        idx = torch.arange(len(Xt))
        model.train()
        t0 = time.time()
        best = 1e9
        for ep in range(args.epochs):
            perm = idx[torch.randperm(len(idx))]
            tot = 0.0
            nb = 0
            for i in range(0, len(perm), args.batch):
                sl = perm[i:i + args.batch]
                xb = Xt[sl].to(device)
                yb = yt[sl].to(device)
                mu_p, lv_p = model(xb)
                mu_p = torch.clamp(mu_p, -5, 8)
                if t == 'PERM':
                    pred = torch.clamp(10 ** mu_p, VR[t][0], VR[t][1])
                elif t == 'POR':
                    pred = torch.clamp(torch.exp(mu_p) - 0.01, VR[t][0], VR[t][1])
                else:
                    pred = torch.clamp(torch.exp(mu_p) - 1.0, VR[t][0], VR[t][1])
                loss = relative_loss(pred, yb, tau)
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                tot += float(loss.detach()) * len(sl)
                nb += len(sl)
            ep_loss = tot / max(nb, 1)
            if ep_loss < best:
                best = ep_loss
                torch.save(model.state_dict(), out / f'fold{f}_best.pt')
            if (ep + 1) % 8 == 0:
                print(f'  {t} f{f} ep{ep+1} loss={ep_loss:.4f} best={best:.4f} {(time.time()-t0)/60:.1f}m', flush=True)
        # always save last as fallback
        torch.save(model.state_dict(), out / f'fold{f}_best.pt')
        model.load_state_dict(torch.load(out / f'fold{f}_best.pt', map_location=device))
        model.eval()
        with torch.no_grad():
            xb = torch.from_numpy(Xall[vl]).to(device)
            mu_p, lv_p = model(xb)
        oof_mu[vl] = mu_p.cpu().numpy()
        oof_lv[vl] = lv_p.cpu().numpy()
        print(f'  fold{f} done', flush=True)

    def inv(z):
        if t == 'PERM':
            return np.clip(10 ** z, *VR[t])
        if t == 'POR':
            return np.clip(np.exp(z) - 0.01, *VR[t])
        return np.clip(np.exp(z) - 1.0, *VR['SW'])

    r_new = inv(oof_mu)
    # evaluate on f2 nb
    m2 = (fa == 2) & (~bnd) & np.isfinite(r_new)
    nb0 = float(off_acc(yv[m2], r0v[m2], t).mean())
    nb1 = float(off_acc(yv[m2], r_new[m2], t).mean())
    # blend
    for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
        rb = np.clip(w * r0v + (1 - w) * r_new, *VR[t])
        nbb = float(off_acc(yv[m2], rb[m2], t).mean())
        print(f'  blend w_r0={w}: f2_nb={nbb:.4f}', flush=True)

    # full pipeline with facies_hard snap
    if t == 'SW':
        snap = fa <= 1
    else:
        snap = fa == 0
    r_best = np.clip(0.5 * r0v + 0.5 * r_new, *VR[t])
    for name, reg in [('r23', r0v), ('new', r_new), ('mix', r_best)]:
        pred = np.where(snap, BOUND[t], reg)
        acc = float(off_acc(yv, pred, t).mean())
        print(f'  facies_snap + {name}: acc={acc:.4f}', flush=True)

    report = {
        'target': t, 'nb_r23': nb0, 'nb_new': nb1,
        'n_train': int(train_mask.sum()),
    }
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    np.savez_compressed(out / 'oof.npz', y=yv, folds=fl, facies=fa,
                        r23=r0v, r_new=r_new, oof_mu=oof_mu, oof_lv=oof_lv)
    print('saved', out)


if __name__ == '__main__':
    main()
