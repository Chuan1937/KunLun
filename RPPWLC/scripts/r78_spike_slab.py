"""R78: spike-and-slab mixture density model for POR/PERM/SW.

Each target is a mixture:
  pi_b * Delta(boundary) + (1-pi_b) * LogNormal(mu, sigma)
trained with proper likelihood. Decision = argmax component expected score.
This is a new formulation vs independent gate + regression.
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

from oof_common import BOUND, VR, off_acc, valid_official, search_threshold, TW

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


class SpikeSlabNet(nn.Module):
    def __init__(self, n_in, w=512):
        super().__init__()
        self.back = nn.Sequential(
            nn.Linear(n_in, w), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(w, w), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(w, w // 2), nn.GELU(),
        )
        self.spike = nn.Linear(w // 2, 1)       # logit P(boundary)
        self.mu = nn.Linear(w // 2, 1)          # log-space mean of slab
        self.logvar = nn.Linear(w // 2, 1)      # log-space var

    def forward(self, x):
        h = self.back(x)
        return self.spike(h).squeeze(-1), self.mu(h).squeeze(-1), self.logvar(h).squeeze(-1)


def spike_slab_nll(spike_logit, mu, logvar, y_raw, t):
    """NLL of y under spike-and-slab in original units (via log transform)."""
    if t == 'PERM':
        z = torch.log10(torch.clamp(y_raw, EPS, None))
        z_mu, z_lv = mu, logvar
    elif t == 'POR':
        z = torch.log(torch.clamp(y_raw, 0, None) + 0.01)
        z_mu, z_lv = mu, logvar
    else:
        z = torch.log(torch.clamp(y_raw, 0, None) + 1.0)
        z_mu, z_lv = mu, logvar
    # slab Gaussian NLL in z-space
    slab_nll = 0.5 * (torch.exp(-z_lv) * (z - z_mu) ** 2 + z_lv + np.log(2 * np.pi))
    # spike: y == boundary exactly
    bnd_v = BOUND[t]
    is_spike = (torch.abs(y_raw - bnd_v) < 1e-4).float()
    # mixture: log(spike_nll if is_spike else slab_nll) via logsumexp
    # P(y) = pi * 1_spike + (1-pi) * N(z|mu,var)
    log_pi = F.logsigmoid(spike_logit)
    log_1mpi = F.logsigmoid(-spike_logit)
    # spike likelihood is a point mass — use large density for exact match
    # Use classification for spike + regression NLL for slab, weighted
    spike_bce = F.binary_cross_entropy_with_logits(spike_logit, is_spike, reduction='none')
    slab_w = 1.0 - is_spike
    nll = spike_bce + slab_w * slab_nll
    return nll.mean(), is_spike


def inv_t(t, mu):
    if t == 'PERM':
        return np.clip(10 ** mu, *VR['PERM'])
    if t == 'POR':
        return np.clip(np.exp(mu) - 0.01, *VR['POR'])
    return np.clip(np.exp(mu) - 1.0, *VR['SW'])


def expected_scores(spike_p, mu, t, n_grid=21):
    """Approx E[score|snap] and E[score|slab] using 3-point slab quantiles."""
    # slab quantiles mu±sigma
    # we only have mu here; use fixed sigma=0.35 in z-space as rough
    sigma = 0.35
    zs = [mu - sigma, mu, mu + sigma]
    ws = [0.25, 0.5, 0.25]
    # snap score vs each quantile-as-y
    e_snap = np.zeros_like(mu)
    e_slab = np.zeros_like(mu)
    pred_s = np.full_like(mu, BOUND[t])
    for z, w in zip(zs, ws):
        y_rep = inv_t(t, z)  # fake y
        e_snap += w * off_acc(y_rep, pred_s, t)
        e_slab += w * off_acc(y_rep, inv_t(t, mu), t)
    return spike_p * 1.0 + (1 - spike_p) * e_snap, spike_p * off_acc(np.full_like(mu, BOUND[t]), inv_t(t, mu), t) + (1 - spike_p) * e_slab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='SW')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=8e-4)
    ap.add_argument('--exp', default='R78_spike_slab')
    args = ap.parse_args()
    t = args.target
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)

    print('load', t, device, flush=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    mu_, sd_ = X.mean(0), X.std(0) + 1e-5
    X = (X - mu_) / sd_

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    y = d[f'{t}_y'].astype(np.float64)
    g = d[f'{t}_gate'].astype(np.float64)
    r0 = np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t])
    folds = d['folds']
    v = valid_official(y, t) & np.isfinite(g) & np.isfinite(r0)
    yv, gv, r0v, fl, Xv = y[v], g[v], r0[v], folds[v], X[v]
    meta = np.column_stack([
        gv, r0v, np.abs(r0v - BOUND[t]),
        d['POR_gate'].astype(float)[v], d['SW_gate'].astype(float)[v],
        d['POR_reg'].astype(float)[v], d['SW_reg'].astype(float)[v],
    ]).astype(np.float32)
    Xall = np.hstack([meta, Xv]).astype(np.float32)
    Xall = np.nan_to_num(Xall, nan=0.0, posinf=0.0, neginf=0.0)

    oof_spike = np.zeros(len(yv))
    oof_mu = np.zeros(len(yv))
    oof_lv = np.zeros(len(yv))
    for f in range(5):
        tr, vl = fl != f, fl == f
        model = SpikeSlabNet(Xall.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        idx = np.where(tr)[0]
        rng = np.random.RandomState(f)
        Xt = torch.from_numpy(Xall)
        yt = torch.from_numpy(yv.astype(np.float32))
        for ep in range(args.epochs):
            rng.shuffle(idx)
            tot = 0.0
            nb = 0
            model.train()
            for i in range(0, len(idx), args.batch):
                sl = idx[i:i + args.batch]
                xb = Xt[sl].to(device)
                yb = yt[sl].to(device)
                sp, mu_p, lv_p = model(xb)
                lv_p = torch.clamp(lv_p, -5, 3)
                loss, _ = spike_slab_nll(sp, mu_p, lv_p, yb, t)
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                tot += float(loss.detach()) * len(sl)
                nb += len(sl)
            if (ep + 1) % 5 == 0:
                print(f'  fold{f} ep{ep+1} nll={tot/max(nb,1):.4f}', flush=True)
        model.eval()
        with torch.no_grad():
            sp, mu_p, lv_p = model(torch.from_numpy(Xall[vl]).to(device))
        oof_spike[vl] = torch.sigmoid(sp).cpu().numpy()
        oof_mu[vl] = mu_p.cpu().numpy()
        oof_lv[vl] = lv_p.cpu().numpy()
        torch.save(model.state_dict(), out / f'{t}_f{f}.pt')
        print(f'fold{f} done', flush=True)

    r_slab = inv_t(t, oof_mu)
    bnd = np.isclose(yv, BOUND[t])
    thr0, acc0 = search_threshold(gv, r0v, yv, t)
    acc0 = float(off_acc(yv, np.where(gv >= thr0, BOUND[t], r0v), t).mean())
    thr1, acc1 = search_threshold(oof_spike, r_slab, yv, t)
    acc1 = float(off_acc(yv, np.where(oof_spike >= thr1, BOUND[t], r_slab), t).mean())
    thr2, acc2 = search_threshold(0.4 * gv + 0.6 * oof_spike, r_slab, yv, t)
    acc2 = float(off_acc(yv, np.where(0.4 * gv + 0.6 * oof_spike >= thr2, BOUND[t], r_slab), t).mean())
    # expected-score decision
    e_snap, e_slab = expected_scores(oof_spike, oof_mu, t)
    use_snap = e_snap > e_slab
    acc3 = float(off_acc(yv, np.where(use_snap, BOUND[t], r_slab), t).mean())
    nb0 = float(off_acc(yv[~bnd], r0v[~bnd], t).mean())
    nb1 = float(off_acc(yv[~bnd], r_slab[~bnd], t).mean())
    print(f'{t}: base={acc0:.4f} spike={acc1:.4f} mix={acc2:.4f} exp={acc3:.4f} oracle={float(off_acc(yv,np.where(bnd,BOUND[t],r_slab),t).mean()):.4f}')
    print(f'  nb r23={nb0:.4f} slab={nb1:.4f}')
    json.dump({'base': acc0, 'spike': acc1, 'mix': acc2, 'exp_score': acc3, 'nb_r23': nb0, 'nb_slab': nb1},
              open(out / f'{t}_metrics.json', 'w'), indent=2)
    np.savez_compressed(out / f'{t}_oof.npz', y=yv, folds=fl, spike=oof_spike, mu=oof_mu, lv=oof_lv, r0=r0v)
    print('saved', out)


if __name__ == '__main__':
    main()
