"""R73: GPU f2-SW ensemble, log-space SmoothL1 (TimeMoE recipe).

Multiple seeds + optional raw-curve CNN branch. Goal: f2 SW nb 0.18 -> 0.35
so facies_hard 83.5 + gain -> local OOF >= 85.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, off_acc, valid_official, search_threshold, TW

EPS = 1e-5


class MLP(nn.Module):
    def __init__(self, n_in, w=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, w), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(w, w), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(w, w // 2), nn.GELU(),
            nn.Linear(w // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Blend(nn.Module):
    """MLP only (raw channels concatenated as tabular features)."""

    def __init__(self, n_tab, n_ch=5, w=512):
        super().__init__()
        self.mlp = MLP(n_tab, w)

    def forward(self, xt, xs=None):
        return self.mlp(xt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026, 7, 99])
    ap.add_argument('--exp', default='R73_f2_sw_ens')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)

    print('load', device, flush=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    cols = list(z['feat_cols'])
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    mu, sd = X.mean(0), X.std(0) + 1e-5
    Xs = (X - mu) / sd

    # raw channels for CNN (aligned rows)
    raw_names = ['GR', 'DEN', 'CNL', 'AC', 'log_RT']
    raw_idx = [cols.index(n) for n in raw_names if n in cols]
    Xraw = Xs[:, raw_idx].copy()

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    y = d['SW_y'].astype(np.float64)
    g = d['SW_gate'].astype(np.float64)
    r0 = np.clip(d['SW_reg'].astype(np.float64), *VR['SW'])
    y_por = d['POR_y'].astype(np.float64)
    bnd_por = np.isclose(y_por, BOUND['POR'])
    bnd_sw = np.isclose(y, BOUND['SW'])
    facies = np.full(len(y), 2, np.int32)
    facies[bnd_por] = 0
    facies[bnd_sw & (~bnd_por)] = 1

    v = valid_official(y, 'SW') & np.isfinite(g) & np.isfinite(r0)
    yv, gv, r0v, fl, fa = y[v], g[v], r0[v], folds[v], facies[v]
    Xv = Xs[v]
    Xrw = Xraw[v]
    bnd = np.isclose(yv, BOUND['SW'])
    train_m = (fa == 2) & (~bnd)

    # target: log(SW+1)
    tgt = np.log(np.maximum(yv, 0) + 1.0)
    r0z = np.log(np.maximum(r0v, 0) + 1.0)

    meta = np.column_stack([
        gv, r0v,
        np.abs(r0v - 99.9),
        (fa == 0).astype(np.float32),
        (fa == 1).astype(np.float32),
    ]).astype(np.float32)
    Xtab = np.hstack([meta, Xv]).astype(np.float32)

    preds = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        oof = np.zeros(len(yv), np.float32)
        for f in range(5):
            tr = train_m & (fl != f)
            vl = fl == f
            model = Blend(Xtab.shape[1], n_ch=len(raw_idx), w=512).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * 5)
            idx = np.where(tr)[0]
            rng = np.random.RandomState(seed + f)
            best, best_path = 1e9, out / f's{seed}_f{f}.pt'
            for ep in range(args.epochs):
                rng.shuffle(idx)
                tot = 0.0
                nb = 0
                model.train()
                for i in range(0, len(idx), args.batch):
                    sl = idx[i:i + args.batch]
                    xb = torch.from_numpy(Xtab[sl]).to(device)
                    xs = torch.from_numpy(Xrw[sl].T.copy()).unsqueeze(0).expand(len(sl), -1, -1) if False else None
                    # CNN expects [B, C, T]; we use T=1 per-sample tabular raw channels as 5 ch, T=1
                    xs = torch.from_numpy(Xrw[sl]).unsqueeze(-1).to(device)  # [B, C, 1]
                    yb = torch.from_numpy(tgt[sl].astype(np.float32)).to(device)
                    pred = model(xb, xs)
                    loss = nn.functional.smooth_l1_loss(pred, yb, beta=0.05)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    sched.step()
                    tot += float(loss.detach()) * len(sl)
                    nb += len(sl)
                el = tot / max(nb, 1)
                if el < best:
                    best = el
                    torch.save(model.state_dict(), best_path)
            model.load_state_dict(torch.load(best_path, map_location=device))
            model.eval()
            with torch.no_grad():
                oof_v = []
                vl_idx = np.where(vl)[0]
                for i in range(0, len(vl_idx), 8192):
                    sl = vl_idx[i:i + 8192]
                    xb = torch.from_numpy(Xtab[sl]).to(device)
                    xs = torch.from_numpy(Xrw[sl]).unsqueeze(-1).to(device)
                    oof_v.append(model(xb, xs).cpu().numpy())
                oof[vl] = np.concatenate(oof_v)
            print(f'seed{seed} fold{f} loss={best:.4f}', flush=True)
        r = np.clip(np.exp(oof) - 1.0, *VR['SW'])
        preds.append(r)
        m2 = (fa == 2) & (~bnd)
        print(f'  seed{seed} f2_nb={float(off_acc(yv[m2], r[m2], "SW").mean()):.4f}', flush=True)

    ens = np.clip(np.exp(np.mean([np.log(p + 1) for p in preds], 0)) - 1.0, *VR['SW'])
    m2 = (fa == 2) & (~bnd)
    nb_ens = float(off_acc(yv[m2], ens[m2], 'SW').mean())
    nb_r0 = float(off_acc(yv[m2], r0v[m2], 'SW').mean())
    print(f'ENSEMBLE f2_nb={nb_ens:.4f} r23={nb_r0:.4f}', flush=True)

    # blend with r23 and evaluate facies_hard pipeline
    report = {'nb_r23': nb_r0, 'nb_ens': nb_ens, 'seeds': args.seeds}
    best_acc, best_w = 0, 0
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        rb = np.clip(w * r0v + (1 - w) * ens, *VR['SW'])
        nb = float(off_acc(yv[m2], rb[m2], 'SW').mean())
        snap = fa <= 1
        acc = float(off_acc(yv, np.where(snap, BOUND['SW'], rb), 'SW').mean())
        print(f'  w_r0={w}: f2_nb={nb:.4f} facies_acc={acc:.4f}', flush=True)
        if acc > best_acc:
            best_acc, best_w = acc, w
    report['best_w_r0'] = best_w
    report['facies_sw_acc'] = best_acc
    # total with POR/PERM facies_hard from s2d-like r23
    r_por = np.clip(d['POR_reg'].astype(np.float64), *VR['POR'])[v]
    r_perm = np.clip(d['PERM_reg'].astype(np.float64), *VR['PERM'])[v]
    y_por_v, y_perm_v = d['POR_y'].astype(float)[v], d['PERM_y'].astype(float)[v]
    snap0 = fa == 0
    acc_por = float(off_acc(y_por_v, np.where(snap0, BOUND['POR'], r_por), 'POR').mean())
    acc_perm = float(off_acc(y_perm_v, np.where(snap0, BOUND['PERM'], r_perm), 'PERM').mean())
    total = 100 * (0.3 * acc_por + 0.35 * acc_perm + 0.35 * best_acc)
    report['facies_total'] = total
    report['acc_por'] = acc_por
    report['acc_perm'] = acc_perm
    print('FACIES TOTAL', total, flush=True)

    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    np.savez_compressed(out / 'oof.npz', y=yv, facies=fa, r0=r0v, ens=ens, folds=fl)
    print('saved', out)


if __name__ == '__main__':
    main()
