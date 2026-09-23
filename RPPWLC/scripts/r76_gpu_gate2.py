"""R76: serious GPU gate ensemble for deployable perfect-gate level.

Cost-sensitive BCE matching official FN/FP costs. Rich features + meta.
Multiple seeds. Goal: capture +2.6 gate gap (local 80.9 -> 83.5 = online 85+).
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

FNW = {'POR': 4.0, 'PERM': 2.5, 'SW': 10.0}


class GateNet(nn.Module):
    def __init__(self, n_in, w=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, w), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(w, w), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(w, w // 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(w // 2, w // 4), nn.GELU(),
            nn.Linear(w // 4, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026, 7, 99])
    ap.add_argument('--target', default='ALL', choices=['ALL', 'POR', 'PERM', 'SW'])
    ap.add_argument('--exp', default='R76_gpu_gate')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)

    print('load', device, flush=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    mu, sd = X.mean(0), X.std(0) + 1e-5
    X = (X - mu) / sd

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    targets = ['POR', 'PERM', 'SW'] if args.target == 'ALL' else [args.target]
    results = {}
    totals = {'gbm': 0.0, 'gpu': 0.0, 'mix': 0.0, 'oracle_bnd': 0.0}

    for t in targets:
        y = d[f'{t}_y'].astype(np.float64)
        g = d[f'{t}_gate'].astype(np.float64)
        r = np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t])
        v = valid_official(y, t) & np.isfinite(g) & np.isfinite(r)
        yv, gv, rv, fl, Xv = y[v], g[v], r[v], folds[v], X[v]
        bnd = np.isclose(yv, BOUND[t])
        meta = np.column_stack([
            gv, rv, np.abs(rv - BOUND[t]),
            d['POR_gate'].astype(float)[v], d['PERM_gate'].astype(float)[v], d['SW_gate'].astype(float)[v],
        ]).astype(np.float32)
        Xall = np.hstack([meta, Xv]).astype(np.float32)

        oof_p = np.zeros(len(yv), np.float32)
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            oof_s = np.zeros(len(yv), np.float32)
            for f in range(5):
                tr, vl = fl != f, fl == f
                model = GateNet(Xall.shape[1], w=768).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
                idx = np.where(tr)[0]
                rng = np.random.RandomState(seed + f)
                Xt = torch.from_numpy(np.nan_to_num(Xall, nan=0.0, posinf=0.0, neginf=0.0))
                yt = torch.from_numpy(bnd.astype(np.float32))
                pos = float(yt[torch.from_numpy(idx)].mean().item()) if len(idx) else 0.5
                posw = float(min(20.0, FNW[t] * (1 - pos) / max(pos, 1e-6)))
                best, bpath = 1e9, out / f'{t}_s{seed}_f{f}.pt'
                for ep in range(args.epochs):
                    rng.shuffle(idx)
                    tot = 0.0
                    nb = 0
                    model.train()
                    for i in range(0, len(idx), args.batch):
                        sl = idx[i:i + args.batch]
                        xb = Xt[sl].to(device)
                        yb = yt[sl].to(device)
                        logit = model(xb)
                        loss = nn.functional.binary_cross_entropy_with_logits(
                            logit, yb, pos_weight=torch.tensor(posw, device=device))
                        if not torch.isfinite(loss):
                            opt.zero_grad()
                            continue
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                        opt.step()
                        tot += float(loss.detach()) * len(sl)
                        nb += len(sl)
                    el = tot / max(nb, 1)
                    if el < best and np.isfinite(el):
                        best = el
                        torch.save(model.state_dict(), bpath)
                if not Path(bpath).exists():
                    torch.save(model.state_dict(), bpath)
                model.load_state_dict(torch.load(bpath, map_location=device))
                model.eval()
                with torch.no_grad():
                    vl_idx = np.where(vl)[0]
                    preds = []
                    for i in range(0, len(vl_idx), 16384):
                        sl = vl_idx[i:i + 16384]
                        preds.append(torch.sigmoid(model(Xt[sl].to(device))).cpu().numpy())
                    oof_s[vl] = np.concatenate(preds)
                print(f'{t} seed{seed} fold{f} loss={best:.4f}', flush=True)
            oof_p += oof_s / len(args.seeds)

        def eval_gate(gp):
            thr, acc = search_threshold(gp, rv, yv, t)
            pred = np.where(gp >= thr, BOUND[t], rv)
            acc = float(off_acc(yv, pred, t).mean())
            return acc, thr

        a_g, th_g = eval_gate(gv)
        a_n, th_n = eval_gate(oof_p)
        a_m, th_m = eval_gate(0.4 * gv + 0.6 * oof_p)
        a_m2, th_m2 = eval_gate(0.5 * gv + 0.5 * oof_p)
        a_or = float(off_acc(yv, np.where(bnd, BOUND[t], rv), t).mean())
        best_a = max(a_g, a_n, a_m, a_m2)
        print(f'{t}: gbm={a_g:.4f} gpu={a_n:.4f} mix={a_m:.4f} mix50={a_m2:.4f} oracle={a_or:.4f}', flush=True)
        totals['gbm'] += TW[t] * a_g
        totals['gpu'] += TW[t] * a_n
        totals['mix'] += TW[t] * best_a
        totals['oracle_bnd'] += TW[t] * a_or
        results[t] = {'gbm': a_g, 'gpu': a_n, 'mix': a_m, 'mix50': a_m2, 'oracle': a_or,
                      'thr_gpu': th_n, 'thr_mix': th_m}
        np.savez_compressed(out / f'{t}_gate_oof.npz', g_gbm=gv, g_gpu=oof_p, y=yv, folds=fl, bnd=bnd)
        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **results},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
