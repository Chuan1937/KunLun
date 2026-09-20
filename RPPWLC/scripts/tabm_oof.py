"""R44: TabM (BatchEnsemble MLP) OOF base learner for POR/PERM/SW.

Standardized rich features, log target, L1 loss, trained on non-boundary points.
Usage:
    python scripts/tabm_oof.py --targets POR --folds 0
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')
from gbm_honest import BOUND, VR, TARGETS, clean_target


def get_X():
    z = np.load('/tmp/opencode/gate_X.npz', allow_pickle=True)
    return z['X'], {t: z[f'y_{t}'] for t in TARGETS}, z['folds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='POR')
    ap.add_argument('--folds', default='0')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--out', default='experiments/R44_tabm')
    args = ap.parse_args()
    import torch
    from tabm import TabM
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X, y, folds = get_X()
    out = PROJECT_ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    for t in args.targets.split(','):
        v, valid = clean_target(y[t], t)
        bnd = np.isclose(v, BOUND[t]) & valid
        d = 0.01 if t == 'POR' else (1.0 if t == 'SW' else 1e-5)
        if t == 'PERM':
            fwd = lambda z: np.log10(np.maximum(z, 1e-5)); inv = lambda z: 10.0 ** z
        else:
            fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d); inv = lambda z, dd=d: np.exp(z) - dd
        for f in [int(x) for x in args.folds.split(',')]:
            tr = np.where((folds != f) & valid & (~bnd))[0]
            vl = np.where((folds == f) & valid)[0]
            mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
            Xtr = torch.from_numpy(((X[tr] - mu) / sd)).to(dev)
            ytr = torch.from_numpy(fwd(v[tr]).astype(np.float32)).to(dev)
            rng = np.random.default_rng(f)
            idx = rng.permutation(len(tr)); nva = len(tr) // 10
            va_i, tr_i = idx[:nva], idx[nva:]
            torch.manual_seed(2026 + f)
            m = TabM(n_num_features=X.shape[1], d_out=1, n_blocks=3, d_block=256, k=args.k,
                     dropout=0.1, start_scaling_init='random-signs').to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
            bs = 4096; best = 1e9; best_state = None
            for ep in range(args.epochs):
                m.train(); perm = torch.from_numpy(rng.permutation(len(tr_i))).to(dev)
                t0 = time.time()
                for i in range(0, len(perm), bs):
                    b = tr_i[perm[i:i + bs].cpu().numpy()]
                    xb = Xtr[b]; yb = ytr[b]
                    opt.zero_grad()
                    pred = m(x_num=xb).squeeze(-1)  # [B, k]
                    loss = torch.nn.functional.l1_loss(pred, yb.unsqueeze(-1).expand_as(pred))
                    loss.backward(); opt.step()
                sched.step()
                m.eval()
                with torch.no_grad():
                    pv = m(x_num=Xtr[va_i]).squeeze(-1)
                    vloss = torch.nn.functional.l1_loss(pv, ytr[va_i].unsqueeze(-1).expand_as(pv)).item()
                if vloss < best:
                    best = vloss; best_state = {kk: vv.detach().clone() for kk, vv in m.state_dict().items()}
                print(f"  {t} f{f} ep{ep} valL1={vloss:.4f} best={best:.4f} {time.time()-t0:.0f}s", flush=True)
            m.load_state_dict(best_state); m.eval()
            Xvl = torch.from_numpy(((X[vl] - mu) / sd)).to(dev)
            preds = []
            with torch.no_grad():
                for i in range(0, len(vl), 16384):
                    preds.append(m(x_num=Xvl[i:i + 16384]).squeeze(-1).mean(-1).cpu().numpy())
            reg = np.full(len(X), np.nan)
            reg[vl] = np.clip(inv(np.concatenate(preds)), *VR[t])
            np.savez_compressed(out / f'{t}_fold{f}.npz', logId=None, reg=reg)
            print(f"done {t} fold{f} best_vall1={best:.4f}", flush=True)
    json.dump({'status': 'ok'}, open(out / 'metrics.json', 'w'))


if __name__ == '__main__':
    main()
