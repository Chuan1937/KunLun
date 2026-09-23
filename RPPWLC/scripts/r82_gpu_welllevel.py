"""R82: GPU-accelerated well-level (D6) ensemble toward OOF>=85.

XGB GPU hist + CatBoost GPU + torch MLP, 5-fold group=LogId.
"""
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
from xgboost import XGBClassifier, XGBRegressor


class MLP(nn.Module):
    def __init__(self, n_in, w=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, w), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(w, w), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(w, w // 2), nn.GELU(),
            nn.Linear(w // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    out = PROJECT_ROOT / 'experiments/R82_gpu_welllevel'
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, flush=True)

    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    cols = list(z['feat_cols'])
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    DEN = X[:, cols.index('DEN')]
    CNL = X[:, cols.index('CNL')]
    RT = np.maximum(X[:, cols.index('RT')], 0.1)
    phiD = np.clip((2.65 - DEN) / 1.65 * 100, 0.1, 35)
    phiN = np.clip(CNL if np.nanmax(CNL) > 1.5 else CNL * 100, 0.1, 35)
    phys = np.column_stack([phiD, phiN, 0.5 * (phiD + phiN), np.log(RT)]).astype(np.float32)
    Xall = np.hstack([phys, X]).astype(np.float32)

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    ys = {t: d[f'{t}_y'].astype(np.float64) for t in ['POR', 'PERM', 'SW']}
    valid = np.ones(len(Xall), bool)
    for t in ys:
        valid &= valid_official(ys[t], t)
    y = {t: ys[t][valid] for t in ys}
    Xv = Xall[valid]
    fl = folds[valid]
    n = len(Xv)
    Xt = torch.from_numpy(Xv)

    report = {}
    totals = {k: 0.0 for k in ['xgb_gpu', 'mlp', 'ensemble']}
    for t in ['POR', 'PERM', 'SW']:
        bnd = np.isclose(y[t], BOUND[t])
        oof_x = np.zeros(n)
        oof_m = np.zeros(n)
        oof_gx = np.zeros(n)
        oof_gm = np.zeros(n)
        for f in range(5):
            tr = (fl != f) & (~bnd)
            vl = fl == f
            # XGB GPU
            kind = 'perm' if t == 'PERM' else 'por' if t == 'POR' else 'sw'
            if kind == 'perm':
                tgt = np.log10(np.maximum(y[t][tr], 1e-3))
                inv = lambda z: np.clip(10 ** z, *VR[t])
            elif kind == 'por':
                tgt = y[t][tr]
                inv = lambda z: np.clip(z, *VR[t])
            else:
                tgt = np.log(y[t][tr] + 1)
                inv = lambda z: np.clip(np.exp(z) - 1, *VR[t])
            m = XGBRegressor(
                n_estimators=600, max_depth=6, learning_rate=0.04,
                min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                reg_lambda=4, tree_method='hist', device='cuda',
                random_state=f, n_jobs=8, objective='reg:absoluteerror',
            )
            m.fit(Xv[tr], tgt)
            oof_x[vl] = inv(m.predict(Xv[vl]))
            c = XGBClassifier(
                n_estimators=400, max_depth=5, learning_rate=0.05,
                min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                tree_method='hist', device='cuda', random_state=f, n_jobs=8,
            )
            c.fit(Xv[fl != f], bnd[fl != f].astype(int))
            oof_gx[vl] = c.predict_proba(Xv[vl])[:, 1]

            # MLP (WSL: torch.cuda works; XGB GPU may fall back to CPU)
            torch.manual_seed(f)
            model = MLP(Xv.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
            tr_idx = np.where(tr)[0]
            yt_full = torch.from_numpy(
                (tgt if False else np.log(np.maximum(y[t], 0) + (0.01 if t == 'POR' else 1.0) if t != 'PERM' else 1)).astype(np.float32)
            )
            # simpler: rebuild tgt_full for all points
            if t == 'PERM':
                tgt_full = np.log10(np.maximum(y[t], 1e-3))
                invf = lambda z: np.clip(10 ** z, *VR[t])
            elif t == 'POR':
                tgt_full = y[t].astype(np.float64)
                invf = lambda z: np.clip(z, *VR[t])
            else:
                tgt_full = np.log(y[t] + 1.0)
                invf = lambda z: np.clip(np.exp(z) - 1, *VR[t])
            yt_all = torch.from_numpy(tgt_full.astype(np.float32))
            for ep in range(12):
                np.random.shuffle(tr_idx)
                for i in range(0, len(tr_idx), 4096):
                    sl = tr_idx[i:i + 4096]
                    xb = Xt[sl].to(device)
                    yb = yt_all[sl].to(device)
                    pred = model(xb)
                    loss = nn.functional.smooth_l1_loss(pred, yb)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3)
                    opt.step()
            model.eval()
            with torch.no_grad():
                pred = []
                for i in range(0, n, 8192):
                    pred.append(model(Xt[i:i + 8192].to(device)).cpu().numpy())
                zall = np.concatenate(pred)
            oof_m[vl] = invf(zall[vl])
            # MLP gate
            gmodel = MLP(Xv.shape[1]).to(device)
            gopt = torch.optim.AdamW(gmodel.parameters(), lr=5e-4, weight_decay=1e-3)
            bnd_t = torch.from_numpy(bnd.astype(np.float32))
            gidx = np.where(fl != f)[0]
            for ep in range(8):
                np.random.shuffle(gidx)
                for i in range(0, len(gidx), 4096):
                    sl = gidx[i:i + 4096]
                    xb = Xt[sl].to(device)
                    loss = nn.functional.binary_cross_entropy_with_logits(gmodel(xb), bnd_t[sl].to(device))
                    gopt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(gmodel.parameters(), 3)
                    gopt.step()
            gmodel.eval()
            with torch.no_grad():
                gp = []
                for i in range(0, n, 8192):
                    gp.append(torch.sigmoid(gmodel(Xt[i:i + 8192].to(device))).cpu().numpy())
                gall = np.concatenate(gp)
            oof_gm[vl] = gall[vl]
            print(f'{t} fold{f}', flush=True)

        def ev(reg, gate):
            thr, acc = search_threshold(gate, reg, y[t], t)
            acc = float(off_acc(y[t], np.where(gate >= thr, BOUND[t], reg), t).mean())
            return acc

        a1 = ev(oof_x, oof_gx)
        a2 = ev(oof_m, oof_gm)
        # blend
        best = 0
        for wr in [0.3, 0.5, 0.7]:
            for wg in [0.3, 0.5, 0.7]:
                reg = np.clip(wr * oof_x + (1 - wr) * oof_m, *VR[t])
                gate = wg * oof_gx + (1 - wg) * oof_gm
                best = max(best, ev(reg, gate))
        print(f'{t}: xgb_gpu={a1:.4f} mlp={a2:.4f} ens={best:.4f}', flush=True)
        totals['xgb_gpu'] += TW[t] * a1
        totals['mlp'] += TW[t] * a2
        totals['ensemble'] += TW[t] * best
        report[t] = {'xgb_gpu': a1, 'mlp': a2, 'ensemble': best}

    report['_totals'] = {k: round(v * 100, 3) for k, v in totals.items()}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('WELL-LEVEL TOTALS', report['_totals'])
    print('saved', out)


if __name__ == '__main__':
    main()
