"""R83: pure-GPU well-level (D6) ensemble.

WSL notes:
- torch.cuda: OK (RTX 4080)
- CatBoost task_type='GPU': OK
- XGBoost device='cuda': falls back to CPU (no visible GPU) — do not use

Pipeline: CatBoost GPU gate+reg + optional Torch MLP, 5-fold group=LogId.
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
from catboost import CatBoostClassifier, CatBoostRegressor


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
    out = PROJECT_ROOT / 'experiments/R83_gpu_pure'
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda'
    assert torch.cuda.is_available()
    print('GPU', torch.cuda.get_device_name(0), flush=True)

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
    Xt = torch.from_numpy(np.nan_to_num(Xv, nan=0.0, posinf=0.0, neginf=0.0))
    print('n', n, 'feat', Xv.shape[1], flush=True)

    report = {}
    totals = {k: 0.0 for k in ['cat_gpu', 'mlp', 'ens']}
    for t in ['POR', 'PERM', 'SW']:
        bnd = np.isclose(y[t], BOUND[t])
        oof_c = np.zeros(n)
        oof_m = np.zeros(n)
        oof_gc = np.zeros(n)
        oof_gm = np.zeros(n)
        if t == 'PERM':
            tgt_all = np.log10(np.maximum(y[t], 1e-3))
            invf = lambda z: np.clip(10 ** z, *VR[t])
        elif t == 'POR':
            tgt_all = y[t].astype(np.float64)
            invf = lambda z: np.clip(z, *VR[t])
        else:
            tgt_all = np.log(y[t] + 1.0)
            invf = lambda z: np.clip(np.exp(z) - 1, *VR[t])

        for f in range(5):
            tr = (fl != f) & (~bnd)
            vl = fl == f
            # CatBoost GPU
            m = CatBoostRegressor(
                iterations=600, depth=6, learning_rate=0.04,
                loss_function='MAE', task_type='GPU', devices='0',
                random_seed=f, verbose=0, allow_writing_files=False,
            )
            m.fit(Xv[tr], tgt_all[tr])
            oof_c[vl] = invf(m.predict(Xv[vl]))
            c = CatBoostClassifier(
                iterations=400, depth=5, learning_rate=0.05,
                task_type='GPU', devices='0',
                random_seed=f, verbose=0, allow_writing_files=False,
            )
            c.fit(Xv[fl != f], bnd[fl != f].astype(int))
            oof_gc[vl] = c.predict_proba(Xv[fl == f])[:, 1] if False else c.predict_proba(Xv)[:, 1][vl]

            # Torch MLP on GPU
            torch.manual_seed(f)
            model = MLP(Xv.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
            tr_idx = np.where(tr)[0]
            yt_all = torch.from_numpy(tgt_all.astype(np.float32))
            for ep in range(15):
                np.random.shuffle(tr_idx)
                for i in range(0, len(tr_idx), 4096):
                    sl = tr_idx[i:i + 4096]
                    loss = nn.functional.smooth_l1_loss(model(Xt[sl].to(device)), yt_all[sl].to(device))
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3)
                    opt.step()
            model.eval()
            with torch.no_grad():
                zm = []
                for i in range(0, n, 8192):
                    zm.append(model(Xt[i:i + 8192].to(device)).cpu().numpy())
                oof_m[vl] = invf(np.concatenate(zm)[vl])

            gmodel = MLP(Xv.shape[1]).to(device)
            gopt = torch.optim.AdamW(gmodel.parameters(), lr=5e-4, weight_decay=1e-3)
            bnd_t = torch.from_numpy(bnd.astype(np.float32))
            gidx = np.where(fl != f)[0]
            for ep in range(10):
                np.random.shuffle(gidx)
                for i in range(0, len(gidx), 4096):
                    sl = gidx[i:i + 4096]
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        gmodel(Xt[sl].to(device)), bnd_t[sl].to(device))
                    gopt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(gmodel.parameters(), 3)
                    gopt.step()
            gmodel.eval()
            with torch.no_grad():
                zg = []
                for i in range(0, n, 8192):
                    zg.append(torch.sigmoid(gmodel(Xt[i:i + 8192].to(device))).cpu().numpy())
                oof_gm[vl] = np.concatenate(zg)[vl]
            print(f'{t} fold{f} gpu_mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB', flush=True)

        def ev(reg, gate):
            thr, _ = search_threshold(gate, reg, y[t], t)
            return float(off_acc(y[t], np.where(gate >= thr, BOUND[t], reg), t).mean())

        a1 = ev(oof_c, oof_gc)
        a2 = ev(oof_m, oof_gm)
        best = 0.0
        for wr in [0.3, 0.5, 0.7]:
            for wg in [0.3, 0.5, 0.7]:
                reg = np.clip(wr * oof_c + (1 - wr) * oof_m, *VR[t])
                gate = wg * oof_gc + (1 - wg) * oof_gm
                best = max(best, ev(reg, gate))
        print(f'{t}: cat_gpu={a1:.4f} mlp={a2:.4f} ens={best:.4f}', flush=True)
        totals['cat_gpu'] += TW[t] * a1
        totals['mlp'] += TW[t] * a2
        totals['ens'] += TW[t] * best
        report[t] = {'cat_gpu': a1, 'mlp': a2, 'ens': best}

    report['_totals'] = {k: round(v * 100, 3) for k, v in totals.items()}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('WELL-LEVEL TOTALS', report['_totals'])
    print('saved', out)


if __name__ == '__main__':
    main()
