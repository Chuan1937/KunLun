"""R70: GPU MLP expected-score router toward local OOF>=85.

Predicts official score of each candidate + SNAP from rich features, then
conservative argmax. Much higher capacity than XGB score heads.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, TARGETS, TW, search_threshold, off_acc, valid_official

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


def keyed(bdf, rel, arrkey='new_reg'):
    a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
    arr = a[arrkey] if arrkey in a else a['sw_reg']
    x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
    x['ri'] = x.groupby('logId').cumcount()
    return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values


def load_cands(d, bdf, t):
    Lsw = lambda z: np.log(np.maximum(z, 0) + 1.0)
    Lpor = lambda z: np.log(np.maximum(z, 0) + 0.01)
    Lp = lambda z: np.log10(np.maximum(z, 1e-5))
    base = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    if t == 'POR':
        seeds = [np.clip(keyed(bdf, r), *VR['POR']) for r in [
            'experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
            'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']]
        s2d = np.exp(np.mean([Lpor(p) for p in seeds], 0)) - 0.01
        return [np.clip(d['POR_reg'].astype(float), *VR['POR'])] + seeds + [s2d,
                np.clip(base['POR_reg_uf'].values.astype(float), *VR['POR']),
                np.clip(base['POR_reg_tm'].values.astype(float), *VR['POR']),
                np.clip(base['POR_reg_fus'].values.astype(float), *VR['POR'])]
    if t == 'SW':
        sws = [np.clip(keyed(bdf, r), *VR['SW']) for r in [
            'experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
            'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz']]
        tms = [np.clip(keyed(bdf, r, 'sw_reg'), *VR['SW']) for r in [
            'experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
            'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']]
        s2d = np.exp(0.7 * np.mean([Lsw(x) for x in tms], 0)
                     + 0.3 * np.mean([Lsw(x) for x in sws], 0)) - 1.0
        return [np.clip(d['SW_reg'].astype(float), *VR['SW'])] + sws + tms + [s2d,
                np.clip(base['SW_reg_uf'].values.astype(float), *VR['SW']),
                np.clip(base['SW_reg_tm'].values.astype(float), *VR['SW'])]
    pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    pt = pe['new_reg'][:len(bdf)].astype(float)
    if len(pt) != len(bdf):
        xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': pt})
        xp['ri'] = xp.groupby('logId').cumcount()
        pt = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
    pt = np.clip(pt, *VR['PERM'])
    s2d = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'].astype(float), *VR['PERM'])) + 0.6 * Lp(pt))
    return [np.clip(d['PERM_reg'].astype(float), *VR['PERM']), pt, s2d,
            np.clip(base['PERM_reg_uf'].values.astype(float), *VR['PERM']),
            np.clip(base['PERM_reg_tm'].values.astype(float), *VR['PERM'])]


class ScoreRouter(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.GELU(),
            nn.Linear(128, n_out),
        )

    def forward(self, x):
        return self.net(x)


def main():
    out = PROJECT_ROOT / 'experiments/R70_gpu_router'
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    Xl = z['X'].astype(np.float32)
    med = np.nanmedian(Xl, 0)
    inds = np.where(~np.isfinite(Xl))
    Xl[inds] = np.take(med, inds[1])
    Xl[~np.isfinite(Xl)] = 0.0
    # standardize
    mu, sd = Xl.mean(0), Xl.std(0) + 1e-5
    Xl = (Xl - mu) / sd

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()

    report = {}
    totals = {k: 0.0 for k in ['default', 'router', 'cons', 'oracle_sel']}

    for t in TARGETS:
        y = d[f'{t}_y'].astype(np.float64)
        g = d[f'{t}_gate'].astype(np.float64)
        v = valid_official(y, t) & np.isfinite(g)
        cl = load_cands(d, bdf, t)
        for a in cl:
            v &= np.isfinite(a)
        yv, gv, fl = y[v], g[v], folds[v]
        C = np.stack([a[v] for a in cl], 0)
        M = len(cl)
        Xv = Xl[v]
        S = np.zeros((M + 1, len(yv)), np.float64)
        S[0] = off_acc(yv, np.full_like(yv, BOUND[t]), t)
        for i in range(M):
            S[i + 1] = off_acc(yv, C[i], t)
        thr, _ = search_threshold(gv, C[min(5, M - 1)], yv, t)
        # default = s2d-ish: use last-but-few or the known s2d
        s2d_i = 5 if t == 'POR' else (2 if t == 'PERM' else 10)
        s2d_i = min(s2d_i, M - 1)
        snap = gv >= thr
        default_act = np.where(snap, 0, 1 + s2d_i)

        def apply_pick(pick):
            pred = np.where(pick == 0, BOUND[t], C[np.maximum(pick - 1, 0), np.arange(len(pick))])
            return float(off_acc(yv, pred, t).mean())

        acc_def = apply_pick(default_act)
        acc_or = float(S.max(0).mean())  # full oracle includes snap
        # oracle_sel: fixed snap
        best_reg = 1 + np.argmax(S[1:], 0)
        acc_ors = apply_pick(np.where(snap, 0, best_reg))

        # meta features
        Xf = np.column_stack([
            C.T, gv,
            C.std(0), C.max(0) - C.min(0),
            np.abs(C[s2d_i] - BOUND[t]),
            np.sign(C.T - BOUND[t]).T if False else C.T.mean(1),
        ]).astype(np.float32)
        # fix last col
        Xf = np.column_stack([C.T, gv, C.std(0), C.max(0) - C.min(0),
                              np.abs(C[s2d_i] - BOUND[t])]).astype(np.float32)
        Xall = np.hstack([Xf, Xv]).astype(np.float32)

        print(f'{t}: M={M} n={len(yv)} def={acc_def:.4f} or_sel={acc_ors:.4f} or_full={acc_or:.4f}', flush=True)

        Sp = np.zeros_like(S)
        Xt = torch.from_numpy(Xall)
        St = torch.from_numpy(S.T.astype(np.float32))  # [N, M+1]
        n_out = M + 1
        for f in range(5):
            tr, vl = fl != f, fl == f
            model = ScoreRouter(Xall.shape[1], n_out).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
            idx = np.where(tr)[0]
            rng = np.random.RandomState(f)
            model.train()
            for ep in range(12):
                rng.shuffle(idx)
                tot = 0.0
                for i in range(0, len(idx), 2048):
                    sl = idx[i:i + 2048]
                    xb = Xt[sl].to(device)
                    yb = St[sl].to(device)
                    pred = model(xb)
                    loss = nn.functional.smooth_l1_loss(pred, yb)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss) * len(sl)
            model.eval()
            with torch.no_grad():
                pred = model(Xt[torch.from_numpy(np.where(vl)[0])].to(device)).cpu().numpy().T
            Sp[:, vl] = pred
            print(f'  fold{f} loss={tot/max(len(idx),1):.4f}', flush=True)

        pick = np.argmax(Sp, 0)
        acc_r = apply_pick(pick)
        sp_def = Sp[default_act, np.arange(len(yv))]
        adv = Sp.max(0) - sp_def
        best = (acc_def, 'default')
        for margin in [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
            use = adv > margin
            pk = np.where(use, np.argmax(Sp, 0), default_act)
            acc = apply_pick(pk)
            mark = ' *' if acc > best[0] else ''
            if acc > best[0]:
                best = (acc, f'cons{margin}')
            print(f'  margin={margin:.2f}: {acc:.4f} ({acc-acc_def:+.4f}) sw={use.mean():.3f}{mark}', flush=True)

        totals['default'] += TW[t] * acc_def
        totals['router'] += TW[t] * acc_r
        totals['cons'] += TW[t] * best[0]
        totals['oracle_sel'] += TW[t] * acc_ors
        report[t] = {'default': acc_def, 'router': acc_r, 'best': best[0], 'cfg': best[1],
                     'oracle_sel': acc_ors, 'oracle_full': acc_or}
        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    print('saved', out)


if __name__ == '__main__':
    main()
