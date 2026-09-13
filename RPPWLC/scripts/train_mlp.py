"""Classic neural-network baseline: per-depth MLP on clean rich features.

No temporal modelling (each depth independent), so this is a clean test of
whether a plain NN can match the GBM on the same 267 features.

Usage:
    python scripts/train_mlp.py --out experiments/E700A_mlp_rich
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')

from src.preprocessing import load_config, load_well, clean_raw_df
from src.features import build_features_for_well, get_feature_columns
from src.losses import MultiTaskLoss
from src.postprocess import optimize_thresholds, apply_postprocess
from src.metric import compute_metrics

TARGETS = ['POR', 'PERM', 'SW']
BOUND = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VR = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}


def build_flat(cfg):
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    Xs, Ys, wids = [], {t: [] for t in TARGETS}, []
    feat_cols = None
    for i, fp in enumerate(files):
        raw = load_well(fp)
        df = clean_raw_df(raw, cfg)
        feats, _ = build_features_for_well(df)
        drop = [c for c in cfg.get('drop_columns', []) if c in feats.columns]
        if drop:
            feats = feats.drop(columns=drop)
        if feat_cols is None:
            feat_cols = get_feature_columns(feats)
        feats = feats.reindex(columns=feat_cols, fill_value=np.nan)
        X = feats.values.astype(np.float32)
        X[~np.isfinite(X)] = np.nan
        Xs.append(X)
        for t in TARGETS:
            v = df[t].values.astype(np.float64)
            v[np.abs(v + 99999) < 1e-3] = np.nan
            v[v < -1e6] = np.nan
            Ys[t].append(v.astype(np.float32))
        wids.extend([fp.stem] * len(df))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(files)} wells")
    return np.concatenate(Xs, 0), {t: np.concatenate(Ys[t]) for t in TARGETS}, wids


def clean_target(v, t):
    v = v.astype(np.float64)
    valid = np.isfinite(v) & (v >= VR[t][0]) & (v <= VR[t][1])
    if t == 'PERM':
        valid &= v > 0
    return v, valid


def compute_stats(y, bnd, valid, train_mask):
    por_delta, sw_delta = 0.01, 1.0
    stats = {}
    m = train_mask & valid['POR'] & (~bnd['POR'])
    z = np.log(np.clip(y['POR'][m], 1e-6, None) + por_delta)
    stats['por'] = {'mu': float(z.mean()), 'sigma': float(max(z.std(), 1e-6))}
    m = train_mask & valid['PERM'] & (~bnd['PERM'])
    z = np.log10(np.clip(y['PERM'][m], 1e-6, None))
    stats['perm'] = {'mu': float(z.mean()), 'sigma': float(max(z.std(), 1e-6))}
    m = train_mask & valid['SW'] & (~bnd['SW'])
    z = np.log(np.clip(y['SW'][m], 1e-6, None) + sw_delta)
    stats['sw'] = {'mu': float(z.mean()), 'sigma': float(max(z.std(), 1e-6))}
    stats['por_delta'] = por_delta
    stats['sw_delta'] = sw_delta
    return stats


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(512, 256, 128), dropout=0.1):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
            prev = h
        self.trunk = nn.Sequential(*layers)
        for name in ['gate_por', 'gate_perm', 'gate_sw', 'gate_joint',
                     'reg_por', 'reg_perm', 'reg_sw']:
            setattr(self, name, nn.Linear(prev, 1))

    def forward(self, x):
        h = self.trunk(x)
        return {n: getattr(self, n)(h).squeeze(-1) for n in
                ['gate_por', 'gate_perm', 'gate_sw', 'gate_joint',
                 'reg_por', 'reg_perm', 'reg_sw']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/E700A_mlp_rich')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--folds', default='0,1,2,3,4')
    args = ap.parse_args()

    cfg = load_config()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("building features...")
    X, y, wids = build_flat(cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print(f"X={X.shape} device={device}")

    bnd, valid = {}, {}
    for t in TARGETS:
        vv, val = clean_target(y[t], t)
        y[t] = vv
        bnd[t] = np.isclose(vv, BOUND[t]) & val
        valid[t] = val
    valid_all = valid['POR'] & valid['PERM'] & valid['SW']

    # fill NaN with 0 after standardization (features already global-standardized)
    Xf = np.where(np.isfinite(X), X, 0.0).astype(np.float32)

    oof = {t: {'gate': np.full(len(X), np.nan), 'reg': np.full(len(X), np.nan)}
           for t in TARGETS}
    for f in [int(x) for x in args.folds.split(',')]:
        tr = folds != f
        vl = folds == f
        stats = compute_stats(y, bnd, valid, tr)
        model = MLP(Xf.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        n = int(tr.sum())
        steps = args.epochs * (n // args.batch + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
        criterion = MultiTaskLoss(target_stats=stats, w_por=.30, w_perm=.35, w_sw=.35,
                                  w_gate=.5, w_joint=.1, focal_gate=True, reg_beta=0.05).to(device)

        # batches onto GPU in chunks
        Xall = torch.from_numpy(Xf[tr])
        yall = {t: torch.from_numpy(y[t][tr].astype(np.float32)) for t in TARGETS}
        vall = {t: torch.from_numpy(valid[t][tr].astype(np.float32)) for t in TARGETS}
        ball = {t: torch.from_numpy(bnd[t][tr].astype(np.float32)) for t in TARGETS}
        ball['JOINT'] = ball['POR'] * ball['PERM'] * ball['SW']
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n)
            tot, nb = 0.0, 0
            for i in range(0, n, args.batch):
                idx = perm[i:i + args.batch]
                xb = Xall[idx].to(device)
                tgt = {t: yall[t][idx].to(device) for t in TARGETS}
                vld = {t: vall[t][idx].to(device) for t in TARGETS}
                bndb = {t: ball[t][idx].to(device) for t in TARGETS}
                bndb['JOINT'] = ball['JOINT'][idx].to(device)
                opt.zero_grad()
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    preds = model(xb)
                loss, _ = criterion(preds, tgt, bndb, vld)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item(); nb += 1
            print(f"  fold{f} ep{ep} loss={tot/max(nb,1):.4f} {time.time()-t0:.0f}s")

        # inference on val
        model.eval()
        Xv = torch.from_numpy(Xf[vl])
        preds_all = {k: [] for k in ['gate_por', 'gate_perm', 'gate_sw', 'gate_joint',
                                     'reg_por', 'reg_perm', 'reg_sw']}
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for i in range(0, len(Xv), 16384):
                p = model(Xv[i:i + 16384].to(device))
                for k in preds_all:
                    preds_all[k].append(p[k].float().cpu().numpy())
        raw = {k: np.concatenate(v) for k, v in preds_all.items()}
        for g in ['gate_por', 'gate_perm', 'gate_sw', 'gate_joint']:
            raw[g] = 1 / (1 + np.exp(-raw[g]))
        tgt_oof = {t: y[t][vl] for t in TARGETS}
        thr = optimize_thresholds(raw, tgt_oof, {}, stats)
        final = apply_postprocess(raw, thr, stats)
        m = compute_metrics(tgt_oof['POR'], final['POR'], tgt_oof['PERM'],
                            final['PERM'], tgt_oof['SW'], final['SW'])
        print(f"  fold{f}: POR={m['Acc_POR']:.4f} PERM={m['Acc_PERM']:.4f} "
              f"SW={m['Acc_SW']:.4f} TOTAL={m['Total_Score']:.4f} thr={thr}")
        for t in TARGETS:
            oof[t]['gate'][vl] = raw[f'gate_{t.lower()}']
            oof[t]['reg'][vl] = raw[f'reg_{t.lower()}']
        del model
        torch.cuda.empty_cache()

    np.savez_compressed(out / 'oof_mlp.npz', folds=folds,
                        **{f'{t}_gate': oof[t]['gate'] for t in TARGETS},
                        **{f'{t}_reg': oof[t]['reg'] for t in TARGETS},
                        **{f'{t}_y': y[t] for t in TARGETS})
    print(f"saved {out / 'oof_mlp.npz'}")


if __name__ == '__main__':
    main()
