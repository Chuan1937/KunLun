"""R18xx: TabR-style learnable cross-well retrieval regression (POR/SW/PERM).

Architecture (compact):
  * retrieval space = standardized input features (fixed), top-k candidates
    excluding the query's own well;
  * encoder: MLP on query features; candidate representation = feat-encoder +
    label-encoder + similarity embedding of the retrieval distance;
  * cross-attention query -> candidates -> context vector;
  * head([query, context]) plus a direct-regression branch head_direct(query).

Well isolation: training queries never retrieve from their own well; the outer
eval well is never in the candidate pool or the scaler fit. A shuffled-candidate-
label evaluation measures whether retrieved labels are actually used.

Usage:
    python scripts/train_tabr.py --target POR --folds 0 --out experiments/R18_tabr_POR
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
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import VR, build_base_frame, off_acc
from tabpfn3_regressor import build_matrix


def fwd_inv(t):
    if t == 'PERM':
        return (lambda z: np.log10(np.maximum(z, 1e-5))), (lambda z: 10 ** z)
    if t == 'POR':
        return (lambda z: np.log(np.maximum(z, 0.0) + 0.01)), (lambda z: np.exp(z) - 0.01)
    return (lambda z: np.log(np.maximum(z, 0.0) + 1.0)), (lambda z: np.exp(z) - 1.0)


def sample_balanced(rng, pool, lids, n):
    pl = lids[pool]
    per = max(1, n // len(np.unique(pl)))
    out = []
    for w in np.unique(pl):
        idx = pool[pl == w]
        out.append(rng.choice(idx, size=min(per, len(idx)), replace=False))
    out = np.concatenate(out)
    if len(out) > n:
        out = rng.choice(out, size=n, replace=False)
    return out


def candidates_for(queries, q_lids, pool, p_lids, Xs, k, rng, exclude_own_well):
    """Return cand_idx [Q,k], cand_dist [Q,k] using kNN in standardized space."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(len(pool), k + 200), algorithm='auto',
                          n_jobs=8).fit(Xs[pool])
    cand_idx = np.empty((len(queries), k), dtype=np.int64)
    cand_dist = np.empty((len(queries), k), dtype=np.float32)
    chunk = 4096
    avail_cache = {}
    for i in range(0, len(queries), chunk):
        qc = queries[i:i + chunk]
        d, p = nn.kneighbors(Xs[qc])
        for r in range(len(qc)):
            own = q_lids[i + r]
            pl = p_lids[p[r]]
            if exclude_own_well:
                pj = p[r][pl != own][:k]
            else:
                pj = p[r][:k]
            if len(pj) < k:
                # pad ONLY with candidates from other wells (well isolation)
                if exclude_own_well:
                    if own not in avail_cache:
                        avail_cache[own] = np.where(p_lids != own)[0]
                    avail = avail_cache[own]
                else:
                    avail = np.arange(len(pool))
                need = k - len(pj)
                if len(avail) < need:
                    raise ValueError(f"not enough isolated candidates: {len(avail)} < {need}")
                pj = np.concatenate([pj, rng.choice(avail, size=need, replace=False)])
            cand_idx[i + r] = pj
            cand_dist[i + r] = np.linalg.norm(
                Xs[qc[r]][None, :] - Xs[pool[pj]], axis=1).astype(np.float32)
    if exclude_own_well:
        assert (p_lids[cand_idx] != q_lids[:, None]).all(), \
            "well isolation violated: a query retrieves a candidate from its own well"
    return cand_idx, cand_dist


class TabR(nn.Module):
    def __init__(self, d_in, dim=128, n_heads=4, use_retrieval=True, direct=True):
        super().__init__()
        self.use_retrieval = use_retrieval
        self.direct = direct
        self.feat = nn.Sequential(nn.Linear(d_in, dim), nn.GELU(),
                                  nn.Linear(dim, dim), nn.GELU())
        self.label = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.sim = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(),
                                  nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        if direct:
            self.head_d = nn.Sequential(nn.Linear(dim, dim), nn.GELU(),
                                        nn.Linear(dim, 1))

    def forward(self, xq, xc, yc, dc):
        q = self.feat(xq).unsqueeze(1)                       # [B,1,dim]
        out = None
        if self.use_retrieval:
            h = self.feat(xc) + self.label(yc.unsqueeze(-1)) + self.sim(dc.unsqueeze(-1))
            ctx, _ = self.attn(q, h, h)                      # [B,1,dim]
            out = self.head(torch.cat([q, ctx], -1)).squeeze(-1).squeeze(-1)
        if self.direct:
            d = self.head_d(self.feat(xq)).squeeze(-1)
            out = d if out is None else out + d
        return out


def run(args, Xs, y_tr, y, X, valid, bnd, nb, folds, lids, dev):
    f = args.fold
    rng = np.random.default_rng(2026 + f)
    tr = np.where(nb & (folds != f))[0]
    ev = np.where(nb & (folds == f))[0]
    pool = sample_balanced(rng, tr, lids, args.pool)
    queries = sample_balanced(rng, tr, lids, args.queries)
    cand_idx, cand_dist = candidates_for(queries, lids[queries], pool, lids[pool],
                                         Xs, args.k, rng, exclude_own_well=True)
    ev_cand_idx, ev_cand_dist = candidates_for(ev, lids[ev], pool, lids[pool],
                                               Xs, args.k, rng, exclude_own_well=False)
    Xc = torch.tensor(Xs[pool], dtype=torch.float32)
    yc_all = torch.tensor(y_tr[pool], dtype=torch.float32)
    Xq = torch.tensor(Xs[queries], dtype=torch.float32)
    yq = torch.tensor(y_tr[queries], dtype=torch.float32)
    ci = torch.tensor(cand_idx); cd = torch.tensor(cand_dist)
    Xev = torch.tensor(Xs[ev], dtype=torch.float32)
    eci = torch.tensor(ev_cand_idx); ecd = torch.tensor(ev_cand_dist)
    Xc, yc_all, Xq, yq, ci, cd, Xev, eci, ecd = [
        t.to(dev) for t in (Xc, yc_all, Xq, yq, ci, cd, Xev, eci, ecd)]

    def evaluate(model, shuffle_labels=False):
        model.eval()
        with torch.no_grad():
            yc_use = yc_all[torch.randperm(len(yc_all))] if shuffle_labels else yc_all
            preds = []
            for i in range(0, len(ev), 16384):
                xi = Xev[i:i + 16384]
                xcj = Xc[eci[i:i + 16384].reshape(-1)].reshape(len(xi), args.k, -1)
                ycj = yc_use[eci[i:i + 16384].reshape(-1)].reshape(len(xi), args.k)
                dcj = ecd[i:i + 16384]
                preds.append(model(xi, xcj, ycj, dcj).cpu().numpy())
        return np.concatenate(preds)

    def nb_score(pred_t):
        inv = fwd_inv(args.target)[1]
        p = np.clip(inv(pred_t), *VR[args.target])
        return float(off_acc(y[ev], p, args.target).mean())

    results = {}
    for tag, use_ret, direct in [('retrieval', True, True),
                                 ('direct_only', False, True),
                                 ('retrieval_direct_off', True, False)]:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        model = TabR(Xs.shape[1], args.dim, args.heads, use_ret, direct).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        n = len(queries)
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n)
            tot = 0
            for i in range(0, n, args.batch):
                b = perm[i:i + args.batch]
                xbj = Xc[ci[b].reshape(-1)].reshape(len(b), args.k, -1)
                ybj = yc_all[ci[b].reshape(-1)].reshape(len(b), args.k)
                dbj = cd[b]
                opt.zero_grad()
                pred = model(Xq[b], xbj, ybj, dbj)
                loss = F.smooth_l1_loss(pred, yq[b], beta=0.05)
                loss.backward(); opt.step()
                tot += loss.item() * len(b)
            if ep % 5 == 0 or ep == args.epochs - 1:
                s = nb_score(evaluate(model))
                print(f"  [{tag}] ep{ep} loss={tot/n:.4f} val_nb={s:.4f}", flush=True)
        s = nb_score(evaluate(model))
        s_shuf = nb_score(evaluate(model, shuffle_labels=True)) if use_ret else float('nan')
        results[tag] = {'val_nb': s, 'val_nb_shuffled_labels': s_shuf}
        print(f"  [{tag}] FINAL val_nb={s:.4f} shuffled={s_shuf:.4f}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='POR')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--features', default='context')
    ap.add_argument('--pool', type=int, default=20000)
    ap.add_argument('--queries', type=int, default=60000)
    ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--gbm-oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    out = PROJECT_ROOT / (args.out or f'experiments/R18_tabr_{args.target}')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    df, wells = build_base_frame(args.gbm_oof)
    X, lids, cols = build_matrix(wells, args.features, args.target)
    y = df[f'{args.target}_y'].values.astype(np.float64)
    valid = df[f'{args.target}_valid'].values
    bnd = df[f'{args.target}_bnd'].values
    nb = valid & ~bnd & np.isfinite(y)
    folds = df['fold'].values
    fwd = fwd_inv(args.target)[0]
    y_tr = fwd(y).astype(np.float64)
    y_tr[~nb] = 0.0
    y_tr = np.nan_to_num(y_tr, nan=0.0, posinf=0.0, neginf=0.0)

    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(np.nan_to_num(X[nb & (folds != args.fold)], nan=0.0))
    Xs = np.clip(sc.transform(np.nan_to_num(X, nan=0.0)), -8, 8).astype(np.float32)

    t0 = time.time()
    res = run(args, Xs, y_tr, y, X, valid, bnd, nb, folds, lids, dev)
    sb = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    sb = sb[sb['fold'] == args.fold]
    mm = sb[f'{args.target}_valid'].values & ~sb[f'{args.target}_bnd'].values & np.isfinite(sb[f'{args.target}_y'].values)
    frozen = float(off_acc(sb[f'{args.target}_y'].values[mm],
                           np.clip(sb[f'{args.target}_reg_fus'].values[mm], *VR[args.target]),
                           args.target).mean())
    out_json = {'target': args.target, 'fold': args.fold, 'features': args.features,
                'pool': args.pool, 'queries': args.queries, 'k': args.k,
                'epochs': args.epochs, 'results': res, 'frozen_nb': frozen,
                'runtime_s': time.time() - t0}
    json.dump(out_json, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps(out_json, indent=2))


if __name__ == '__main__':
    main()
