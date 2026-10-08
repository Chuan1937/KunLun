"""E9: sequence deep-learning model (dilated CNN / TCN) on raw daily series.

Directly consumes trailing W-day multivariate series per (group, indicator) and
predicts short/long + values. Trained per forecast origin exactly like the
GBDT scenes (labels <= origin only), evaluated on cal / audit / recent46 and
ensembled with saved GBDT heads when available.

Usage:
  python experiments/exp9_dl_seq.py --window audit --epochs 8
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from scoring import official_score  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
W = 120  # trailing window days
CHANNELS = ["INJ_VOL_DAILY", "INJ_LIQ_DAILY", "STEAM_INJ_PRES", "INJ_WHTEMP",
            "LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "PROD_WHTEMP",
            "MAX_TUBING_PRES"]


def build_channel_cache(ds):
    """Return dict group -> (T, 9) float32 channel matrix + date index."""
    inj, prod = ds["inj"], ds["prod"]
    inj = inj.copy()
    prod = prod.copy()
    # rename injection WH_TEMP to avoid confusion
    inj = inj.rename(columns={"WH_TEMP": "INJ_WHTEMP"})
    prod = prod.rename(columns={"WH_TEMP": "PROD_WHTEMP"})
    ia = pd.concat([
        inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["INJ_VOL_DAILY", "INJ_LIQ_DAILY"]].sum(),
        inj.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["INJ_WHTEMP", "STEAM_INJ_PRES"]].mean(),
    ], axis=1)
    pa = pd.concat([
        prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["LIQ_PROD_DAILY", "OIL_PROD_DAILY"]].sum(),
        prod.groupby(["WELL_GROUP_NAME", "PROD_DATE"])[["WATER_CUT", "PROD_WHTEMP", "MAX_TUBING_PRES"]].mean(),
    ], axis=1)
    dates = pd.date_range("2025-03-01", "2026-05-31", freq="D")
    groups = sorted(set(ds["labels"].WELL_GROUP_NAME) |
                    set(ia.index.get_level_values(0)) | set(pa.index.get_level_values(0)))
    cache = {}
    for g in groups:
        cols = []
        for src, name in ((ia, "INJ_VOL_DAILY"), (ia, "INJ_LIQ_DAILY"),
                          (ia, "STEAM_INJ_PRES"), (ia, "INJ_WHTEMP"),
                          (pa, "LIQ_PROD_DAILY"), (pa, "OIL_PROD_DAILY"),
                          (pa, "WATER_CUT"), (pa, "PROD_WHTEMP"),
                          (pa, "MAX_TUBING_PRES")):
            try:
                s = src.loc[g, name].reindex(dates).astype(float)
            except KeyError:
                s = pd.Series(np.nan, index=dates)
            cols.append(s)
        m = pd.concat(cols, axis=1)
        m.columns = CHANNELS
        cache[g] = m.ffill(limit=5).to_numpy(dtype=np.float32)
    return cache, dates


def standardize(cache, dates, fit_mask):
    stacked = np.concatenate([cache[g][fit_mask] for g in cache], axis=0)
    mu = np.nanmean(stacked, axis=0)
    sd = np.nanstd(stacked, axis=0) + 1e-6
    for g in cache:
        a = (cache[g] - mu) / sd
        cache[g] = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return mu, sd


def make_sequences(cache, dates, rows, ind_to_idx):
    n = len(rows)
    X = np.zeros((n, len(CHANNELS) + 5, W), dtype=np.float32)
    miss = np.zeros(n, dtype=np.float32)
    for k, (g, d, ind) in enumerate(zip(rows.WELL_GROUP_NAME, rows.PROD_DATE, rows.PROD_INDICATOR)):
        pos = dates.get_loc(pd.Timestamp(d))
        lo = max(0, pos - W + 1)
        seg = cache[g][lo:pos + 1]          # (<=W, C)
        if seg.shape[0] < W:
            pad = np.zeros((W - seg.shape[0], seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([pad, seg], axis=0)
        X[k, :len(CHANNELS)] = seg.T
        X[k, len(CHANNELS) + ind_to_idx[ind], :] = 1.0
    return X


def attach_scalars(q, labels):
    """Label-history + forecast-day scalars (labels <= origin only)."""
    from features import attach_history
    h = attach_history(q.copy(), labels)
    cols = ["hist_last", "hist_previous", "hist_mean", "hist_std", "hist_median",
            "hist_recent_mean", "hist_short_fraction", "hist_recent_short_fraction",
            "hist_last_change", "hist_n", "hist_age", "forecast_day"]
    s = h[cols].copy()
    s["ind_code"] = q.PROD_INDICATOR.map({k: i for i, k in enumerate(lib.INDICATORS)})
    return s.to_numpy(dtype=np.float32)


class TCN(nn.Module):
    def __init__(self, cin, n_scalars, ch=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(cin, ch, 5, padding=2), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=8, dilation=4), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=16, dilation=8), nn.ReLU(),
        )
        self.sm = nn.Sequential(nn.Linear(n_scalars, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(ch * 2 + 64, 96), nn.ReLU(), nn.Linear(96, 3))

    def forward(self, x, s):
        h = self.body(x)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2), self.sm(s)], dim=1)
        return self.head(h)


def train_model(Xtr, Str, ytr, epochs, bs=1024, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = TCN(Xtr.shape[1], Str.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    short = (y <= 3).float()
    X = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    S = torch.tensor(Str, dtype=torch.float32, device=DEVICE)
    n = len(y)
    bce = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            out = model(X[idx], S[idx])
            logit, sh, lo = out[:, 0], out[:, 1], out[:, 2]
            sm = short[idx]
            loss = bce(logit, sm)
            m1 = sm > 0.5
            if m1.any():
                loss = loss + 0.3 * (sh[m1] - y[idx][m1]).abs().mean()
            m0 = ~m1
            if m0.any():
                loss = loss + 0.01 * (lo[m0] - y[idx][m0]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        print(f"  epoch {ep+1}/{epochs} loss={tot/n:.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict_model(model, X, S, bs=4096):
    model.eval()
    outs = []
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    St = torch.tensor(S, dtype=torch.float32, device=DEVICE)
    for i in range(0, len(X), bs):
        out = model(Xt[i:i + bs], St[i:i + bs])
        outs.append(torch.stack([torch.sigmoid(out[:, 0]), out[:, 1], out[:, 2]], 1).cpu().numpy())
    o = np.concatenate(outs)
    return np.clip(o[:, 0], 1e-4, 1 - 1e-4), o[:, 1], o[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", nargs="+", default=["cal", "audit", "recent46"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--max-rows", type=int, default=120000)
    ap.add_argument("--stride", type=int, default=21)
    args = ap.parse_args()

    ds = lib.load_dataset()
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    ind_to_idx = {k: i for i, k in enumerate(lib.INDICATORS)}

    t0 = time.time()
    cachep = lib.CACHE_DIR / "dl_channels.npz"
    if cachep.exists():
        z = np.load(cachep, allow_pickle=True)
        dates = pd.to_datetime(z["dates"])
        cache = {g: z[g] for g in z["groups"]}
    else:
        cache, dates = build_channel_cache(ds)
        np.savez(cachep, dates=dates.values.astype("datetime64[D]"),
                 groups=np.array(list(cache.keys()), dtype=object),
                 **cache)
    fit_mask = (dates >= "2025-03-01") & (dates <= "2026-02-28")
    standardize(cache, dates, fit_mask)
    print(f"channels ready in {time.time()-t0:.0f}s, {len(cache)} groups, {len(dates)} days", flush=True)

    windows = {"cal": (end - pd.Timedelta(days=2 * 92), 92),
               "audit": (end - pd.Timedelta(days=92), 92),
               "recent46": (end - pd.Timedelta(days=46), 46)}
    for wname in args.windows:
        origin, horizon = windows[wname]
        t0 = time.time()
        historic = labels[labels.PROD_DATE <= origin].copy()
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=horizon))].copy()
        qtrain = lib.training_queries(historic, origin, 92, args.max_rows, stride=args.stride)
        Xtr = make_sequences(cache, dates, qtrain, ind_to_idx)
        Str = attach_scalars(qtrain, historic)
        smu = np.nanmean(Str, axis=0); ssd = np.nanstd(Str, axis=0) + 1e-6
        Str = np.nan_to_num((Str - smu) / ssd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        ytr = qtrain.OPTIMAL_LAG_DAYS.to_numpy(int)
        Xv = make_sequences(cache, dates, hold, ind_to_idx)
        hold_scaled = hold.copy()
        hold_scaled["origin"] = origin
        Sv = np.nan_to_num((attach_scalars(hold_scaled, historic) - smu) / ssd,
                           nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        yv = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
        print(f"[{wname}] train={len(ytr)} hold={len(yv)} X={Xtr.shape}", flush=True)
        p_list, s_list, l_list = [], [], []
        for seed in args.seeds:
            model = train_model(Xtr, Str, ytr, args.epochs, seed=seed)
            p, s, l = predict_model(model, Xv, Sv)
            p_list.append(p); s_list.append(np.clip(s, 0, 3)); l_list.append(np.clip(l, 4, 45))
        p = np.mean(p_list, 0); s = np.mean(s_list, 0); l = np.mean(l_list, 0)
        np.savez(lib.CACHE_DIR / f"e9_dl_{wname}_heads.npz", y=yv, p=p, s=s, l=l,
                 dates=hold.PROD_DATE.values.astype("datetime64[D]"),
                 groups=hold.WELL_GROUP_NAME.values, inds=hold.PROD_INDICATOR.values)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(yv <= 3, p)
        print(f"[{wname}] AUC={auc:.4f}")
        for thr in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
            pred = np.where(p >= thr, np.rint(s).clip(0, 3), 6).astype(int)
            m = official_score(yv, pred)
            print(f"[{wname}] thr={thr}: score={m['score']:.2f} acc={m['segment_accuracy']:.3f} "
                  f"shMAE={m['short_mae']:.2f}")
        print(f"[{wname}] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
