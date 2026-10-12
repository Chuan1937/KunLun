"""Chronos compact probe: do frozen zero-shot forecasts carry segment signal?

For the audit-window validation rows we build causal sequences (through the
target day t), ask Chronos (zero-shot, no fine-tuning) to forecast the key
channels 14 steps ahead, and measure the segment AUC of simple forecast-
derived features (level vs last observed, trend, uncertainty spread).
No training and no labels enter the features; the labels are used only to
evaluate the AUC on the audit window.
"""
from __future__ import annotations
import argparse
import typing
import typing_extensions

if not hasattr(typing, "TypeAlias"):
    typing.TypeAlias = typing_extensions.TypeAlias  # py3.9 chronos shim

import numpy as np
import pandas as pd
import torch

from features import read_dataset
from scoring import official_score
from sklearn.metrics import roc_auc_score
from v3.data import SignalStore, Window

CHANNELS = {"inj_vol": 0, "liq_prod": 4, "oil_prod": 5, "water_cut": 6,
            "wh_temp": 7, "tubing_pres": 8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--channels", nargs="+",
                    default=["inj_vol", "liq_prod", "oil_prod"])
    ap.add_argument("--context", type=int, default=96)
    ap.add_argument("--predict", type=int, default=14)
    ap.add_argument("--checkpoint", default="amazon/chronos-t5-small")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--device", default="auto",
                    help="auto | cpu | cuda (auto prefers CUDA when present)")
    args = ap.parse_args()

    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    origin = end - pd.Timedelta(days=args.horizon)
    hold = labels[(labels.PROD_DATE > origin) &
                  (labels.PROD_DATE <= origin + pd.Timedelta(days=args.horizon))].copy()
    hold["origin"] = origin
    if args.sample and len(hold) > args.sample:
        hold = hold.sample(args.sample, random_state=7).reset_index(drop=True)
    store = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin + pd.Timedelta(days=args.horizon)],
                         "prod": ds["prod"][ds["prod"].PROD_DATE <= origin + pd.Timedelta(days=args.horizon)]})
    norm = store.normalizer(origin)

    seqs = np.zeros((len(hold), 96 + 45, 18), dtype=np.float32)
    for i, r in enumerate(hold.itertuples(index=False)):
        snap = Window(origin=r.origin, horizon_days=args.horizon, lookahead=45,
                      allow_future_raw=False)
        seqs[i] = store.window(r.WELL_GROUP_NAME, r.PROD_DATE, snap, norm)

    from chronos import ChronosPipeline
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[chronos] device={device}", flush=True)
    pipe = ChronosPipeline.from_pretrained(args.checkpoint, device_map=device)

    feats = {}
    for name in args.channels:
        ch = CHANNELS[name]
        ctx = seqs[:, 95 - args.context + 1:96, ch]          # causal context
        mask = seqs[:, 95 - args.context + 1:96, 9 + ch] > 0
        x = torch.as_tensor(ctx)
        x = torch.where(torch.as_tensor(mask), x, torch.zeros_like(x))
        out = []
        for k in range(0, len(x), args.batch):
            fc = pipe.predict(x[k:k + args.batch].to(device),
                              prediction_length=args.predict)
            # fc: [B, num_quantiles, H] -> median is the middle quantile
            med = fc[:, fc.shape[1] // 2, :].float().cpu().numpy()
            lo = fc[:, 0, :].float().cpu().numpy()
            hi = fc[:, -1, :].float().cpu().numpy()
            out.append(np.concatenate([med, lo, hi], axis=1))
        o = np.concatenate(out, axis=0)
        H = args.predict
        last = np.where(mask[:, -1], ctx[:, -1], 0.0)
        feats[f"{name}_med7_minus_last"] = o[:, 6] - last
        feats[f"{name}_med14_minus_last"] = o[:, H - 1] - last
        feats[f"{name}_trend"] = o[:, H - 1] - o[:, 0]
        feats[f"{name}_spread7"] = o[:, 2 * H + 6] - o[:, H + 6]
        feats[f"{name}_level_last"] = last
        print(f"[chronos] {name} done", flush=True)

    fdf = pd.DataFrame(feats)
    y = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
    seg = (y <= 3).astype(int)
    print(f"[chronos] n={len(fdf)} short_rate={seg.mean():.3f}")
    aucs = {}
    for col in fdf.columns:
        v = fdf[col].to_numpy()
        if np.isfinite(v).all() and v.std() > 0:
            aucs[col] = abs(roc_auc_score(seg, v) - 0.5) + 0.5
    for k, v in sorted(aucs.items(), key=lambda x: -x[1])[:8]:
        print(f"  AUC {k:32s} {v:.4f}")

    # quick GBDT probe on forecast features only (5-fold CV inside the window)
    from sklearn.model_selection import StratifiedKFold
    from lightgbm import LGBMClassifier
    X = fdf.fillna(0).to_numpy()
    auc_cv = []
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for tr, te in skf.split(X, seg):
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                           verbosity=-1)
        m.fit(X[tr], seg[tr])
        auc_cv.append(roc_auc_score(seg[te], m.predict_proba(X[te])[:, 1]))
    print(f"[chronos] 5-fold segment AUC of forecast features: "
          f"{np.mean(auc_cv):.4f} +/- {np.std(auc_cv):.4f}")


if __name__ == "__main__":
    main()
