"""MOMENT frozen-embedding probe (causal, audit-window protocol).

Builds the same V2+scan design matrix for one time fold, extracts frozen
MOMENT-1-small embeddings for the same samples (masked causal sequences) and
trains the identical 3-head XGBoost probe with vs without the 512-d embedding
block. Reports the audit score of both arms with the fixed joint decision.

Requires: momentfm (Python>=3.10 wheel shimmed for 3.9), HF_ENDPOINT mirror.
python -m v3.moment_probe --data-dir ./data --horizon 92
"""
from __future__ import annotations
import argparse
import os

import numpy as np
import pandas as pd
import torch

from features import read_dataset, attach_history, build_all_signals
from run import training_queries
from scoring import official_score, threshold_decision
from v3.data import SignalStore, Window
from v3.scan import build_features, feature_matrix, fit_xgb_heads, predict_xgb_heads


def build_sequences(queries, store, norm, horizon, lookahead=45):
    n = len(queries)
    seqs = np.zeros((n, 96 + lookahead, 18), dtype=np.float32)
    for i, r in enumerate(queries.itertuples(index=False)):
        snap = Window(origin=getattr(r, "origin"), horizon_days=horizon,
                      lookahead=lookahead, allow_future_raw=False)
        seqs[i] = store.window(r.WELL_GROUP_NAME, r.PROD_DATE, snap, norm)
    return seqs


@torch.inference_mode()
def embed(model, seqs, device="cuda", batch=256, padded_len=512):
    out = []
    for k in range(0, len(seqs), batch):
        x = torch.as_tensor(seqs[k:k + batch, :, :9], dtype=torch.float32)
        mask_t = torch.as_tensor(seqs[k:k + batch, :, 9:18] > 0.5).any(-1).float()
        pad = padded_len - x.shape[1]
        x = torch.nn.functional.pad(x.transpose(1, 2), (pad, 0)).to(device)
        m = torch.nn.functional.pad(mask_t, (pad, 0)).to(device)
        o = model(x_enc=x, input_mask=m)
        emb = o.embeddings if hasattr(o, "embeddings") else o
        out.append(np.asarray(emb.float().cpu()))
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thr", type=float, default=0.40)
    ap.add_argument("--long", type=int, default=4)
    ap.add_argument("--checkpoint", default="AutonLab/MOMENT-1-small")
    ap.add_argument("--limit-embed", type=int, default=0,
                    help="optional cap on embedded rows for a quick pass")
    args = ap.parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    origin = end - pd.Timedelta(days=args.horizon)
    historical = labels[labels.PROD_DATE <= origin].copy()
    hold = labels[(labels.PROD_DATE > origin) &
                  (labels.PROD_DATE <= origin + pd.Timedelta(days=args.horizon))].copy()
    qtrain = training_queries(historical, origin, args.horizon, args.max_rows)
    qval = hold.copy()
    qval["origin"] = origin
    signals = build_all_signals(ds)
    raw_train = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin],
                             "prod": ds["prod"][ds["prod"].PROD_DATE <= origin]})
    raw_val = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin + pd.Timedelta(days=args.horizon)],
                           "prod": ds["prod"][ds["prod"].PROD_DATE <= origin + pd.Timedelta(days=args.horizon)]})
    norm = raw_train.normalizer(origin)

    def design(q, store):
        x = build_features(q, store, norm, horizon=args.horizon,
                           allow_future=False)
        b = feature_matrix(q, signals, historical)
        x = pd.concat([b.reset_index(drop=True), x.reset_index(drop=True)], axis=1)
        h = attach_history(q, historical)
        for c in ("hist_last", "hist_mean", "hist_recent_mean",
                  "hist_short_fraction", "hist_recent_short_fraction",
                  "forecast_day"):
            x[c] = h[c].to_numpy()
        return x

    xt, xv = design(qtrain, raw_train), design(qval, raw_val)
    y_tr = qtrain.OPTIMAL_LAG_DAYS.to_numpy(int)
    y_va = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
    print(f"[moment] design xt={xt.shape} xv={xv.shape}", flush=True)

    st = build_sequences(qtrain, raw_train, norm, args.horizon)
    sv = build_sequences(qval, raw_val, norm, args.horizon)
    if args.limit_embed:
        st, sv = st[:args.limit_embed], sv[:args.limit_embed]

    from momentfm import MOMENTPipeline
    model = MOMENTPipeline.from_pretrained(
        args.checkpoint, model_kwargs={"task_name": "embedding"})
    model.init()
    model = model.to("cuda").eval()
    et = embed(model, st)
    ev = embed(model, sv)
    print(f"[moment] embeddings {et.shape} {ev.shape}", flush=True)

    def arm(name, x_tr, x_va):
        bundle = fit_xgb_heads(x_tr, y_tr, trees=args.trees,
                               threads=args.threads, seed=args.seed,
                               sample_weight=None)
        p, s, _ = predict_xgb_heads(bundle, x_va)
        m = official_score(y_va, threshold_decision(p, s, args.thr, args.long))
        print(f"[moment] {name:16s} audit={m['score']:.2f} "
              f"acc={m['segment_accuracy']:.4f} "
              f"mae=({m['short_mae']:.2f},{m['long_mae']:.2f})", flush=True)
        return m

    # note: limit-embed only valid for arm comparison diagnostics
    if len(et) == len(xt):
        arm("tabular-only", np.asarray(xt, np.float32), np.asarray(xv, np.float32))
        xt2 = pd.concat([xt.reset_index(drop=True),
                         pd.DataFrame(et, columns=[f"memb_{i}" for i in range(et.shape[1])])],
                        axis=1)
        xv2 = pd.concat([xv.reset_index(drop=True),
                         pd.DataFrame(ev, columns=[f"memb_{i}" for i in range(ev.shape[1])])],
                        axis=1)
        arm("tabular+moment", np.asarray(xt2, np.float32), np.asarray(xv2, np.float32))
    else:
        m = arm("moment-only", et, ev)
        print("[moment] quick-pass mode (embedding-only arm)")

    name = f"runs_v3_agent/moment_probe_audit_h{args.horizon}.npz"
    np.savez_compressed(name, et=et, ev=ev, y=y_va)
    print("saved", name)


if __name__ == "__main__":
    main()
