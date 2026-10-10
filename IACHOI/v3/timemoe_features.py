"""Time-MoE-50M frozen features under the nested rolling-origin protocol.

Extracts per-channel mean-pooled hidden states of the pretrained Time-MoE
foundation model (Maple728/TimeMoE-50M, 113M params incl. MoE experts) for
the same causal 96-day windows the small-DL probe used, together with the
fold-relative v2 tabular features, so downstream heads (XGBoost / linear
probe) can be trained and evaluated with the exact same inner-selection /
outer-scoring protocol.

8GB constraints: one model on GPU at a time, bfloat16 autocast, batch of
~1.7k univariate series, inference only (frozen), no gradients.

Usage:
    python -m v3.timemoe_features --data-dir ./data \\
        --work-dir runs_v3_nested/timemoe \\
        --model-dir runs_v3_nested/models/TimeMoE-50M \\
        --folds "F1:2025-05-28,F2:2025-08-28,F3:2025-11-28"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from v3 import pipeline
from v3.data import LagDataset, SequenceCache

HIDDEN = 384  # TimeMoE-50M hidden size
CHANNELS = 18


def extract_series(seq, base, device, batch_series=1728, log_context="",
                   pools=("mean",)):
    """Per-series z-score -> Time-MoE hidden states -> pooled features.

    ``seq`` is (n, 96, 18) float32; returns (n, 18*384*len(pools)) float16,
    pools concatenated in the requested order: mean / last / std over time.
    """
    n = len(seq)
    rows_per_batch = max(1, batch_series // seq.shape[2])
    width = seq.shape[2] * HIDDEN * len(pools)
    out = np.empty((n, width), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for k in range(0, n, rows_per_batch):
            x = torch.from_numpy(np.ascontiguousarray(
                seq[k:k + rows_per_batch], dtype=np.float32)).to(device)
            b, _t, c = x.shape
            x = x.permute(0, 2, 1).reshape(b * c, -1)
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            x = (x - x.mean(-1, keepdim=True)) / x.std(
                -1, keepdim=True).clamp_min(1e-6)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = base(x.unsqueeze(-1),
                              use_cache=False).last_hidden_state
            h = hidden.float()
            parts = []
            for pool in pools:
                if pool == "mean":
                    parts.append(h.mean(1))
                elif pool == "last":
                    parts.append(h[:, -1])
                elif pool == "std":
                    parts.append(h.std(1))
                else:
                    raise ValueError(f"unknown pool {pool}")
            pooled = (torch.cat(parts, dim=1).reshape(b, -1)
                      .to(torch.float16).cpu().numpy())
            out[k:k + b] = pooled
            if k == 0 or (k // rows_per_batch) % 200 == 199:
                done = min(k + rows_per_batch, n)
                print(f"  [{log_context}] {done}/{n} rows "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return out


def process_fold(data_dir, name, origin, args, log):
    from transformers import AutoModelForCausalLM
    work = Path(args.work_dir)
    t0 = time.time()
    fold = pipeline.build_fold(data_dir, name, origin, horizon=args.horizon,
                               with_v2=True, max_rows=args.max_rows)
    log(f"[tm:{name}] fold built: train {len(fold.xt)} rows, "
        f"window {len(fold.xw)} rows ({time.time() - t0:.0f}s)")
    train_ds = LagDataset(fold.store_train, fold.labels, fold.qtrain,
                          horizon=args.horizon, lookahead=0,
                          norm_cutoff=fold.origin, compute_profiles=False)
    window_ds = LagDataset(fold.store_window, fold.labels, fold.qwindow,
                           horizon=args.horizon, lookahead=0,
                           norm_cutoff=fold.origin, compute_profiles=False)
    train_cache = SequenceCache(train_ds)
    window_cache = SequenceCache(window_ds)
    log(f"[tm:{name}] sequences cached: {train_cache.n} + "
        f"{window_cache.n} rows, shape {train_cache.seq.shape} "
        f"({time.time() - t0:.0f}s)")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, trust_remote_code=True,
        torch_dtype=torch.bfloat16)
    model = model.to(args.device).eval()
    base = model.model
    ftrain = extract_series(train_cache.seq, base, args.device,
                            args.batch_series, f"{name}/train",
                            pools=args.pools)
    fwindow = extract_series(window_cache.seq, base, args.device,
                             args.batch_series, f"{name}/window",
                             pools=args.pools)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    del model, base, train_cache, window_cache
    torch.cuda.empty_cache()
    window = fold.qwindow
    out_path = work / f"timemoe_{name}.npz"
    np.savez_compressed(
        out_path,
        ftrain=ftrain, fwindow=fwindow,
        xt=fold.xt.to_numpy(np.float32), xw=fold.xw.to_numpy(np.float32),
        columns=np.array(json.dumps(list(fold.xt.columns))),
        yt=fold.yt.astype(np.int32), yw=fold.yw.astype(np.int32),
        indicator=window.PROD_INDICATOR.astype(str).to_numpy(),
        group=window.WELL_GROUP_NAME.astype(str).to_numpy(),
        date=window.PROD_DATE.dt.strftime("%Y-%m-%d").astype(str).to_numpy())
    meta = dict(name=name, origin=str(pd.Timestamp(origin).date()),
                n_train=int(len(ftrain)), n_window=int(len(fwindow)),
                feature_dim=int(ftrain.shape[1]), pools=list(args.pools),
                model=args.model_dir, amp="bfloat16",
                batch_series=args.batch_series,
                runtime_s=round(time.time() - t0, 1),
                gpu_peak_torch_mib=round(peak, 1),
                work=str(out_path))
    (work / f"timemoe_{name}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[tm:{name}] done: features {ftrain.shape} + {fwindow.shape}, "
        f"{time.time() - t0:.0f}s, torch peak {peak:.0f} MiB")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/timemoe")
    ap.add_argument("--model-dir",
                    default="runs_v3_nested/models/TimeMoE-50M")
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--batch-series", type=int, default=1728)
    ap.add_argument("--pools", nargs="+", default=["mean"],
                    choices=["mean", "last", "std"],
                    help="temporal pooling(s) concatenated per channel")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "timemoe_features.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    metas = []
    for part in args.folds.split(","):
        name, _, origin = part.partition(":")
        metas.append(process_fold(args.data_dir, name.strip(), origin.strip(),
                                  args, log))
    (work / "timemoe_features_meta.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
    print("[tm] folds done:", [m["name"] for m in metas])


if __name__ == "__main__":
    main()
