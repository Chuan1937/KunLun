"""MantisV2 frozen features under the nested protocol (phase 2, run in .venv-mantis).

Mantis is a time-series *classification* foundation model (ICML 2026,
``mantis-tsfm`` 1.1.0). Following its zero-shot feature-extraction recipe we
use ``return_transf_layer=2`` and ``output_token='combined'``, run each of
the 18 channels independently (the model is univariate), and concatenate the
512-dim per-channel features into a 9216-dim representation per scene. The
output npz matches the Time-MoE feature format, so the existing head builder
and joint candidate evaluation are reused unchanged.

Requires huggingface_hub 2.x, hence the separate ``.venv-mantis`` venv.

Usage (from the repo root):
    .venv-mantis/bin/python -m v3.mantis_features --data-dir ./data \\
        --work-dir runs_v3_nested/mantis \\
        --model-dir runs_v3_nested/models/MantisV2 \\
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

FEATURE_DIM = 512  # 2 * hidden_dim (combined tokens, layer 2)


def build_model(model_dir, device):
    from mantis.architecture.version2 import MantisV2
    model = MantisV2(return_transf_layer=2, output_token="combined",
                     device=device)
    model = model.from_pretrained(model_dir)
    model.eval()
    return model


@torch.inference_mode()
def extract_series(seq, model, device, batch_rows=64, log_context=""):
    """seq (n, 96, 18) float32 -> (n, 18*512) float16."""
    n, t, c = seq.shape
    out = np.empty((n, c * FEATURE_DIM), dtype=np.float16)
    t0 = time.time()
    for k in range(0, n, batch_rows):
        x = torch.from_numpy(np.ascontiguousarray(
            seq[k:k + batch_rows], dtype=np.float32)).to(device)
        b = x.shape[0]
        x = x.permute(0, 2, 1).reshape(b * c, 1, t)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device == "cuda"):
            feats = model(x)
        out[k:k + b] = (feats.float().reshape(b, c * FEATURE_DIM)
                        .to(torch.float16).cpu().numpy())
        if k == 0 or (k // batch_rows) % 200 == 199:
            done = min(k + batch_rows, n)
            print(f"  [{log_context}] {done}/{n} rows "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return out


def process_fold(data_dir, name, origin, args, log):
    work = Path(args.work_dir)
    t0 = time.time()
    fold = pipeline.build_fold(data_dir, name, origin, horizon=args.horizon,
                               with_v2=True, max_rows=args.max_rows)
    log(f"[mantis:{name}] fold built: train {len(fold.xt)} rows, "
        f"window {len(fold.xw)} rows ({time.time() - t0:.0f}s)")
    train_ds = LagDataset(fold.store_train, fold.labels, fold.qtrain,
                          horizon=args.horizon, lookahead=0,
                          norm_cutoff=fold.origin, compute_profiles=False)
    window_ds = LagDataset(fold.store_window, fold.labels, fold.qwindow,
                           horizon=args.horizon, lookahead=0,
                           norm_cutoff=fold.origin, compute_profiles=False)
    train_cache = SequenceCache(train_ds)
    window_cache = SequenceCache(window_ds)
    log(f"[mantis:{name}] sequences cached: {train_cache.n} + "
        f"{window_cache.n} ({time.time() - t0:.0f}s)")
    model = build_model(args.model_dir, args.device)
    ftrain = extract_series(train_cache.seq, model, args.device,
                            args.batch_rows, f"{name}/train")
    fwindow = extract_series(window_cache.seq, model, args.device,
                             args.batch_rows, f"{name}/window")
    peak = (torch.cuda.max_memory_allocated() / 2 ** 20
            if args.device == "cuda" else 0.0)
    del model, train_cache, window_cache
    if args.device == "cuda":
        torch.cuda.empty_cache()
    window = fold.qwindow
    np.savez_compressed(
        work / f"timemoe_{name}.npz",
        ftrain=ftrain, fwindow=fwindow,
        xt=fold.xt.to_numpy(np.float32), xw=fold.xw.to_numpy(np.float32),
        columns=np.array(json.dumps(list(fold.xt.columns))),
        yt=fold.yt.astype(np.int32), yw=fold.yw.astype(np.int32),
        indicator=window.PROD_INDICATOR.astype(str).to_numpy(),
        group=window.WELL_GROUP_NAME.astype(str).to_numpy(),
        date=window.PROD_DATE.dt.strftime("%Y-%m-%d").astype(str).to_numpy())
    meta = dict(name=name, origin=str(pd.Timestamp(origin).date()),
                n_train=int(len(ftrain)), n_window=int(len(fwindow)),
                feature_dim=int(ftrain.shape[1]), model=args.model_dir,
                recipe="return_transf_layer=2, output_token=combined",
                amp="bfloat16", batch_rows=args.batch_rows,
                runtime_s=round(time.time() - t0, 1),
                gpu_peak_torch_mib=round(peak, 1))
    (work / f"mantis_{name}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[mantis:{name}] done: {ftrain.shape} + {fwindow.shape}, "
        f"{time.time() - t0:.0f}s, torch peak {peak:.0f} MiB")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/mantis")
    ap.add_argument("--model-dir", default="runs_v3_nested/models/MantisV2")
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--batch-rows", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "mantis_features.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    metas = []
    for part in args.folds.split(","):
        name, _, origin = part.partition(":")
        metas.append(process_fold(args.data_dir, name.strip(), origin.strip(),
                                  args, log))
    (work / "mantis_features_meta.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
    print("[mantis] folds done:", [m["name"] for m in metas])


if __name__ == "__main__":
    main()
