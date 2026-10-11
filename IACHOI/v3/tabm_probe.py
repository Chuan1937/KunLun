"""Phase 1: TabM + time-context feature modulation under the nested protocol.

Drift-aware neural tabular model (research plan "方案 B"):
- backbone: the official TabM (ICLR 2025, parameter-efficient MLP ensemble,
  ``tabm`` PyPI package), k members sharing base weights with rank-1 deltas;
- feature-aware modulation: calendar/history context vector -> per-feature
  scale/shift (FiLM) applied to the 316 engineered features before the
  backbone; context is concatenated as well;
- heads: 46-class posterior + short/long regressors, trained with the repo's
  multitask loss; predictions plug into the same nested candidate evaluation
  as every other model family.

Only pre-origin labels and test-period raw features are used anywhere.

Usage:
    python -m v3.tabm_probe --data-dir ./data --work-dir runs_v3_nested/tabm \\
        --folds "F1:2025-05-28,F2:2025-08-28,F3:2025-11-28" --epochs 30
    python -m v3.timemoe_probe --evaluate --work-dir runs_v3_nested/tabm \\
        --xgb-dir runs_v3_nested/full
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from v3 import pipeline
from v3.model import multitask_loss

CONTEXT_COLS = ["forecast_day", "day_of_year_sin", "day_of_year_cos",
                "time_trend", "hist_age", "hist_n", "hist_last",
                "hist_recent_short_fraction", "n_injectors", "n_producers",
                "group_code", "indicator_code"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fold_matrices(data_dir, name, origin, horizon, max_rows):
    fold = pipeline.build_fold(data_dir, name, origin, horizon=horizon,
                               with_v2=True, max_rows=max_rows)
    cols = [str(c) for c in fold.xt.columns]
    xt = np.nan_to_num(fold.xt.to_numpy(np.float32), nan=0.0, posinf=0.0,
                       neginf=0.0)
    xw = np.nan_to_num(fold.xw.to_numpy(np.float32), nan=0.0, posinf=0.0,
                       neginf=0.0)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(xt)
    xt = scaler.transform(xt).astype(np.float32)
    xw = scaler.transform(xw).astype(np.float32)
    ctx_idx = [cols.index(c) for c in CONTEXT_COLS if c in cols]
    meta = fold.window_meta()
    return dict(xt=xt, xw=xw, yt=fold.yt.astype(np.int64),
                yw=fold.yw.astype(np.int64), ctx_idx=ctx_idx, meta=meta,
                n_cols=len(cols), origin=fold.origin)


class TimeModulatedTabM(nn.Module):
    def __init__(self, d_in, ctx_idx, d_ctx, k=32, d_block=512, n_blocks=3,
                 dropout=0.1, modulation=True):
        super().__init__()
        self.register_buffer("ctx_idx", torch.tensor(ctx_idx, dtype=torch.long))
        self.d_in = d_in
        self.modulation = bool(modulation)
        if self.modulation:
            self.mod = nn.Sequential(
                nn.Linear(d_ctx, d_ctx * 2), nn.GELU(),
                nn.Linear(d_ctx * 2, 2 * d_in))
        from tabm import TabM
        self.tabm = TabM.make(n_num_features=d_in + d_ctx, d_out=None, k=k,
                              n_blocks=n_blocks, d_block=d_block,
                              dropout=dropout)
        d_repr = self.tabm.backbone.get_original_output_shape()[0]
        self.cls = nn.Linear(d_repr, 46)
        self.short = nn.Linear(d_repr, 1)
        self.long = nn.Linear(d_repr, 1)

    def forward(self, x):
        ctx = x[:, self.ctx_idx]
        if self.modulation:
            gb = self.mod(ctx)
            gamma = torch.tanh(gb[:, :self.d_in])
            beta = gb[:, self.d_in:]
            x_mod = x * (1.0 + gamma) + beta
        else:
            x_mod = x
        h = self.tabm(torch.cat([x_mod, ctx], dim=1))  # [B, k, d]
        return self.cls(h), self.short(h).squeeze(-1), self.long(h).squeeze(-1)


def train_one(mat, args, seed, log, tag):
    seed_everything(seed)
    device = torch.device(args.device)
    xt = torch.from_numpy(mat["xt"]).to(device)
    yt = torch.from_numpy(mat["yt"]).to(device)
    model = TimeModulatedTabM(
        d_in=mat["xt"].shape[1], ctx_idx=mat["ctx_idx"],
        d_ctx=len(mat["ctx_idx"]), k=args.k, d_block=args.d_block,
        n_blocks=args.n_blocks, dropout=args.dropout,
        modulation=not args.no_modulation).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                 else torch.float16)
    use_amp = args.device == "cuda"
    n = len(xt)
    t0 = time.time()
    model.train()
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        total, steps = 0.0, 0
        for k in range(0, n, args.batch_size):
            idx = perm[k:k + args.batch_size]
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, short, long = model(xt[idx])
            kk = logits.shape[1]
            loss = multitask_loss(
                logits.reshape(-1, 46).float(),
                short.reshape(-1).float(), long.reshape(-1).float(),
                yt[idx].repeat_interleave(kk))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            steps += 1
        sched.step()
        if (epoch + 1) % max(1, args.epochs // 6) == 0 or epoch == 0:
            log(f"[tabm:{tag}] epoch {epoch + 1}/{args.epochs} "
                f"loss={total / max(steps, 1):.4f} ({time.time() - t0:.0f}s)")
    return model


@torch.inference_mode()
def predict_model(model, x_np, args):
    device = next(model.parameters()).device
    x = torch.from_numpy(x_np).to(device)
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                 else torch.float16)
    ps, ss, ls = [], [], []
    model.eval()
    for k in range(0, len(x), args.batch_size):
        xb = x[k:k + args.batch_size]
        with torch.autocast("cuda", dtype=amp_dtype,
                            enabled=args.device == "cuda"):
            logits, short, long = model(xb)
        prob = logits.float().softmax(-1)[..., :4].sum(-1)
        ps.append(prob.mean(1).cpu().numpy())
        ss.append(short.float().mean(1).cpu().numpy())
        ls.append(long.float().mean(1).cpu().numpy())
    p = np.clip(np.concatenate(ps), 0.001, 0.999)
    s = np.clip(np.concatenate(ss), 0, 3)
    long_pred = np.clip(np.concatenate(ls), 4, 45)
    return p, s, long_pred


def run_fold(data_dir, name, origin, args, log):
    work = Path(args.work_dir)
    t0 = time.time()
    mat = fold_matrices(data_dir, name, origin, args.horizon, args.max_rows)
    log(f"[tabm:{name}] fold built: train {mat['xt'].shape} "
        f"window {mat['xw'].shape} ctx {len(mat['ctx_idx'])} "
        f"({time.time() - t0:.0f}s)")
    ps, ss, ls = [], [], []
    for seed in args.seeds:
        model = train_one(mat, args, seed, log, f"{name}-s{seed}")
        p, s, long_pred = predict_model(model, mat["xw"], args)
        ps.append(p)
        ss.append(s)
        ls.append(long_pred)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    p = np.clip(np.mean(ps, axis=0), 0.001, 0.999)
    s = np.clip(np.mean(ss, axis=0), 0, 3)
    long_pred = np.clip(np.mean(ls, axis=0), 4, 45)
    peak = (torch.cuda.max_memory_allocated() / 2 ** 20
            if args.device == "cuda" else 0.0)
    cfg = args.name
    ckpt_path = work / f"timemoe_ckpt_{name}.npz"
    if ckpt_path.exists():
        existing = np.load(ckpt_path, allow_pickle=True)
        arrays = {k: existing[k] for k in existing.files}
    else:
        arrays = dict(y=mat["yw"],
                      meta_indicator=np.asarray(
                          mat["meta"]["indicator"]).astype(str),
                      meta_group=np.asarray(mat["meta"]["group"]).astype(str),
                      meta_date=np.asarray(mat["meta"]["date"]).astype(str))
    for tag, arr in (("p", p), ("s", s), ("l", long_pred)):
        arrays[f"cfg|{cfg}|{tag}"] = arr
    np.savez_compressed(ckpt_path, **arrays)
    info = dict(name=name, origin=str(pd.Timestamp(origin).date()),
                config=cfg, n_train=int(len(mat["yt"])),
                n_window=int(len(mat["yw"])), n_cols=mat["n_cols"],
                n_ctx=len(mat["ctx_idx"]), k=args.k, d_block=args.d_block,
                n_blocks=args.n_blocks, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr,
                modulation=not args.no_modulation, seeds=list(args.seeds),
                amp="bfloat16", gpu_peak_torch_mib=round(peak, 1),
                runtime_s=round(time.time() - t0, 1))
    (work / f"tabm_{name}_{cfg}.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[tabm:{name}] saved cfg={cfg} ({time.time() - t0:.0f}s, "
        f"torch peak {peak:.0f} MiB)")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/tabm")
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--d-block", type=int, default=512)
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default="tabm")
    ap.add_argument("--no-modulation", action="store_true",
                    help="ablation: disable time-context modulation")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "tabm_probe.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    metas = []
    for part in args.folds.split(","):
        name, _, origin = part.partition(":")
        metas.append(run_fold(args.data_dir, name.strip(), origin.strip(),
                              args, log))
    (work / "tabm_meta.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
    print("[tabm] folds done:", [m["name"] for m in metas])


if __name__ == "__main__":
    main()
