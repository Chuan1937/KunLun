"""Phase 4: MMoE multi-task heads + well-group graph aggregation features.

Tasks are the five production indicators; the model follows the MMoE idea
(shared experts + per-task gates, KDD 2018) and adds a lightweight graph
aggregation: for every scene, the leave-one-out mean of the MantisV2
embeddings of all *other* scenes in the same well group on the same target
date (plus peer counts). No label of any scene enters the aggregation.

Ablations: ``mmoe`` (full), ``mmoe-nopeer`` (drop graph features),
``mlp-shared`` (single shared tower, per-task heads, no gating).

Usage:
    python -m v3.mmoe_probe --data-dir ./data --work-dir runs_v3_nested/mmoe \\
        --folds "F1:2025-05-28,F2:2025-08-28,F3:2025-11-28"
    python -m v3.timemoe_probe --evaluate --work-dir runs_v3_nested/mmoe \\
        --xgb-dir runs_v3_nested/full --out-name mmoe_eval.json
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

INDICATORS = ["LIQ_PROD_DAILY", "MAX_TUBING_PRES", "OIL_PROD_DAILY",
              "WATER_CUT", "WH_TEMP"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def peer_aggregate(meta: pd.DataFrame, z: np.ndarray):
    """Leave-one-out same-group same-date peer means of z plus counts."""
    keys = meta.groupby(["WELL_GROUP_NAME", "PROD_DATE"]).ngroup().to_numpy()
    k = int(keys.max()) + 1 if len(keys) else 1
    sums = np.zeros((k, z.shape[1]), dtype=np.float64)
    np.add.at(sums, keys, z.astype(np.float64))
    counts = np.bincount(keys, minlength=k)
    denom = np.maximum(counts[keys] - 1, 1)[:, None]
    peer = ((sums[keys] - z) / denom).astype(np.float32)
    peer[counts[keys] <= 1] = 0.0
    n_peer = (counts[keys] - 1).astype(np.float32)
    return peer, n_peer


def load_fold(data_dir, name, origin, args):
    """Mantis projections + v2 tabular + graph features, train/window."""
    fold = pipeline.build_fold(data_dir, name, origin, horizon=args.horizon,
                               with_v2=True, max_rows=args.max_rows)
    src = Path(args.mantis_dir) / f"timemoe_{name}.npz"
    data = np.load(src, allow_pickle=True)
    ztr = data["ftrain"].astype(np.float32)
    zw = data["fwindow"].astype(np.float32)
    xt = np.nan_to_num(fold.xt.to_numpy(np.float32), nan=0.0, posinf=0.0,
                       neginf=0.0)
    xw = np.nan_to_num(fold.xw.to_numpy(np.float32), nan=0.0, posinf=0.0,
                       neginf=0.0)
    if len(ztr) != len(xt) or len(zw) != len(xw):
        raise ValueError(f"row mismatch for fold {name}")
    ptr, nptr = peer_aggregate(fold.qtrain, ztr)
    pw, npw = peer_aggregate(fold.qwindow, zw)
    from sklearn.preprocessing import StandardScaler
    def assemble(z, x, peer, npeer, scaler_x, scaler_z, scaler_p, with_peer):
        parts = [scaler_z.transform(z), scaler_x.transform(x)]
        if with_peer:
            parts += [scaler_p.transform(peer), npeer[:, None] / 10.0]
        return np.concatenate(parts, axis=1).astype(np.float32)
    scaler_x = StandardScaler().fit(xt)
    scaler_z = StandardScaler().fit(ztr)
    scaler_p = StandardScaler().fit(ptr)
    full_tr = assemble(ztr, xt, ptr, nptr, scaler_x, scaler_z, scaler_p, True)
    full_w = assemble(zw, xw, pw, npw, scaler_x, scaler_z, scaler_p, True)
    nopeer_tr = assemble(ztr, xt, ptr, nptr, scaler_x, scaler_z, scaler_p,
                         False)
    nopeer_w = assemble(zw, xw, pw, npw, scaler_x, scaler_z, scaler_p, False)
    task_tr = np.array([INDICATORS.index(str(v))
                        for v in fold.qtrain.PROD_INDICATOR])
    task_w = np.array([INDICATORS.index(str(v))
                       for v in fold.qwindow.PROD_INDICATOR])
    meta = fold.window_meta()
    return dict(full_tr=full_tr, full_w=full_w, nopeer_tr=nopeer_tr,
                nopeer_w=nopeer_w, yt=fold.yt.astype(np.int64),
                yw=fold.yw.astype(np.int64), task_tr=task_tr,
                task_w=task_w, meta=meta, n_peer_w=npw)


class MMoEProbe(nn.Module):
    def __init__(self, d_in, n_tasks=5, n_experts=4, d_hidden=192,
                 dropout=0.10, gated=True):
        super().__init__()
        self.n_tasks = n_tasks
        self.gated = gated

        def mlp(d0, d1):
            return nn.Sequential(nn.Linear(d0, d1), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d1, d1),
                                 nn.GELU())
        if gated:
            self.experts = nn.ModuleList(
                [mlp(d_in, d_hidden) for _ in range(n_experts)])
            self.gates = nn.ModuleList(
                [nn.Linear(d_in, n_experts) for _ in range(n_tasks)])
        else:
            self.trunk = mlp(d_in, d_hidden)
        self.towers = nn.ModuleList(
            [mlp(d_hidden, d_hidden) for _ in range(n_tasks)])
        self.cls = nn.ModuleList(
            [nn.Linear(d_hidden, 46) for _ in range(n_tasks)])
        self.short = nn.ModuleList(
            [nn.Linear(d_hidden, 1) for _ in range(n_tasks)])
        self.long = nn.ModuleList(
            [nn.Linear(d_hidden, 1) for _ in range(n_tasks)])

    def _task_output(self, h_in, task_idx):
        if self.gated:
            experts = torch.stack([e(h_in) for e in self.experts], dim=1)
            gate = self.gates[task_idx](h_in).softmax(dim=-1)
            h = (gate.unsqueeze(-1) * experts).sum(dim=1)
        else:
            h = self.trunk(h_in)
        h = self.towers[task_idx](h)
        return (self.cls[task_idx](h), self.short[task_idx](h).squeeze(-1),
                self.long[task_idx](h).squeeze(-1))

    def forward(self, x, task):
        if self.gated:
            experts = torch.stack([e(x) for e in self.experts], dim=1)
            hs = []
            for t in range(self.n_tasks):
                gate = self.gates[t](x).softmax(dim=-1)
                h = (gate.unsqueeze(-1) * experts).sum(dim=1)
                hs.append(self.towers[t](h))
        else:
            h0 = self.trunk(x)
            hs = [self.towers[t](h0) for t in range(self.n_tasks)]
        logits = torch.stack([self.cls[t](hs[t]) for t in range(self.n_tasks)],
                             dim=1)                       # [B,T,46]
        short = torch.stack(
            [self.short[t](hs[t]).squeeze(-1)
             for t in range(self.n_tasks)], dim=1)        # [B,T]
        long = torch.stack(
            [self.long[t](hs[t]).squeeze(-1)
             for t in range(self.n_tasks)], dim=1)
        sel = task.view(-1, 1, 1).expand(-1, 1, logits.shape[-1])
        logits = logits.gather(1, sel).squeeze(1)
        short = short.gather(1, task.view(-1, 1)).squeeze(1)
        long = long.gather(1, task.view(-1, 1)).squeeze(1)
        return logits, short, long


def train_variant(mat, d_in_key, args, seed, log, tag):
    seed_everything(seed)
    device = torch.device(args.device)
    xt = torch.from_numpy(mat[d_in_key.replace("_w", "_tr")]).to(device)
    yt = torch.from_numpy(mat["yt"]).to(device)
    task = torch.from_numpy(mat["task_tr"]).to(device)
    model = MMoEProbe(d_in=xt.shape[1], gated=args.gated).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                 else torch.float16)
    n = len(xt)
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        total, steps = 0.0, 0
        for k in range(0, n, args.batch_size):
            idx = perm[k:k + args.batch_size]
            with torch.autocast("cuda", dtype=amp_dtype,
                                enabled=args.device == "cuda"):
                logits, short, long = model(xt[idx], task[idx])
            loss = multitask_loss(logits.float(), short.float(),
                                  long.float(), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            steps += 1
        sched.step()
        if (epoch + 1) % max(1, args.epochs // 6) == 0 or epoch == 0:
            log(f"[mmoe:{tag}] epoch {epoch + 1}/{args.epochs} "
                f"loss={total / max(steps, 1):.4f} ({time.time() - t0:.0f}s)")
    return model


@torch.inference_mode()
def predict_model(model, x_np, task_np, args):
    device = next(model.parameters()).device
    x = torch.from_numpy(x_np).to(device)
    task = torch.from_numpy(task_np).to(device)
    ps, ss, ls = [], [], []
    model.eval()
    for k in range(0, len(x), args.batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=args.device == "cuda"):
            logits, short, long = model(x[k:k + args.batch_size],
                                        task[k:k + args.batch_size])
        ps.append(logits.float().softmax(-1)[:, :4].sum(-1).cpu().numpy())
        ss.append(short.float().cpu().numpy())
        ls.append(long.float().cpu().numpy())
    return (np.clip(np.concatenate(ps), 0.001, 0.999),
            np.clip(np.concatenate(ss), 0, 3),
            np.clip(np.concatenate(ls), 4, 45))


def run_fold(data_dir, name, origin, args, log):
    work = Path(args.work_dir)
    t0 = time.time()
    mat = load_fold(data_dir, name, origin, args)
    log(f"[mmoe:{name}] fold built: train {mat['full_tr'].shape} "
        f"window {mat['full_w'].shape} ({time.time() - t0:.0f}s)")
    ckpt_path = work / f"timemoe_ckpt_{name}.npz"
    arrays = {}
    if ckpt_path.exists():
        existing = np.load(ckpt_path, allow_pickle=True)
        arrays = {k: existing[k] for k in existing.files}
    else:
        arrays = dict(y=mat["yw"],
                      meta_indicator=np.asarray(
                          mat["meta"]["indicator"]).astype(str),
                      meta_group=np.asarray(mat["meta"]["group"]).astype(str),
                      meta_date=np.asarray(mat["meta"]["date"]).astype(str))
    variants = [("mmoe", "full", True), ("mmoe-nopeer", "nopeer", True),
                ("mlp-shared", "full", False)]
    info = []
    for cfg, key, gated in variants:
        args.gated = gated
        preds = []
        for seed in args.seeds:
            model = train_variant(mat, f"{key}_w", args, seed, log,
                                  f"{name}-{cfg}-s{seed}")
            preds.append(predict_model(model, mat[f"{key}_w"], mat["task_w"],
                                       args))
            del model
            if args.device == "cuda":
                torch.cuda.empty_cache()
        p = np.clip(np.mean([x[0] for x in preds], axis=0), 0.001, 0.999)
        s = np.clip(np.mean([x[1] for x in preds], axis=0), 0, 3)
        long_pred = np.clip(np.mean([x[2] for x in preds], axis=0), 4, 45)
        for tag, arr in (("p", p), ("s", s), ("l", long_pred)):
            arrays[f"cfg|{cfg}|{tag}"] = arr
        info.append(dict(config=cfg, gated=gated, d_in=int(mat[
            f"{key}_tr"].shape[1])))
    np.savez_compressed(ckpt_path, **arrays)
    peak = (torch.cuda.max_memory_allocated() / 2 ** 20
            if args.device == "cuda" else 0.0)
    meta = dict(name=name, origin=str(pd.Timestamp(origin).date()),
                n_train=int(len(mat["yt"])), n_window=int(len(mat["yw"])),
                variants=info, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr,
                seeds=list(args.seeds), gpu_peak_torch_mib=round(peak, 1),
                runtime_s=round(time.time() - t0, 1))
    (work / f"mmoe_{name}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[mmoe:{name}] saved ({time.time() - t0:.0f}s, "
        f"torch peak {peak:.0f} MiB)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/mmoe")
    ap.add_argument("--mantis-dir", default="runs_v3_nested/mantis")
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "mmoe_probe.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    metas = []
    for part in args.folds.split(","):
        name, _, origin = part.partition(":")
        metas.append(run_fold(args.data_dir, name.strip(), origin.strip(),
                              args, log))
    (work / "mmoe_meta.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
    print("[mmoe] folds done:", [m["name"] for m in metas])


if __name__ == "__main__":
    main()
