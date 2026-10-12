"""Phase 2c: MantisV2 partial fine-tuning (run in .venv-mantis).

Freeze the pretrained backbone except the last transformer layer, attach a
task head (46-class + short/long regressors) on the concatenated per-channel
features, and fine-tune on the fold's pre-origin labels with the repo's
multitask loss. ``--freeze-backbone`` gives the head-only ablation.

Usage:
    .venv-mantis/bin/python -m v3.mantis_ft --data-dir ./data \\
        --work-dir runs_v3_nested/mantis_ft --folds "F2:2025-08-28"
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
from v3.data import LagDataset, SequenceCache
from v3.model import multitask_loss


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(model_dir, device, freeze_backbone):
    from mantis.architecture.version2 import MantisV2
    backbone = MantisV2(return_transf_layer=-1, output_token="combined",
                        device=device)
    backbone = backbone.from_pretrained(model_dir)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    if not freeze_backbone:
        for p in backbone.transf_unit.transformer.layers[-1].parameters():
            p.requires_grad = True

    class FineTuned(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            d = 512 * 18
            self.head = nn.Sequential(
                nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(512, 512), nn.GELU())
            self.cls = nn.Linear(512, 46)
            self.short = nn.Linear(512, 1)
            self.long = nn.Linear(512, 1)

        def forward(self, x):  # x: [B, 96, 18]
            b, t, c = x.shape
            z = x.permute(0, 2, 1).reshape(b * c, 1, t)
            z = self.backbone(z)                    # [B*C, 512]
            h = self.head(z.reshape(b, c * 512))
            return (self.cls(h), self.short(h).squeeze(-1),
                    self.long(h).squeeze(-1))

    return FineTuned().to(device)


def build_sequences(data_dir, name, origin, args):
    fold = pipeline.build_fold(data_dir, name, origin, horizon=args.horizon,
                               with_v2=False, max_rows=args.max_rows)
    train_ds = LagDataset(fold.store_train, fold.labels, fold.qtrain,
                          horizon=args.horizon, lookahead=0,
                          norm_cutoff=fold.origin, compute_profiles=False)
    window_ds = LagDataset(fold.store_window, fold.labels, fold.qwindow,
                           horizon=args.horizon, lookahead=0,
                           norm_cutoff=fold.origin, compute_profiles=False)
    return (SequenceCache(train_ds), SequenceCache(window_ds),
            fold.yt.astype(np.int64), fold.yw.astype(np.int64),
            fold.qwindow)


def train_one(model, seq, y, args, log, tag):
    device = next(model.parameters()).device
    n = len(y)
    rng = np.random.default_rng(args.seed)
    idx = (rng.choice(n, args.sample_rows, replace=False)
           if 0 < args.sample_rows < n else np.arange(n))
    x = torch.from_numpy(seq[idx]).to(device)
    yt = torch.from_numpy(y[idx]).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    backbone_params = [p for p in model.backbone.parameters()
                       if p.requires_grad]
    head_params = [p for p in model.head.parameters()] + \
        [p for p in model.cls.parameters()] + \
        [p for p in model.short.parameters()] + \
        [p for p in model.long.parameters()]
    opt = torch.optim.AdamW([
        dict(params=backbone_params, lr=args.backbone_lr),
        dict(params=head_params, lr=args.head_lr)], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))
    amp_dtype = torch.bfloat16
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(x), device=device)
        total, steps = 0.0, 0
        for k in range(0, len(x), args.batch_size):
            b_idx = perm[k:k + args.batch_size]
            with torch.autocast("cuda", dtype=amp_dtype):
                logits, short, long = model(x[b_idx])
            loss = multitask_loss(logits.float(), short.float(),
                                  long.float(), yt[b_idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += float(loss.detach())
            steps += 1
        sched.step()
        log(f"[mantis-ft:{tag}] epoch {epoch + 1}/{args.epochs} "
            f"loss={total / max(steps, 1):.4f} ({time.time() - t0:.0f}s)")
    return model


@torch.inference_mode()
def predict(model, seq, args):
    device = next(model.parameters()).device
    x = torch.from_numpy(seq).to(device)
    ps, ss, ls = [], [], []
    model.eval()
    for k in range(0, len(x), args.batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, short, long = model(x[k:k + args.batch_size])
        ps.append(logits.float().softmax(-1)[:, :4].sum(-1).cpu().numpy())
        ss.append(short.float().cpu().numpy())
        ls.append(long.float().cpu().numpy())
    return (np.clip(np.concatenate(ps), 0.001, 0.999),
            np.clip(np.concatenate(ss), 0, 3),
            np.clip(np.concatenate(ls), 4, 45))


def run_fold(data_dir, name, origin, args, log):
    work = Path(args.work_dir)
    t0 = time.time()
    train_cache, window_cache, yt, yw, qwindow = build_sequences(
        data_dir, name, origin, args)
    log(f"[mantis-ft:{name}] sequences: {train_cache.n} + "
        f"{window_cache.n} ({time.time() - t0:.0f}s)")
    ckpt_path = work / f"timemoe_ckpt_{name}.npz"
    arrays = {}
    if ckpt_path.exists():
        existing = np.load(ckpt_path, allow_pickle=True)
        arrays = {k: existing[k] for k in existing.files}
    else:
        arrays = dict(y=yw,
                      meta_indicator=qwindow.PROD_INDICATOR.astype(
                          str).to_numpy(),
                      meta_group=qwindow.WELL_GROUP_NAME.astype(
                          str).to_numpy(),
                      meta_date=qwindow.PROD_DATE.dt.strftime(
                          "%Y-%m-%d").astype(str).to_numpy())
    infos = []
    for cfg, freeze in (("mantis-ft", False), ("mantis-head", True)):
        seed_everything(args.seed)
        model = build_model(args.model_dir, args.device, freeze)
        model = train_one(model, train_cache.seq, yt, args, log,
                          f"{name}-{cfg}")
        p, s, long_pred = predict(model, window_cache.seq, args)
        for tag, arr in (("p", p), ("s", s), ("l", long_pred)):
            arrays[f"cfg|{cfg}|{tag}"] = arr
        infos.append(dict(config=cfg, freeze_backbone=freeze))
        del model
        torch.cuda.empty_cache()
        np.savez_compressed(ckpt_path, **arrays)
        log(f"[mantis-ft:{name}] {cfg} saved ({time.time() - t0:.0f}s)")
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    meta = dict(name=name, origin=str(pd.Timestamp(origin).date()),
                sample_rows=args.sample_rows, epochs=args.epochs,
                batch_size=args.batch_size, seed=args.seed,
                variants=infos, gpu_peak_torch_mib=round(peak, 1),
                runtime_s=round(time.time() - t0, 1))
    (work / f"mantis_ft_{name}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/mantis_ft")
    ap.add_argument("--model-dir", default="runs_v3_nested/models/MantisV2")
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--sample-rows", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--backbone-lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "mantis_ft.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    metas = []
    for part in args.folds.split(","):
        name, _, origin = part.partition(":")
        metas.append(run_fold(args.data_dir, name.strip(), origin.strip(),
                              args, log))
    (work / "mantis_ft_meta.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
    print("[mantis-ft] folds done:", [m["name"] for m in metas])


if __name__ == "__main__":
    main()
