"""R8 P1: HLF-Net label-only trajectory forecaster (first ablation).

Predicts, at a simulated origin, the *whole future trajectory* of the lag
labels (46 days x 5 indicators) from the past label trajectories alone:
integer lag values, missing masks, days-since-label and state dwell time.
No raw covariates and no frozen FM features in this step (P2 adds them).

Data rules (as-of-origin, strictly enforced):
    history  labels with PROD_DATE <= origin (values, mask, dwell)
    targets  labels with origin < PROD_DATE <= cutoff (masked loss)
Training scenes use origins <= the evaluation origin with cutoff equal to
the evaluation origin, so no label after the evaluation origin is ever
seen during training.

Model: per-indicator temporal conv encoder -> cross-indicator transformer
-> per-horizon heads (segment logit + 46-class lag distribution). Tiny by
design (d=64, ~0.4M params) because the dense regime has only ~31 groups.

Usage:
    .venv/bin/python -m v3.hlf_probe --train --eval \\
        --data-dir ./data --out runs_v3_nested/hlf
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from scoring import official_score, threshold_decision

HIST_DAYS = 90
HORIZON = 46
N_CLASSES = 46
TRAIN_CUTOFF = "2026-01-13"
EVAL_ORIGIN = "2026-01-13"
EVAL_CUTOFF = "2026-02-28"
INDICATORS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
              "MAX_TUBING_PRES")
RAW_INJ = ("INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP", "STEAM_INJ_PRES")
RAW_PROD = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
            "MAX_TUBING_PRES")
FROZEN_RULE = dict(threshold=0.40, long_value=4)
LEAD_BUCKETS = ((1, 7), (8, 14), (15, 21), (22, 30), (31, 46))


def raw_channels(ia, pa, group, indicator, origin, hist_grid):
    """Causal raw covariates on the history grid (9 channels, z-scored)."""
    chans = []
    for src, col in [(ia, c) for c in RAW_INJ] + [(pa, c) for c in RAW_PROD]:
        try:
            s = src.loc[group, col].sort_index()
        except KeyError:
            chans.append(np.zeros(len(hist_grid), np.float32))
            continue
        raw = s.reindex(hist_grid).to_numpy(dtype=float)
        if col in ("INJ_VOL_DAILY", "INJ_LIQ_DAILY"):
            raw = np.log1p(np.clip(raw, 0, None))
        mu = np.nanmean(raw)
        sd = np.nanstd(raw) or 1.0
        v = (raw - mu) / sd
        chans.append(np.where(np.isfinite(v), v, 0.0).astype(np.float32))
    return np.stack(chans, axis=-1)  # (T, 9)


def build_samples(labels, origin, cutoff, groups=None, log=None, ia=None,
                  pa=None):
    """Per (group, indicator) history tensor + future targets."""
    origin = pd.Timestamp(origin)
    cutoff = pd.Timestamp(cutoff)
    hist_grid = pd.date_range(origin - pd.Timedelta(days=HIST_DAYS - 1),
                              origin, freq="D")
    fut_grid = pd.date_range(origin + pd.Timedelta(days=1),
                             origin + pd.Timedelta(days=HORIZON), freq="D")
    visible = labels[labels.PROD_DATE <= cutoff]
    if groups is not None:
        visible = visible[visible.WELL_GROUP_NAME.isin(groups)]
    samples = []
    for (g, m), part in visible.groupby(["WELL_GROUP_NAME",
                                         "PROD_INDICATOR"]):
        s = part.set_index("PROD_DATE").OPTIMAL_LAG_DAYS.sort_index()
        seg = (s <= 3).astype(int)
        sw = s.index[1:][(seg.to_numpy()[1:] != seg.to_numpy()[:-1])]
        hist = s[s.index <= origin]
        x = np.zeros((HIST_DAYS, 4), dtype=np.float32)
        last_label = None
        for i, d in enumerate(hist_grid):
            if d in hist.index:
                x[i, 0] = hist.loc[d] / 45.0
                x[i, 1] = 1.0
                last_label = d
            x[i, 3] = ((d - last_label).days if last_label is not None
                       else HIST_DAYS) / HIST_DAYS
            sws = sw[sw <= d]
            x[i, 2] = ((d - sws[-1]).days if len(sws) else HIST_DAYS
                       ) / HIST_DAYS
        if ia is not None and pa is not None:
            raw = raw_channels(ia, pa, str(g), str(m), origin, hist_grid)
            x = np.concatenate([x, raw], axis=1)
        if last_label is not None:
            lastv = float(hist.loc[last_label])
            last_age = (origin - last_label).days / HIST_DAYS
        else:
            lastv, last_age = 1.5, 1.0
        last_feat = np.array([lastv / 45.0, float(lastv <= 3), last_age],
                             dtype=np.float32)
        yv = np.full(HORIZON, -1, dtype=np.int64)
        ym = np.zeros(HORIZON, dtype=np.float32)
        for i, d in enumerate(fut_grid):
            if d in s.index and d <= cutoff:
                yv[i] = int(s.loc[d])
                ym[i] = 1.0
        if ym.sum() == 0 and hist.empty:
            continue
        samples.append(dict(origin=str(origin.date()), group=str(g),
                            indicator=str(m), x=x, yv=yv, ym=ym,
                            last=last_feat))
    if log:
        log(f"[hlf] {origin.date()}->{cutoff.date()}: {len(samples)} series, "
            f"{int(sum(s['ym'].sum() for s in samples))} target rows")
    return samples


def group_batches(samples):
    """Assemble per-(origin, group) 5-indicator tensors for the model."""
    by_key = {}
    for s in samples:
        by_key.setdefault((s["origin"], s["group"]), {})[s["indicator"]] = s
    n_ch = samples[0]["x"].shape[1]
    keys, xs, yvs, yms, lasts = [], [], [], [], []
    for key, parts in by_key.items():
        x = np.zeros((len(INDICATORS), HIST_DAYS, n_ch), dtype=np.float32)
        yv = np.full((len(INDICATORS), HORIZON), -1, dtype=np.int64)
        ym = np.zeros((len(INDICATORS), HORIZON), dtype=np.float32)
        last = np.zeros((len(INDICATORS), 3), dtype=np.float32)
        for i, ind in enumerate(INDICATORS):
            if ind in parts:
                x[i] = parts[ind]["x"]
                yv[i] = parts[ind]["yv"]
                ym[i] = parts[ind]["ym"]
                last[i] = parts[ind]["last"]
        keys.append(key)
        xs.append(x)
        yvs.append(yv)
        yms.append(ym)
        lasts.append(last)
    return dict(keys=keys, x=np.stack(xs), yv=np.stack(yvs),
                ym=np.stack(yms), last=np.stack(lasts))


class HLFNet(nn.Module):
    def __init__(self, d=64, n_groups=140, n_ind=5, dropout=0.1, n_in=4):
        super().__init__()
        self.ind_emb = nn.Embedding(n_ind, 8)
        self.group_emb = nn.Embedding(n_groups, 16)
        self.inp = nn.Conv1d(n_in, d, 5, padding=2)
        self.conv = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2), nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2), nn.GELU())
        self.pool = nn.Linear(d, 1)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True,
                                           dropout=dropout,
                                           activation="gelu")
        self.cross = nn.TransformerEncoder(layer, num_layers=2)
        self.horizon_emb = nn.Embedding(HORIZON, 16)
        self.head = nn.Sequential(
            nn.Linear(d + 8 + 16 + 16 + 3, 128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, N_CLASSES + 1))

    def forward(self, x, group_ids, last):
        # x: (B, 5, T, 4); last: (B, 5, 3)
        b, n_ind, t, c = x.shape
        z = x.reshape(b * n_ind, t, c).transpose(1, 2)
        z = F.gelu(self.inp(z))
        z = self.conv(z)                       # (B*5, d, T)
        w = torch.softmax(self.pool(z.transpose(1, 2)).squeeze(-1), dim=-1)
        tok = (z * w.unsqueeze(1)).sum(dim=-1)  # (B*5, d)
        tok = tok.reshape(b, n_ind, -1)
        tok = self.cross(tok)                   # (B, 5, d)
        g = self.group_emb(group_ids)           # (B, 16)
        h = self.horizon_emb.weight             # (H, 16)
        tok = tok.unsqueeze(2).expand(b, n_ind, HORIZON, tok.shape[-1])
        g = g[:, None, None, :].expand(b, n_ind, HORIZON, g.shape[-1])
        h = h[None, None, :, :].expand(b, n_ind, HORIZON, h.shape[-1])
        ind = self.ind_emb.weight[None, :, None, :].expand(
            b, n_ind, HORIZON, self.ind_emb.weight.shape[-1])
        lf = last[:, :, None, :].expand(b, n_ind, HORIZON, 3)
        out = self.head(torch.cat([tok, g, h, ind, lf], dim=-1))
        return out  # (B, 5, H, 47): 0 = segment logit, 1..46 = classes


def _batch_tensors(batch, groups_index, device):
    x = torch.from_numpy(batch["x"]).to(device)
    gid = torch.tensor([groups_index[k[1]] for k in batch["keys"]],
                       device=device)
    yv = torch.from_numpy(batch["yv"]).to(device)
    ym = torch.from_numpy(batch["ym"]).to(device)
    last = torch.from_numpy(batch["last"]).to(device)
    return x, gid, yv, ym, last


def train_model(train_data, groups_index, epochs=60, batch_groups=16,
                lr=1e-3, device="cuda", log=None, seed=42):
    torch.manual_seed(seed)
    net = HLFNet(n_groups=len(groups_index),
                 n_in=train_data["x"].shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train_data["keys"])
    rng = np.random.default_rng(seed)
    use_amp = device == "cuda"
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot, steps = 0.0, 0
        for i in range(0, n, batch_groups):
            idx = perm[i:i + batch_groups]
            batch = dict(keys=[train_data["keys"][j] for j in idx],
                         x=train_data["x"][idx], yv=train_data["yv"][idx],
                         ym=train_data["ym"][idx],
                         last=train_data["last"][idx])
            x, gid, yv, ym, last = _batch_tensors(batch, groups_index, device)
            with torch.autocast(device_type=device, dtype=amp_dtype,
                                enabled=use_amp):
                out = net(x, gid, last)
            out = out.float()
            seg_logit = out[..., 0]
            val_logit = out[..., 1:]
            seg_t = (yv <= 3).float()
            loss = F.binary_cross_entropy_with_logits(
                seg_logit, seg_t, weight=ym)
            if ym.sum() > 0:
                ce = F.cross_entropy(
                    val_logit.reshape(-1, N_CLASSES),
                    yv.clamp(min=0).reshape(-1), reduction="none"
                ).reshape(yv.shape)
                loss = loss + (ce * ym).sum() / ym.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss)
            steps += 1
        if log and (ep + 1) % 10 == 0:
            log(f"[hlf] epoch {ep + 1}/{epochs} loss={tot / max(steps, 1):.4f}")
    return net


@torch.inference_mode()
def predict(net, data, groups_index, device):
    net.eval()
    x, gid, _, _, last = _batch_tensors(data, groups_index, device)
    use_amp = device == "cuda"
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
        out = net(x, gid, last).float().cpu().numpy()
    p_short = 1.0 / (1.0 + np.exp(-out[..., 0]))
    val = out[..., 1:].argmax(-1)
    return p_short, val


def evaluate(net, eval_data, groups_index, device, log):
    p_short, val = predict(net, eval_data, groups_index, device)
    y_list, p_list, v_list, lead_list, ind_list = [], [], [], [], []
    for gi, key in enumerate(eval_data["keys"]):
        for i, ind in enumerate(INDICATORS):
            m = eval_data["ym"][gi, i] > 0
            if not m.any():
                continue
            y_list.append(eval_data["yv"][gi, i][m])
            p_list.append(p_short[gi, i][m])
            v_list.append(val[gi, i][m])
            lead_list.append(np.arange(1, HORIZON + 1)[m])
            ind_list.append(np.full(int(m.sum()), ind))
    y = np.concatenate(y_list)
    p = np.concatenate(p_list)
    v = np.concatenate(v_list)
    leads = np.concatenate(lead_list)
    inds = np.concatenate(ind_list)
    values = threshold_decision(p, np.clip(v, 0, 3), FROZEN_RULE["threshold"],
                                FROZEN_RULE["long_value"])
    met = official_score(y, values)
    per_lead = {}
    for lo, hi in LEAD_BUCKETS:
        m = (leads >= lo) & (leads <= hi)
        if m.any():
            per_lead[f"{lo}-{hi}d"] = round(float(np.mean(
                (values[m] <= 3) == (y[m] <= 3))), 4)
    per_ind = {}
    for ind in sorted(set(inds.tolist())):
        m = inds == ind
        per_ind[ind] = round(float(np.mean(
            (values[m] <= 3) == (y[m] <= 3))), 4)
    out = dict(rows=int(len(y)), short_rate=round(float(np.mean(y <= 3)), 4),
               score=round(met["score"], 4),
               segment_accuracy=round(met["segment_accuracy"], 4),
               short_mae=round(met["short_mae"], 4),
               long_mae=round(met["long_mae"], 4),
               per_lead_segment_accuracy=per_lead,
               per_indicator_segment_accuracy=per_ind)
    if log:
        log(f"[hlf] eval score={out['score']:.2f} acc="
            f"{out['segment_accuracy']:.4f} per-lead={per_lead}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="runs_v3_nested/hlf")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--raw", action="store_true",
                    help="P2: add the 9 raw covariate channels")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "hlf_probe.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    from features import _group_daily, read_dataset
    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["PROD_DATE"] = pd.to_datetime(labels.PROD_DATE).dt.normalize()
    ia = pa = None
    if args.raw:
        ia, pa = _group_daily(ds)
    dense_groups = sorted(labels[labels.PROD_DATE >= "2026-01-01"
                                 ].WELL_GROUP_NAME.unique().tolist())
    all_groups = sorted(labels.WELL_GROUP_NAME.unique().tolist())
    groups_index = {g: i for i, g in enumerate(all_groups)}
    t0 = time.time()
    train_samples = []
    train_origins = pd.date_range("2025-05-01", TRAIN_CUTOFF, freq="7D")
    for o in train_origins:
        train_samples += build_samples(labels, o, TRAIN_CUTOFF, log=None,
                                       ia=ia, pa=pa)
    train_data = group_batches(train_samples)
    log(f"[hlf] training scenes: {len(train_data['keys'])} groups "
        f"({len(train_origins)} origins, cutoff {TRAIN_CUTOFF}) "
        f"({time.time() - t0:.0f}s)")
    eval_samples = build_samples(labels, EVAL_ORIGIN, EVAL_CUTOFF,
                                 groups=dense_groups, log=log, ia=ia, pa=pa)
    eval_data = group_batches(eval_samples)
    if args.train:
        net = train_model(train_data, groups_index, epochs=args.epochs,
                          device=args.device, log=log, seed=args.seed)
        torch.save(dict(state=net.state_dict(), groups=groups_index,
                        n_in=train_data["x"].shape[-1]),
                   out / "hlf_model.pt")
        log("[hlf] model saved")
        if args.eval:
            res = evaluate(net, eval_data, groups_index, args.device, log)
            (out / "hlf_eval.json").write_text(
                json.dumps(dict(date=pd.Timestamp.now().strftime("%F %T"),
                                args=vars(args), eval=res),
                           indent=2, ensure_ascii=False),
                encoding="utf8")
    elif args.eval:
        ck = torch.load(out / "hlf_model.pt", weights_only=False)
        net = HLFNet(n_groups=len(ck["groups"]), n_in=ck.get("n_in", 4)
                     ).to(args.device)
        net.load_state_dict(ck["state"])
        res = evaluate(net, eval_data, groups_index, args.device, log)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
