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
                  pa=None, target_raw=False):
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
        xf = np.zeros((HORIZON, 9 if target_raw else 0), dtype=np.float32)
        if target_raw and ia is not None and pa is not None:
            xf = target_raw_features(ia, pa, str(g), str(m), fut_grid)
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
                            last=last_feat, xf=xf))
    if log:
        log(f"[hlf] {origin.date()}->{cutoff.date()}: {len(samples)} series, "
            f"{int(sum(s['ym'].sum() for s in samples))} target rows")
    return samples


def target_raw_features(ia, pa, group, indicator, target_dates):
    """Causal raw covariates at each target date (K=9 per horizon row)."""
    series = {}
    for src, col in ((ia, "INJ_VOL_DAILY"), (ia, "STEAM_INJ_PRES"),
                     (pa, indicator)):
        try:
            series[col] = src.loc[group, col].sort_index().astype(float)
        except KeyError:
            series[col] = None
    out = np.zeros((len(target_dates), 9), dtype=np.float32)
    for i, d in enumerate(target_dates):
        d = pd.Timestamp(d)
        feats = []
        for col in ("INJ_VOL_DAILY", "STEAM_INJ_PRES", indicator):
            s = series.get(col)
            if s is None:
                feats += [0.0, 0.0, 0.0]
                continue
            s = s[s.index <= d]
            if col == "INJ_VOL_DAILY":
                s = np.log1p(np.clip(s, 0, None))
            tail7 = s.tail(7)
            tail30 = s.tail(30)
            m7 = (float(np.nanmean(tail7)) if tail7.notna().any() else 0.0)
            m30 = (float(np.nanmean(tail30)) if tail30.notna().any()
                   else m7)
            prev7 = s.tail(14).head(7)
            d7 = (float(np.nanmean(tail7) - np.nanmean(prev7))
                  if len(s) >= 14 and tail7.notna().any() and prev7.notna().any()
                  else 0.0)
            feats += [m7, m30, d7]
        out[i] = np.nan_to_num(np.asarray(feats, dtype=np.float32),
                               nan=0.0, posinf=0.0, neginf=0.0)
    return out


def group_batches(samples):
    """Assemble per-(origin, group) 5-indicator tensors for the model."""
    by_key = {}
    for s in samples:
        by_key.setdefault((s["origin"], s["group"]), {})[s["indicator"]] = s
    n_ch = samples[0]["x"].shape[1]
    n_tgt = samples[0]["xf"].shape[1]
    keys, xs, yvs, yms, lasts, xfs = [], [], [], [], [], []
    for key, parts in by_key.items():
        x = np.zeros((len(INDICATORS), HIST_DAYS, n_ch), dtype=np.float32)
        yv = np.full((len(INDICATORS), HORIZON), -1, dtype=np.int64)
        ym = np.zeros((len(INDICATORS), HORIZON), dtype=np.float32)
        last = np.zeros((len(INDICATORS), 3), dtype=np.float32)
        xf = np.zeros((len(INDICATORS), HORIZON, n_tgt), dtype=np.float32)
        for i, ind in enumerate(INDICATORS):
            if ind in parts:
                x[i] = parts[ind]["x"]
                yv[i] = parts[ind]["yv"]
                ym[i] = parts[ind]["ym"]
                last[i] = parts[ind]["last"]
                xf[i] = parts[ind]["xf"]
        keys.append(key)
        xs.append(x)
        yvs.append(yv)
        yms.append(ym)
        lasts.append(last)
        xfs.append(xf)
    return dict(keys=keys, x=np.stack(xs), yv=np.stack(yvs),
                ym=np.stack(yms), last=np.stack(lasts), xf=np.stack(xfs))


class HLFNet(nn.Module):
    def __init__(self, d=64, n_groups=140, n_ind=5, dropout=0.1, n_in=4,
                 n_tgt=0):
        super().__init__()
        self.ind_emb = nn.Embedding(n_ind, 8)
        self.group_emb = nn.Embedding(n_groups, 16)
        self.n_tgt = n_tgt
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
            nn.Linear(d + 8 + 16 + 16 + 3 + n_tgt, 128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, N_CLASSES + 1))

    def forward(self, x, group_ids, last, xf=None):
        # x: (B, 5, T, 4); last: (B, 5, 3); xf: (B, 5, H, n_tgt)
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
        parts = [tok, g, h, ind, lf]
        if self.n_tgt > 0 and xf is not None:
            parts.append(xf)
        out = self.head(torch.cat(parts, dim=-1))
        return out  # (B, 5, H, 47): 0 = segment logit, 1..46 = classes


def _batch_tensors(batch, groups_index, device):
    x = torch.from_numpy(batch["x"]).to(device)
    gid = torch.tensor([groups_index[k[1]] for k in batch["keys"]],
                       device=device)
    yv = torch.from_numpy(batch["yv"]).to(device)
    ym = torch.from_numpy(batch["ym"]).to(device)
    last = torch.from_numpy(batch["last"]).to(device)
    xf = torch.from_numpy(batch["xf"]).to(device)
    return x, gid, yv, ym, last, xf


def train_model(train_data, groups_index, epochs=60, batch_groups=16,
                lr=1e-3, device="cuda", log=None, seed=42, d=64):
    torch.manual_seed(seed)
    net = HLFNet(d=d, n_groups=len(groups_index),
                 n_in=train_data["x"].shape[-1],
                 n_tgt=train_data["xf"].shape[-1]).to(device)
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
                         last=train_data["last"][idx],
                         xf=train_data["xf"][idx])
            x, gid, yv, ym, last, xf = _batch_tensors(batch, groups_index,
                                                      device)
            with torch.autocast(device_type=device, dtype=amp_dtype,
                                enabled=use_amp):
                out = net(x, gid, last, xf)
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
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            steps += 1
        if log and (ep + 1) % 10 == 0:
            log(f"[hlf] epoch {ep + 1}/{epochs} loss={tot / max(steps, 1):.4f}")
    return net


@torch.inference_mode()
def predict_probs(net, data, groups_index, device):
    net.eval()
    x, gid, _, _, last, xf = _batch_tensors(data, groups_index, device)
    use_amp = device == "cuda"
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
        out = net(x, gid, last, xf).float().cpu()
    p_short = torch.sigmoid(out[..., 0]).numpy()
    probs = torch.softmax(out[..., 1:], dim=-1).numpy()
    return p_short, probs


def predict_ensemble(nets, data, groups_index, device):
    ps, cs = [], []
    for net in nets:
        p, c = predict_probs(net, data, groups_index, device)
        ps.append(p)
        cs.append(c)
    return np.mean(ps, axis=0), np.mean(cs, axis=0)


def evaluate(nets, eval_data, groups_index, device, log):
    p_short, probs = predict_ensemble(nets, eval_data, groups_index, device)
    # soft short value: expectation over the 0..3 classes (argmax over all
    # 46 classes is far too crude for the 30-point short MAE term)
    ks4 = np.arange(4, dtype=np.float64)
    mass = probs[..., :4].sum(-1)
    exp_short = (probs[..., :4] * ks4).sum(-1) / np.maximum(mass, 1e-6)
    exp_short = np.where(mass > 1e-3, exp_short, 1.0)
    val = exp_short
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
    short_m = y <= 3
    short_vals = np.clip(v, 0, 3)
    best = None
    for thr in np.arange(0.15, 0.76, 0.05):
        v_t = threshold_decision(p, short_vals, float(thr),
                                 FROZEN_RULE["long_value"])
        met_t = official_score(y, v_t)
        if best is None or met_t["score"] > best:
            best = met_t["score"]
    oracle = round(float(best), 4) if best is not None else None
    out = dict(rows=int(len(y)), short_rate=round(float(np.mean(y <= 3)), 4),
               score=round(met["score"], 4),
               segment_accuracy=round(met["segment_accuracy"], 4),
               short_mae=round(met["short_mae"], 4),
               long_mae=round(met["long_mae"], 4),
               short_as_long_rate=round(float(np.mean(values[short_m] > 3)), 4),
               long_as_short_rate=round(float(np.mean(values[~short_m] <= 3)),
                                        4),
               oracle_score=oracle,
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
    ap.add_argument("--target-raw", action="store_true",
                    help="add the 9 causal raw features at each target date")
    ap.add_argument("--train-start", default="2025-05-01",
                    help="first training origin (7-day stride to the cutoff)")
    ap.add_argument("--seeds", default="42",
                    help="comma-separated training seeds (ensemble)")
    ap.add_argument("--d", type=int, default=64, help="model width")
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
    train_origins = pd.date_range(args.train_start, TRAIN_CUTOFF, freq="7D")
    for o in train_origins:
        train_samples += build_samples(labels, o, TRAIN_CUTOFF, log=None,
                                       ia=ia, pa=pa,
                                       target_raw=args.target_raw)
    train_data = group_batches(train_samples)
    log(f"[hlf] training scenes: {len(train_data['keys'])} groups "
        f"({len(train_origins)} origins, cutoff {TRAIN_CUTOFF}) "
        f"({time.time() - t0:.0f}s)")
    eval_samples = build_samples(labels, EVAL_ORIGIN, EVAL_CUTOFF,
                                 groups=dense_groups, log=log, ia=ia, pa=pa,
                                 target_raw=args.target_raw)
    eval_data = group_batches(eval_samples)
    if args.target_raw and train_data["xf"].shape[-1] > 0:
        # standardise the target-date raw features with training-target
        # statistics only (no eval-period information)
        mask = train_data["ym"] > 0
        flat = np.nan_to_num(train_data["xf"][mask], nan=0.0)
        mu = flat.mean(axis=0)
        sd = flat.std(axis=0) + 1e-6
        train_data["xf"] = np.clip((np.nan_to_num(train_data["xf"])
                                    - mu) / sd, -5, 5)
        eval_data["xf"] = np.clip((np.nan_to_num(eval_data["xf"])
                                   - mu) / sd, -5, 5)
    if args.train:
        seeds = [int(s) for s in args.seeds.split(",")]
        nets = []
        for seed in seeds:
            net = train_model(train_data, groups_index, epochs=args.epochs,
                              device=args.device, log=log, seed=seed,
                              d=args.d)
            nets.append(net)
        torch.save(dict(states=[n.state_dict() for n in nets],
                        groups=groups_index,
                        n_in=train_data["x"].shape[-1],
                        n_tgt=train_data["xf"].shape[-1], d=args.d),
                   out / "hlf_model.pt")
        log("[hlf] model saved")
        if args.eval:
            res = evaluate(nets, eval_data, groups_index, args.device, log)
            (out / "hlf_eval.json").write_text(
                json.dumps(dict(date=pd.Timestamp.now().strftime("%F %T"),
                                args=vars(args), eval=res),
                           indent=2, ensure_ascii=False),
                encoding="utf8")
    elif args.eval:
        ck = torch.load(out / "hlf_model.pt", weights_only=False)
        nets = []
        for st in ck["states"]:
            net = HLFNet(d=ck.get("d", 64), n_groups=len(ck["groups"]),
                         n_in=ck.get("n_in", 4),
                         n_tgt=ck.get("n_tgt", 0)).to(args.device)
            net.load_state_dict(st)
            nets.append(net)
        res = evaluate(nets, eval_data, groups_index, args.device, log)
        (out / "hlf_eval.json").write_text(
            json.dumps(dict(date=pd.Timestamp.now().strftime("%F %T"),
                            args=vars(args), eval=res),
                       indent=2, ensure_ascii=False),
            encoding="utf8")
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
