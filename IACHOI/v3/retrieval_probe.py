"""R7-A: supervised metric/retrieval head on frozen FM embeddings.

Pipeline per nested fold (no future labels anywhere):

    embed     Time-MoE (6912d) and MantisV2 (9216d) frozen features ->
              StandardScaler + PCA(256) each, fit on the fold's training
              scenes only -> concatenated 512d state embedding
    metric    small MLP projection (L2-normalised 64d output) trained with a
              supervised contrastive objective on the training scenes;
              same-indicator / different-class pairs are upweighted as hard
              negatives (similar injection-production conditions but a
              different label), per the R7-A requirement
    retrieve  window scenes query the training-scene memory with cosine kNN
              (k=32, softmax weights) -> p_short / short / long heads
    evaluate  nested protocol: inner folds select the threshold and blend
              weight, each outer window is scored once; candidates include
              retrieval-only, GBDT+retrieval rank blends and the current
              three-model ensemble as reference

Leakage control: the scaler/PCA, the metric network and the memory bank see
only pre-origin training scenes and labels; window labels are used for
scoring only. The FMs stay frozen (features loaded from disk, no fine-tune).
GPU: RTX 4060 Ti 8GB, mini-batches with AMP; the metric net is ~0.2M params.

Usage:
    python -m v3.retrieval_probe --build \\
        --tm-dir runs_v3_nested/timemoe \\
        --mantis-dir runs_v3_nested/mantis \\
        --work-dir runs_v3_nested/retrieval
    python -m v3.retrieval_probe --evaluate \\
        --work-dir runs_v3_nested/retrieval \\
        --xgb-dir runs_v3_nested/full \\
        --joint-dir runs_v3_nested/joint2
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

from scoring import (official_score, select_threshold_decision,
                     threshold_actions, threshold_decision)
from v3.scan_final import rank_blend_multi

FOLDS = ("F1", "F2", "F3")
ORIGINS = {"F1": "2025-05-28", "F2": "2025-08-28", "F3": "2025-11-28"}
KNN_K = 32
KNN_TEMP = 0.1
SUPCON_TAU = 0.1
HARD_WEIGHT = 3.0
EPOCHS = 15
BATCH = 512
LR = 1e-3
HIDDEN = 256
OUT_DIM = 64
SEED = 42
HORIZON = 92
MAX_ROWS = 70000
DEFAULT_DECISION = dict(threshold=0.40, long_value=4, use_long_head=False)
REFERENCE_CANDIDATES = (
    "gbdt-a0.3_r2_p0.4", "tm-v2-st", "mv2-v2-st",
    "rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25")


# ------------------------------------------------------------------ views ---

def _pca_view(ftrain, fwindow, pca_dim, log, tag):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    scaler = StandardScaler()
    ztr = scaler.fit_transform(np.asarray(ftrain, dtype=np.float32))
    zwe = scaler.transform(np.asarray(fwindow, dtype=np.float32))
    pca = PCA(n_components=min(pca_dim, ztr.shape[1], ztr.shape[0]),
              random_state=0)
    ztr = pca.fit_transform(ztr).astype(np.float32)
    zwe = pca.transform(zwe).astype(np.float32)
    log(f"[ret] {tag} PCA {ztr.shape[1]}d explained "
        f"{pca.explained_variance_ratio_.sum():.3f} ({time.time() - t0:.0f}s)")
    return ztr, zwe


def _load_views(path, pca_dim, log, tag):
    """Load one feature npz once and return the PCA views of both splits."""
    data = np.load(path, allow_pickle=True)
    ztr, zwe = _pca_view(data["ftrain"], data["fwindow"], pca_dim, log, tag)
    del data
    return ztr, zwe


def _train_meta(fold, data_dir):
    """Reconstruct the exact training-scene rows (deterministic queries)."""
    from features import read_dataset
    from run import training_queries
    ds = read_dataset(data_dir, need_test=False)
    labels = ds["labels"]
    origin = pd.Timestamp(ORIGINS[fold]).normalize()
    historical = labels[labels.PROD_DATE <= origin].copy()
    qtrain = training_queries(historical, origin, HORIZON, MAX_ROWS)
    return qtrain


# ------------------------------------------------------------------ metric ---

class MetricNet(nn.Module):
    def __init__(self, d_in, hidden=HIDDEN, d_out=OUT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def supcon_loss(z, short, ind_code, tau=SUPCON_TAU, hard_weight=HARD_WEIGHT):
    """Supervised contrastive loss with hard-negative upweighting.

    Negatives with the same indicator code (similar injection-production
    conditions) but a different class are weighted ``hard_weight`` times in
    the denominator, per the R7-A hard-negative requirement.
    """
    b = z.shape[0]
    sim = (z @ z.t()) / tau
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    same = short[:, None] == short[None, :]
    pos = same & ~eye
    neg = ~same
    same_ind = ind_code[:, None] == ind_code[None, :]
    row_max = sim.max(dim=1, keepdim=True).values
    exp_sim = torch.exp(sim - row_max)
    w_pos = pos.to(exp_sim.dtype)
    w_neg = neg.to(exp_sim.dtype)
    w_neg = torch.where(neg & same_ind,
                        torch.full_like(w_neg, float(hard_weight)), w_neg)
    num = (exp_sim * w_pos).sum(dim=1)
    den = num + (exp_sim * w_neg).sum(dim=1)
    valid = (num > 0) & (den > 0)
    if not bool(valid.any()):
        return torch.zeros((), device=z.device, dtype=z.dtype)
    return -(torch.log(num[valid] / den[valid])).mean()


def train_metric(ztr, ytr, itr, device, log, tag):
    torch.manual_seed(SEED)
    net = MetricNet(ztr.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    zt = torch.as_tensor(np.ascontiguousarray(ztr), device=device)
    short = torch.as_tensor((ytr <= 3).astype(np.int64), device=device)
    it = torch.as_tensor(itr.astype(np.int64), device=device)
    n = len(ytr)
    rng = np.random.default_rng(SEED)
    use_amp = device == "cuda"
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    losses = []
    for epoch in range(EPOCHS):
        perm = rng.permutation(n)
        total, steps = 0.0, 0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            if len(idx) < 8:
                continue
            with torch.autocast(device_type=device, dtype=amp_dtype,
                                enabled=use_amp):
                z = net(zt[idx])
            loss = supcon_loss(z.float(), short[idx], it[idx])
            if not loss.requires_grad or not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss)
            steps += 1
        losses.append(round(total / max(steps, 1), 4))
        log(f"[ret] {tag} epoch {epoch + 1}/{EPOCHS} "
            f"loss={losses[-1]:.4f}")
    return net, losses


@torch.inference_mode()
def retrieve(net, z_mem, y_mem, z_q, device, k=KNN_K, temp=KNN_TEMP):
    """Cosine-kNN retrieval vote; returns p_short, short value, long value."""
    net.eval()
    zm = net(torch.as_tensor(np.ascontiguousarray(z_mem), device=device)).float()
    zq = net(torch.as_tensor(np.ascontiguousarray(z_q), device=device)).float()
    yk_all = torch.as_tensor(np.asarray(y_mem, dtype=np.float32),
                             device=device)
    k = min(k, len(y_mem))
    n = len(z_q)
    p = np.empty(n, np.float32)
    s = np.empty(n, np.float32)
    long_p = np.empty(n, np.float32)
    for i in range(0, n, 1024):
        sim = zq[i:i + 1024] @ zm.t()
        vals, idx = torch.topk(sim, k, dim=1)
        w = torch.softmax(vals / temp, dim=1)
        yk = yk_all[idx]
        short_k = yk <= 3
        w_short = (w * short_k).sum(dim=1)
        w_long = (w * (~short_k)).sum(dim=1)
        num_s = (w * torch.where(short_k, yk, torch.zeros_like(yk))).sum(1)
        num_l = (w * torch.where(~short_k, yk, torch.zeros_like(yk))).sum(1)
        sv = torch.where(w_short > 1e-6, num_s / w_short.clamp_min(1e-6),
                         torch.full_like(w_short, 1.5))
        lv = torch.where(w_long > 1e-6, num_l / w_long.clamp_min(1e-6),
                         torch.full_like(w_long, 10.0))
        p[i:i + 1024] = w_short.cpu().numpy()
        s[i:i + 1024] = sv.clamp(0, 3).cpu().numpy()
        long_p[i:i + 1024] = lv.clamp(4, 45).cpu().numpy()
    return np.clip(p, 0.0, 1.0), s, long_p


# ------------------------------------------------------------------- build ---

def build_fold(fold, args, log, device):
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tm_path = Path(args.tm_dir) / f"timemoe_{fold}.npz"
    mv_path = Path(args.mantis_dir) / f"timemoe_{fold}.npz"
    ztr_tm, zwe_tm = _load_views(tm_path, args.pca, log, f"{fold}/timemoe")
    ztr_mv, zwe_mv = _load_views(mv_path, args.pca, log, f"{fold}/mantis")
    tm = np.load(tm_path, allow_pickle=True)
    mv = np.load(mv_path, allow_pickle=True)
    yt = np.asarray(tm["yt"], int)
    yw = np.asarray(tm["yw"], int)
    if not (np.array_equal(yt, np.asarray(mv["yt"], int))
            and np.array_equal(yw, np.asarray(mv["yw"], int))):
        raise ValueError(f"{fold}: TM/Mantis label rows misaligned")
    for key in ("indicator", "group", "date"):
        if not np.array_equal(np.asarray(tm[key]).astype(str),
                              np.asarray(mv[key]).astype(str)):
            raise ValueError(f"{fold}: TM/Mantis {key} rows misaligned")
    xt = np.asarray(tm["xt"], np.float32)
    xw = np.asarray(tm["xw"], np.float32)
    indicator = np.asarray(tm["indicator"]).astype(str)
    group = np.asarray(tm["group"]).astype(str)
    date = np.asarray(tm["date"]).astype(str)
    del tm, mv
    qtrain = _train_meta(fold, args.data_dir)
    if len(qtrain) != len(yt) or not np.array_equal(
            qtrain.OPTIMAL_LAG_DAYS.to_numpy(int), yt):
        raise ValueError(f"{fold}: reconstructed training rows do not match "
                         "the stored features")
    ind_train = qtrain.PROD_INDICATOR.astype(str).to_numpy()
    codes = {v: i for i, v in enumerate(sorted(set(ind_train.tolist())))}
    itr = np.array([codes[v] for v in ind_train], dtype=np.int64)

    # variant 1: FM embeddings only; variant 2: FM + v2 tabular features
    # (v2 features contain NaN/-999 sentinels for early-history rows; the
    # tree heads consume them natively, the metric net needs them imputed:
    # NaN -> training mean (0 after standardisation), sentinels kept)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xt)
    xt_std = np.nan_to_num(sc.transform(xt), nan=0.0, posinf=0.0, neginf=0.0)
    xw_std = np.nan_to_num(sc.transform(xw), nan=0.0, posinf=0.0, neginf=0.0)
    ztr_tm = np.nan_to_num(ztr_tm, nan=0.0, posinf=0.0, neginf=0.0)
    zwe_tm = np.nan_to_num(zwe_tm, nan=0.0, posinf=0.0, neginf=0.0)
    ztr_mv = np.nan_to_num(ztr_mv, nan=0.0, posinf=0.0, neginf=0.0)
    zwe_mv = np.nan_to_num(zwe_mv, nan=0.0, posinf=0.0, neginf=0.0)
    variants = {
        "ret-fm": (np.hstack([ztr_tm, ztr_mv]),
                   np.hstack([zwe_tm, zwe_mv])),
        "ret-fmv2": (np.hstack([ztr_tm, ztr_mv, xt_std]),
                     np.hstack([zwe_tm, zwe_mv, xw_std])),
    }
    arrays = dict(y=yw,
                  meta_indicator=indicator, meta_group=group, meta_date=date)
    meta = dict(name=fold, origin=ORIGINS[fold], n_train=len(yt),
                n_window=len(yw), pca=args.pca,
                knn_k=KNN_K, knn_temp=KNN_TEMP, supcon_tau=SUPCON_TAU,
                hard_weight=HARD_WEIGHT, epochs=EPOCHS, batch=BATCH,
                lr=LR, seed=SEED, variants={})
    for name, (ztr_v, zwe_v) in variants.items():
        net, losses = train_metric(ztr_v, yt, itr, device, log, f"{fold}/{name}")
        p, s, long_p = retrieve(net, ztr_v, yt, zwe_v, device)
        arrays[f"cfg|{name}|p"] = p
        arrays[f"cfg|{name}|s"] = s
        arrays[f"cfg|{name}|l"] = long_p
        meta["variants"][name] = dict(
            d_in=int(ztr_v.shape[1]), losses=losses,
            window_short_rate=round(float(np.mean(p >= 0.5)), 4))
        log(f"[ret] {fold}/{name} done p_mean={p.mean():.3f} "
            f"({time.time() - t0:.0f}s)")
    peak = (torch.cuda.max_memory_allocated() / 2 ** 20
            if device == "cuda" else 0.0)
    meta["gpu_peak_torch_mib"] = round(peak, 1)
    meta["runtime_s"] = round(time.time() - t0, 1)
    np.savez_compressed(work / f"retrieval_ckpt_{fold}.npz", **arrays)
    (work / f"retrieval_ckpt_{fold}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[ret] {fold} saved ({time.time() - t0:.0f}s)")
    return meta


# ---------------------------------------------------------------- evaluate ---

def _apply(p, s, long_p, dec):
    if dec.get("use_long_head"):
        return threshold_actions(p, s, long_p, dec)
    return threshold_decision(p, s, dec["threshold"], dec["long_value"])


def load_candidates(fold, args):
    out = {}
    xd = np.load(Path(args.xgb_dir) / f"ckpt_{fold}.npz", allow_pickle=True)
    key = "cfg|a0.3_r2_p0.4"
    out["gbdt-a0.3_r2_p0.4"] = dict(
        p=np.asarray(xd[f"{key}|p"], float), s=np.asarray(xd[f"{key}|s"], float),
        l=np.asarray(xd[f"{key}|l"], float), y=np.asarray(xd["y"], int))
    td = np.load(Path(args.joint_dir) / f"timemoe_ckpt_{fold}.npz",
                 allow_pickle=True)
    for cfg in ("tm-v2-st", "mv2-v2-st"):
        out[cfg] = dict(p=np.asarray(td[f"cfg|{cfg}|p"], float),
                        s=np.asarray(td[f"cfg|{cfg}|s"], float),
                        l=np.asarray(td[f"cfg|{cfg}|l"], float),
                        y=np.asarray(td["y"], int))
    rd = np.load(Path(args.work_dir) / f"retrieval_ckpt_{fold}.npz",
                 allow_pickle=True)
    for cfg in ("ret-fm", "ret-fmv2"):
        out[cfg] = dict(p=np.asarray(rd[f"cfg|{cfg}|p"], float),
                        s=np.asarray(rd[f"cfg|{cfg}|s"], float),
                        l=np.asarray(rd[f"cfg|{cfg}|l"], float),
                        y=np.asarray(rd["y"], int))
    ys = {tuple(v["y"]) for v in out.values()}
    if len(ys) > 1:
        raise ValueError(f"window {fold}: candidate label rows disagree")
    base = out["gbdt-a0.3_r2_p0.4"]
    for name in ("ret-fm", "ret-fmv2"):
        for w in (0.25, 0.5):
            out[f"rank(gbdt,{name})@{w}"] = dict(
                p=rank_blend_multi([base["p"], out[name]["p"]], [1 - w, w]),
                s=base["s"], l=base["l"], y=base["y"])
    for parts, label in (
            ([("gbdt-a0.3_r2_p0.4", 0.5), ("tm-v2-st", 0.25),
              ("mv2-v2-st", 0.25)],
             "rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25"),
            ([("gbdt-a0.3_r2_p0.4", 0.5), ("tm-v2-st", 0.25),
              ("ret-fmv2", 0.25)],
             "rank(gbdt,tm-v2-st,ret-fmv2)@0.5/0.25/0.25")):
        if all(k in out for k, _ in parts):
            out[label] = dict(
                p=rank_blend_multi([out[k]["p"] for k, _ in parts],
                                   [w for _, w in parts]),
                s=base["s"], l=base["l"], y=base["y"])
    return out


def correction_stats(y, values_cand, values_ref):
    c_ok = (values_cand <= 3) == (y <= 3)
    r_ok = (values_ref <= 3) == (y <= 3)
    return dict(cand_only=int(np.sum(c_ok & ~r_ok)),
                ref_only=int(np.sum(r_ok & ~c_ok)),
                both=int(np.sum(c_ok & r_ok)),
                neither=int(np.sum(~c_ok & ~r_ok)))


def evaluate(args, log):
    cache = {}

    def cands_for(name):
        if name not in cache:
            cache[name] = load_candidates(name, args)
        return cache[name]

    all_rows, summary, corrections = [], [], {}
    for i, fold in enumerate(FOLDS):
        inner = FOLDS[:i]
        cands = cands_for(fold)
        rows = []
        for label, pred in cands.items():
            if inner:
                parts = [cands_for(k)[label] for k in inner]
                dec = select_threshold_decision(
                    np.concatenate([v["y"] for v in parts]),
                    np.concatenate([v["p"] for v in parts]),
                    np.concatenate([v["s"] for v in parts]),
                    np.concatenate([v["l"] for v in parts]))
            else:
                dec = dict(DEFAULT_DECISION)
            values = _apply(pred["p"], pred["s"], pred["l"], dec)
            met = official_score(pred["y"], values)
            from sklearn.metrics import roc_auc_score
            auc = round(float(roc_auc_score(
                (pred["y"] <= 3).astype(int), pred["p"])), 4)
            short_mask = pred["y"] <= 3
            row = dict(fold=fold, candidate=label, threshold=dec["threshold"],
                       long_value=dec["long_value"],
                       score=round(met["score"], 4),
                       segment_accuracy=round(met["segment_accuracy"], 4),
                       auc=auc,
                       short_as_long_rate=round(float(np.mean(
                           values[short_mask] > 3)), 4) if short_mask.any()
                       else None,
                       long_as_short_rate=round(float(np.mean(
                           values[~short_mask] <= 3)), 4) if (~short_mask).any()
                       else None,
                       short_mae=round(met["short_mae"], 4),
                       long_mae=round(met["long_mae"], 4),
                       inner=",".join(inner))
            rows.append(row)
            all_rows.append(row)
            log(f"[ret-eval:{fold}] {label} thr={dec['threshold']} "
                f"score={met['score']:.2f} acc={met['segment_accuracy']:.4f}")
        if inner:
            scored = []
            for label in cands:
                inner_scores = []
                for j in inner:
                    others = [k for k in inner if k != j] or [j]
                    parts = [cands_for(k)[label] for k in others]
                    dec = select_threshold_decision(
                        np.concatenate([v["y"] for v in parts]),
                        np.concatenate([v["p"] for v in parts]),
                        np.concatenate([v["s"] for v in parts]),
                        np.concatenate([v["l"] for v in parts]))
                    pj = cands_for(j)[label]
                    met = official_score(
                        pj["y"], _apply(pj["p"], pj["s"], pj["l"], dec))
                    inner_scores.append(met["score"])
                scored.append(dict(candidate=label,
                                   mean=float(np.mean(inner_scores)),
                                   worst=float(np.min(inner_scores))))
            best = max(scored, key=lambda r: (round(r["mean"], 3),
                                              round(r["worst"], 3)))
            outer = next(r for r in rows if r["candidate"] == best["candidate"])
            summary.append(dict(scope="selected", inner_candidates=scored,
                                **outer))
        else:
            default = next(r for r in rows
                           if r["candidate"] == "gbdt-a0.3_r2_p0.4")
            summary.append(dict(scope="no_inner_default",
                                inner_candidates=[], **default))
        # correction overlap vs the GBDT base for the retrieval designs
        base_row = next(r for r in rows
                        if r["candidate"] == "gbdt-a0.3_r2_p0.4")
        base_pred = cands["gbdt-a0.3_r2_p0.4"]
        base_values = _apply(base_pred["p"], base_pred["s"], base_pred["l"],
                             dict(threshold=base_row["threshold"],
                                  long_value=base_row["long_value"]))
        corrections[fold] = {}
        for label in ("ret-fm", "ret-fmv2", "rank(gbdt,ret-fmv2)@0.5",
                      "rank(gbdt,tm-v2-st,ret-fmv2)@0.5/0.25/0.25"):
            if label not in cands:
                continue
            row = next(r for r in rows if r["candidate"] == label)
            values = _apply(cands[label]["p"], cands[label]["s"],
                            cands[label]["l"],
                            dict(threshold=row["threshold"],
                                 long_value=row["long_value"]))
            corrections[fold][label] = correction_stats(
                cands[label]["y"], values, base_values)
    return all_rows, summary, corrections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--tm-dir", default="runs_v3_nested/timemoe")
    ap.add_argument("--mantis-dir", default="runs_v3_nested/mantis")
    ap.add_argument("--work-dir", default="runs_v3_nested/retrieval")
    ap.add_argument("--xgb-dir", default="runs_v3_nested/full")
    ap.add_argument("--joint-dir", default="runs_v3_nested/joint2")
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", default="F1,F2,F3")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "retrieval_probe.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    if args.build:
        device = args.device if torch.cuda.is_available() else "cpu"
        metas = []
        for fold in (f.strip() for f in args.folds.split(",")):
            metas.append(build_fold(fold, args, log, device))
        (work / "retrieval_build_meta.json").write_text(
            json.dumps(metas, indent=2, ensure_ascii=False, default=float),
            encoding="utf8")
        print("[ret] built:", [m["name"] for m in metas])
        return
    if args.evaluate:
        rows, summary, corrections = evaluate(args, log)
        out = dict(date=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                   rows=rows, summary=summary, corrections=corrections,
                   args=vars(args))
        (work / "retrieval_eval.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False, default=float),
            encoding="utf8")
        print(pd.DataFrame(
            [[s["fold"], s["scope"], s["candidate"], s["threshold"],
              f"{s['score']:.2f}", f"{s['segment_accuracy']:.4f}"]
             for s in summary],
            columns=["fold", "scope", "candidate", "thr", "score", "acc"]
        ).to_string(index=False))
        return
    ap.error("choose --build or --evaluate")


if __name__ == "__main__":
    main()
