"""Small supervised temporal Transformer probe (DualStream) under the nested
rolling-origin protocol — RTX 4060 8GB friendly.

Trigger: the escalation rule of the V3 task document. Self-training and the
state-transition fusion produced no stable cross-window gain, so a small
PatchTST-style model is tried next, with:
- batch 32/64 + AMP (bfloat16 when supported) + gradient accumulation,
- one model in GPU memory at a time, per-fold sequential training,
- fold-relative normalization and labels (labels <= fold origin only),
- the same inner-selection / outer-scoring decision protocol as the GBDT
  backtest, including optional probability fusion with the GBDT predictions.

Usage:
    python -m v3.dl_probe --data-dir ./data --work-dir runs_v3_nested/dl \
        --epochs 16 --batch-size 64 --accum 2
    python -m v3.dl_probe --evaluate --xgb-dir runs_v3_nested/full \
        --work-dir runs_v3_nested/dl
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

from scoring import (official_score, select_threshold_decision,
                     threshold_actions, threshold_decision)
from v3 import pipeline
from v3.data import LagDataset, SequenceCache


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_fold_caches(data_dir, name, origin, horizon=92, max_rows=70000):
    """Train scenes and window rows as causal 96-day sequences."""
    from run import training_queries
    ds = pipeline.load_dataset(data_dir, need_test=False)
    labels = ds["labels"]
    origin = pd.Timestamp(origin).normalize()
    historical = labels[labels.PROD_DATE <= origin].copy()
    window = labels[(labels.PROD_DATE > origin) &
                    (labels.PROD_DATE <=
                     origin + pd.Timedelta(days=horizon))].copy()
    if window.empty:
        raise ValueError(f"Fold {name}: empty evaluation window")
    qtrain = training_queries(historical, origin, horizon, max_rows)
    qwindow = window.copy()
    qwindow["origin"] = origin
    store_train = pipeline.raw_store(ds, origin)
    store_window = pipeline.raw_store(ds, origin + pd.Timedelta(days=horizon))
    train_ds = LagDataset(store_train, historical, qtrain, horizon=horizon,
                          lookahead=0, norm_cutoff=origin,
                          compute_profiles=False)
    window_ds = LagDataset(store_window, historical, qwindow, horizon=horizon,
                           lookahead=0, norm_cutoff=origin,
                           compute_profiles=False)
    return (SequenceCache(train_ds), SequenceCache(window_ds), window,
            qtrain)


def _device_tensors(cache, device):
    return dict(seq=torch.from_numpy(cache.seq).to(device),
                history=torch.from_numpy(cache.history).to(device),
                ind=torch.from_numpy(cache.ind).to(device),
                group=torch.from_numpy(cache.group).to(device),
                target=torch.from_numpy(cache.target).to(device))


def train_fold(data_dir, name, origin, args, log):
    from v3.model import multitask_loss
    if args.arch == "dualstream":
        from v3.model import DualStreamLagTransformer as Net
    elif args.arch == "itransformer":
        from v3.itransformer import ITransformerLite as Net
    elif args.arch == "lagattn":
        from v3.lagattn import LagAttentionNet as Net
    else:
        raise ValueError(f"unknown arch {args.arch}")
    t0 = time.time()
    seed_everything(args.seed)
    device = torch.device(args.device)
    train_cache, window_cache, window, qtrain = build_fold_caches(
        data_dir, name, origin, horizon=args.horizon, max_rows=args.max_rows)
    if args.arch == "dualstream":
        net = Net(dim=args.dim, depth=args.depth, dropout=args.dropout,
                  forward_profile=False, profiles_in_model=True, lookahead=0,
                  regression_heads=True).to(device)
    elif args.arch == "lagattn":
        net = Net(dim=args.dim, dropout=args.dropout,
                  regression_heads=True).to(device)
    else:
        net = Net(dim=args.dim, depth=args.depth, dropout=args.dropout,
                  regression_heads=True).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr,
                                  weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs))
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = (torch.bfloat16
                 if torch.cuda.is_bf16_supported() else torch.float16)
    t = _device_tensors(train_cache, device)
    if not t["target"].ge(0).all():
        raise ValueError("Training targets missing")
    n = train_cache.n
    net.train()
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        totals, steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for k in range(0, n, args.batch_size):
            idx = perm[k:k + args.batch_size]
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, short, long = net.forward_full(
                    t["seq"][idx], None, t["history"][idx], t["ind"][idx],
                    t["group"][idx], None)
            # losses run in fp32: BCE is unsafe under autocast
            loss = multitask_loss(logits.float(),
                                  short.float() if short is not None else None,
                                  long.float() if long is not None else None,
                                  t["target"][idx])
            (loss / args.accum).backward()
            if ((k // args.batch_size) + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            totals += float(loss.detach())
            steps += 1
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        log(f"[dl:{name}] epoch {epoch + 1}/{args.epochs} "
            f"loss={totals / max(steps, 1):.4f} ({time.time() - t0:.0f}s)")
    net.eval()
    p, s, long_pred = infer(net, window_cache, args)
    peak = (torch.cuda.max_memory_allocated() / 2 ** 20
            if device.type == "cuda" else 0.0)
    out = dict(name=name, origin=str(pd.Timestamp(origin).date()),
               n_train=int(n), n_window=int(len(p)), p=p, s=s,
               l=long_pred,
               y=window.OPTIMAL_LAG_DAYS.to_numpy(int),
               indicator=window.PROD_INDICATOR.to_numpy(),
               group=window.WELL_GROUP_NAME.to_numpy(),
               date=window.PROD_DATE.dt.strftime("%Y-%m-%d").to_numpy(),
               runtime_s=time.time() - t0, gpu_peak_torch_mib=peak,
               epochs=args.epochs, batch_size=args.batch_size,
               accum=args.accum, dim=args.dim, depth=args.depth,
               amp=str(amp_dtype) if use_amp else "off",
               arch=args.arch,
               seed=args.seed)
    np.savez_compressed(Path(args.work_dir) / f"dl_{name}.npz",
                        p=p, s=s, l=long_pred, y=out["y"])
    return out


@torch.inference_mode()
def infer(net, cache, args):
    device = next(net.parameters()).device
    t = _device_tensors(cache, device)
    ps, ss, ls = [], [], []
    for k in range(0, cache.n, args.batch_size):
        sl = slice(k, k + args.batch_size)
        logits, short, long = net.forward_full(
            t["seq"][sl], None, t["history"][sl], t["ind"][sl],
            t["group"][sl], None)
        prob = logits.softmax(-1)
        ps.append(prob[:, :4].sum(1).cpu().numpy())
        ss.append(short.squeeze(-1).cpu().numpy())
        ls.append(long.squeeze(-1).cpu().numpy())
    p = np.clip(np.concatenate(ps), 0.001, 0.999)
    s = np.clip(np.concatenate(ss), 0, 3)
    long_pred = np.clip(np.concatenate(ls), 4, 45)
    del t
    return p, s, long_pred


# --------------------------------------------------------------------------
# evaluation under the inner-selection / outer-scoring protocol
# --------------------------------------------------------------------------
def apply_decision(p, s, long_pred, dec):
    if dec.get("use_long_head"):
        return threshold_actions(p, s, long_pred, dec)
    return threshold_decision(p, s, dec["threshold"], dec["long_value"])


def _xgb_pred(xgb_dir, config, fold):
    key = "a0_r0" if config == "a0_r0" else config
    data = np.load(Path(xgb_dir) / f"ckpt_{fold}.npz", allow_pickle=False)
    return {tag: data[f"cfg|{key}|{tag}"] for tag in ("p", "s", "l")}


def evaluate(args, log):
    work = Path(args.work_dir)
    folds = [("F1", "2025-05-28"), ("F2", "2025-08-28"),
             ("F3", "2025-11-28")]
    dl = {}
    for name, _origin in folds:
        path = work / f"dl_{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; run training first")
        data = np.load(path, allow_pickle=False)
        dl[name] = {tag: data[tag] for tag in ("p", "s", "l", "y")}
    results = []
    # fusion weight = weight of the DL probability in the convex blend
    fusion_weights = (0.0, 0.25, 0.5, 0.75)
    for i, (name, _origin) in enumerate(folds):
        inner = [f[0] for f in folds[:i]]
        y = dl[name]["y"]
        for config in args.xgb_configs:
            xgb = _xgb_pred(args.xgb_dir, config, name)
            for w in fusion_weights:
                if inner:
                    y_sel = np.concatenate([dl[k]["y"] for k in inner])
                    p_sel = np.concatenate([
                        pipeline.fuse_short_probability(
                            _xgb_pred(args.xgb_dir, config, k)["p"],
                            dl[k]["p"], w)
                        for k in inner])
                    s_sel = np.concatenate([
                        _xgb_pred(args.xgb_dir, config, k)["s"]
                        if w > 0 and args.fuse_heads == "xgb" else dl[k]["s"]
                        for k in inner])
                    l_sel = np.concatenate([
                        _xgb_pred(args.xgb_dir, config, k)["l"]
                        if w > 0 and args.fuse_heads == "xgb" else dl[k]["l"]
                        for k in inner])
                    dec = select_threshold_decision(y_sel, p_sel, s_sel, l_sel)
                else:
                    dec = dict(threshold=0.40, long_value=4,
                               use_long_head=False)
                if w > 0:
                    p_eval = pipeline.fuse_short_probability(
                        xgb["p"], dl[name]["p"], w)
                    s_eval = xgb["s"] if args.fuse_heads == "xgb" else dl[name]["s"]
                    l_eval = xgb["l"] if args.fuse_heads == "xgb" else dl[name]["l"]
                else:
                    p_eval, s_eval, l_eval = (dl[name]["p"], dl[name]["s"],
                                              dl[name]["l"])
                values = apply_decision(p_eval, s_eval, l_eval, dec)
                met = official_score(y, values)
                results.append(dict(
                    fold=name, inner=inner, model="dl" if w == 0 else "dl+xgb",
                    xgb_config=config, fusion_w=w,
                    threshold=dec["threshold"], long_value=dec["long_value"],
                    score=met["score"],
                    segment_accuracy=met["segment_accuracy"],
                    short_mae=met["short_mae"], long_mae=met["long_mae"]))
                log(f"[dl-eval:{name}] {results[-1]['model']} "
                    f"w={w} cfg={config} thr={dec['threshold']} "
                    f"score={met['score']:.2f} acc={met['segment_accuracy']:.4f}")
    # selection rule on inner folds: mean then worst then lower w
    summary = []
    for i, (name, _origin) in enumerate(folds):
        inner = [f[0] for f in folds[:i]]
        rows = [r for r in results if r["fold"] == name]
        if inner:
            table = []
            for r in rows:
                inner_scores = []
                for j in inner:
                    # decision selected on the other inner folds (or itself)
                    others = [k for k in inner if k != j] or [j]
                    y_sel, p_sel, s_sel, l_sel = [], [], [], []
                    for k in others:
                        xp = _xgb_pred(args.xgb_dir, r["xgb_config"], k)
                        p_sel.append(pipeline.fuse_short_probability(
                            xp["p"], dl[k]["p"], r["fusion_w"]))
                        y_sel.append(dl[k]["y"])
                        if r["fusion_w"] > 0 and args.fuse_heads == "xgb":
                            s_sel.append(xp["s"])
                            l_sel.append(xp["l"])
                        else:
                            s_sel.append(dl[k]["s"])
                            l_sel.append(dl[k]["l"])
                    dec = select_threshold_decision(
                        np.concatenate(y_sel), np.concatenate(p_sel),
                        np.concatenate(s_sel), np.concatenate(l_sel))
                    xj = _xgb_pred(args.xgb_dir, r["xgb_config"], j)
                    if r["fusion_w"] > 0:
                        pj = pipeline.fuse_short_probability(
                            xj["p"], dl[j]["p"], r["fusion_w"])
                        sj, lj = ((xj["s"], xj["l"])
                                  if args.fuse_heads == "xgb"
                                  else (dl[j]["s"], dl[j]["l"]))
                    else:
                        pj, sj, lj = dl[j]["p"], dl[j]["s"], dl[j]["l"]
                    met = official_score(dl[j]["y"],
                                         apply_decision(pj, sj, lj, dec))
                    inner_scores.append(met["score"])
                table.append(dict(mean=float(np.mean(inner_scores)),
                                  worst=float(np.min(inner_scores)), **r))
            best = max(table, key=lambda r: (round(r["mean"], 3),
                                             round(r["worst"], 3),
                                             -r["fusion_w"]))
            summary.append(dict(scope="selected", **best))
        else:
            default = [r for r in rows if r["model"] == "dl"][0]
            summary.append(dict(scope="unselected_default", **default))
    return results, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/dl")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arch",
                    choices=["dualstream", "itransformer", "lagattn"],
                    default="dualstream")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--xgb-dir", default="runs_v3_nested/full")
    ap.add_argument("--xgb-configs", nargs="+", default=["a0_r0"])
    ap.add_argument("--fuse-heads", choices=["xgb", "dl"], default="xgb")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "dl_probe.log"
    log_file = log_path.open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    if args.evaluate:
        results, summary = evaluate(args, log)
        out = dict(date=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                   results=results, summary=summary, args=vars(args))
        (work / "dl_eval.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False, default=float),
            encoding="utf8")
        print(pd.DataFrame(summary)[["fold", "scope", "model", "fusion_w",
                                     "threshold", "score",
                                     "segment_accuracy"]].to_string())
        return
    outputs = []
    for part in args.folds.split(","):
        name, _, origin = part.partition(":")
        outputs.append(train_fold(args.data_dir, name.strip(), origin.strip(),
                                  args, log))
    meta = [{k: v for k, v in o.items()
             if k not in ("p", "s", "l", "y", "indicator", "group", "date")}
            for o in outputs]
    (work / "dl_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=float),
        encoding="utf8")
    print("[dl] trained folds:", [o["name"] for o in outputs])


if __name__ == "__main__":
    main()
