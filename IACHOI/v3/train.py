"""V3 GPU training and honest chronological backtest.

python -m v3.train backtest --data-dir ./data --work-dir ./runs_v3
python -m v3.train train --data-dir ./data --work-dir ./runs_v3
python -m v3.train predict --data-dir ./data --work-dir ./runs_v3
python -m v3.train pack --work-dir ./runs_v3

No existing V2 files are modified, and no unverified score is claimed.
"""
from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Some servers have a mismatched cuDNN/driver build where only non-cuDNN
# kernels initialize (CUDNN_STATUS_NOT_INITIALIZED). Opt out via env var.
if os.environ.get("V3_DISABLE_CUDNN") == "1":
    torch.backends.cudnn.enabled = False

from features import read_dataset
from scoring import official_score, threshold_decision
from v3.data import LagDataset, SequenceCache, SignalStore, chronological_scenes
from v3.decoder import decide, decide_em, em_decision, select_bias
from v3.model import DualStreamLagTransformer, multitask_loss, ordinal_loss


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset, args, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=args.workers > 0)


def _device_tensors(cache, device):
    return dict(
        seq=torch.from_numpy(cache.seq).to(device),
        history=torch.from_numpy(cache.history).to(device),
        ind=torch.from_numpy(cache.ind).to(device),
        group=torch.from_numpy(cache.group).to(device),
        target=torch.from_numpy(cache.target).to(device))


def train_one_model(train_data, args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and
                          not args.cpu else "cpu")
    forward = bool(getattr(args, "bidirectional", False))
    lookahead = int(getattr(args, "lookahead", 45))
    reg_heads = bool(getattr(args, "reg_heads", True))
    net = DualStreamLagTransformer(
        dim=args.dim, depth=args.depth, forward_profile=forward,
        profiles_in_model=True, lookahead=lookahead,
        regression_heads=reg_heads).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs))
    net.train()

    def step_loss(seq, history, ind, group, y):
        logits, short, long = net.forward_full(seq, None, history, ind, group,
                                               None)
        if net.regression_heads:
            return multitask_loss(logits, short, long, y)
        return ordinal_loss(logits, y)

    if isinstance(train_data, SequenceCache):
        # Everything lives on the GPU: one shuffle + slice per batch.
        t = _device_tensors(train_data, device)
        n = train_data.n
        if not t["target"].ge(0).all():
            raise ValueError("Training targets missing")
        for epoch in range(args.epochs):
            perm = torch.randperm(n, device=device)
            totals = 0.
            steps = 0
            for k in range(0, n, args.batch_size):
                idx = perm[k:k + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = step_loss(t["seq"][idx], t["history"][idx],
                                 t["ind"][idx], t["group"][idx],
                                 t["target"][idx])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                totals += float(loss.detach())
                steps += 1
            scheduler.step()
            print(f"[v3] epoch {epoch+1}/{args.epochs}, "
                  f"loss={totals/max(steps,1):.4f}", flush=True)
        net.eval()
        return net
    loader = make_loader(train_data, args, shuffle=True)
    for epoch in range(args.epochs):
        totals = 0.
        steps = 0
        for batch in loader:
            if len(batch) == 7:
                seq, lag, fwd, history, ind, group, y = batch
            else:
                seq, lag, history, ind, group, y = batch
                fwd = None
            seq = seq.to(device, non_blocking=True)
            lag = lag.to(device, non_blocking=True)
            history = history.to(device, non_blocking=True)
            ind = ind.to(device, non_blocking=True)
            group = group.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if fwd is not None:
                fwd = fwd.to(device, non_blocking=True)
            if (y < 0).any():
                raise ValueError("Training targets missing")
            optimizer.zero_grad(set_to_none=True)
            logits, short, long = net.forward_full(seq, lag, history, ind,
                                                   group, fwd)
            if net.regression_heads:
                loss = multitask_loss(logits, short, long, y)
            else:
                loss = ordinal_loss(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            totals += float(loss.detach())
            steps += 1
        scheduler.step()
        print(f"[v3] epoch {epoch+1}/{args.epochs}, loss={totals/max(steps,1):.4f}",
              flush=True)
    net.eval()
    return net


@torch.inference_mode()
def infer(net, dataset, args):
    device = next(net.parameters()).device
    out = []
    if isinstance(dataset, SequenceCache):
        t = _device_tensors(dataset, device)
        for k in range(0, dataset.n, args.batch_size):
            sl = slice(k, k + args.batch_size)
            logits = net(t["seq"][sl], None, t["history"][sl], t["ind"][sl],
                         t["group"][sl], None)
            out.append(logits.softmax(-1).cpu().numpy())
        return np.concatenate(out, axis=0)
    for batch in make_loader(dataset, args):
        if len(batch) == 7:
            seq, lag, fwd, history, ind, group, _ = batch
        else:
            seq, lag, history, ind, group, _ = batch
            fwd = None
        logits = net(seq.to(device), lag.to(device), history.to(device),
                     ind.to(device), group.to(device),
                     None if fwd is None else fwd.to(device))
        out.append(logits.softmax(-1).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.inference_mode()
def infer_full(net, dataset, args):
    """Posterior plus optional short/long regressor outputs."""
    device = next(net.parameters()).device
    has_reg = bool(getattr(net, "regression_heads", False))
    posts, shorts, longs = [], [], []
    if isinstance(dataset, SequenceCache):
        t = _device_tensors(dataset, device)
        n = dataset.n
        for k in range(0, n, args.batch_size):
            sl = slice(k, k + args.batch_size)
            logits, short, long = net.forward_full(
                t["seq"][sl], None, t["history"][sl], t["ind"][sl],
                t["group"][sl], None)
            posts.append(logits.softmax(-1).cpu().numpy())
            if has_reg:
                shorts.append(short.cpu().numpy())
                longs.append(long.cpu().numpy())
        posterior = np.concatenate(posts, axis=0)
        short = np.concatenate(shorts) if shorts else None
        long = np.concatenate(longs) if longs else None
        return posterior, short, long
    for batch in make_loader(dataset, args):
        if len(batch) == 7:
            seq, lag, fwd, history, ind, group, _ = batch
        else:
            seq, lag, history, ind, group, _ = batch
            fwd = None
        logits, short, long = net.forward_full(
            seq.to(device), lag.to(device), history.to(device), ind.to(device),
            group.to(device), None if fwd is None else fwd.to(device))
        posts.append(logits.softmax(-1).cpu().numpy())
        if has_reg:
            shorts.append(short.cpu().numpy())
            longs.append(long.cpu().numpy())
    return (np.concatenate(posts, axis=0),
            np.concatenate(shorts) if shorts else None,
            np.concatenate(longs) if longs else None)


def build_store(ds, raw_cutoff=None):
    if raw_cutoff is not None:
        data = {**ds}
        for k in ("inj", "prod"):
            data[k] = ds[k][ds[k].PROD_DATE <= pd.Timestamp(raw_cutoff)].copy()
        return SignalStore(data)
    return SignalStore(ds)


def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False,
                               default=lambda x: float(x)), encoding="utf-8")


def fit_at_origin(ds, origin, args):
    labels = ds["labels"]
    historical = labels[labels.PROD_DATE <= origin].copy()
    if len(historical) < 500:
        raise ValueError("Not enough labels for chronological training")
    scenes = chronological_scenes(historical, origin, horizon=args.horizon,
                                   stride=args.stride, limit=args.max_rows,
                                   seed=args.seed)
    # Restrict train raw to outer training cutoff, even when future observations
    # for the validation window exist in the downloaded full data.
    train_store = build_store(ds, raw_cutoff=origin)
    forward_days = int(getattr(args, "lookahead", 45))
    train = LagDataset(train_store, historical, scenes, horizon=args.horizon,
                       allow_future_raw=args.bidirectional, norm_cutoff=origin,
                       with_forward_profile=False,
                       lookahead=forward_days, compute_profiles=False)
    print(f"[v3] origin={origin.date()} train scenes={len(train)}, "
          f"bidirectional={args.bidirectional}", flush=True)
    cache = SequenceCache(train, verbose=True)
    model = train_one_model(cache, args)
    norm = train.normalizer
    return model, historical, norm


def validate_at_origin(ds, origin, args):
    label = ds["labels"]
    historic = label[label.PROD_DATE <= origin].copy()
    hold = label[(label.PROD_DATE > origin) &
                 (label.PROD_DATE <= origin + pd.Timedelta(days=args.horizon))].copy()
    if len(hold) < 25:
        raise ValueError("No meaningful validation targets")
    hold["origin"] = origin
    net, historical, norm = fit_at_origin(ds, origin, args)
    # validation inputs may see raw data through origin+H (if enabled);
    # output must remain invariant to raw events after that boundary.
    val_store = build_store(ds, raw_cutoff=origin + pd.Timedelta(days=args.horizon))
    val_data = LagDataset(val_store, historical, hold,
                          horizon=args.horizon, allow_future_raw=args.bidirectional,
                          norm_cutoff=origin,
                          with_forward_profile=False,
                          lookahead=int(getattr(args, "lookahead", 45)),
                          compute_profiles=False)
    # Match normalization to the fit dataset, which observes only <= origin.
    val_data.normalizer = norm
    posterior, short, long = infer_full(net, SequenceCache(val_data), args)
    y = hold.OPTIMAL_LAG_DAYS.to_numpy(dtype=int)
    prior = np.clip((historical.OPTIMAL_LAG_DAYS <= 3).mean(), 0.1, 0.9)
    return y, posterior, short, long, float(prior), hold


def threshold_actions(p_short, pred_short, pred_long, dec):
    """Apply the calibration-selected threshold rule, optionally with the
    regressed long value (dec['use_long_head'])."""
    p = np.asarray(p_short, float)
    s = np.rint(np.asarray(pred_short, float)).clip(0, 3).astype(int)
    if dec.get("use_long_head") and pred_long is not None:
        v = np.clip(np.rint(np.asarray(pred_long, float)), 4, 45).astype(int)
    else:
        v = np.full(len(p), int(dec["long_value"]), dtype=int)
    return np.where(p >= float(dec["threshold"]), s, v).astype(int)


def backtest(ds, args):
    end = ds["labels"].PROD_DATE.max()
    results = []
    selected = None
    target = Path(args.work_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, origin in (("calibration", end-pd.Timedelta(days=2*args.horizon)),
                         ("audit", end-pd.Timedelta(days=args.horizon))):
        y, q, short, long, prior, hold = validate_at_origin(ds, origin, args)
        np.savez_compressed(
            target/f"val_{name}.npz", y=y, posterior=q,
            short=np.asarray([]) if short is None else short,
            long=np.asarray([]) if long is None else long,
            prior=prior,
            group=hold.WELL_GROUP_NAME.to_numpy(),
            date=hold.PROD_DATE.dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
            indicator=hold.PROD_INDICATOR.to_numpy())
        if name == "calibration":
            p_short = q[:, :4].sum(axis=1)
            selected = {"fixed": select_bias(y, q, prior, official_score),
                        "em": select_bias(y, q, prior, official_score,
                                          decision=em_decision)}
            if short is not None:
                from scoring import select_threshold_decision
                selected["threshold"] = select_threshold_decision(
                    y, p_short, short, pred_long=long)
        # report every decoder on every window; audit remains read-only
        for tag, decision in (("fixed", decide), ("em", em_decision)):
            bias = selected[tag]["bias"]
            actions = decision(q, prior_short=prior, bias=bias)
            metrics = official_score(y, actions)
            results.append(dict(window=name, decoder=tag,
                                origin=str(origin.date()), n=len(y),
                                prior_short=prior, bias=bias, **metrics))
            print(f"[v3] {name}:{tag} {metrics}", flush=True)
        if "threshold" in selected and short is not None:
            dec = selected["threshold"]
            actions = threshold_actions(q[:, :4].sum(axis=1), short, long, dec)
            metrics = official_score(y, actions)
            results.append(dict(window=name, decoder="threshold",
                                origin=str(origin.date()), n=len(y),
                                prior_short=prior,
                                bias=dec["long_value"], **metrics))
            print(f"[v3] {name}:threshold {metrics}", flush=True)
    target = Path(args.work_dir)
    target.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(target/"backtest.csv", index=False)
    save_json(target/"decision.json",
              {"primary": args.decision,
               "fixed": selected["fixed"], "em": selected["em"],
               **({"threshold": selected["threshold"]}
                  if "threshold" in selected else {})})
    print("[v3] audit is read-only; NO threshold fitting on audit", flush=True)


def final_train(ds, args):
    origin = ds["labels"].PROD_DATE.max()
    model, historical, norm = fit_at_origin(ds, origin, args)
    work = Path(args.work_dir)
    decision = work/"decision.json"
    bias, decoder = 0.0, "fixed"
    threshold_params = None
    if decision.exists():
        rec = json.loads(decision.read_text(encoding="utf8"))
        if "primary" in rec:
            candidates = {}
            for tag in ("fixed", "em", "threshold"):
                if tag in rec and rec[tag].get("calibration_score") is not None:
                    candidates[tag] = rec[tag]["calibration_score"]
            if args.decision == "auto":
                decoder = max(candidates, key=candidates.get)
            elif args.decision == "threshold" and "threshold" not in candidates:
                decoder = "fixed"
            else:
                decoder = args.decision
            bias = float(rec[decoder]["bias"])
            if decoder == "threshold":
                threshold_params = dict(
                    threshold=float(rec["threshold"]["threshold"]),
                    long_value=int(rec["threshold"]["long_value"]),
                    use_long_head=bool(rec["threshold"].get("use_long_head", False)))
            print(f"[v3] decoder={decoder} bias={bias} candidates={candidates}",
                  flush=True)
        else:
            bias = float(rec["bias"])
    else:
        print("[v3] WARNING no calibration found, using fixed bias=0", flush=True)
    lookahead = int(getattr(args, "lookahead", 45))
    metadata = dict(model_config=dict(dim=args.dim, depth=args.depth,
                                      forward_profile=bool(args.bidirectional),
                                      profiles_in_model=True,
                                      lookahead=lookahead,
                                      patches=(96 + lookahead) // 8,
                                      regression_heads=bool(getattr(args, "reg_heads", True))),
                    origin=str(origin.date()), horizon=args.horizon,
                    bidirectional=bool(args.bidirectional),
                    forward_days=lookahead,
                    prior_short=float((historical.OPTIMAL_LAG_DAYS<=3).mean()),
                    bias=bias, decoder=decoder, seed=args.seed,
                    threshold=threshold_params,
                    reg_heads=bool(getattr(args, "reg_heads", True)),
                    norm_mu=norm[0].tolist(), norm_scale=norm[1].tolist())
    path = work/"models"/"v3.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=model.cpu().state_dict(), meta=metadata), path)
    save_json(work/"model_manifest.json", metadata)
    print(f"[v3] model saved: {path}", flush=True)


def predict_with_checkpoint(data_dir, checkpoint, output, batch_size=256,
                            workers=0, cpu=False):
    ds = read_dataset(data_dir, need_test=True)
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError("Unable to load certified V3 checkpoint") from exc
    meta = saved["meta"]
    origin = pd.Timestamp(meta["origin"])
    if origin != ds["labels"].PROD_DATE.max():
        raise ValueError("Model training cutoff does not match dataset")
    template = ds["target_raw"].copy()
    q = template.copy()
    q["PROD_DATE"] = pd.to_datetime(q.PROD_DATE).dt.normalize()
    if (q.PROD_DATE <= origin).any():
        raise ValueError("Test contains target date at/before training cutoff")
    if (q.PROD_DATE > origin + pd.Timedelta(days=meta["horizon"])).any():
        raise ValueError("Test targets exceed trained forecast horizon")
    q["origin"] = origin
    store = build_store(ds, raw_cutoff=origin+pd.Timedelta(days=meta["horizon"]))
    cfg = dict(meta["model_config"])
    if "profiles_in_model" not in cfg:  # legacy checkpoint compatibility
        cfg["profiles_in_model"] = False
        cfg.setdefault("lookahead", 32)
        cfg.setdefault("patches", 16)
    lookahead = int(cfg.get("lookahead", meta.get("forward_days", 45)))
    profiles_in_model = bool(cfg["profiles_in_model"])
    dataset = LagDataset(store, ds["labels"], q, horizon=meta["horizon"],
                         allow_future_raw=meta["bidirectional"],
                         norm_cutoff=origin,
                         with_forward_profile=bool(meta["bidirectional"]),
                         forward=lookahead,
                         lookahead=lookahead,
                         compute_profiles=not profiles_in_model)
    dataset.normalizer = (np.asarray(meta["norm_mu"], np.float32),
                          np.asarray(meta["norm_scale"], np.float32))
    opts = argparse.Namespace(batch_size=batch_size, workers=workers)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    net = DualStreamLagTransformer(**cfg).to(device)
    net.load_state_dict(saved["weights"], strict=True)
    net.eval()
    posterior, short, long = (infer_full(net, SequenceCache(dataset), opts)
                              if profiles_in_model
                              else infer_full(net, dataset, opts))
    decoder = meta.get("decoder", "fixed")
    if decoder == "threshold" and short is not None:
        tp = meta.get("threshold") or {}
        if tp.get("use_long_head"):
            values = threshold_actions(posterior[:, :4].sum(axis=1), short,
                                       long, tp)
        else:
            values = threshold_decision(posterior[:, :4].sum(axis=1), short,
                                        tp.get("threshold", 0.35),
                                        tp.get("long_value", 6))
    elif decoder == "em":
        values = decide_em(posterior, meta["prior_short"], meta["bias"])[0]
    else:
        values = decide(posterior, meta["prior_short"], meta["bias"])
    if len(values) != len(template) or len(values) != 11020:
        raise ValueError(f"Expected 11020 test targets, got {len(values)}")
    template["OPTIMAL_LAG_DAYS"] = values.astype(int)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    print(f"[v3] wrote {len(template)} predictions to {path}", flush=True)
    return path


def package(args):
    work = Path(args.work_dir)
    root = Path(__file__).resolve().parents[1]
    model_path = work/"models"/"v3.pt"
    result_path = work/"submission"/"test_optimal_lag_days.csv"
    if not model_path.exists() or not result_path.exists():
        raise FileNotFoundError("Train + predict before packaging")
    with zipfile.ZipFile(result_path.parent/"result.zip", "w",
                         compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(result_path, arcname="test_optimal_lag_days.csv")
    with zipfile.ZipFile(result_path.parent/"submission_code.zip", "w",
                         compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(root/"v3"/"entrypoint.py", arcname="predict.py")
        for name in ("features.py", "scoring.py", "requirements.txt", "requirements-v3.txt"):
            archive.write(root/name, arcname=name)
        for name in ("__init__.py", "data.py", "model.py", "decoder.py",
                     "train.py"):
            archive.write(root/"v3"/name, arcname="v3/"+name)
        archive.write(model_path, arcname="models/v3.pt")
    print("[v3] reproducible archives under", result_path.parent, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["backtest", "train", "predict", "pack"])
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="./runs_v3")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--stride", type=int, default=21)
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--lookahead", type=int, default=45,
                    help="Days of provided raw observations after the target "
                         "visible in the sequence and forward lag profile")
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bidirectional", action="store_true",
                    help="Use known future RAW observations through origin+H; only if contest permits")
    ap.add_argument("--decision", choices=["auto", "fixed", "em", "threshold"],
                    default="auto",
                    help="auto picks the best calibration score among fixed-prior, self-consistent EM and threshold decoders")
    ap.add_argument("--reg-heads", action="store_true", default=True,
                    help="train short/long L1 regressors with the posterior (default)")
    ap.add_argument("--no-reg-heads", action="store_false", dest="reg_heads")
    args = ap.parse_args()
    if args.action == "pack":
        return package(args)
    if args.action == "predict":
        return predict_with_checkpoint(args.data_dir,
             Path(args.work_dir)/"models"/"v3.pt",
             Path(args.work_dir)/"submission"/"test_optimal_lag_days.csv",
             args.batch_size, args.workers, args.cpu)
    ds = read_dataset(args.data_dir, need_test=True)
    if args.action == "backtest":
        backtest(ds, args)
    else:
        final_train(ds, args)


if __name__ == "__main__":
    main()
