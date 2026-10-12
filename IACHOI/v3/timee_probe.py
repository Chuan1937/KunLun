"""Phase 2b: TimEE in-context classification probe (run in .venv-mantis).

TimEE (arXiv 2607.07500, ``timee-ts``) classifies query series in one forward
pass given a labeled support set. We build the support set from pre-origin
labeled scenes only (stratified binary sample: short vs long) and classify the
window scenes; the decision short/long heads are borrowed from the GBDT
a0_r0 stage (documented), so the candidate plugs into the standard nested
evaluation. Binary first, as required; 46-class one-vs-rest is out of scope.

Usage:
    .venv-mantis/bin/python -m v3.timee_probe --data-dir ./data \\
        --work-dir runs_v3_nested/timee --support 128
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v3 import pipeline
from v3.data import LagDataset, SequenceCache

VALUE_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8]


def build_sequences(data_dir, name, origin, args):
    fold = pipeline.build_fold(data_dir, name, origin, horizon=args.horizon,
                               with_v2=False, max_rows=args.max_rows)
    train_ds = LagDataset(fold.store_train, fold.labels, fold.qtrain,
                          horizon=args.horizon, lookahead=0,
                          norm_cutoff=fold.origin, compute_profiles=False)
    window_ds = LagDataset(fold.store_window, fold.labels, fold.qwindow,
                           horizon=args.horizon, lookahead=0,
                           norm_cutoff=fold.origin, compute_profiles=False)
    train_cache = SequenceCache(train_ds)
    window_cache = SequenceCache(window_ds)
    return (train_cache.seq, window_cache.seq, fold.yt.astype(int),
            fold.yw.astype(int), fold.qwindow)


def stratified_support(y, size, seed=42):
    rng = np.random.default_rng(seed)
    short = np.flatnonzero(y <= 3)
    long_ = np.flatnonzero(y >= 4)
    n_short = min(len(short), size // 2)
    n_long = min(len(long_), size - n_short)
    idx = np.concatenate([rng.choice(short, n_short, replace=False),
                          rng.choice(long_, n_long, replace=False)])
    rng.shuffle(idx)
    return idx


def run_fold(data_dir, name, origin, args, log):
    from timee import TimeeClassifier
    work = Path(args.work_dir)
    t0 = time.time()
    train_seq, window_seq, yt, yw, qwindow = build_sequences(
        data_dir, name, origin, args)
    log(f"[timee:{name}] sequences: train {train_seq.shape} "
        f"window {window_seq.shape} ({time.time() - t0:.0f}s)")
    sup_idx = stratified_support(yt, args.support)
    y_sup = (yt[sup_idx] <= 3).astype(int)
    clf = TimeeClassifier.from_pretrained(args.model_dir,
                                          device=args.device,
                                          use_ensemble=not args.no_ensemble)
    xg = np.load(Path(args.xgb_dir) / f"ckpt_{name}.npz", allow_pickle=False)
    s_head = xg["cfg|a0_r0|s"]
    l_head = xg["cfg|a0_r0|l"]
    ckpt_path = work / f"timemoe_ckpt_{name}.npz"
    arrays = {}
    if ckpt_path.exists():
        existing = np.load(ckpt_path, allow_pickle=True)
        arrays = {k: existing[k] for k in existing.files}
    else:
        meta = dict(group=qwindow.WELL_GROUP_NAME.to_numpy(),
                    indicator=qwindow.PROD_INDICATOR.to_numpy(),
                    date=qwindow.PROD_DATE.dt.strftime("%Y-%m-%d").to_numpy())
        arrays = dict(y=yw,
                      meta_indicator=np.asarray(
                          meta["indicator"]).astype(str),
                      meta_group=np.asarray(meta["group"]).astype(str),
                      meta_date=np.asarray(meta["date"]).astype(str))
    variants = {"timee-all": list(range(train_seq.shape[2])),
                "timee-val": VALUE_CHANNELS}
    infos = []
    for cfg, chans in variants.items():
        t1 = time.time()
        x_sup = np.ascontiguousarray(
            train_seq[sup_idx][:, :, chans].transpose(0, 2, 1),
            dtype=np.float32)
        n_q = (args.query_limit if args.query_limit > 0
               else len(window_seq))
        chunk = args.chunk if args.chunk > 0 else n_q
        probs_all = []
        for start in range(0, n_q, chunk):
            x_test = np.ascontiguousarray(
                window_seq[start:start + chunk][:, :, chans]
                .transpose(0, 2, 1), dtype=np.float32)
            _, probs = clf.predict(x_sup, y_sup, x_test)
            probs_all.append(np.asarray(probs))
        probs = np.concatenate(probs_all, axis=0)
        p = np.clip(probs[:, 1], 0.001, 0.999)
        if n_q < len(window_seq):
            p = np.pad(p, (0, len(window_seq) - n_q), mode="edge")
        for tag, arr in (("p", p), ("s", s_head), ("l", l_head)):
            arrays[f"cfg|{cfg}|{tag}"] = arr
        infos.append(dict(config=cfg, channels=len(chans),
                          predict_s=round(time.time() - t1, 1)))
        log(f"[timee:{name}] {cfg} done ({time.time() - t1:.0f}s)")
    np.savez_compressed(ckpt_path, **arrays)
    meta_out = dict(name=name, origin=str(pd.Timestamp(origin).date()),
                    support=int(len(sup_idx)), support_short=int(
                        y_sup.sum()), n_window=int(len(yw)),
                    variants=infos, model=args.model_dir,
                    runtime_s=round(time.time() - t0, 1))
    (work / f"timee_{name}.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[timee:{name}] saved ({time.time() - t0:.0f}s)")
    return meta_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="runs_v3_nested/timee")
    ap.add_argument("--model-dir", default="runs_v3_nested/models/timee")
    ap.add_argument("--xgb-dir", default="runs_v3_nested/full")
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--support", type=int, default=128)
    ap.add_argument("--query-limit", type=int, default=0,
                    help="smoke-test cap on window queries (0 = all)")
    ap.add_argument("--chunk", type=int, default=2000,
                    help="queries per predict call (0 = single call)")
    ap.add_argument("--no-ensemble", action="store_true",
                    help="disable the 4-member preprocessing ensemble")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "timee_probe.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    metas = []
    for part in args.folds.split(","):
        name, _, origin = part.partition(":")
        metas.append(run_fold(args.data_dir, name.strip(), origin.strip(),
                              args, log))
    (work / "timee_meta.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
    print("[timee] folds done:", [m["name"] for m in metas])


if __name__ == "__main__":
    main()
