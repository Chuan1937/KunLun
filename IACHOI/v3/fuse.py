"""Fuse saved validation predictions from several models.

Loads ``val_{window}.npz`` (transformer backtests) and
``scan_preds_{window}.npz`` (scan GBDT) from several work dirs, aligns rows by
(group, date, indicator), and evaluates fusion rules with parameters selected
on calibration only. Audit stays read-only. No test labels are involved.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import official_score, threshold_decision, select_threshold_decision
from v3.decoder import decide, select_bias


def load_predictions(work_dir, window):
    work = Path(work_dir)
    for name in (f"val_{window}.npz", f"scan_preds_{window}.npz"):
        path = work / name
        if path.exists():
            z = np.load(path, allow_pickle=True)
            out = {k: z[k] for k in z.files}
            if "pred_short" not in out and "short" in out:
                out["pred_short"] = out["short"]
            if "pred_long" not in out and "long" in out:
                out["pred_long"] = out["long"]
            if "p_short" not in out:
                out["p_short"] = out["posterior"][:, :4].sum(axis=1)
            if "pred_short" not in out or out["pred_short"].size == 0:
                out["pred_short"] = np.full(len(out["y"]), 1.5)
            return out
    raise FileNotFoundError(f"no predictions in {work_dir} for {window}")


def keys_of(pred):
    return [f"{g}|{d}|{i}" for g, d, i in
            zip(pred["group"], pred["date"], pred["indicator"])]


def align_to(base, other):
    if "group" not in other:
        if not np.array_equal(np.asarray(base["y"]), np.asarray(other["y"])):
            raise ValueError("keyless source has a different row order")
        return np.arange(len(base["y"]))
    idx = {k: i for i, k in enumerate(keys_of(base))}
    if len(idx) != len(base["y"]):
        raise ValueError("duplicate keys in base predictions")
    return np.array([idx[k] for k in keys_of(other)], dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dirs", nargs="+", required=True)
    ap.add_argument("--out", default="./runs_v3_agent/reports/fusion.csv")
    args = ap.parse_args()

    state = {}
    results = []
    for window in ("calibration", "audit"):
        sources = []
        for wd in args.work_dirs:
            try:
                sources.append((Path(wd).name, load_predictions(wd, window)))
            except FileNotFoundError as exc:
                print("[fuse] skip", exc)
        if len(sources) < 2:
            raise ValueError("need at least two prediction sources")
        keyed = [s for s in sources if "group" in s[1]]
        if keyed:
            sources.remove(keyed[0])
            sources.insert(0, keyed[0])
        base = sources[0][1]
        y = base["y"].astype(int)

        def metric(actions, rule, **params):
            m = official_score(y, actions)
            results.append(dict(window=window, rule=rule, **params, **m))
            print(f"[fuse] {window:12s} {rule:28s} score={m['score']:.3f} "
                  f"acc={m['segment_accuracy']:.3f}", flush=True)

        # individual sources as references (threshold decision)
        for name, p in sources:
            order = align_to(base, p)
            p_short = np.asarray(p["p_short"], float)[order]
            short = np.asarray(p["pred_short"], float)[order]
            key = f"{name}:threshold"
            if window == "calibration":
                state[key] = select_threshold_decision(y, p_short, short)
            dec = state[key]
            metric(threshold_decision(p_short, short, dec["threshold"],
                                      dec["long_value"]),
                   key, threshold=dec["threshold"], long_value=dec["long_value"])

        # fusion 1: averaged short probability + averaged short regressor
        p_avg = np.mean([np.asarray(p["p_short"], float)[align_to(base, p)]
                         for _, p in sources], axis=0)
        s_avg = np.mean([np.asarray(p["pred_short"], float)[align_to(base, p)]
                         for _, p in sources], axis=0)
        key = "fuse:threshold"
        if window == "calibration":
            state[key] = select_threshold_decision(y, p_avg, s_avg)
        dec = state[key]
        metric(threshold_decision(p_avg, s_avg, dec["threshold"],
                                  dec["long_value"]),
               key, threshold=dec["threshold"], long_value=dec["long_value"])

        # fusion 2: averaged posterior + expected-utility decision
        post_avg = np.mean([np.asarray(p["posterior"], float)[align_to(base, p)]
                            for _, p in sources], axis=0)
        prior = float(np.clip(post_avg[:, :4].sum(axis=1).mean(), 0.1, 0.9))
        key = "fuse:posterior"
        if window == "calibration":
            state[key] = select_bias(y, post_avg, prior, official_score)
        sel = state[key]
        metric(decide(post_avg, prior_short=prior, bias=sel["bias"]),
               key, bias=sel["bias"], prior=prior)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out, index=False)
    print("[fuse] saved", out)


if __name__ == "__main__":
    main()
