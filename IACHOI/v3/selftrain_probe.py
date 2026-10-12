"""Single-level nested self-training probe (no audit-based selection).

The original probe selected alpha/rounds by maximizing the audit score, which
invalidated the audit window as an independent evaluation. This rewrite:

1. materializes an *inner* window strictly before the audit origin and selects
   (alpha, rounds, threshold, long value) on that inner window only;
2. trains the chosen configuration up to the audit origin, self-trains on the
   unlabeled audit window and reports the audit score exactly once.

Superseded by the full rolling protocol in ``v3.nested_backtest``; kept as a
quick single-window probe. Any audit number produced here is labeled
``exploratory`` because earlier rounds of this project used the audit window
for model development.

Usage:
    python -m v3.selftrain_probe --data-dir ./data \
        --work-dir ./runs_v3_probe --out ./runs_v3_probe/probe.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import official_score, select_threshold_decision
from v3 import pipeline

CONFIGS = [dict(alpha=a, rounds=r, pseudo_thr=0.40)
           for a, r in ((0.0, 0), (0.1, 1), (0.1, 2), (0.3, 1), (0.3, 2))]


def config_key(cfg):
    if cfg["alpha"] <= 0 or cfg["rounds"] <= 0:
        return "a0_r0"
    return f"a{cfg['alpha']}_r{cfg['rounds']}_p{cfg['pseudo_thr']}"


def run(args):
    ds = pipeline.load_dataset(args.data_dir, need_test=False)
    end = ds["labels"].PROD_DATE.max()
    audit_origin = pd.Timestamp(args.audit_origin) if args.audit_origin \
        else end - pd.Timedelta(days=args.horizon)
    inner_origin = pd.Timestamp(args.inner_origin) if args.inner_origin \
        else audit_origin - pd.Timedelta(days=args.horizon)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    inner = pipeline.build_fold(args.data_dir, "inner", inner_origin,
                                horizon=args.horizon,
                                max_rows=args.max_rows)
    audit = pipeline.build_fold(args.data_dir, "audit", audit_origin,
                                horizon=args.horizon,
                                max_rows=args.max_rows)
    print(f"[probe] inner={inner.origin.date()} "
          f"({len(inner.xt)} train / {len(inner.xw)} window) "
          f"audit={audit.origin.date()} ({len(audit.xw)} window)")

    # --- inner selection (labels strictly before the audit window) ----------
    best_key, best_score, inner_rows = None, -np.inf, []
    for cfg in CONFIGS:
        pred = pipeline.fit_predict_window(
            inner.xt, inner.yt, inner.xw, cfg, seeds=tuple(args.seeds),
            trees=args.trees, depth=args.depth, device=args.device,
            max_bin=args.max_bin, threads=args.threads)
        dec = select_threshold_decision(inner.yw, pred["p"], pred["s"],
                                        pred["l"])
        values = np.where(pred["p"] >= dec["threshold"],
                          np.rint(pred["s"]).clip(0, 3).astype(int),
                          dec["long_value"]).astype(int)
        met = official_score(inner.yw, values)
        inner_rows.append(dict(config=config_key(cfg), inner_score=met["score"],
                               inner_acc=met["segment_accuracy"],
                               threshold=dec["threshold"],
                               long_value=dec["long_value"]))
        print(f"[probe] inner {config_key(cfg):18s} "
              f"score={met['score']:.2f} acc={met['segment_accuracy']:.4f}")
        if met["score"] > best_score + 1e-9:
            best_key, best_score = config_key(cfg), met["score"]
    best_cfg = next(c for c in CONFIGS if config_key(c) == best_key)
    best_dec = next(r for r in inner_rows if r["config"] == best_key)
    print(f"[probe] selected on inner: {best_key} score={best_score:.2f}")

    # --- audit window: one read-only evaluation -----------------------------
    pred = pipeline.fit_predict_window(
        audit.xt, audit.yt, audit.xw, best_cfg, seeds=tuple(args.seeds),
        trees=args.trees, depth=args.depth, device=args.device,
        max_bin=args.max_bin, threads=args.threads)
    values = np.where(pred["p"] >= best_dec["threshold"],
                      np.rint(pred["s"]).clip(0, 3).astype(int),
                      best_dec["long_value"]).astype(int)
    met = official_score(audit.yw, values)
    print(f"[probe] audit(exploratory, read-only) score={met['score']:.2f} "
          f"acc={met['segment_accuracy']:.4f} "
          f"mae=({met['short_mae']:.2f},{met['long_mae']:.2f})")
    report = dict(
        exploratory=True,
        note="audit labels were used for model development in earlier rounds; "
             "this probe selects only on the inner window but the audit score "
             "is not a clean independent estimate",
        inner_origin=str(inner.origin.date()),
        audit_origin=str(audit.origin.date()),
        selection=dict(config=best_key, threshold=best_dec["threshold"],
                       long_value=best_dec["long_value"],
                       inner_score=best_score),
        inner_candidates=inner_rows,
        audit=dict(score=met["score"], segment_accuracy=met["segment_accuracy"],
                   short_mae=met["short_mae"], long_mae=met["long_mae"]),
    )
    out = Path(args.out) if args.out else work / "probe.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=float), encoding="utf8")
    print("[probe] wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="./runs_v3_probe")
    ap.add_argument("--out", default=None)
    ap.add_argument("--audit-origin", default=None)
    ap.add_argument("--inner-origin", default=None)
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--max-bin", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
