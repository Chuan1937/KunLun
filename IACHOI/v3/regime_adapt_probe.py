"""R13 P0.5: new-label emphasis XGB (negative-transfer diagnosis).

Same features, trees, seeds and decision rule for every regime; only the
training-row selection / weighting changes:

    all          every training row <= origin (baseline)
    dense_only   target date >= 2026-01-01 only (the 2026 regime)
    w3_2026      2026 rows weighted 3x
    w10_2026     2026 rows weighted 10x
    hl30 / hl60  exponential recency weights, half-life 30 / 60 days

Evaluation is the exact 6655-row A-like window (origin 2026-01-13) with the
frozen rule (threshold 0.40, long 4); the frozen reference heads are loaded
on the same rows.  The pre-registered R13 gate: a new-label-emphasis regime
must reach >= frozen GBDT + 3 official points AND >= +4pp 15-46d (mid/late)
segment accuracy, otherwise R13 stops.

Usage:
    .venv/bin/python -m v3.regime_adapt_probe --data-dir ./data \\
        --out v3/results/r13_adapt.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import official_score, threshold_decision
from v3 import pipeline
from v3.dense_regime_backtest import _unique_columns
from v3.quantized_program_search import load_same_row_baselines
from v3.scan import fit_xgb_heads, predict_xgb_heads

ORIGIN = "2026-01-13"
DENSE_START = "2026-01-01"
FROZEN = dict(threshold=0.40, long_value=4)
HEAD = dict(trees=400, depth=5, device="cuda", max_bin=256, threads=8)
SEEDS = (42, 52, 62)
LEAD_BUCKETS = ((1, 7), (8, 14), (15, 21), (22, 30), (31, 46), (15, 46))
REFERENCE = dict(gbdt=62.2727, tm=62.4822, mantis=62.883,
                 jointrank=61.2717)


def _log(msg):
    print(msg, flush=True)


def _r(v, d=4):
    return None if v is None else round(float(v), d)


def _strict(obj):
    if isinstance(obj, dict):
        return {k: _strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def metrics(y, p, s, dates, origin):
    values = threshold_decision(p, s, FROZEN["threshold"],
                                FROZEN["long_value"])
    met = official_score(y, values)
    leads = (pd.Series(pd.to_datetime(np.asarray(dates)))
             - pd.Timestamp(origin)).dt.days.to_numpy()
    per_lead = {}
    for lo, hi in LEAD_BUCKETS:
        m = (leads >= lo) & (leads <= hi)
        if m.any():
            per_lead[f"{lo}-{hi}d"] = _r(np.mean((values[m] <= 3)
                                                 == (y[m] <= 3)))
    return dict(score=_r(met["score"]),
                segment_accuracy=_r(met["segment_accuracy"]),
                short_mae=_r(met["short_mae"]),
                long_mae=_r(met["long_mae"]), per_lead_acc=per_lead)


def regime_weights(qtrain, regime):
    """Row weights for a regime (None -> unweighted)."""
    dates = pd.to_datetime(qtrain.PROD_DATE)
    dense = (dates >= DENSE_START).to_numpy()
    if regime == "all":
        return None
    if regime == "dense_only":
        return dense.astype(float)
    if regime == "w3_2026":
        return np.where(dense, 3.0, 1.0)
    if regime == "w10_2026":
        return np.where(dense, 10.0, 1.0)
    if regime in ("hl30", "hl60"):
        hl = 30.0 if regime == "hl30" else 60.0
        age = (pd.Timestamp(ORIGIN) - dates).dt.days.to_numpy(float)
        return 0.5 ** (age / hl)
    raise ValueError(regime)


def bootstrap_delta(y, p_a, s_a, p_b, s_b, dates, origin, draws=300,
                    seed=5):
    rng = np.random.default_rng(seed)
    va = threshold_decision(p_a, s_a, FROZEN["threshold"],
                            FROZEN["long_value"])
    vb = threshold_decision(p_b, s_b, FROZEN["threshold"],
                            FROZEN["long_value"])
    d = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), size=len(y))
        d.append(official_score(y[idx], va[idx])["score"]
                 - official_score(y[idx], vb[idx])["score"])
    return dict(mean=_r(np.mean(d)),
                ci=[_r(np.percentile(d, 2.5)),
                    _r(np.percentile(d, 97.5))], draws=draws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="v3/results/r13_adapt.json")
    ap.add_argument("--regimes", default="all,dense_only,w3_2026,w10_2026,"
                                         "hl30,hl60")
    ap.add_argument("--seeds", default="42,52,62")
    args = ap.parse_args()
    t0 = time.time()
    seeds = tuple(int(s) for s in args.seeds.split(","))
    ds_dir = args.data_dir
    from features import read_dataset
    ds = read_dataset(ds_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["PROD_DATE"] = pd.to_datetime(labels.PROD_DATE).dt.normalize()
    horizon = 46
    fold = pipeline.build_fold(ds_dir, f"D_{ORIGIN}", ORIGIN,
                               horizon=horizon, with_v2=True,
                               max_rows=70000)
    xt = _unique_columns(fold.xt)
    xw = _unique_columns(fold.xw)
    yt = np.asarray(fold.yt, int)
    yw = np.asarray(fold.yw, int)
    qtrain = fold.qtrain
    qwindow = fold.qwindow
    _log(f"[r13] fold {ORIGIN}: xt={xt.shape} xw={xw.shape}")
    report = dict(date=pd.Timestamp.now().strftime("%F %T"), args=vars(args),
                  reference=REFERENCE,
                  note=("same features/trees/seeds/threshold for every "
                        "regime; evaluation window is the exact 6655-row "
                        "A-like template"))
    results = {}
    preds = {}
    for regime in (r.strip() for r in args.regimes.split(",")):
        w = regime_weights(qtrain, regime)
        t_r = time.time()
        bundles = [fit_xgb_heads(xt, yt, trees=HEAD["trees"],
                                 threads=HEAD["threads"], seed=s,
                                 device=HEAD["device"], depth=HEAD["depth"],
                                 sample_weight=w, max_bin=HEAD["max_bin"])
                   for s in seeds]
        ps, ss = [], []
        for b in bundles:
            p, sv, _ = predict_xgb_heads(b, xw)
            ps.append(p)
            ss.append(sv)
        pred = dict(p=np.clip(np.mean(ps, axis=0), 0.001, 0.999),
                    s=np.clip(np.mean(ss, axis=0), 0, 3),
                    runtime_s=round(time.time() - t_r, 1),
                    n_train=int(np.sum(w != 0) if w is not None else len(yt)))
        preds[regime] = pred
        results[regime] = metrics(yw, pred["p"], pred["s"],
                                  qwindow.PROD_DATE, ORIGIN)
        results[regime]["runtime_s"] = pred["runtime_s"]
        results[regime]["n_train"] = pred["n_train"]
        _log(f"[r13] {regime}: score={results[regime]['score']} "
             f"acc={results[regime]['segment_accuracy']} "
             f"15-46d={results[regime]['per_lead_acc'].get('15-46d')} "
             f"({pred['runtime_s']}s)")
    # frozen heads on the same rows + bootstrap vs the all baseline
    keys = list(zip(qwindow.WELL_GROUP_NAME, qwindow.PROD_INDICATOR,
                    qwindow.PROD_DATE))
    same_row = load_same_row_baselines(labels, "./runs_v3_nested/dense",
                                       ORIGIN, "2026-02-28", keys)
    if "all" in preds:
        for regime in results:
            if regime == "all":
                continue
            results[regime]["bootstrap_vs_all"] = bootstrap_delta(
                yw, preds[regime]["p"], preds[regime]["s"],
                preds["all"]["p"], preds["all"]["s"], qwindow.PROD_DATE,
                ORIGIN)
    report["regimes"] = results
    report["same_row_frozen"] = {
        k: v.get("score") for k, v in same_row.items()
        if isinstance(v, dict)}
    # pre-registered gate
    gate = dict(go=False, threshold=None, reasons=[])
    base15 = None
    if "all" in results:
        base15 = results["all"]["per_lead_acc"].get("15-46d")
    best = None
    for regime, m in results.items():
        if regime == "all":
            continue
        acc15 = m["per_lead_acc"].get("15-46d")
        if m["score"] is None or acc15 is None or base15 is None:
            continue
        gain = m["score"] - REFERENCE["gbdt"]
        acc_gain = acc15 - base15
        cand = dict(regime=regime, score=m["score"], gain_vs_gbdt=_r(gain),
                    acc15=acc15, acc15_gain_vs_all=_r(acc_gain))
        if best is None or cand["gain_vs_gbdt"] > best["gain_vs_gbdt"]:
            best = cand
    if best:
        ok = (best["gain_vs_gbdt"] >= 3.0
              and best["acc15_gain_vs_all"] >= 0.04)
        reasons = []
        if not ok:
            reasons.append(
                f"best {best['regime']}: gain_vs_gbdt "
                f"{best['gain_vs_gbdt']} (need >= +3), 15-46d acc gain "
                f"{best['acc15_gain_vs_all']} (need >= +0.04)")
        gate = dict(go=bool(ok), best=best, threshold=3.0,
                    acc_threshold=0.04, reasons=reasons)
    report["gate"] = gate
    report["runtime_s"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_strict(report), indent=2, ensure_ascii=False,
                      allow_nan=False)
    out.write_text(text, encoding="utf8")
    json.loads(text)
    _log(f"[r13-p0.5] wrote {args.out} ({report['runtime_s']}s) gate={gate}")
    _render_md(report, out.with_suffix(".md"))


def _render_md(report, path):
    lines = ["# R13 P0.5 新标签强调型 XGB（负迁移诊断）", "",
             f"- 运行 {report['runtime_s']}s（GPU 单卡 4060）",
             f"- 冻结参照（同行）：{report['same_row_frozen']}", "",
             "| regime | n_train | score | acc | sMAE | 1-7d | 15-46d | "
             "Δ vs all |", "|---|---|---|---|---|---|---|---|"]
    for regime, m in report["regimes"].items():
        b = m.get("bootstrap_vs_all", {})
        lines.append(
            f"| {regime} | {m.get('n_train')} | {m['score']} | "
            f"{m['segment_accuracy']} | {m['short_mae']} | "
            f"{m['per_lead_acc'].get('1-7d')} | "
            f"{m['per_lead_acc'].get('15-46d')} | {b.get('mean')} "
            f"{b.get('ci')} |")
    g = report["gate"]
    lines += ["", f"- P0.5 门槛：GO = **{g['go']}**；{g.get('best')}；"
              f"理由 {g.get('reasons')}", ""]
    path.write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
