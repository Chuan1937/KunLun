"""R8 P0: dense-regime A-like backtest (``dense_regime_backtest``).

The official A board evaluates 2026-03-01..04-15 (46 days) with the model
trained through 2026-02-28. The only dense-label regime is 2026-01/02
(~31 groups x 5 indicators x ~53 label days), so this probe simulates the
same task *inside* the dense regime: train strictly on labels <= origin,
predict the remaining dense labels up to 2026-02-28 (32-46 days).

Primary origin: 2026-01-13 (exactly 46 days to 2026-02-28). The other
origins (01-10/17/20/24/27) overlap and are robustness diagnostics only -
they are NOT independent outer folds and must not be reported as such.

Baselines, all as-of-origin (future labels never enter inputs):
    persistence   last label <= origin per (group, indicator)
    mode30        mode of the last 30 days of labels
    agew30        age-weighted (exp, 10d) rounded mean of the last 30 days
    gbdt          R4 three-head XGBoost (a0.3/r2) with inverse-duplication
                  weights on (group, indicator, target_date)
    tm / mantis   frozen-FM heads for the primary origin (optional; the
                  feature npz files must be extracted first)
    jointrank     0.5 gbdt + 0.25 tm + 0.25 mantis rank blend (optional)

Reported per origin/baseline: rows, short rate, official score, segment
accuracy, short/long MAE, per-lead segment accuracy buckets and the
per-indicator breakdown. Any oracle-threshold entry is marked ``oracle``
and is diagnostic-only.

Usage:
    .venv/bin/python -m v3.dense_regime_backtest --data-dir ./data \\
        --out runs_v3_nested/dense --baselines persistence,mode30,agew30,gbdt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import read_dataset
from scoring import official_score, threshold_decision
from v3 import pipeline
from v3.scan import fit_xgb_heads, predict_xgb_heads
from v3.scan_final import rank_blend_multi

DENSE_END = "2026-02-28"
PRIMARY = "2026-01-13"
ROBUST_ORIGINS = ("2026-01-10", "2026-01-17", "2026-01-20", "2026-01-24",
                  "2026-01-27")
MAX_LEAD = 46
LEAD_BUCKETS = ((1, 7), (8, 14), (15, 21), (22, 30), (31, 46))
SELF_TRAIN = dict(alpha=0.3, rounds=2, pseudo_thr=0.40)
HEAD_KWARGS = dict(seeds=(42, 52, 62), trees=400, depth=5, device="cuda",
                   max_bin=256, threads=8)
FROZEN_RULE = dict(threshold=0.40, long_value=4, use_long_head=False)


def window_for(labels, origin):
    o = pd.Timestamp(origin)
    end = min(o + pd.Timedelta(days=MAX_LEAD), pd.Timestamp(DENSE_END))
    w = labels[(labels.PROD_DATE > o) & (labels.PROD_DATE <= end)].copy()
    w["origin"] = o
    return w


def persistence_values(labels, origin, window):
    past = labels[labels.PROD_DATE <= pd.Timestamp(origin)].sort_values(
        "PROD_DATE")
    last = past.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"
                         ]).OPTIMAL_LAG_DAYS.last()
    idx = pd.MultiIndex.from_arrays(
        [window.WELL_GROUP_NAME, window.PROD_INDICATOR])
    vals = last.reindex(idx).to_numpy(dtype=float)
    return np.where(np.isfinite(vals), vals, 2.0)


def _recent_labels(labels, origin, days):
    o = pd.Timestamp(origin)
    return labels[(labels.PROD_DATE <= o)
                  & (labels.PROD_DATE > o - pd.Timedelta(days=days))]


def mode30_values(labels, origin, window, days=30):
    past = _recent_labels(labels, origin, days)
    mode = past.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"
                         ]).OPTIMAL_LAG_DAYS.agg(
        lambda s: float(s.mode().iloc[0]) if len(s) else np.nan)
    idx = pd.MultiIndex.from_arrays(
        [window.WELL_GROUP_NAME, window.PROD_INDICATOR])
    vals = mode.reindex(idx).to_numpy(dtype=float)
    return np.where(np.isfinite(vals), vals, 2.0)


def agew30_values(labels, origin, window, days=30, tau=10.0):
    o = pd.Timestamp(origin)
    past = _recent_labels(labels, origin, days)
    out = {}
    for (g, m), part in past.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        age = (o - part.PROD_DATE).dt.days.to_numpy(dtype=float)
        w = np.exp(-age / tau)
        out[(g, m)] = float(np.round((part.OPTIMAL_LAG_DAYS.to_numpy(float)
                                      * w).sum() / w.sum()))
    vals = np.array([out.get((g, m), np.nan)
                     for g, m in zip(window.WELL_GROUP_NAME,
                                     window.PROD_INDICATOR)], dtype=float)
    return np.where(np.isfinite(vals), vals, 2.0)


def _unique_columns(frame):
    seen, cols = {}, []
    for c in frame.columns:
        if c in seen:
            seen[c] += 1
            cols.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 1
            cols.append(c)
    out = frame.copy()
    out.columns = cols
    return out


def gbdt_fold(data_dir, name, origin, horizon, log):
    """R4 three-head GBDT at a simulated origin (inverse-dup weights)."""
    fold = pipeline.build_fold(data_dir, name, origin, horizon=horizon,
                               with_v2=True, max_rows=70000)
    xt = _unique_columns(fold.xt)
    xw = _unique_columns(fold.xw)
    yt = np.asarray(fold.yt, int)
    yw = np.asarray(fold.yw, int)
    keys = fold.qtrain[["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE"]]
    dup = keys.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR",
                        "PROD_DATE"]).transform("size").to_numpy(float)
    w_train = 1.0 / dup
    log(f"[dense] {name}: train={len(yt)} window={len(yw)} "
        f"dup-weighted={int((dup > 1).sum())} rows")
    bundles = [fit_xgb_heads(xt, yt, trees=HEAD_KWARGS["trees"],
                             threads=HEAD_KWARGS["threads"], seed=seed,
                             device=HEAD_KWARGS["device"],
                             depth=HEAD_KWARGS["depth"],
                             sample_weight=w_train,
                             max_bin=HEAD_KWARGS["max_bin"])
               for seed in HEAD_KWARGS["seeds"]]
    alpha = SELF_TRAIN["alpha"]
    x_all = pd.concat([xt, xw], ignore_index=True)
    w_all = np.concatenate([w_train, np.full(len(xw), alpha)])
    for rnd in range(SELF_TRAIN["rounds"]):
        ps, ss = [], []
        for bundle in bundles:
            p, s, _ = predict_xgb_heads(bundle, xw)
            ps.append(p)
            ss.append(s)
        p_mean = np.mean(ps, axis=0)
        s_mean = np.mean(ss, axis=0)
        pseudo = np.where(p_mean >= SELF_TRAIN["pseudo_thr"],
                          np.rint(s_mean).clip(0, 3), 4).astype(int)
        y_all = np.concatenate([yt, pseudo])
        bundles = [fit_xgb_heads(x_all, y_all, trees=HEAD_KWARGS["trees"],
                                 threads=HEAD_KWARGS["threads"], seed=seed,
                                 device=HEAD_KWARGS["device"],
                                 depth=HEAD_KWARGS["depth"],
                                 sample_weight=w_all,
                                 max_bin=HEAD_KWARGS["max_bin"])
                   for seed in HEAD_KWARGS["seeds"]]
        log(f"[dense] {name}: self-train round {rnd + 1} done")
    ps, ss, ls = [], [], []
    for bundle in bundles:
        p, s, long_p = predict_xgb_heads(bundle, xw)
        ps.append(p)
        ss.append(s)
        ls.append(long_p)
    return dict(p=np.clip(np.mean(ps, axis=0), 0.001, 0.999),
                s=np.clip(np.mean(ss, axis=0), 0, 3),
                l=np.clip(np.mean(ls, axis=0), 4, 45), y=yw, window=fold.qwindow)


def metrics(y, values, origin, dates, indicators, extra=None):
    y = np.asarray(y, int)
    values = np.asarray(values, int)
    met = official_score(y, values)
    leads = (pd.Series(pd.to_datetime(np.asarray(dates)))
             - pd.Timestamp(origin)).dt.days.to_numpy()
    per_lead = {}
    for lo, hi in LEAD_BUCKETS:
        m = (leads >= lo) & (leads <= hi)
        if m.any():
            per_lead[f"{lo}-{hi}d"] = round(float(np.mean(
                (values[m] <= 3) == (y[m] <= 3))), 4)
    per_ind = {}
    for ind in sorted(set(np.asarray(indicators).tolist())):
        m = np.asarray(indicators) == ind
        per_ind[str(ind)] = round(float(np.mean(
            (values[m] <= 3) == (y[m] <= 3))), 4)
    out = dict(rows=int(len(y)), short_rate=round(float(np.mean(y <= 3)), 4),
               score=round(met["score"], 4),
               segment_accuracy=round(met["segment_accuracy"], 4),
               short_mae=round(met["short_mae"], 4),
               long_mae=round(met["long_mae"], 4),
               per_lead_segment_accuracy=per_lead,
               per_indicator_segment_accuracy=per_ind)
    if extra:
        out.update(extra)
    return out


def oracle_rule(y, p, s, origin, dates, indicators):
    """Diagnostic-only oracle threshold/long constant on the target window."""
    best = None
    for thr in np.arange(0.15, 0.76, 0.05):
        for long_v in range(4, 46, 2):
            v = threshold_decision(p, s, float(thr), long_v)
            met = official_score(y, v)
            if best is None or met["score"] > best["score"]:
                best = dict(threshold=round(float(thr), 3), long_value=long_v,
                            score=round(met["score"], 4),
                            segment_accuracy=round(met["segment_accuracy"], 4))
    best["oracle"] = True
    return best


def run_origin(origin, args, labels, log):
    window = window_for(labels, origin)
    if window.empty:
        return None
    horizon = int((window.PROD_DATE.max() - pd.Timestamp(origin)).days)
    y = window.OPTIMAL_LAG_DAYS.to_numpy(int)
    dates = window.PROD_DATE
    inds = window.PROD_INDICATOR.to_numpy()
    res = dict(origin=str(pd.Timestamp(origin).date()), horizon_days=horizon,
               baselines={})
    for name in args.baselines.split(","):
        name = name.strip()
        if name == "persistence":
            values = np.rint(persistence_values(labels, origin, window)).astype(int)
            res["baselines"]["persistence"] = metrics(
                y, values, origin, dates, inds)
        elif name == "mode30":
            values = np.rint(mode30_values(labels, origin, window)).astype(int)
            res["baselines"]["mode30"] = metrics(y, values, origin, dates, inds)
        elif name == "agew30":
            values = np.rint(agew30_values(labels, origin, window)).astype(int)
            res["baselines"]["agew30"] = metrics(y, values, origin, dates, inds)
        elif name == "gbdt":
            t0 = time.time()
            fit = gbdt_fold(args.data_dir, f"D_{origin}", origin, horizon, log)
            values = threshold_decision(fit["p"], fit["s"],
                                        FROZEN_RULE["threshold"],
                                        FROZEN_RULE["long_value"])
            res["baselines"]["gbdt"] = metrics(
                y, values, origin, dates, inds,
                extra=dict(runtime_s=round(time.time() - t0, 1),
                           oracle=oracle_rule(y, fit["p"], fit["s"], origin,
                                              dates, inds)))
            np.savez_compressed(
                Path(args.out) / f"gbdt_ckpt_{origin}.npz",
                p=fit["p"], s=fit["s"], l=fit["l"], y=y)
        else:
            raise ValueError(f"unknown baseline {name}")
        log(f"[dense] {origin} {name}: "
            f"score={res['baselines'][name]['score']:.2f} "
            f"acc={res['baselines'][name]['segment_accuracy']:.4f}")
    return res


def add_frozen_heads(res, origin, args, labels, log):
    """tm/mantis heads + joint rank blend for the primary origin."""
    base = Path(args.out)
    ck = base / "tm" / f"timemoe_ckpt_D_{origin}.npz"
    mk = base / "mantis" / f"timemoe_ckpt_D_{origin}.npz"
    gk = base / f"gbdt_ckpt_{origin}.npz"
    if not (ck.exists() and gk.exists()):
        log(f"[dense] frozen heads skipped for {origin}: missing ckpts")
        return res
    window = window_for(labels, origin)
    y = window.OPTIMAL_LAG_DAYS.to_numpy(int)
    dates = window.PROD_DATE
    inds = window.PROD_INDICATOR.to_numpy()
    gd = np.load(gk)
    td = np.load(ck, allow_pickle=True)
    p_tm = np.asarray(td["cfg|tm-v2-st|p"], float)
    p_mv = None
    if mk.exists():
        md = np.load(mk, allow_pickle=True)
        p_mv = np.asarray(md["cfg|mv2-v2-st|p"], float)
    s_g = gd["s"]
    res["baselines"]["tm-v2-st"] = metrics(
        y, threshold_decision(p_tm, s_g, FROZEN_RULE["threshold"],
                              FROZEN_RULE["long_value"]), origin, dates, inds)
    if p_mv is not None:
        res["baselines"]["mv2-v2-st"] = metrics(
            y, threshold_decision(p_mv, s_g, FROZEN_RULE["threshold"],
                                  FROZEN_RULE["long_value"]),
            origin, dates, inds)
        p_joint = rank_blend_multi([gd["p"], p_tm, p_mv], [0.5, 0.25, 0.25])
        res["baselines"]["jointrank"] = metrics(
            y, threshold_decision(p_joint, s_g, FROZEN_RULE["threshold"],
                                  FROZEN_RULE["long_value"]),
            origin, dates, inds,
            extra=dict(oracle=oracle_rule(y, p_joint, s_g, origin, dates,
                                          inds)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="runs_v3_nested/dense")
    ap.add_argument("--origins", default=PRIMARY + "," + ",".join(ROBUST_ORIGINS))
    ap.add_argument("--baselines", default="persistence,mode30,agew30,gbdt")
    ap.add_argument("--frozen-heads", action="store_true",
                    help="also report tm/mantis/jointrank for origins with "
                         "extracted feature checkpoints")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "dense_regime_backtest.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["PROD_DATE"] = pd.to_datetime(labels.PROD_DATE).dt.normalize()
    report = dict(date=pd.Timestamp.now().strftime("%F %T"),
                  primary=PRIMARY, dense_end=DENSE_END,
                  note=("robustness origins overlap; not independent outer "
                        "folds; oracle entries are diagnostic-only"),
                  args=vars(args), origins={})
    for origin in (o.strip() for o in args.origins.split(",")):
        res = run_origin(origin, args, labels, log)
        if res is None:
            continue
        if args.frozen_heads:
            res = add_frozen_heads(res, origin, args, labels, log)
        report["origins"][origin] = res
    (out / "dense_regime_backtest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float),
        encoding="utf8")
    lines = ["# 密集期 A-like 回测（R8 P0）", "",
             f"主原点 {PRIMARY}（→{DENSE_END}，46 天）；其余原点为重叠稳健性"
             "诊断，不是独立外层折。冻结规则 threshold=0.40 / long=4。", "",
             "| 原点 | 跨度 | 基线 | 行数 | 短率 | score | acc | sMAE | lMAE |",
             "|------|------|------|------|------|-------|-----|------|------|"]
    for origin, res in report["origins"].items():
        for name, m in res["baselines"].items():
            lines.append(f"| {origin} | {res['horizon_days']}d | {name} | "
                         f"{m['rows']} | {m['short_rate']} | {m['score']} | "
                         f"{m['segment_accuracy']} | {m['short_mae']} | "
                         f"{m['long_mae']} |")
    lines += ["", "逐 lead 分段准确率（主原点）：", ""]
    main_res = report["origins"].get(PRIMARY)
    if main_res:
        for name, m in main_res["baselines"].items():
            lines.append(f"- {name}: {m['per_lead_segment_accuracy']}")
    (out / "dense_regime_backtest.md").write_text("\n".join(lines),
                                                  encoding="utf8")
    print("\n".join(lines[:40]), flush=True)


if __name__ == "__main__":
    main()
