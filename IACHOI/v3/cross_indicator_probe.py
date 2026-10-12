"""Cross-indicator feature probe (R7 modelling-side experiment).

Adds, for every (group x indicator x date) row, the *other four* production
metrics' as-of-origin trajectory statistics (7/30/90d means, 30d std,
7/30d deltas, 30d slope), computed causally from the group-level daily
series. The same three-head XGBoost protocol (a0.3/r2 self-training) is
trained on [316 v2 features + 28 cross-indicator features] and evaluated in
the nested protocol against the plain v2 baseline and the current
rank-blend ensemble.

Usage:
    .venv/bin/python -m v3.cross_indicator_probe --build --data-dir ./data \\
        --work-dir runs_v3_nested/crossind
    .venv/bin/python -m v3.cross_indicator_probe --evaluate \\
        --work-dir runs_v3_nested/crossind --xgb-dir runs_v3_nested/full \\
        --joint-dir runs_v3_nested/joint2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import _group_daily, read_dataset
from v3 import pipeline
from v3.retrieval_probe import _train_meta
from v3.scan_final import rank_blend_multi
from v3.timemoe_probe import _columns_of, SELF_TRAIN_CFG, HEAD_KWARGS

FOLDS = ("F1", "F2", "F3")
ORIGINS = {"F1": "2025-05-28", "F2": "2025-08-28", "F3": "2025-11-28"}
PROD_METRICS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
                "MAX_TUBING_PRES")
STAT_KEYS = ("mean_7", "mean_30", "mean_90", "std_30", "delta_7", "delta_30",
             "slope_30")
DEFAULT_DECISION = dict(threshold=0.40, long_value=4, use_long_head=False)


def _metric_stats(series, origin, cache):
    key = (id(series), origin)
    if key in cache:
        return cache[key]
    s = series[series.index <= origin].astype(float)
    out = {}
    if len(s) == 0:
        cache[key] = None
        return None
    for w in (7, 30, 90):
        out[f"mean_{w}"] = float(s.tail(w).mean())
    out["std_30"] = float(s.tail(30).std())
    out["delta_7"] = (float(s.tail(7).mean() - s.tail(14).head(7).mean())
                      if len(s) >= 14 else np.nan)
    out["delta_30"] = (float(s.tail(30).mean() - s.tail(60).head(30).mean())
                       if len(s) >= 60 else np.nan)
    y = s.tail(30).to_numpy(dtype=float)
    out["slope_30"] = (float(np.polyfit(np.arange(len(y)), y, 1)[0])
                       if len(y) >= 5 and np.isfinite(y).all() else np.nan)
    cache[key] = out
    return out


def cross_features(ds, q):
    """Other-metric as-of-origin statistics, row-aligned with ``q``."""
    _, pa = _group_daily(ds)
    series_cache = {}
    stat_cache = {}
    origins = pd.to_datetime(q["origin"].to_numpy())
    groups = np.asarray(q["WELL_GROUP_NAME"]).astype(str)
    indicators = np.asarray(q["PROD_INDICATOR"]).astype(str)
    rows = []
    for g, ind, origin in zip(groups, indicators, origins):
        row = {}
        for m in PROD_METRICS:
            key = (g, m)
            if key not in series_cache:
                try:
                    series_cache[key] = pa.loc[g, m].sort_index()
                except KeyError:
                    series_cache[key] = None
            series = series_cache[key]
            st = (_metric_stats(series, origin, stat_cache)
                  if series is not None else None)
            for k in STAT_KEYS:
                row[f"x_{m}_{k}"] = (st or {}).get(k, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def build_fold(fold, args, log):
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"]
    origin = pd.Timestamp(ORIGINS[fold]).normalize()
    npz = np.load(Path(args.tm_dir) / f"timemoe_{fold}.npz",
                  allow_pickle=True)
    xt = np.asarray(npz["xt"], np.float32)
    xw = np.asarray(npz["xw"], np.float32)
    yt = np.asarray(npz["yt"], int)
    yw = np.asarray(npz["yw"], int)
    cols = [str(c) for c in _columns_of(npz)]
    qtrain = _train_meta(fold, args.data_dir)
    if len(qtrain) != len(yt) or not np.array_equal(
            qtrain.OPTIMAL_LAG_DAYS.to_numpy(int), yt):
        raise ValueError(f"{fold}: reconstructed training rows mismatch")
    window = labels[(labels.PROD_DATE > origin)
                    & (labels.PROD_DATE <= origin
                       + pd.Timedelta(days=92))].copy()
    window["origin"] = origin
    window["PROD_DATE"] = window.PROD_DATE.dt.normalize()
    if not np.array_equal(pd.to_datetime(npz["date"]).normalize(),
                          window.PROD_DATE.to_numpy()):
        raise ValueError(f"{fold}: reconstructed window rows mismatch")
    log(f"[cross] {fold}: qtrain={len(qtrain)} window={len(window)}")
    # the v2 columns contain duplicate names (two encodings of group_code /
    # indicator_code); rename subsequent occurrences to keep every feature
    seen = {}
    cols_u = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            cols_u.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 1
            cols_u.append(c)
    cross_tr = cross_features(ds, qtrain)
    cross_w = cross_features(ds, window)
    xtd = pd.concat([pd.DataFrame(xt, columns=cols_u).reset_index(drop=True),
                     cross_tr.reset_index(drop=True)], axis=1)
    xwd = pd.concat([pd.DataFrame(xw, columns=cols_u).reset_index(drop=True),
                     cross_w.reset_index(drop=True)], axis=1)
    log(f"[cross] {fold}: design {xtd.shape} -> {xwd.shape}")
    fit = pipeline.fit_predict_window(xtd, yt, xwd, SELF_TRAIN_CFG,
                                      **HEAD_KWARGS)
    arrays = dict(y=yw,
                  meta_indicator=np.asarray(npz["indicator"]).astype(str),
                  meta_group=np.asarray(npz["group"]).astype(str),
                  meta_date=np.asarray(npz["date"]).astype(str))
    for tag in ("p", "s", "l"):
        arrays[f"cfg|cross-v2-st|{tag}"] = fit[tag]
    np.savez_compressed(work / f"crossind_ckpt_{fold}.npz", **arrays)
    meta = dict(name=fold, origin=str(origin.date()), n_train=int(len(yt)),
                n_window=int(len(yw)), n_cross=int(cross_tr.shape[1]),
                runtime_s=round(time.time() - t0, 1))
    (work / f"crossind_ckpt_{fold}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[cross] {fold} saved ({time.time() - t0:.0f}s)")
    return meta


def _apply(p, s, long_p, dec):
    from scoring import threshold_actions, threshold_decision
    if dec.get("use_long_head"):
        return threshold_actions(p, s, long_p, dec)
    return threshold_decision(p, s, dec["threshold"], dec["long_value"])


def load_candidates(fold, args):
    out = {}
    xd = np.load(Path(args.xgb_dir) / f"ckpt_{fold}.npz", allow_pickle=True)
    key = "cfg|a0.3_r2_p0.4"
    out["gbdt-a0.3_r2_p0.4"] = dict(
        p=np.asarray(xd[f"{key}|p"], float),
        s=np.asarray(xd[f"{key}|s"], float),
        l=np.asarray(xd[f"{key}|l"], float), y=np.asarray(xd["y"], int))
    td = np.load(Path(args.joint_dir) / f"timemoe_ckpt_{fold}.npz",
                 allow_pickle=True)
    for cfg in ("tm-v2-st", "mv2-v2-st"):
        out[cfg] = dict(p=np.asarray(td[f"cfg|{cfg}|p"], float),
                        s=np.asarray(td[f"cfg|{cfg}|s"], float),
                        l=np.asarray(td[f"cfg|{cfg}|l"], float),
                        y=np.asarray(td["y"], int))
    cd = np.load(Path(args.work_dir) / f"crossind_ckpt_{fold}.npz",
                 allow_pickle=True)
    out["cross-v2-st"] = dict(p=np.asarray(cd["cfg|cross-v2-st|p"], float),
                              s=np.asarray(cd["cfg|cross-v2-st|s"], float),
                              l=np.asarray(cd["cfg|cross-v2-st|l"], float),
                              y=np.asarray(cd["y"], int))
    ys = {tuple(v["y"]) for v in out.values()}
    if len(ys) > 1:
        raise ValueError(f"window {fold}: candidate label rows disagree")
    base = out["gbdt-a0.3_r2_p0.4"]
    for w in (0.25, 0.5):
        out[f"rank(gbdt,cross-v2-st)@{w}"] = dict(
            p=rank_blend_multi([base["p"], out["cross-v2-st"]["p"]],
                               [1 - w, w]),
            s=base["s"], l=base["l"], y=base["y"])
    for parts, label in (
            ([("gbdt-a0.3_r2_p0.4", 0.5), ("cross-v2-st", 0.25),
              ("tm-v2-st", 0.25)],
             "rank(gbdt,cross-v2-st,tm-v2-st)@0.5/0.25/0.25"),
            ([("gbdt-a0.3_r2_p0.4", 0.5), ("tm-v2-st", 0.25),
              ("mv2-v2-st", 0.25)],
             "rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25")):
        if all(k in out for k, _ in parts):
            out[label] = dict(
                p=rank_blend_multi([out[k]["p"] for k, _ in parts],
                                   [w for _, w in parts]),
                s=base["s"], l=base["l"], y=base["y"])
    return out


def evaluate(args, log):
    from scoring import official_score, select_threshold_decision
    from sklearn.metrics import roc_auc_score
    cache = {}

    def cands_for(name):
        if name not in cache:
            cache[name] = load_candidates(name, args)
        return cache[name]

    rows_all, summary = [], []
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
            auc = round(float(roc_auc_score((pred["y"] <= 3).astype(int),
                                            pred["p"])), 4)
            row = dict(fold=fold, candidate=label, threshold=dec["threshold"],
                       long_value=dec["long_value"],
                       score=round(met["score"], 4),
                       segment_accuracy=round(met["segment_accuracy"], 4),
                       auc=auc,
                       short_mae=round(met["short_mae"], 4),
                       long_mae=round(met["long_mae"], 4),
                       inner=",".join(inner))
            rows.append(row)
            rows_all.append(row)
            log(f"[cross-eval:{fold}] {label} thr={dec['threshold']} "
                f"score={met['score']:.2f} acc={met['segment_accuracy']:.4f} "
                f"auc={auc:.4f}")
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
    return rows_all, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--tm-dir", default="runs_v3_nested/timemoe")
    ap.add_argument("--work-dir", default="runs_v3_nested/crossind")
    ap.add_argument("--xgb-dir", default="runs_v3_nested/full")
    ap.add_argument("--joint-dir", default="runs_v3_nested/joint2")
    ap.add_argument("--folds", default="F1,F2,F3")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "crossind_probe.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    if args.build:
        metas = []
        for fold in (f.strip() for f in args.folds.split(",")):
            metas.append(build_fold(fold, args, log))
        (work / "crossind_build_meta.json").write_text(
            json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
        print("[cross] built:", [m["name"] for m in metas])
        return
    if args.evaluate:
        rows, summary = evaluate(args, log)
        out = dict(date=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                   rows=rows, summary=summary, args=vars(args))
        (work / "crossind_eval.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False, default=float),
            encoding="utf8")
        print(pd.DataFrame(
            [[s["fold"], s["scope"], s["candidate"], s["threshold"],
              f"{s['score']:.2f}", f"{s['segment_accuracy']:.4f}",
              s["auc"]] for s in summary],
            columns=["fold", "scope", "candidate", "thr", "score", "acc",
                     "auc"]).to_string(index=False))
        return
    ap.error("choose --build or --evaluate")


if __name__ == "__main__":
    main()
