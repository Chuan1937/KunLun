"""Downstream heads on Time-MoE frozen features + joint nested evaluation.

Feature pipeline (per fold, fit on training rows only):
    per-channel Time-MoE hidden states (18*384) -> StandardScaler -> PCA(256)

Candidate models:
    tm-xgb      XGBoost 3-head (a0_r0 protocol) on the Time-MoE PCA features
    tm-v2-xgb   same, with the fold's v2 tabular features concatenated
    tm-lr       logistic probe (p) + Ridge short/long heads on the PCA view

Evaluation reuses the nested rolling-origin protocol: for each outer fold the
decision is selected on inner folds only and the outer window is scored once;
candidates (including the nested GBDT checkpoints and previously trained small
DL models, plus probability fusions) are ranked by leave-one-inner-out mean on
the inner windows only.

Usage:
    python -m v3.timemoe_probe --build --work-dir runs_v3_nested/timemoe
    python -m v3.timemoe_probe --evaluate --work-dir runs_v3_nested/timemoe \\
        --xgb-dir runs_v3_nested/full \
        --dl-dirs "dualstream=runs_v3_nested/dl,itransformer=runs_v3_nested/dl_itrans"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import official_score, select_threshold_decision, threshold_actions
from v3 import pipeline

HEAD_CFG = dict(alpha=0.0, rounds=0, pseudo_thr=0.0)
SELF_TRAIN_CFG = dict(alpha=0.3, rounds=2, pseudo_thr=0.40)
HEAD_KWARGS = dict(seeds=(42, 52, 62), trees=400, depth=5, device="cuda",
                   max_bin=256, threads=8)
FOLDS = [("F1", "2025-05-28"), ("F2", "2025-08-28"), ("F3", "2025-11-28")]
CANDIDATE_ORDER = ["gbdt-a0_r0", "gbdt-a0.3_r2_p0.4", "tm-xgb", "tm-v2-xgb",
                   "tm-v2-st", "tm-lr", "tabm", "dualstream", "itransformer"]
# finer blend grid for the strongest pairs; (0.25, 0.5) elsewhere
FINE_GRID_PAIRS = {("gbdt-a0.3_r2_p0.4", "tm-v2-xgb"),
                   ("gbdt-a0.3_r2_p0.4", "tm-v2-st")}
FINE_WEIGHTS = (0.1, 0.15, 0.25, 0.35, 0.5)
COARSE_WEIGHTS = (0.25, 0.5)


def _rank_blend(a, b, w, extra=None):
    """Rank-average blend within the given window (robust to calibration)."""
    from scipy.stats import rankdata
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    p = (1.0 - float(w)) * rankdata(a) / len(a) + float(w) * rankdata(b) / len(b)
    if extra is not None:
        c, wc = extra
        c = np.asarray(c, dtype=float)
        p = p * (1.0 - float(wc)) + float(wc) * rankdata(c) / len(c)
    return p


def _rank_blend_multi(cands, parts):
    """Rank-average blend over several candidates with given weights."""
    from scipy.stats import rankdata
    p = None
    for key, w in parts:
        a = np.asarray(cands[key]["p"], dtype=float)
        r = rankdata(a) / len(a)
        p = w * r if p is None else p + w * r
    return np.clip(p, 0.001, 0.999)


def _fusion_weights(base, addl):
    if (base, addl) in FINE_GRID_PAIRS:
        return FINE_WEIGHTS
    return COARSE_WEIGHTS


def _df(a, prefix):
    return pd.DataFrame(a, columns=[f"{prefix}{i}" for i in range(a.shape[1])])


def _read_npz(path):
    # Local, self-produced artifacts only: string/object columns are expected
    # (indicator, group, date, feature names), so pickled objects are allowed.
    return np.load(path, allow_pickle=True)


def _columns_of(data, path=None):
    try:
        raw = data["columns"]
    except ValueError:
        if path is None:
            raise
        raw = np.load(path, allow_pickle=True)["columns"]
    if raw.dtype.kind in "OUS" or raw.ndim == 0:
        text_value = raw.item() if raw.ndim == 0 else raw
        text = text_value if isinstance(text_value, str) else str(text_value)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(c) for c in parsed]
        except json.JSONDecodeError:
            pass
    return [str(c) for c in list(raw)]


def build_fold(work, name, args, log):
    data = _read_npz(work / f"timemoe_{name}.npz")
    ftrain = data["ftrain"].astype(np.float32)
    fwindow = data["fwindow"].astype(np.float32)
    t0 = time.time()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(ftrain)
    ztrain = scaler.transform(ftrain)
    zwindow = scaler.transform(fwindow)
    pca = PCA(n_components=min(args.pca, ztrain.shape[1], ztrain.shape[0]),
              random_state=0)
    ztrain = pca.fit_transform(ztrain).astype(np.float32)
    zwindow = pca.transform(zwindow).astype(np.float32)
    log(f"[tm-build:{name}] PCA {ztrain.shape[1]} comps, "
        f"explained {pca.explained_variance_ratio_.sum():.3f} "
        f"({time.time() - t0:.0f}s)")
    yt = data["yt"].astype(int)
    yw = data["yw"].astype(int)
    ckpt_path = work / f"timemoe_ckpt_{name}.npz"
    existing = None
    if args.extend and ckpt_path.exists():
        existing = _read_npz(ckpt_path)
        log(f"[tm-build:{name}] extend from existing ckpt "
            f"({len(existing.files)} arrays)")

    prefix = args.cfg_prefix
    names = dict(xgb=f"{prefix}-xgb", v2=f"{prefix}-v2-xgb",
                 st=f"{prefix}-v2-st", lr=f"{prefix}-lr")

    def have(variant):
        return (existing is not None
                and f"cfg|{variant}|p" in existing.files)

    out = {}
    if not have(names["xgb"]):
        preds = pipeline.fit_predict_window(
            _df(ztrain, "tm"), yt, _df(zwindow, "tm"), HEAD_CFG,
            **HEAD_KWARGS)
        out[names["xgb"]] = {t: preds[t] for t in ("p", "s", "l")}
        log(f"[tm-build:{name}] {names['xgb']} done "
            f"({time.time() - t0:.0f}s)")
    xt = data["xt"]
    xw = data["xw"]
    cols = _columns_of(data, work / f"timemoe_{name}.npz")
    xtd = pd.DataFrame(np.hstack([xt, ztrain]),
                       columns=cols + [f"tm{i}" for i in range(ztrain.shape[1])])
    xwd = pd.DataFrame(np.hstack([xw, zwindow]),
                       columns=cols + [f"tm{i}" for i in range(zwindow.shape[1])])
    if not have(names["v2"]):
        preds = pipeline.fit_predict_window(xtd, yt, xwd, HEAD_CFG,
                                            **HEAD_KWARGS)
        out[names["v2"]] = {t: preds[t] for t in ("p", "s", "l")}
        log(f"[tm-build:{name}] {names['v2']} done "
            f"({time.time() - t0:.0f}s)")
    if not have(names["lr"]):
        from sklearn.linear_model import LogisticRegression, Ridge
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(ztrain, (yt <= 3).astype(int))
        p_lr = lr.predict_proba(zwindow)[:, 1]
        short_mask = yt <= 3
        ridge_s = Ridge(alpha=1.0).fit(ztrain[short_mask], yt[short_mask])
        ridge_l = Ridge(alpha=1.0).fit(ztrain[~short_mask], yt[~short_mask])
        out[names["lr"]] = dict(p=p_lr,
                                s=np.clip(ridge_s.predict(zwindow), 0, 3),
                                l=np.clip(ridge_l.predict(zwindow), 4, 45))
        log(f"[tm-build:{name}] {names['lr']} done "
            f"({time.time() - t0:.0f}s)")
    if not have(names["st"]):
        preds = pipeline.fit_predict_window(xtd, yt, xwd, SELF_TRAIN_CFG,
                                            **HEAD_KWARGS)
        out[names["st"]] = {t: preds[t] for t in ("p", "s", "l")}
        log(f"[tm-build:{name}] {names['st']} (alpha=0.3, rounds=2) done "
            f"({time.time() - t0:.0f}s)")
    if existing is not None:
        arrays = {k: existing[k] for k in existing.files}
    else:
        arrays = dict(y=yw,
                      meta_indicator=np.asarray(data["indicator"]).astype(str),
                      meta_group=np.asarray(data["group"]).astype(str),
                      meta_date=np.asarray(data["date"]).astype(str))
    for cfg, pred in out.items():
        for tag in ("p", "s", "l"):
            arrays[f"cfg|{cfg}|{tag}"] = pred[tag]
    np.savez_compressed(ckpt_path, **arrays)
    meta = dict(name=name, pca=int(ztrain.shape[1]),
                explained=float(pca.explained_variance_ratio_.sum()),
                n_train=int(len(yt)), n_window=int(len(yw)),
                trained=sorted(out), extended=bool(existing is not None),
                runtime_s=round(time.time() - t0, 1))
    (work / f"timemoe_ckpt_{name}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    log(f"[tm-build:{name}] saved ({time.time() - t0:.0f}s)")
    return meta


def load_candidates(name, args):
    """All candidate predictions for one window, row-aligned (y must match)."""
    out = {}
    xgb_path = Path(args.xgb_dir) / f"ckpt_{name}.npz"
    if xgb_path.exists():
        data = np.load(xgb_path, allow_pickle=False)
        for cfg in ("a0_r0", "a0.3_r2_p0.4"):
            key = f"cfg|{cfg}"
            if f"{key}|p" in data.files:
                out[f"gbdt-{cfg}"] = dict(
                    p=data[f"{key}|p"], s=data[f"{key}|s"], l=data[f"{key}|l"],
                    y=data["y"])
    tm_path = Path(args.work_dir) / f"timemoe_ckpt_{name}.npz"
    if tm_path.exists():
        data = _read_npz(tm_path)
        cfgs = []
        for key in data.files:
            if key.startswith("cfg|") and key.endswith("|p"):
                cfgs.append(key.split("|")[1])
        for cfg in cfgs:
            key = f"cfg|{cfg}"
            if f"{key}|s" in data.files and f"{key}|l" in data.files:
                out[cfg] = dict(p=data[f"{key}|p"], s=data[f"{key}|s"],
                                l=data[f"{key}|l"], y=data["y"])
    for spec in args.dl_dirs.split(","):
        if not spec.strip():
            continue
        label, _, path = spec.partition("=")
        dl_path = Path(path) / f"dl_{name}.npz"
        if dl_path.exists():
            data = np.load(dl_path, allow_pickle=False)
            out[label.strip()] = dict(p=data["p"], s=data["s"], l=data["l"],
                                      y=data["y"])
    ys = {tuple(v["y"]) for v in out.values()}
    if len(ys) > 1:
        raise ValueError(f"window {name}: candidate label rows disagree")
    fused = {}
    rank_pairs = (("gbdt-a0.3_r2_p0.4", "tm-v2-xgb", (0.35, 0.5)),
                  ("gbdt-a0.3_r2_p0.4", "tm-v2-st", (0.35, 0.5)),
                  ("gbdt-a0_r0", "tm-v2-st", (0.5,)),
                  ("gbdt-a0.3_r2_p0.4", "mv2-v2-st", (0.5,)),
                  ("gbdt-a0.3_r2_p0.4", "mv2-v2-xgb", (0.5,)))
    for base, addl, weights in rank_pairs:
        if base not in out or addl not in out:
            continue
        for w in weights:
            fused[f"rank({base},{addl})@{w}"] = dict(
                p=_rank_blend(out[base]["p"], out[addl]["p"], w),
                s=out[base]["s"], l=out[base]["l"], y=out[base]["y"])
    if ("gbdt-a0.3_r2_p0.4" in out and "tm-v2-xgb" in out
            and "tm-v2-st" in out):
        fused["rank(gbdt-a0.3_r2_p0.4,tm-v2-xgb,tm-v2-st)@0.5/0.25/0.25"] = dict(
            p=_rank_blend(out["gbdt-a0.3_r2_p0.4"]["p"],
                          out["tm-v2-xgb"]["p"], 0.5, extra=
                          (out["tm-v2-st"]["p"], 0.25)),
            s=out["gbdt-a0.3_r2_p0.4"]["s"],
            l=out["gbdt-a0.3_r2_p0.4"]["l"],
            y=out["gbdt-a0.3_r2_p0.4"]["y"])
    # joint FM-family rank blends (Time-MoE + Mantis) requested for the
    # combined-design re-verification
    fm_parts = [("gbdt-a0.3_r2_p0.4", 0.5), ("tm-v2-st", 0.25),
                ("mv2-v2-st", 0.25)]
    if all(k in out for k, _ in fm_parts):
        label = "rank(" + ",".join(k for k, _ in fm_parts) + ")@0.5/0.25/0.25"
        fused[label] = dict(
            p=_rank_blend_multi(out, fm_parts),
            s=out["gbdt-a0.3_r2_p0.4"]["s"],
            l=out["gbdt-a0.3_r2_p0.4"]["l"],
            y=out["gbdt-a0.3_r2_p0.4"]["y"])
    fm_parts2 = [("gbdt-a0.3_r2_p0.4", 0.4), ("tm-v2-st", 0.3),
                 ("mv2-v2-st", 0.3)]
    if all(k in out for k, _ in fm_parts2):
        label = "rank(" + ",".join(k for k, _ in fm_parts2) + ")@0.4/0.3/0.3"
        fused[label] = dict(
            p=_rank_blend_multi(out, fm_parts2),
            s=out["gbdt-a0.3_r2_p0.4"]["s"],
            l=out["gbdt-a0.3_r2_p0.4"]["l"],
            y=out["gbdt-a0.3_r2_p0.4"]["y"])
    for base in ("gbdt-a0.3_r2_p0.4", "gbdt-a0_r0"):
        if base not in out:
            continue
        for addl in ("tm-v2-xgb", "tm-v2-st", "tm-xgb", "mv2-v2-xgb",
                     "mv2-v2-st", "mv2-xgb", "itransformer", "dualstream"):
            if addl not in out:
                continue
            for w in _fusion_weights(base, addl):
                fused[f"{base}+{addl}@{w}"] = dict(
                    p=pipeline.fuse_short_probability(out[base]["p"],
                                                      out[addl]["p"], w),
                    s=out[base]["s"], l=out[base]["l"], y=out[base]["y"])
    out.update(fused)
    return out


def _rank(label):
    """Preference order for tie-breaking: simpler candidates win."""
    if "+" in label:
        return (len(CANDIDATE_ORDER) + 1, label)
    base = label.split("@")[0]
    try:
        return (CANDIDATE_ORDER.index(base), label)
    except ValueError:
        return (len(CANDIDATE_ORDER), label)


def _select_decision(y, p, s, long_pred):
    if len(y):
        return select_threshold_decision(y, p, s, long_pred)
    return dict(threshold=0.40, long_value=4, use_long_head=False)


def _apply(p, s, long_pred, dec):
    if dec.get("use_long_head"):
        return threshold_actions(p, s, long_pred, dec)
    from scoring import threshold_decision
    return threshold_decision(p, s, dec["threshold"], dec["long_value"])


def evaluate(args, log):
    cache = {}

    def cands_for(name):
        if name not in cache:
            cands = load_candidates(name, args)
            if args.candidates:
                keep = tuple(x.strip() for x in args.candidates.split(",")
                             if x.strip())
                cands = {k: v for k, v in cands.items() if k in keep}
            cache[name] = cands
        return cache[name]

    all_rows, summary = [], []
    for i, (name, _origin) in enumerate(FOLDS):
        inner = [f[0] for f in FOLDS[:i]]
        cands = cands_for(name)
        rows = []
        for label, pred in cands.items():
            if inner:
                parts = [cands_for(k)[label] for k in inner]
                y = np.concatenate([v["y"] for v in parts])
                p = np.concatenate([v["p"] for v in parts])
                s = np.concatenate([v["s"] for v in parts])
                long_p = np.concatenate([v["l"] for v in parts])
                dec = _select_decision(y, p, s, long_p)
            else:
                dec = dict(threshold=0.40, long_value=4, use_long_head=False)
            values = _apply(pred["p"], pred["s"], pred["l"], dec)
            met = official_score(pred["y"], values)
            short_mask = pred["y"] <= 3
            row = dict(fold=name, candidate=label, threshold=dec["threshold"],
                       long_value=dec["long_value"], score=round(met["score"], 4),
                       segment_accuracy=round(met["segment_accuracy"], 4),
                       short_as_long_rate=round(float(
                           np.mean(values[short_mask] > 3)), 4)
                       if short_mask.any() else None,
                       long_as_short_rate=round(float(
                           np.mean(values[~short_mask] <= 3)), 4)
                       if (~short_mask).any() else None,
                       short_mae=round(met["short_mae"], 4)
                       if np.isfinite(met["short_mae"]) else None,
                       long_mae=round(met["long_mae"], 4)
                       if np.isfinite(met["long_mae"]) else None,
                       inner=",".join(inner))
            rows.append(row)
            all_rows.append(row)
            log(f"[tm-eval:{name}] {label} thr={dec['threshold']} "
                f"long={dec['long_value']} score={met['score']:.2f} "
                f"acc={met['segment_accuracy']:.4f}")
        if inner:
            scored = []
            for label in cands:
                inner_scores = []
                for j in inner:
                    others = [k for k in inner if k != j] or [j]
                    parts = [cands_for(k)[label] for k in others]
                    y_sel = np.concatenate([v["y"] for v in parts])
                    dec = _select_decision(
                        y_sel, np.concatenate([v["p"] for v in parts]),
                        np.concatenate([v["s"] for v in parts]),
                        np.concatenate([v["l"] for v in parts]))
                    pj = cands_for(j)[label]
                    met = official_score(pj["y"],
                                         _apply(pj["p"], pj["s"], pj["l"], dec))
                    inner_scores.append(met["score"])
                scored.append(dict(
                    candidate=label, mean=float(np.mean(inner_scores)),
                    worst=float(np.min(inner_scores))))
            best = max(scored, key=lambda r: (round(r["mean"], 3),
                                              round(r["worst"], 3),
                                              -_rank(r["candidate"])[0]))
            outer = next(r for r in rows if r["candidate"] == best["candidate"])
            summary.append(dict(scope="selected",
                                inner_candidates=scored, **outer))
        else:
            default = next(r for r in rows if r["candidate"] == "gbdt-a0_r0")
            summary.append(dict(scope="no_inner_default",
                                inner_candidates=[], **default))
    return all_rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="runs_v3_nested/timemoe")
    ap.add_argument("--xgb-dir", default="runs_v3_nested/full")
    ap.add_argument("--dl-dirs", default="")
    ap.add_argument("--candidates", default="",
                    help="comma-separated exact candidate names: restrict the "
                         "pool (e.g. for a pre-declared finalist set)")
    ap.add_argument("--out-name", default="timemoe_eval.json")
    ap.add_argument("--folds", default="F1:2025-05-28,F2:2025-08-28,"
                                      "F3:2025-11-28")
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--cfg-prefix", default="tm",
                    help="candidate name prefix for the built heads")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--extend", action="store_true",
                    help="with --build: only train variants missing from an "
                         "existing ckpt (keeps already trained heads)")
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_file = (work / "timemoe_probe.log").open("a", encoding="utf8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    if args.build:
        metas = []
        for part in args.folds.split(","):
            name, _, origin = part.partition(":")
            metas.append(build_fold(work, name.strip(), args, log))
        (work / "timemoe_ckpt_meta.json").write_text(
            json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf8")
        print("[tm-probe] built:", [m["name"] for m in metas])
        return
    if args.evaluate:
        rows, summary = evaluate(args, log)
        out = dict(date=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                   rows=rows, summary=summary, args=vars(args))
        (work / args.out_name).write_text(
            json.dumps(out, indent=2, ensure_ascii=False, default=float),
            encoding="utf8")
        print(pd.DataFrame(
            [[s["fold"], s["scope"], s["candidate"], s["threshold"],
              f"{s['score']:.2f}", f"{s['segment_accuracy']:.4f}"]
             for s in summary],
            columns=["fold", "scope", "candidate", "thr", "score",
                     "acc"]).to_string(index=False))
        return
    ap.error("choose --build or --evaluate")


if __name__ == "__main__":
    main()
