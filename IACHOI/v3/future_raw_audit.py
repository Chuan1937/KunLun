"""R11 P0: full-horizon future-raw audit (CPU; no neural network).

Question (R11): under the assumption that the officially provided test raw
observations (2026-03-01..05-31) may be used, does a *nonlinear future-aware*
feature block add >= +3 official points on the A-like window over the
strongest same-window baseline (Mantis 62.88 -> >= 65.88) with a >= +5pp
15-46d segment-accuracy gain?  Otherwise STOP (no GPU training).

Rule-check status (from the official materials available in-repo: 10
screenshots summarised in v3/results/competition_facts.md, the data guide):
    * the test set is described as providing injection/production raw data for
      2026-03-01..05-31 with empty labels to be predicted;
    * the anti-cheating clause targets hidden-label/data leakage; there is no
      explicit statement permitting or forbidding post-target raw covariates;
    * therefore: UNRESOLVED -> research only; no submission package may use
      this information until the organisers confirm.  final_jointrank is
      untouched.

Design
    regimes (raw visibility cut for the *new* block):
        origin : no post-origin raw (the new block is fully masked; the
                 established V2 features stay per-row as-of-target)
        target : raw <= target date (block fully masked; equivalent to the
                 established causal pipeline)
        pm14   : raw <= target + 14 days
        full   : raw <= min(target + 45, raw end of the fold)
    new nonlinear block per (group, indicator, target date):
        per channel (injection vol/pressure/temp, own production metric,
        joint production mean): future mean/std/half-window trend/change-point
        count/innovation-vs-EWMA/availability at h in 1,3,7,14,30,45 and past
        mirrors at h in 7,14,30,45; two-sided availability masks.
    negative controls (full regime): block row-permutation within groups,
        time-reversed series, value-permuted series.
    schema/missingness audit: per-month coverage and missing rates for train
        and test raw; INJ_LIQ_DAILY (100% missing) excluded; missing != zero
        documented.

Pre-registered decision (identical to the R11 comment):
    GO to P1 iff full regime A-like official score >= 65.88 (Mantis + 3)
    AND 15-46d acc >= baseline + 5pp AND the secondary block does not
    collapse.  Otherwise STOP.

Usage:
    .venv/bin/python -m v3.future_raw_audit --data-dir ./data \\
        --out v3/results/r11_p0_future_raw.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import _group_daily, read_dataset
from scoring import official_score, threshold_decision
from v3 import pipeline
from v3.scan import fit_xgb_heads, predict_xgb_heads

INDICATORS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
              "MAX_TUBING_PRES")
OWN_TAG = {"LIQ_PROD_DAILY": "LIQ", "OIL_PROD_DAILY": "OIL",
           "WATER_CUT": "WC", "WH_TEMP": "PT", "MAX_TUBING_PRES": "MTP"}
HORIZONS = (1, 3, 7, 14, 30, 45)
PAST_H = (7, 14, 30, 45)
FROZEN = dict(threshold=0.40, long_value=4)
LEAD_BUCKETS = ((1, 7), (8, 14), (15, 21), (22, 30), (31, 46), (15, 46))
HEAD_KWARGS = dict(trees=400, depth=5, device="cuda", max_bin=256, threads=8)
SEEDS = (42, 52, 62)
REGIMES = dict(origin=-1, target=0, pm14=14, full=45)
PRIMARY_ORIGIN = "2026-01-13"
SECONDARY_ORIGIN = "2026-01-27"
RAW_END = "2026-02-28"
MANTIS_SCORE = 62.883


def _log(msg):
    print(msg, flush=True)


def _r(v, d=4):
    return None if v is None else round(float(v), d)


def load_channels(ds):
    """Group-level daily channel matrices (dates x groups), NaN-aware."""
    ia, pa = _group_daily(ds)
    chans = {}
    vol = ia["INJ_VOL_DAILY"].unstack(0).sort_index()
    chans["INJVOL"] = np.log1p(vol.clip(lower=0))
    chans["PRES"] = ia["STEAM_INJ_PRES"].unstack(0).sort_index()
    chans["INJTEMP"] = ia["WH_TEMP"].unstack(0).sort_index()
    prod = {}
    for m, tag in OWN_TAG.items():
        s = pa[m].unstack(0).sort_index()
        prod[tag] = np.log1p(s.clip(lower=0)) if m in ("LIQ_PROD_DAILY",
                                                       "OIL_PROD_DAILY") else s
    chans.update(prod)
    joint = None
    for tag in OWN_TAG.values():
        s = prod[tag]
        joint = s if joint is None else joint.add(s, fill_value=np.nan)
    chans["JOINT"] = joint / len(OWN_TAG)
    return chans


def _block_for_channel(s, tag):
    """Future/past nonlinear features for one channel series ``s``."""
    out = {}
    diff = s.diff()
    std30 = s.rolling(30, min_periods=10).std()
    flag = (diff.abs() > 2.0 * std30).astype(float)
    ewma7 = s.ewm(span=7, min_periods=3).mean()
    scale = s.rolling(30, min_periods=10).std()
    obs = s.notna().astype(float)
    for h in HORIZONS:
        fut_mean = s.rolling(h, min_periods=1).mean().shift(-h)
        out[f"{tag}_fut_mean_h{h}"] = fut_mean
        if h >= 2:
            out[f"{tag}_fut_std_h{h}"] = s.rolling(
                h, min_periods=min(2, h)).std().shift(-h)
        half = max(h // 2, 1)
        later = s.rolling(half, min_periods=1).mean().shift(-half)
        earlier = s.rolling(half, min_periods=1).mean().shift(-h)
        out[f"{tag}_fut_trend_h{h}"] = (later - earlier) / (half / 2.0)
        out[f"{tag}_fut_cp_h{h}"] = (flag.rolling(h, min_periods=1).sum()
                                     .shift(-h))
        out[f"{tag}_fut_innov_h{h}"] = ((fut_mean - ewma7).abs()
                                        / (scale + 1e-6))
        out[f"{tag}_fut_avail_h{h}"] = (obs.rolling(h, min_periods=1).mean()
                                        .shift(-h))
    for h in PAST_H:
        out[f"{tag}_past_mean_h{h}"] = s.rolling(h, min_periods=1).mean()
        out[f"{tag}_past_std_h{h}"] = s.rolling(
            h, min_periods=min(2, h)).std()
        out[f"{tag}_past_avail_h{h}"] = obs.rolling(h,
                                                    min_periods=1).mean()
    return pd.DataFrame(out)


def build_block(chans, queries, origin, raw_end):
    """Assemble the maximal-visibility future block for the given rows.

    Vectorised: per (tag, group) the block frame is computed once and then
    re-indexed for all query rows through a (group, date) MultiIndex.
    """
    queries = queries.reset_index(drop=True)
    raw_end = pd.Timestamp(raw_end)
    dates = pd.to_datetime(queries.PROD_DATE).dt.normalize()
    groups = queries.WELL_GROUP_NAME.astype(str).to_numpy()
    inds = queries.PROD_INDICATOR.astype(str).to_numpy()
    idx = pd.MultiIndex.from_arrays([groups, dates], names=["g", "d"])

    frames = {}
    for tag, mat in chans.items():
        blocks = {}
        for g in mat.columns:
            blocks[str(g)] = _block_for_channel(mat[g].sort_index(), tag)
        big = pd.concat(blocks, names=["g", "d"])
        sel = big.reindex(idx)
        frames[tag] = sel
    n = len(queries)
    out = {}
    for tag in ("INJVOL", "PRES", "INJTEMP", "JOINT"):
        sel = frames[tag]
        for c in sel.columns:
            out[c] = sel[c].to_numpy(dtype=float)
    # own production channel: populated only for the row's indicator
    own_tags = sorted(set(OWN_TAG.values()))
    own_for = {t: (inds == [k for k, v in OWN_TAG.items() if v == t][0])
               for t in own_tags}
    for t in own_tags:
        sel = frames[t]
        mask = own_for[t]
        for c in sel.columns:
            col = np.full(n, np.nan)
            vals = sel[c].to_numpy(dtype=float)
            col[mask] = vals[mask]
            out[f"OWN_{c}"] = col
    block = pd.DataFrame(out)
    return block, None


def mask_regime(block, cut):
    """Mask the future columns beyond the visibility cut (cut <= 0 -> all)."""
    df = block.copy()
    fut_cols = [c for c in df.columns if "_fut_" in c]
    if cut <= 0:
        df[fut_cols] = np.nan
    else:
        drop = [c for c in fut_cols if int(c.rsplit("_h", 1)[1]) > cut]
        if drop:
            df[drop] = np.nan
    return df


def reverse_series(chans):
    out = {}
    for tag, mat in chans.items():
        rev = mat.sort_index().copy()
        for g in rev.columns:
            col = rev[g].to_numpy()
            rev[g] = col[::-1]
        out[tag] = rev
    return out


def permute_series(chans, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for tag, mat in chans.items():
        p = mat.sort_index().copy()
        for g in p.columns:
            col = p[g].to_numpy().copy()
            p[g] = col[rng.permutation(len(col))]
        out[tag] = p
    return out


def evaluate(y, p, s, dates, inds, origin):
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
    per_ind = {}
    for ind in sorted(set(np.asarray(inds).tolist())):
        m = np.asarray(inds) == ind
        per_ind[str(ind)] = _r(np.mean((values[m] <= 3) == (y[m] <= 3)))
    return dict(rows=int(len(y)), score=_r(met["score"]),
                segment_accuracy=_r(met["segment_accuracy"]),
                short_mae=_r(met["short_mae"]),
                long_mae=_r(met["long_mae"]),
                per_lead_acc=per_lead, per_indicator_acc=per_ind)


def fit_predict(xt, yt, xw, log, tag, seeds=SEEDS, self_train=False):
    t0 = time.time()
    bundles = [fit_xgb_heads(xt, yt, trees=HEAD_KWARGS["trees"],
                             threads=HEAD_KWARGS["threads"], seed=s,
                             device=HEAD_KWARGS["device"],
                             depth=HEAD_KWARGS["depth"],
                             max_bin=HEAD_KWARGS["max_bin"])
               for s in seeds]
    ps, ss, ls = [], [], []
    for b in bundles:
        p, sv, lv = predict_xgb_heads(b, xw)
        ps.append(p)
        ss.append(sv)
        ls.append(lv)
    out = dict(p=np.clip(np.mean(ps, axis=0), 0.001, 0.999),
               s=np.clip(np.mean(ss, axis=0), 0, 3),
               l=np.clip(np.mean(ls, axis=0), 4, 45),
               runtime_s=round(time.time() - t0, 1))
    log(f"[p0] {tag}: fitted {len(seeds)} seeds in {out['runtime_s']}s")
    return out


def bootstrap_delta(y, p_a, p_b, s, draws=300, seed=5):
    rng = np.random.default_rng(seed)
    va = threshold_decision(p_a, s, FROZEN["threshold"], FROZEN["long_value"])
    vb = threshold_decision(p_b, s, FROZEN["threshold"], FROZEN["long_value"])
    n = len(y)
    d = []
    for _ in range(draws):
        idx = rng.integers(0, n, size=n)
        d.append(official_score(y[idx], va[idx])["score"]
                 - official_score(y[idx], vb[idx])["score"])
    return dict(mean=_r(np.mean(d)), ci=[_r(np.percentile(d, 2.5)),
                                         _r(np.percentile(d, 97.5))],
                draws=draws)


def schema_audit(ds, data_dir):
    """Monthly coverage/missingness comparison train vs test raw."""
    out = {}
    test_inj = pd.read_csv(Path(data_dir) / "test" / "well_inj_data.csv",
                           parse_dates=["PROD_DATE"])
    test_prod = pd.read_csv(Path(data_dir) / "test" / "well_prod_data.csv",
                            parse_dates=["PROD_DATE"])
    for name, df, cols in (
            ("train_inj", ds["inj"],
             ["INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP", "STEAM_INJ_PRES"]),
            ("test_inj", test_inj,
             ["INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP", "STEAM_INJ_PRES"]),
            ("train_prod", ds["prod"],
             ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
              "MAX_TUBING_PRES"]),
            ("test_prod", test_prod,
             ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
              "MAX_TUBING_PRES"])):
        d = df.copy()
        d["ym"] = pd.to_datetime(d.PROD_DATE).dt.to_period("M").astype(str)
        rows = {}
        for ym, part in d.groupby("ym"):
            rows[ym] = dict(
                rows=int(len(part)),
                days=int(part.PROD_DATE.dt.normalize().nunique()),
                missing={c: _r(part[c].isna().mean(), 3) for c in cols},
                wells=int(part.WELL_NAME.nunique()),
                groups=int(part.WELL_GROUP_NAME.nunique()))
        out[name] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="v3/results/r11_p0_future_raw.json")
    ap.add_argument("--origins", default=f"{PRIMARY_ORIGIN},{SECONDARY_ORIGIN}")
    ap.add_argument("--seeds", default="42,52,62")
    args = ap.parse_args()
    t_start = time.time()
    seeds = tuple(int(s) for s in args.seeds.split(","))

    ds = read_dataset(args.data_dir, need_test=False)
    chans = load_channels(ds)
    labels = ds["labels"].copy()
    labels["PROD_DATE"] = pd.to_datetime(labels.PROD_DATE).dt.normalize()
    report = dict(date=pd.Timestamp.now().strftime("%F %T"), args=vars(args),
                  rule_check=dict(
                      status="UNRESOLVED",
                      basis=("official materials (10 screenshots / facts / "
                             "data guide) describe the test raw as provided "
                             "and target the hidden labels in the anti-"
                             "cheating clause; no explicit permission or "
                             "prohibition for post-target raw covariates"),
                      action=("research only; no submission package may use "
                              "future raw until the organisers confirm; "
                              "final_jointrank untouched")))
    _log("[A] schema/missingness audit ...")
    report["schema_audit"] = schema_audit(ds, args.data_dir)

    from v3.dense_regime_backtest import _unique_columns

    for origin in (o.strip() for o in args.origins.split(",")):
        _log(f"[B] fold {origin} ...")
        horizon = int((pd.Timestamp(RAW_END) - pd.Timestamp(origin)).days)
        fold = pipeline.build_fold(args.data_dir, f"D_{origin}", origin,
                                   horizon=horizon, with_v2=True,
                                   max_rows=70000)
        xt = _unique_columns(fold.xt)
        xw = _unique_columns(fold.xw)
        yt = np.asarray(fold.yt, int)
        yw = np.asarray(fold.yw, int)
        qtrain = fold.qtrain
        qwindow = fold.qwindow
        raw_end = pd.Timestamp(RAW_END)
        _log(f"    xt={xt.shape} xw={xw.shape} yw={len(yw)}")
        block_train, _ = build_block(chans, qtrain, origin, raw_end)
        block_window, _ = build_block(chans, qwindow, origin, raw_end)
        _log(f"    block cols={block_train.shape[1]}")
        # strict regime: the same block indexed at the origin (past as-of
        # origin; all future columns masked)
        oq_train = qtrain.copy()
        oq_train["PROD_DATE"] = pd.Timestamp(origin)
        oq_window = qwindow.copy()
        oq_window["PROD_DATE"] = pd.Timestamp(origin)
        origin_past_train, _ = build_block(chans, oq_train, origin, raw_end)
        origin_past_window, _ = build_block(chans, oq_window, origin, raw_end)

        def assemble(block, origin_past, cut):
            if cut == -1:
                df = mask_regime(origin_past, 0)
                df = df.reindex(columns=block.columns)
            else:
                df = mask_regime(block, cut)
            return df.reset_index(drop=True)

        results = {}
        preds = {}
        regimes_run = (REGIMES if origin == PRIMARY_ORIGIN
                       else {k: REGIMES[k] for k in ("target", "full")})
        for name, cut in regimes_run.items():
            bt = assemble(block_train, origin_past_train, cut)
            bw = assemble(block_window, origin_past_window, cut)
            xt_full = pd.concat([xt.reset_index(drop=True), bt], axis=1)
            xw_full = pd.concat([xw.reset_index(drop=True), bw], axis=1)
            fit = fit_predict(xt_full, yt, xw_full, _log,
                              f"{origin}:{name}", seeds=seeds)
            preds[name] = fit
            results[name] = evaluate(yw, fit["p"], fit["s"],
                                     qwindow.PROD_DATE,
                                     qwindow.PROD_INDICATOR, origin)
            _log(f"    {name}: score={results[name]['score']} "
                 f"acc={results[name]['segment_accuracy']} "
                 f"15-46d={results[name]['per_lead_acc'].get('15-46d')}")
        # negative controls on the full regime (primary origin only)
        controls = {}
        ctrl_preds = {}
        control_specs = (("perm_rows", None),
                         ("reverse", reverse_series(chans)),
                         ("perm_series", permute_series(chans, seed=7)))
        if origin != PRIMARY_ORIGIN:
            control_specs = ()
        for cname, series in control_specs:
            if series is None:
                rng = np.random.default_rng(11)
                bt = block_train.copy()
                bw = block_window.copy()
                for g in qtrain.WELL_GROUP_NAME.unique():
                    tri = np.flatnonzero(qtrain.WELL_GROUP_NAME == g)
                    bt.iloc[tri] = bt.iloc[tri].to_numpy()[
                        rng.permutation(len(tri))]
                for g in qwindow.WELL_GROUP_NAME.unique():
                    wri = np.flatnonzero(qwindow.WELL_GROUP_NAME == g)
                    bw.iloc[wri] = bw.iloc[wri].to_numpy()[
                        rng.permutation(len(wri))]
            else:
                bt, _ = build_block(series, qtrain, origin, raw_end)
                bw, _ = build_block(series, qwindow, origin, raw_end)
            xt_full = pd.concat([xt.reset_index(drop=True),
                                 bt.reset_index(drop=True)], axis=1)
            xw_full = pd.concat([xw.reset_index(drop=True),
                                 bw.reset_index(drop=True)], axis=1)
            fit = fit_predict(xt_full, yt, xw_full, _log,
                              f"{origin}:ctrl_{cname}", seeds=seeds)
            ctrl_preds[cname] = fit
            controls[cname] = evaluate(yw, fit["p"], fit["s"],
                                       qwindow.PROD_DATE,
                                       qwindow.PROD_INDICATOR, origin)
            _log(f"    ctrl {cname}: score={controls[cname]['score']} "
                 f"acc={controls[cname]['segment_accuracy']} "
                 f"15-46d={controls[cname]['per_lead_acc'].get('15-46d')}")
        # bootstrap deltas vs the target regime
        deltas = {}
        if "target" in preds and "full" in preds:
            deltas["full_vs_target"] = bootstrap_delta(
                yw, preds["full"]["p"], preds["target"]["p"],
                preds["full"]["s"])
        if "target" in preds:
            for cname in controls:
                deltas[f"ctrl_{cname}_vs_target"] = bootstrap_delta(
                    yw, ctrl_preds[cname]["p"], preds["target"]["p"],
                    preds["target"]["s"])
        report.setdefault("origins", {})[origin] = dict(
            horizon=horizon, rows=int(len(yw)), results=results,
            controls=controls, bootstrap_deltas=deltas,
            feature_cols=int(block_train.shape[1]))

    # pre-registered gate on the primary origin
    primary = report["origins"].get(PRIMARY_ORIGIN)
    gate = dict(go=False, reasons=[])
    if primary:
        res = primary["results"]
        base = res.get("target", {})
        full = res.get("full", {})
        base15 = (base.get("per_lead_acc") or {}).get("15-46d")
        full15 = (full.get("per_lead_acc") or {}).get("15-46d")
        ok_score = full.get("score") is not None and full["score"] >= 65.88
        ok_15 = (base15 is not None and full15 is not None
                 and full15 - base15 >= 0.05)
        delta15 = (_r(full15 - base15)
                   if (full15 is not None and base15 is not None) else None)
        # secondary block no-collapse check
        sec = report["origins"].get(SECONDARY_ORIGIN)
        ok_sec = True
        if sec:
            s_full = sec["results"].get("full", {}).get("score")
            s_tgt = sec["results"].get("target", {}).get("score")
            if s_full is not None and s_tgt is not None:
                ok_sec = s_full >= s_tgt - 1.0
        gate.update(dict(
            go=bool(ok_score and ok_15 and ok_sec),
            full_score=full.get("score"), target_score=base.get("score"),
            mantis_reference=MANTIS_SCORE, threshold=65.88,
            full_15_46=full15, target_15_46=base15, delta_15_46=(
                _r(full15 - base15) if (full15 is not None
                                        and base15 is not None) else None),
            secondary_no_collapse=ok_sec,
            reasons=(
                ([] if ok_score else
                 [f"score {full.get('score')} < 65.88"]) +
                ([] if ok_15 else
                 [f"15-46d delta {delta15} < +0.05"]) +
                ([] if ok_sec else ["secondary block collapsed"]))))
    report["gate"] = gate
    report["runtime_s"] = round(time.time() - t_start, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=float), encoding="utf8")
    _log(f"[r11-p0] wrote {args.out} ({report['runtime_s']}s) gate={gate}")
    _render_md(report, out.with_suffix(".md"))


def _render_md(report, path):
    lines = ["# R11 P0 全时域未来 raw 审计", "",
             f"- 规则核查：{report['rule_check']['status']}（"
             f"{report['rule_check']['basis']}）→ 只做研究，不制作正式提交包",
             f"- 运行：{report['runtime_s']}s（CPU 特征 + GPU XGB；单卡 4060）",
             ""]
    for origin, res in report.get("origins", {}).items():
        lines += [f"## 原点 {origin}（{res['rows']} 行，"
                  f"{res['feature_cols']} 个未来块特征）", "",
                  "| 可见性 | score | acc | sMAE | lMAE | 1-7d | 15-46d |",
                  "|--------|-------|-----|------|------|------|--------|"]
        for name, m in res["results"].items():
            pl = m["per_lead_acc"]
            lines.append(f"| {name} | {m['score']} | {m['segment_accuracy']} "
                         f"| {m['short_mae']} | {m['long_mae']} | "
                         f"{pl.get('1-7d')} | {pl.get('15-46d')} |")
        if res["controls"]:
            lines += ["", "负控制（full 可见性同配方）：", "",
                      "| 控制 | score | acc | 15-46d |",
                      "|------|-------|-----|--------|"]
            for name, m in res["controls"].items():
                lines.append(f"| {name} | {m['score']} | "
                             f"{m['segment_accuracy']} | "
                             f"{m['per_lead_acc'].get('15-46d')} |")
        if res["bootstrap_deltas"]:
            lines += ["", "bootstrap Δ（行级 300 次）："]
            for k, v in res["bootstrap_deltas"].items():
                lines.append(f"- {k}: mean {v['mean']} CI {v['ci']}")
        lines.append("")
    g = report["gate"]
    lines += ["## 预注册门槛", "",
              f"- GO = **{g['go']}**；full {g.get('full_score')} vs 门槛 "
              f"{g.get('threshold')}（Mantis {g.get('mantis_reference')}）；"
              f"15-46d Δ={g.get('delta_15_46')}；"
              f"次块不坍塌={g.get('secondary_no_collapse')}",
              f"- 理由：{g.get('reasons')}", ""]
    path.write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
