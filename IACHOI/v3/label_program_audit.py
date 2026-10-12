"""R12 A: label-generation program fingerprint audit (CPU).

Questions (R12-A):
    1. Is the 4/5/7/8 gap (excluding 6), the 6 spike and the 44<->45 shift a
       global codebook/version effect or a Simpson confound of changing
       sample composition?  Group-level holdouts + same-group cross-era
       matching.
    2. Are the conditional transitions y_{t+1} predictable from calendar,
       group, indicator, last value, dwell and *causal* raw features?  The
       audit deliberately separates the two tasks: "update day" prediction
       vs "post-update value" prediction.
    3. Event study on cross-group synchronised update days: uniform mapping
       y_after = F(y_before, indicator)?  Can sync days be predicted *in
       advance* from date rules (rolling forward to unseen dates)?
    4. Sampling days vs true state changes are kept strictly apart (sparse
       months must not be filled as "unchanged").
    5. New reports are strict JSON (allow_nan=False, explicit nulls).

Protocol: identification 2025-07..08 / selection 2025-09 / cross-era
diagnostic 2026-01 prefix / exposed confirmatory A-like 2026-01-14..02-28.
No hidden test labels are ever read.

Usage:
    .venv/bin/python -m v3.label_program_audit --data-dir ./data \\
        --out v3/results/r12_program_audit.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from features import _group_daily, read_dataset

INDICATORS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
              "MAX_TUBING_PRES")
DENSE = ("2026-01-01", "2026-02-28")
JS = ("2025-07-01", "2025-09-30")
ID_ERA = ("2025-07-01", "2025-08-31")
SEL_ERA = ("2025-09-01", "2025-09-30")
A_LIKE = ("2026-01-14", "2026-02-28")


def _log(msg):
    print(msg, flush=True)


def _r(v, d=4):
    return None if v is None else round(float(v), d)


def strict(obj):
    """Recursively replace NaN/inf with None for allow_nan=False JSON."""
    if isinstance(obj, dict):
        return {k: strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strict(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def load_labels(data_dir):
    ds = read_dataset(data_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["PROD_DATE"] = pd.to_datetime(labels.PROD_DATE).dt.normalize()
    return ds, labels


# --------------------------------------------------------------------------
# A1: codebook / era / Simpson audit
# --------------------------------------------------------------------------
def codebook_audit(labels):
    out = {}
    for name, (lo, hi) in (("jul_sep", JS), ("dense", DENSE)):
        part = labels[(labels.PROD_DATE >= lo) & (labels.PROD_DATE <= hi)]
        h = part.OPTIMAL_LAG_DAYS.value_counts()
        out[name] = dict(
            n=int(len(part)),
            gap_4_5_7_8=int(sum(h.get(v, 0) for v in (4, 5, 7, 8))),
            mass6=int(h.get(6, 0)), mass44=int(h.get(44, 0)),
            mass45=int(h.get(45, 0)))
    # per-group 6-mass and gap-mass (within dense) -> is the spike universal?
    dense = labels[(labels.PROD_DATE >= DENSE[0]) & (labels.PROD_DATE <= DENSE[1])]
    per_group = []
    for g, part in dense.groupby("WELL_GROUP_NAME"):
        n = len(part)
        per_group.append(dict(
            group=str(g), n=n,
            six=float((part.OPTIMAL_LAG_DAYS == 6).mean()),
            gap=float(part.OPTIMAL_LAG_DAYS.isin([4, 5, 7, 8]).mean()),
            cap44=float((part.OPTIMAL_LAG_DAYS == 44).mean()),
            cap45=float((part.OPTIMAL_LAG_DAYS == 45).mean())))
    six = np.asarray([p["six"] for p in per_group])
    gap = np.asarray([p["gap"] for p in per_group])
    out["per_group_dense"] = dict(
        groups=len(per_group),
        six_groups_with_mass=int((six > 0).sum()),
        six_median=_r(np.median(six)), six_max=_r(six.max()),
        gap_groups_with_mass=int((gap > 0).sum()),
        gap_median=_r(np.median(gap)),
        six_top5=sorted(per_group, key=lambda p: -p["six"])[:5])
    # same-group cross-era matching: the 29 groups present in both eras
    js = labels[(labels.PROD_DATE >= JS[0]) & (labels.PROD_DATE <= JS[1])]
    common = sorted(set(js.WELL_GROUP_NAME) & set(dense.WELL_GROUP_NAME))
    rows = []
    for g in common:
        a = js[js.WELL_GROUP_NAME == g].OPTIMAL_LAG_DAYS
        b = dense[dense.WELL_GROUP_NAME == g].OPTIMAL_LAG_DAYS
        if not len(a) or not len(b):
            continue
        rows.append(dict(
            group=str(g), n_js=len(a), n_dense=len(b),
            js_44=int((a == 44).sum()), js_45=int((a == 45).sum()),
            dense_44=int((b == 44).sum()), dense_45=int((b == 45).sum()),
            js_six=int((a == 6).sum()), dense_six=int((b == 6).sum())))
    m = pd.DataFrame(rows)
    if m.empty:
        m = pd.DataFrame(columns=["group", "n_js", "n_dense", "js_44",
                                  "js_45", "dense_44", "dense_45",
                                  "js_six", "dense_six"])
    out["same_group_cross_era"] = dict(
        groups=len(m),
        js_44_total=int(m.js_44.sum()), js_45_total=int(m.js_45.sum()),
        dense_44_total=int(m.dense_44.sum()),
        dense_45_total=int(m.dense_45.sum()),
        js_six_total=int(m.js_six.sum()),
        dense_six_total=int(m.dense_six.sum()),
        top_js44=sorted(rows, key=lambda r: -r["js_44"])[:4])
    # per-indicator dense gap/six
    per_ind = {}
    for m_, part in dense.groupby("PROD_INDICATOR"):
        per_ind[str(m_)] = dict(
            n=int(len(part)),
            gap=int(part.OPTIMAL_LAG_DAYS.isin([4, 5, 7, 8]).sum()),
            six=int((part.OPTIMAL_LAG_DAYS == 6).sum()),
            m44=int((part.OPTIMAL_LAG_DAYS == 44).sum()),
            m45=int((part.OPTIMAL_LAG_DAYS == 45).sum()))
    out["per_indicator_dense"] = per_ind
    return out


# --------------------------------------------------------------------------
# A2: transition predictability (update day vs post-update value)
# --------------------------------------------------------------------------
def _transition_frame(labels, raw):
    """Adjacent label-day pairs with causal features as of the previous day.

    Anti-leakage rule: every feature for day ``i`` is computed from strictly
    past information only.  In particular ``dwell_since_update`` uses the
    last *past* update (a change strictly before day ``i``); the current
    day's label is only folded into ``last_update`` after the row has been
    emitted, so it can serve the *next* day (teacher forcing with past-only
    inputs).
    """
    rows = []
    for (g, m), part in labels.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        y = part.OPTIMAL_LAG_DAYS.to_numpy(float)
        d = pd.DatetimeIndex(part.PROD_DATE)
        last_update = None
        for i in range(1, len(y)):
            gap = (d[i] - d[i - 1]).days
            if gap == 1:
                feats = raw.get((g, m), {})
                dwell = ((d[i] - last_update).days
                         if last_update is not None else 999)
                rows.append(dict(
                    g=str(g), m=str(m), date=d[i], y_prev=y[i - 1],
                    y_next=y[i], is_update=int(y[i] != y[i - 1]),
                    dy=y[i] - y[i - 1],
                    dwell_days=gap,
                    dwell_since_update=dwell,
                    dom=d[i].day, dow=d[i].dayofweek,
                    is_month_start=int(d[i].day == 1),
                    is_month_end=int(d[i].is_month_end),
                    days_since_month_start=d[i].day - 1,
                    **{k: _lookup(feats.get(k), d[i]) for k in
                       ("dlogvol1", "dlogvol7", "active", "dprod7")}))
            # fold the current-day update into the state only *after* the
            # row's features were produced
            if y[i] != y[i - 1]:
                last_update = d[i]
    return pd.DataFrame(rows)


def _lookup(series, date):
    if series is None:
        return np.nan
    try:
        sub = series.loc[:date].dropna()
        return float(sub.iloc[-1]) if len(sub) else np.nan
    except (KeyError, IndexError):
        return np.nan


def build_raw_causal(labels, ds):
    """Causal raw features keyed by (group, indicator) as Series."""
    ia, pa = _group_daily(ds)
    vol = ia["INJ_VOL_DAILY"].unstack(0).sort_index()
    lv = np.log1p(vol.clip(lower=0))
    d1 = lv.diff(1)
    d7 = lv.diff(7)
    active = vol.notna().astype(float)
    out = {}
    for m in INDICATORS:
        if m not in pa.columns:
            continue
        s = pa[m].unstack(0).sort_index()
        if m in ("LIQ_PROD_DAILY", "OIL_PROD_DAILY"):
            s = np.log1p(s.clip(lower=0))
        ds7 = s.diff(7)
        for g in labels[labels.PROD_INDICATOR == m].WELL_GROUP_NAME.unique():
            g = str(g)
            if g not in d1.columns:
                continue
            out[(g, m)] = dict(
                dlogvol1=d1[g], dlogvol7=d7[g], active=active[g],
                dprod7=ds7[g] if g in ds7.columns else None)
    return out


def _fit_eval_auc(train, test, features, target="is_update"):
    tr = train.dropna(subset=features)
    te = test.dropna(subset=features)
    if len(tr) < 50 or len(te) < 30 or tr[target].nunique() < 2 \
            or te[target].nunique() < 2:
        return None
    lr = LogisticRegression(max_iter=500, C=1.0)
    lr.fit(tr[features], tr[target])
    p = lr.predict_proba(te[features])[:, 1]
    return _r(roc_auc_score(te[target], p))


def transition_audit(labels, ds):
    raw = build_raw_causal(labels, ds)
    df = _transition_frame(labels, raw)
    out = dict(rows=int(len(df)), update_rate=_r(df.is_update.mean()))
    cal = ["is_month_start", "is_month_end", "dow", "dom"]
    raw_f = ["dlogvol1", "dlogvol7", "active", "dprod7"]
    state = ["y_prev", "dwell_days"]
    combos = dict(calendar=cal, raw=raw_f, state=state,
                  calendar_raw=cal + raw_f, all=cal + raw_f + state)
    eras = dict(identification=ID_ERA, selection=SEL_ERA,
                dense=A_LIKE, jul_sep=JS)
    frames = {k: df[(df.date >= lo) & (df.date <= hi)]
              for k, (lo, hi) in eras.items()}
    res = {}
    for name, feats in combos.items():
        res[name] = dict(
            id_to_sel=_fit_eval_auc(frames["identification"],
                                    frames["selection"], feats),
            id_to_dense=_fit_eval_auc(frames["identification"],
                                      frames["dense"], feats),
            julsep_to_dense=_fit_eval_auc(frames["jul_sep"],
                                          frames["dense"], feats))
    out["update_day_auc"] = res
    # permutation control on the best combo (shuffle features within group)
    rng = np.random.default_rng(7)
    ctrl = {}
    for name, feats in combos.items():
        tr = frames["identification"].dropna(subset=feats).copy()
        te = frames["selection"].dropna(subset=feats).copy()
        if len(tr) < 50 or len(te) < 30 or tr.is_update.nunique() < 2:
            continue
        aucs = []
        for _ in range(20):
            tr_n = tr.reset_index(drop=True).copy()
            for g, idx in tr_n.groupby("g").indices.items():
                for f in feats:
                    tr_n.loc[idx, f] = tr_n.loc[idx, f].to_numpy()[
                        rng.permutation(len(idx))]
            lr = LogisticRegression(max_iter=300, C=1.0)
            lr.fit(tr_n[feats], tr_n.is_update)
            if te.is_update.nunique() > 1:
                aucs.append(roc_auc_score(
                    te.is_update, lr.predict_proba(te[feats])[:, 1]))
        if aucs:
            ctrl[name] = dict(null_mean=_r(np.mean(aucs)),
                              null_p95=_r(np.percentile(aucs, 95)))
    out["update_day_perm_null"] = ctrl
    # post-update value prediction (conditional on update)
    upd = df[df.is_update == 1].copy()
    res2 = {}
    for name, feats in combos.items():
        tr = upd[(upd.date >= ID_ERA[0]) & (upd.date <= ID_ERA[1])].dropna(
            subset=feats)
        te = upd[(upd.date >= SEL_ERA[0]) & (upd.date <= SEL_ERA[1])].dropna(
            subset=feats)
        if len(tr) < 30 or len(te) < 20:
            res2[name] = None
            continue
        lr = LogisticRegression(max_iter=300)
        lr.fit(tr[feats], (tr.y_next <= 3).astype(int))
        p = lr.predict_proba(te[feats])[:, 1]
        res2[name] = dict(
            n=int(len(te)),
            short_agreement=_r(np.mean((p >= 0.5)
                                       == (te.y_next <= 3).astype(bool))),
            persistence_short_agreement=_r(np.mean(
                (te.y_prev <= 3) == (te.y_next <= 3))),
            exact=_r(np.mean(np.rint(np.where(p >= 0.5, np.minimum(
                te.y_prev, 3), np.maximum(te.y_prev, 4))) == te.y_next)))
    out["post_update_value"] = res2
    return out


# --------------------------------------------------------------------------
# A3: synchronised update days
# --------------------------------------------------------------------------
def sync_audit(labels):
    """Daily update counts + uniform mapping + advance predictability."""
    out = {}
    for name, (lo, hi) in (("jul_sep", JS), ("dense", DENSE)):
        part = labels[(labels.PROD_DATE >= lo) & (labels.PROD_DATE <= hi)]
        per_day = {}
        for (g, m), grp in part.groupby(["WELL_GROUP_NAME",
                                         "PROD_INDICATOR"]):
            grp = grp.sort_values("PROD_DATE")
            y = grp.OPTIMAL_LAG_DAYS.to_numpy(float)
            d = pd.DatetimeIndex(grp.PROD_DATE)
            upd = d[1:][y[1:] != y[:-1]]
            for dd in upd:
                per_day[dd] = per_day.get(dd, 0) + 1
        s = pd.Series(per_day).sort_index()
        thr = np.percentile(s.to_numpy(), 90) if len(s) else 0
        sync_days = s[s >= thr]
        out[name] = dict(
            update_events=int(s.sum()), days=int(len(s)),
            mean_per_day=_r(s.mean()),
            top_days={str(d.date()): int(c) for d, c in
                      s.sort_values(ascending=False).head(8).items()},
            sync_threshold=_r(thr),
            sync_days=[str(d.date()) for d in sync_days.index])
        # uniform mapping on sync days: dy distribution per indicator
        maps = {}
        for m in INDICATORS:
            dys = []
            for (g, mm), grp in part.groupby(["WELL_GROUP_NAME",
                                              "PROD_INDICATOR"]):
                if mm != m:
                    continue
                grp = grp.sort_values("PROD_DATE")
                y = grp.OPTIMAL_LAG_DAYS.to_numpy(float)
                d = pd.DatetimeIndex(grp.PROD_DATE)
                for i in range(1, len(y)):
                    if y[i] != y[i - 1] and (d[i] - d[i - 1]).days == 1 \
                            and d[i] in sync_days.index:
                        dys.append(y[i] - y[i - 1])
            if not dys:
                continue
            dys = np.asarray(dys)
            vc = pd.Series(dys).value_counts()
            maps[str(m)] = dict(
                n=len(dys), top_dy=int(vc.index[0]),
                top_share=_r(vc.iloc[0] / len(dys)),
                share_plus1=_r(np.mean(dys == 1)),
                share_minus1=_r(np.mean(dys == -1)))
        out[name]["sync_day_dy_by_indicator"] = maps
    # advance predictability of dense sync days from date features
    dense = labels[(labels.PROD_DATE >= DENSE[0]) & (labels.PROD_DATE <= DENSE[1])]
    per_day = {}
    for (g, m), grp in dense.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        grp = grp.sort_values("PROD_DATE")
        y = grp.OPTIMAL_LAG_DAYS.to_numpy(float)
        d = pd.DatetimeIndex(grp.PROD_DATE)
        for dd in d[1:][y[1:] != y[:-1]]:
            per_day[dd] = per_day.get(dd, 0) + 1
    s = pd.Series(per_day).sort_index()
    cal = pd.date_range(DENSE[0], DENSE[1], freq="D")
    rows = []
    last_sync = None
    for d in cal:
        cnt = int(s.get(d, 0))
        rows.append(dict(date=d, sync=int(cnt >= 60),
                         cnt=cnt, dom=d.day, dow=d.dayofweek,
                         is_month_start=int(d.day == 1),
                         is_month_end=int(d.is_month_end),
                         days_since_sync=(d - last_sync).days
                         if last_sync is not None else 999))
        if cnt >= 60:
            last_sync = d
    f = pd.DataFrame(rows)
    # rolling-origin evaluation: fit on the first 30 days, test on the rest
    tr = f[f.date < "2026-02-01"].dropna()
    te = f[f.date >= "2026-02-01"].dropna()
    auc = None
    if tr.sync.nunique() > 1 and te.sync.nunique() > 1:
        feats = ["dom", "dow", "is_month_start", "is_month_end",
                 "days_since_sync"]
        lr = LogisticRegression(max_iter=300)
        lr.fit(tr[feats], tr.sync)
        auc = _r(roc_auc_score(te.sync, lr.predict_proba(te[feats])[:, 1]))
    out["dense_advance_predictability"] = dict(
        n_days=int(len(f)), sync_days=int(f.sync.sum()),
        rolling_auc_feb=auc,
        note=("features use only dates and past sync days; the February "
              "evaluation is confirmatory (exposed), not a fresh holdout"))
    return out


# --------------------------------------------------------------------------
# A4/A5: sampling vs state + strict JSON
# --------------------------------------------------------------------------
def sampling_note(labels):
    monthly = labels.groupby(
        labels.PROD_DATE.dt.to_period("M")).agg(
        rows=("OPTIMAL_LAG_DAYS", "size"),
        days=("PROD_DATE", "nunique"))
    return dict(
        monthly={str(k): dict(rows=int(v["rows"]), days=int(v["days"]))
                 for k, v in monthly.iterrows()},
        rule=("adjacent-label-day pairs only; sparse months are never "
              "filled as 'unchanged'"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="v3/results/r12_program_audit.json")
    args = ap.parse_args()
    t0 = time.time()
    ds, labels = load_labels(args.data_dir)
    report = dict(date=pd.Timestamp.now().strftime("%F %T"), args=vars(args),
                  protocol=dict(
                      identification=list(ID_ERA), selection=list(SEL_ERA),
                      cross_era=list(DENSE), exposed_confirm=list(A_LIKE),
                      note=("A-like has been read in R7-R11; 2025-09 is the "
                            "legitimate model-selection month")))
    _log("[A1] codebook / Simpson audit ...")
    report["codebook"] = codebook_audit(labels)
    _log("[A2] transition predictability ...")
    report["transitions"] = transition_audit(labels, ds)
    _log("[A3] synchronised update days ...")
    report["sync"] = sync_audit(labels)
    _log("[A4/A5] sampling note + strict JSON ...")
    report["sampling"] = sampling_note(labels)
    report["runtime_s"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(strict(report), indent=2, ensure_ascii=False,
                      allow_nan=False)
    out.write_text(text, encoding="utf8")
    # prove strict parsing works
    json.loads(text)
    _log(f"[r12-a] wrote {args.out} ({report['runtime_s']}s)")
    _render_md(report, out.with_suffix(".md"))


def _render_md(report, path):
    c = report["codebook"]
    lines = ["# R12-A 标签生成程序指纹审计", "",
             "- 协议：识别 07-08 / 选择 09 / 跨时代 01-02（已暴露）",
             f"- 运行 {report['runtime_s']}s（CPU）", "",
             "## A1 码本/时代/Simpson", "",
             f"- jul_sep: gap(4/5/7/8)={c['jul_sep']['gap_4_5_7_8']} "
             f"six={c['jul_sep']['mass6']} 44={c['jul_sep']['mass44']} "
             f"45={c['jul_sep']['mass45']}（n={c['jul_sep']['n']}）",
             f"- dense: gap={c['dense']['gap_4_5_7_8']} "
             f"six={c['dense']['mass6']} 44={c['dense']['mass44']} "
             f"45={c['dense']['mass45']}（n={c['dense']['n']}）",
             f"- 组内 6 尖峰：{c['per_group_dense']['six_groups_with_mass']}"
             f"/{c['per_group_dense']['groups']} 组有质量，中位 "
             f"{c['per_group_dense']['six_median']}",
             f"- 同组跨时代 44/45：jul_sep {c['same_group_cross_era']['js_44_total']}"
             f"/{c['same_group_cross_era']['js_45_total']} → dense "
             f"{c['same_group_cross_era']['dense_44_total']}"
             f"/{c['same_group_cross_era']['dense_45_total']}", ""]
    t = report["transitions"]
    lines += ["## A2 转移可预测性（更新日 AUC）", "",
              f"- 行数 {t['rows']}，更新率 {t['update_rate']}",
              "| 特征组 | id→09 | id→dense | jul-sep→dense |",
              "|--------|-------|----------|---------------|"]
    for name, v in t["update_day_auc"].items():
        lines.append(f"| {name} | {v['id_to_sel']} | {v['id_to_dense']} | "
                     f"{v['julsep_to_dense']} |")
    lines += ["", f"- 置换零假说：{t['update_day_perm_null']}", ""]
    lines += ["## A2b 更新后数值（短段一致性）", "",
              "| 特征组 | n | short | persistence short |", "|---|---|---|---|"]
    for name, v in (t.get("post_update_value") or {}).items():
        if v:
            lines.append(f"| {name} | {v['n']} | {v['short_agreement']} | "
                         f"{v['persistence_short_agreement']} |")
    s = report["sync"]
    lines += ["", "## A3 同步日", ""]
    for era in ("jul_sep", "dense"):
        v = s[era]
        lines.append(f"- {era}: 更新事件 {v['update_events']}，日均 "
                     f"{v['mean_per_day']}，top 日 {v['top_days']}")
        lines.append(f"  - 同步日 Δy（按指标）："
                     f"{v.get('sync_day_dy_by_indicator')}")
    lines += ["", f"- 密集期同步日事先可预测性（2 月滚动）："
              f"{s['dense_advance_predictability']}", ""]
    path.write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
