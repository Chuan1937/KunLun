"""R13 P0: 2026 label-regime *segment* shift diagnostics (CPU).

Question: beyond the known 44/45 endpoint drift, did the conditional law of
``short = (lag <= 3)`` change between the 2025 and 2026 labelling regimes?
Only training labels and legal metadata are used; no hidden test labels.

Sections
    A  paired per-series short-rate differences across blocks
    B  fixed-effects logistic short ~ era + group + indicator with
       group-level bootstrap and a within-series conditional-randomisation
       null for the era coefficient (log-odds drift)
    C  cross-era conditional predictive drift on adjacent-day transitions
       (train one era -> test the other: AUC, ECE, calibration slope,
       worst-group short error)
    D  domain decomposition: is the drift in the short/long boundary or only
       in the long-value endpoints (44/45)?  Era-identifiability from the
       short indicator vs the long value.
    E  selection/metadata audit: label emission, group info, test calendar

Usage:
    .venv/bin/python -m v3.regime_shift_diagnostics --data-dir ./data \\
        --out v3/results/r13_regime_shift.json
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

from v3.label_program_audit import (build_raw_causal, load_labels, strict,
                                    _transition_frame)

BLOCKS = dict(jul_sep=("2025-07-01", "2025-09-30"),
              oct_dec=("2025-10-01", "2025-12-31"),
              jan_feb=("2026-01-01", "2026-02-28"))
ERA_A, ERA_B = "jul_sep", "jan_feb"
FEATURES = ["y_prev", "dwell_since_update", "dom", "dow", "is_month_start",
            "is_month_end", "days_since_month_start", "dlogvol1", "dlogvol7",
            "active", "dprod7"]


def _log(msg):
    print(msg, flush=True)


def _r(v, d=4):
    return None if v is None else round(float(v), d)


def common_series(labels, min_n=5):
    """(group, indicator) pairs with >=min_n labels in both compared blocks."""
    a = labels[(labels.PROD_DATE >= BLOCKS[ERA_A][0])
               & (labels.PROD_DATE <= BLOCKS[ERA_A][1])]
    b = labels[(labels.PROD_DATE >= BLOCKS[ERA_B][0])
               & (labels.PROD_DATE <= BLOCKS[ERA_B][1])]
    ca = a.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]).size()
    cb = b.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]).size()
    keys = sorted(set(ca[ca >= min_n].index) & set(cb[cb >= min_n].index))
    return keys


def paired_rates(labels, keys, seed=3, draws=500):
    rng = np.random.default_rng(seed)
    rows = []
    for g, m in keys:
        a = labels[(labels.WELL_GROUP_NAME == g)
                   & (labels.PROD_INDICATOR == m)
                   & (labels.PROD_DATE >= BLOCKS[ERA_A][0])
                   & (labels.PROD_DATE <= BLOCKS[ERA_A][1])]
        b = labels[(labels.WELL_GROUP_NAME == g)
                   & (labels.PROD_INDICATOR == m)
                   & (labels.PROD_DATE >= BLOCKS[ERA_B][0])
                   & (labels.PROD_DATE <= BLOCKS[ERA_B][1])]
        rows.append(dict(group=str(g), indicator=str(m),
                         n_a=len(a), n_b=len(b),
                         short_a=float((a.OPTIMAL_LAG_DAYS <= 3).mean()),
                         short_b=float((b.OPTIMAL_LAG_DAYS <= 3).mean())))
    df = pd.DataFrame(rows)
    df["delta"] = df.short_b - df.short_a
    groups = df.group.unique()
    boot = []
    for _ in range(draws):
        pick = rng.choice(groups, size=len(groups), replace=True)
        boot.append(df[df.group.isin(pick)].delta.mean())
    n_pos = int((df.delta > 0).sum())
    from math import comb
    p_sign = sum(comb(len(df), k) for k in range(n_pos, len(df) + 1)) / 2 ** len(df)
    return dict(n_series=int(len(df)),
                mean_short_a=_r(df.short_a.mean()),
                mean_short_b=_r(df.short_b.mean()),
                mean_delta=_r(df.delta.mean()),
                median_delta=_r(df.delta.median()),
                boot_ci=[_r(np.percentile(boot, 2.5)),
                         _r(np.percentile(boot, 97.5))],
                frac_positive=_r((df.delta > 0).mean()),
                sign_p_one_sided=_r(min(1.0, p_sign)),
                draws=draws)


def fe_logistic(labels, keys, seed=7, draws=60):
    """short ~ era + group + indicator; era coefficient with bootstrap and
    within-series conditional-randomisation null."""
    lo, hi = BLOCKS[ERA_A][0], BLOCKS[ERA_B][1]
    part = labels[(labels.PROD_DATE >= lo) & (labels.PROD_DATE <= hi)]
    part = part[part.set_index(["WELL_GROUP_NAME", "PROD_INDICATOR"]
                               ).index.isin(keys)].reset_index(drop=True)
    part = part.copy()
    part["era"] = (part.PROD_DATE >= BLOCKS[ERA_B][0]).astype(int)
    part["short"] = (part.OPTIMAL_LAG_DAYS <= 3).astype(int)
    x = pd.get_dummies(part[["WELL_GROUP_NAME", "PROD_INDICATOR"]],
                       drop_first=True).astype(float)
    x["era"] = part.era.to_numpy(float)
    y = part.short.to_numpy()
    base = LogisticRegression(max_iter=1000, C=1.0).fit(x, y)
    coef = float(base.coef_[0][-1])
    groups = np.unique(part.WELL_GROUP_NAME)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        pick = rng.choice(groups, size=len(groups), replace=True)
        idx = part.index[part.WELL_GROUP_NAME.isin(pick)]
        xb = x.iloc[idx]
        yb = y[idx.to_numpy()]
        if len(np.unique(yb)) < 2:
            continue
        boot.append(float(LogisticRegression(max_iter=600, C=1.0)
                          .fit(xb, yb).coef_[0][-1]))
    # conditional randomisation: within each series keep the value multiset
    # and the era sizes, permute which observations receive era=1
    null = []
    for _ in range(draws):
        era_perm = np.zeros(len(part), int)
        for _, idx in part.groupby(["WELL_GROUP_NAME",
                                    "PROD_INDICATOR"]).indices.items():
            k = int(part.era.iloc[idx].sum())
            sel = rng.choice(idx, size=k, replace=False)
            era_perm[sel] = 1
        xn = x.copy()
        xn["era"] = era_perm.astype(float)
        null.append(float(LogisticRegression(max_iter=600, C=1.0)
                          .fit(xn, y).coef_[0][-1]))
    null = np.asarray(null)
    p_upper = (1 + int((null >= coef).sum())) / (len(null) + 1)
    p_lower = (1 + int((null <= coef).sum())) / (len(null) + 1)
    p_two = min(1.0, 2 * min(p_upper, p_lower))
    return dict(n=int(len(part)), era_coef=_r(coef),
                boot_ci=[_r(np.percentile(boot, 2.5)),
                         _r(np.percentile(boot, 97.5))],
                p_randomisation_two_sided=_r(p_two),
                p_randomisation_lower=_r(p_lower),
                p_randomisation_upper=_r(p_upper),
                null_mean=_r(np.mean(null)), draws=draws,
                note=("positive era_coef => 2026 rows have higher short "
                      "log-odds after group/indicator fixed effects"))


def _era_frame(labels, raw, block, keys):
    df = _transition_frame(labels, raw)
    lo, hi = BLOCKS[block]
    df = df[(df.date >= lo) & (df.date <= hi)]
    df = df[df.set_index(["g", "m"]).index.isin(keys)].copy()
    df["short_next"] = (df.y_next <= 3).astype(int)
    x = df[FEATURES].copy()
    ind = pd.get_dummies(df.m, drop_first=True).astype(float)
    x = pd.concat([x.reset_index(drop=True), ind.reset_index(drop=True)],
                  axis=1)
    # impute with the era-specific medians (missing raw covariates)
    x = x.fillna(x.median(numeric_only=True))
    return df.reset_index(drop=True), x


def _ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] + (1e-9 if i == bins - 1
                                                   else 0))
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def cross_era_drift(labels, raw, keys):
    out = {}
    frames = {b: _era_frame(labels, raw, b, keys) for b in (ERA_A, ERA_B)}
    aa_batches = {}
    for train_b in (ERA_A, ERA_B):
        df_tr, x_tr = frames[train_b]
        for test_b in (ERA_A, ERA_B):
            df_te, x_te = frames[test_b]
            if train_b == test_b:
                # temporal split inside the block: first 60% of dates
                dates = np.sort(df_tr.date.unique())
                cut = dates[int(len(dates) * 0.6)]
                tr = (df_tr.date < cut).to_numpy()
                te = ~tr
                xt, yt = x_tr[tr], df_tr.short_next[tr]
                xe, ye = x_tr[te], df_tr.short_next[te]
                g_eval = df_tr.g.to_numpy()[te]
            else:
                xt, yt = x_tr, df_tr.short_next
                xe, ye = x_te, df_te.short_next
                g_eval = df_te.g.to_numpy()
            lr = LogisticRegression(max_iter=800, C=1.0)
            lr.fit(xt, yt)
            p = lr.predict_proba(xe)[:, 1]
            if ye.nunique() < 2:
                continue
            auc = float(roc_auc_score(ye, p))
            logit = np.log(np.clip(p, 1e-6, 1 - 1e-6)
                           / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            slope = float(LogisticRegression(max_iter=400)
                          .fit(logit.reshape(-1, 1), ye).coef_[0][0])
            # worst-group short error at 0.5
            errs = {}
            for g, sub in pd.DataFrame(dict(y=np.asarray(ye),
                                            p=p)).groupby(g_eval):
                errs[str(g)] = abs((sub.p >= 0.5).mean() - sub.y.mean())
            aa_batches[f"{train_b}->{test_b}"] = dict(
                n=int(len(ye)), auc=_r(auc), ece=_r(_ece(ye.to_numpy(), p)),
                calibration_slope=_r(slope),
                worst_group_gap=_r(max(errs.values()) if errs else None))
    out["matrix"] = aa_batches
    return out


def domain_decomposition(labels, keys):
    lo = BLOCKS[ERA_A][0]
    hi = BLOCKS[ERA_B][1]
    part = labels[(labels.PROD_DATE >= lo) & (labels.PROD_DATE <= hi)].copy()
    part = part[part.set_index(["WELL_GROUP_NAME", "PROD_INDICATOR"]
                               ).index.isin(keys)]
    part["era"] = np.where(part.PROD_DATE >= BLOCKS[ERA_B][0],
                           "jan_feb", "jul_sep")
    out = {}
    for era, sub in part.groupby("era"):
        long = sub[sub.OPTIMAL_LAG_DAYS >= 4]
        out[era] = dict(
            n=int(len(sub)), short_rate=_r((sub.OPTIMAL_LAG_DAYS <= 3).mean()),
            p44_given_long=_r((long.OPTIMAL_LAG_DAYS == 44).mean()),
            p45_given_long=_r((long.OPTIMAL_LAG_DAYS == 45).mean()),
            p_cap_given_long=_r((long.OPTIMAL_LAG_DAYS >= 44).mean()))
    # era identifiability from the short indicator vs the long value
    y = (part.era == "jan_feb").astype(int)
    auc_short = roc_auc_score(y, (part.OPTIMAL_LAG_DAYS <= 3).astype(int))
    long_mask = part.OPTIMAL_LAG_DAYS >= 4
    auc_long = roc_auc_score(y[long_mask],
                             (part.OPTIMAL_LAG_DAYS[long_mask] == 45
                              ).astype(int))
    out["era_identifiability"] = dict(
        from_short_indicator_only=_r(auc_short),
        from_cap45_indicator_given_long=_r(auc_long))
    # short-state transition rates per era
    trans = {}
    for era, sub in part.groupby("era"):
        a, b = [], []
        for (g, m), grp in sub.sort_values("PROD_DATE").groupby(
                ["WELL_GROUP_NAME", "PROD_INDICATOR"]):
            v = (grp.OPTIMAL_LAG_DAYS.to_numpy() <= 3).astype(int)
            d = grp.PROD_DATE.diff().dt.days.to_numpy()
            for i in range(1, len(v)):
                if d[i] == 1:
                    a.append(v[i - 1])
                    b.append(v[i])
        a = np.asarray(a)
        b = np.asarray(b)
        trans[era] = dict(
            n=int(len(a)),
            p_short_next_given_short=_r(b[a == 1].mean()),
            p_short_next_given_long=_r(b[a == 0].mean()))
    out["short_transitions"] = trans
    return out


def selection_audit(labels, ds, data_dir):
    out = {}
    for name, (lo, hi) in BLOCKS.items():
        part = labels[(labels.PROD_DATE >= lo) & (labels.PROD_DATE <= hi)]
        out[name] = dict(
            rows=int(len(part)),
            groups=int(part.WELL_GROUP_NAME.nunique()),
            series=int(part.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]
                                    ).ngroups),
            label_days=int(part.PROD_DATE.nunique()),
            rows_per_day=_r(len(part) / max(part.PROD_DATE.nunique(), 1)),
            short_rate=_r((part.OPTIMAL_LAG_DAYS <= 3).mean()))
    info = ds["info"]
    out["group_info"] = dict(
        columns=list(info.columns),
        groups=int(info.WELL_GROUP_NAME.nunique()),
        convert_date_min=str(pd.to_datetime(info.CONVERT_DATE).min()),
        convert_date_max=str(pd.to_datetime(info.CONVERT_DATE).max()))
    test = pd.read_csv(Path(data_dir) / "test" / "test_optimal_lag_days.csv",
                       parse_dates=["PROD_DATE"])
    out["test_calendar"] = dict(
        rows=int(len(test)), non_null=int(test.OPTIMAL_LAG_DAYS.notna().sum()),
        groups=int(test.WELL_GROUP_NAME.nunique()),
        days=int(test.PROD_DATE.dt.normalize().nunique()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="v3/results/r13_regime_shift.json")
    args = ap.parse_args()
    t0 = time.time()
    ds, labels = load_labels(args.data_dir)
    report = dict(date=pd.Timestamp.now().strftime("%F %T"), args=vars(args),
                  protocol=dict(blocks={k: list(v) for k, v in BLOCKS.items()},
                                compare=[ERA_A, ERA_B],
                                note="training labels + legal metadata only"))
    keys = common_series(labels)
    _log(f"[A] paired series: {len(keys)} (group, indicator) pairs")
    report["paired_rates"] = paired_rates(labels, keys)
    # group-level paired summary (pool the 5 indicators per group)
    grp_rows = []
    for g in sorted({k[0] for k in keys}):
        a, b = [], []
        for gg, m in keys:
            if gg != g:
                continue
            aa = labels[(labels.WELL_GROUP_NAME == gg)
                        & (labels.PROD_INDICATOR == m)
                        & (labels.PROD_DATE >= BLOCKS[ERA_A][0])
                        & (labels.PROD_DATE <= BLOCKS[ERA_A][1])]
            bb = labels[(labels.WELL_GROUP_NAME == gg)
                        & (labels.PROD_INDICATOR == m)
                        & (labels.PROD_DATE >= BLOCKS[ERA_B][0])
                        & (labels.PROD_DATE <= BLOCKS[ERA_B][1])]
            a += (aa.OPTIMAL_LAG_DAYS <= 3).tolist()
            b += (bb.OPTIMAL_LAG_DAYS <= 3).tolist()
        if a and b:
            grp_rows.append(dict(group=str(g), short_a=np.mean(a),
                                 short_b=np.mean(b),
                                 delta=np.mean(b) - np.mean(a)))
    gr = pd.DataFrame(grp_rows)
    report["paired_rates_group_level"] = dict(
        n_groups=int(len(gr)), mean_delta=_r(gr.delta.mean()),
        median_delta=_r(gr.delta.median()),
        frac_negative=_r((gr.delta < 0).mean()))
    _log("[B] fixed-effects logistic ...")
    report["fe_logistic"] = fe_logistic(labels, keys)
    _log("[C] cross-era conditional drift ...")
    raw = build_raw_causal(labels, ds)
    report["cross_era"] = cross_era_drift(labels, raw, keys)
    _log("[D] domain decomposition ...")
    report["decomposition"] = domain_decomposition(labels, keys)
    _log("[E] selection audit ...")
    report["selection_audit"] = selection_audit(labels, ds, args.data_dir)
    # P0 verdict (drift evidence part; the XGB gate lives in the adapt probe)
    fe = report["fe_logistic"]
    pr = report["paired_rates"]
    cross = report["cross_era"]["matrix"]
    base_auc = cross.get(f"{ERA_A}->{ERA_A}", {}).get("auc")
    x_auc = cross.get(f"{ERA_A}->{ERA_B}", {}).get("auc")
    ci = pr["boot_ci"]
    fe_low = fe.get("p_randomisation_lower")
    # stable = paired CI excludes 0 in the same direction as the FE lower
    # tail (a negative era coefficient means the 2026 regime has fewer
    # short segments; both tests must agree on that direction)
    neg = (pr["mean_delta"] is not None and pr["mean_delta"] < 0)
    ci_excl0 = ci[0] is not None and (ci[1] < 0 or ci[0] > 0)
    fe_agrees = (fe_low is not None and fe_low < 0.05
                 and (fe["era_coef"] or 0) < 0) if neg else (
        fe_low is not None and fe_low < 0.05 and (fe["era_coef"] or 0) > 0)
    stable = bool(neg == (fe["era_coef"] < 0) if fe["era_coef"] is not None
                  else False) and ci_excl0 and fe_agrees
    report["drift_verdict"] = dict(
        paired_delta=pr["mean_delta"], paired_ci=pr["boot_ci"],
        fe_era_coef=fe["era_coef"],
        fe_p_two_sided=fe.get("p_randomisation_two_sided"),
        fe_p_lower=fe.get("p_randomisation_lower"),
        cross_era_auc_drop=(_r(base_auc - x_auc)
                            if (base_auc is not None and x_auc is not None)
                            else None),
        stable_direction=bool(stable),
        note=("GO to the P1 gate requires stable drift AND the XGB "
              "emphasis experiment to beat the frozen baseline by +3; "
              "the XGB part is in r13_adapt.json"))
    report["runtime_s"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(strict(report), indent=2, ensure_ascii=False,
                      allow_nan=False)
    out.write_text(text, encoding="utf8")
    json.loads(text)
    _log(f"[r13-p0] wrote {args.out} ({report['runtime_s']}s)")
    _render_md(report, out.with_suffix(".md"))


def _render_md(report, path):
    pr = report["paired_rates"]
    fe = report["fe_logistic"]
    dd = report["decomposition"]
    lines = ["# R13 P0 标签 regime 漂移诊断（短长段边界）", "",
             f"- 配对序列 {pr['n_series']}（28 组×5 指标）；"
             f"运行 {report['runtime_s']}s（CPU）", "",
             "## A 配对短率（jul_sep → jan_feb）", "",
             f"- 均值 {pr['mean_short_a']} → {pr['mean_short_b']}，"
             f"Δ {pr['mean_delta']}（CI {pr['boot_ci']}，"
             f"正比例 {pr['frac_positive']}，符号 p={pr['sign_p_one_sided']}）",
             "",
             "## B 固定效应 log-odds drift", "",
             f"- era 系数 {fe['era_coef']}（bootstrap CI {fe['boot_ci']}，"
             f"条件随机化 p2s={fe.get('p_randomisation_two_sided')}"
             f"（lower={fe.get('p_randomisation_lower')}））", "",
             "## C 跨时代条件预测漂移（AUC / ECE / 斜率 / worst-group）", ""]
    for k, v in report["cross_era"]["matrix"].items():
        if v:
            lines.append(f"- {k}: AUC {v['auc']} / ECE {v['ece']} / slope "
                         f"{v['calibration_slope']} / worst-group gap "
                         f"{v['worst_group_gap']}")
    lines += ["", "## D 域分解（边界 vs 端点）", ""]
    for era in ("jul_sep", "jan_feb"):
        v = dd[era]
        lines.append(f"- {era}: P(short) {v['short_rate']} / "
                     f"P(44|long) {v['p44_given_long']} / "
                     f"P(45|long) {v['p45_given_long']}")
    lines += ["",
              "- 时代可辨识性：仅用 short 指示 "
              f"{dd['era_identifiability']['from_short_indicator_only']}"
              " vs 仅用 cap45（给定 long） "
              f"{dd['era_identifiability']['from_cap45_indicator_given_long']}",
              f"- 短态转移：{dd['short_transitions']}", ""]
    v = report["drift_verdict"]
    lines += ["## 漂移判定（P0 漂移部分）", "",
              f"- stable_direction={v['stable_direction']}；跨时代 AUC 下降 "
              f"{v['cross_era_auc_drop']}；{v['note']}", ""]
    path.write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
