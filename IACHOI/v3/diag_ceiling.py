"""R7 diagnostics: information ceilings of the three saved branches.

Only stored out-of-time predictions for the labeled walk-forward windows
(F1/F2/F3) are used. Everything here is diagnostic: every ``oracle*`` entry
uses true labels, is labeled as such in the output, and must never enter
model selection or a submission.

Diagnostics
    1. ranking ability: binary AUC / PR-AUC / ECE per branch per window, the
       protocol decision (inner-fold selected threshold), and per-indicator /
       per-month / worst-group misclassification;
    2. information ceilings: oracle-global-threshold and
       oracle-per-indicator-threshold maximum scores (diagnostic bounds);
    3. complementarity: the 8 (gbdt, tm, mv2) right/wrong patterns, the
       union-of-correct bound, pairwise disagreement and rank correlation;
    4. rank-blend generalisation: batch-relative rank blending vs a fixed
       empirical-CDF mapping fitted on the inner windows, plus subsample /
       per-indicator / date-half composition drift of the batch ranking.

Usage:
    python -m v3.diag_ceiling --xgb-dir runs_v3_nested/full \
        --tm-dir runs_v3_nested/joint2 --out runs_v3_nested/diag
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from scoring import (official_score, select_threshold_decision,
                     threshold_actions, threshold_decision)
from v3.scan_final import rank_blend_multi

FOLDS = ("F1", "F2", "F3")
GBDT_CFG = "a0.3_r2_p0.4"
BRANCH_ORDER = ("gbdt", "tm", "mv2")
BRANCH_CFG = {"tm": "tm-v2-st", "mv2": "mv2-v2-st"}
BRANCH_LABEL = {"gbdt": "GBDT a0.3_r2", "tm": "Time-MoE tm-v2-st",
                "mv2": "MantisV2 mv2-v2-st"}
BLEND_WEIGHTS = (0.5, 0.25, 0.25)
THRESHOLD_GRID = np.round(np.arange(0.02, 0.99, 0.01), 3)
DEFAULT_DECISION = dict(threshold=0.40, long_value=4, use_long_head=False)


# ---------------------------------------------------------------- loading ---

def load_branch_preds(xgb_dir, tm_dir):
    """Per-fold branch predictions with strict y/meta row alignment."""
    folds = {}
    for fold in FOLDS:
        xd = np.load(Path(xgb_dir) / f"ckpt_{fold}.npz", allow_pickle=True)
        key = f"cfg|{GBDT_CFG}"
        branches = {"gbdt": dict(
            p=np.asarray(xd[f"{key}|p"], float),
            s=np.asarray(xd[f"{key}|s"], float),
            l=np.asarray(xd[f"{key}|l"], float),
            y=np.asarray(xd["y"], int))}
        td = np.load(Path(tm_dir) / f"timemoe_ckpt_{fold}.npz",
                     allow_pickle=True)
        for name, cfg in BRANCH_CFG.items():
            key = f"cfg|{cfg}"
            branches[name] = dict(
                p=np.asarray(td[f"{key}|p"], float),
                s=np.asarray(td[f"{key}|s"], float),
                l=np.asarray(td[f"{key}|l"], float),
                y=np.asarray(td["y"], int))
        y_ref = branches["gbdt"]["y"]
        for name, branch in branches.items():
            if (len(branch["y"]) != len(y_ref)
                    or not np.array_equal(branch["y"], y_ref)):
                raise ValueError(f"{fold}/{name}: label rows misaligned")
        for mkey in ("meta_group", "meta_indicator", "meta_date"):
            if mkey in xd.files and mkey in td.files:
                if not np.array_equal(xd[mkey], td[mkey]):
                    raise ValueError(f"{fold}: {mkey} rows misaligned")
        folds[fold] = dict(
            branches=branches,
            meta=dict(group=np.asarray(td["meta_group"]).astype(str),
                      indicator=np.asarray(td["meta_indicator"]).astype(str),
                      date=np.asarray(td["meta_date"]).astype(str)))
    return folds


# ---------------------------------------------------------------- metrics ---

def ece_binary(y_short, p, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(p)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == bins - 1 else p < hi)
        if not m.any():
            continue
        ece += m.sum() / total * abs(p[m].mean() - y_short[m].mean())
    return float(ece)


def _apply(p, s, long_p, dec):
    if dec.get("use_long_head"):
        return threshold_actions(p, s, long_p, dec)
    return threshold_decision(p, s, dec["threshold"], dec["long_value"])


def protocol_decision(folds, fold, name):
    inner = FOLDS[:FOLDS.index(fold)]
    if not inner:
        return dict(DEFAULT_DECISION)
    parts = [folds[k]["branches"][name] for k in inner]
    return select_threshold_decision(
        np.concatenate([v["y"] for v in parts]),
        np.concatenate([v["p"] for v in parts]),
        np.concatenate([v["s"] for v in parts]),
        np.concatenate([v["l"] for v in parts]))


def _misclass(y, values, key_values):
    rows = {}
    for kv in sorted(set(key_values.tolist())):
        m = key_values == kv
        ys, vs = y[m], values[m]
        short = ys <= 3
        rows[str(kv)] = dict(
            n=int(m.sum()),
            accuracy=round(float(np.mean((ys <= 3) == (vs <= 3))), 4),
            short_as_long=round(float(np.mean(vs[short] > 3)), 4)
            if short.any() else None,
            long_as_short=round(float(np.mean(vs[~short] <= 3)), 4)
            if (~short).any() else None)
    return rows


def oracle_global(y, p, s, grid=THRESHOLD_GRID):
    best = None
    for t in grid:
        values = threshold_decision(p, s, float(t), 4)
        met = official_score(y, values)
        if best is None or met["score"] > best["score"]:
            best = dict(threshold=round(float(t), 3),
                        score=round(met["score"], 4),
                        segment_accuracy=round(met["segment_accuracy"], 4),
                        short_mae=round(met["short_mae"], 4),
                        long_mae=round(met["long_mae"], 4))
    return best


def oracle_per_indicator(y, p, s, indicators, grid=THRESHOLD_GRID):
    values = np.empty(len(y), dtype=int)
    picks = {}
    for ind in sorted(set(indicators.tolist())):
        m = indicators == ind
        best = None
        for t in grid:
            v = threshold_decision(p[m], s[m], float(t), 4)
            met = official_score(y[m], v)
            if best is None or met["score"] > best["score"]:
                best = dict(threshold=round(float(t), 3),
                            score=float(met["score"]))
        picks[str(ind)] = best["threshold"]
        values[m] = threshold_decision(p[m], s[m], best["threshold"], 4)
    met = official_score(y, values)
    return dict(score=round(met["score"], 4),
                segment_accuracy=round(met["segment_accuracy"], 4),
                picks=picks)


# ------------------------------------------------------------ diagnostics ---

def branch_diagnostics(folds, fold):
    meta = folds[fold]["meta"]
    out = {}
    for name in BRANCH_ORDER:
        b = folds[fold]["branches"][name]
        y, p, s = b["y"], b["p"], b["s"]
        y_short = (y <= 3).astype(int)
        dec = protocol_decision(folds, fold, name)
        values = _apply(p, s, b["l"], dec)
        met = official_score(y, values)
        months = np.array([d[:7] for d in meta["date"]])
        out[name] = dict(
            label=BRANCH_LABEL[name],
            auc=round(float(roc_auc_score(y_short, p)), 4),
            pr_auc=round(float(average_precision_score(y_short, p)), 4),
            ece=round(ece_binary(y_short, p), 4),
            protocol=dict(threshold=dec["threshold"],
                          long_value=dec["long_value"],
                          use_long_head=bool(dec.get("use_long_head")),
                          score=round(met["score"], 4),
                          segment_accuracy=round(met["segment_accuracy"], 4),
                          short_mae=round(met["short_mae"], 4),
                          long_mae=round(met["long_mae"], 4)),
            misclass=dict(
                per_indicator=_misclass(y, values, meta["indicator"]),
                per_month=_misclass(y, values, months)),
            oracle=dict(
                global_threshold=oracle_global(y, p, s),
                per_indicator=oracle_per_indicator(y, p, s,
                                                   meta["indicator"])))
    b = folds[fold]["branches"]["gbdt"]
    p_fused = rank_blend_multi([folds[fold]["branches"][k]["p"]
                                for k in BRANCH_ORDER], list(BLEND_WEIGHTS))
    inner = FOLDS[:FOLDS.index(fold)]
    if inner:
        dec_fused = select_threshold_decision(
            np.concatenate([folds[k]["branches"]["gbdt"]["y"]
                            for k in inner]),
            rank_blend_multi([np.concatenate([folds[k]["branches"][n]["p"]
                                              for k in inner])
                              for n in BRANCH_ORDER], list(BLEND_WEIGHTS)),
            np.concatenate([folds[k]["branches"]["gbdt"]["s"] for k in inner]),
            np.concatenate([folds[k]["branches"]["gbdt"]["l"] for k in inner]))
    else:
        dec_fused = dict(DEFAULT_DECISION)
    values_fused = _apply(p_fused, b["s"], b["l"], dec_fused)
    met_fused = official_score(b["y"], values_fused)
    out["fused"] = dict(
        label="rank(GBDT,TM,Mantis)@0.5/0.25/0.25",
        protocol=dict(threshold=dec_fused["threshold"],
                      long_value=dec_fused["long_value"],
                      score=round(met_fused["score"], 4),
                      segment_accuracy=round(met_fused["segment_accuracy"], 4),
                      short_mae=round(met_fused["short_mae"], 4),
                      long_mae=round(met_fused["long_mae"], 4)),
        oracle=dict(global_threshold=oracle_global(b["y"], p_fused, b["s"]),
                    per_indicator=oracle_per_indicator(
                        b["y"], p_fused, b["s"], meta["indicator"])))
    return out


def complement_diagnostics(folds, fold, branch_reports):
    b = folds[fold]["branches"]
    y = b["gbdt"]["y"]
    short = y <= 3
    hard = {}
    for name in BRANCH_ORDER:
        thr = branch_reports[name]["protocol"]["threshold"]
        hard[name] = b[name]["p"] >= thr
    ok = {name: hard[name] == short for name in BRANCH_ORDER}
    pattern = np.zeros(len(y), dtype=int)
    for i, name in enumerate(BRANCH_ORDER):
        pattern += ok[name].astype(int) << i
    counts = {format(k, "03b"): int((pattern == k).sum()) for k in range(8)}
    pairs = {}
    for i, a in enumerate(BRANCH_ORDER):
        for c in BRANCH_ORDER[i + 1:]:
            pairs[f"{a}-{c}"] = dict(
                disagreement=round(float(np.mean(hard[a] != hard[c])), 4),
                spearman=round(float(spearmanr(b[a]["p"], b[c]["p"]).statistic),
                               4))
    p_fused = rank_blend_multi([b[k]["p"] for k in BRANCH_ORDER],
                               list(BLEND_WEIGHTS))
    fused_short = p_fused >= branch_reports["fused"]["protocol"]["threshold"]
    fused_ok = fused_short == short
    # diagnostic-only per-row oracle selection among the three branches and
    # the fused decision (upper bound on any per-row selector; uses true y)
    branch_values = {k: threshold_decision(
        b[k]["p"], b[k]["s"], branch_reports[k]["protocol"]["threshold"], 4)
        for k in BRANCH_ORDER}
    fused_values = threshold_decision(
        p_fused, b["gbdt"]["s"],
        branch_reports["fused"]["protocol"]["threshold"], 4)
    vals = np.stack([branch_values[k] for k in BRANCH_ORDER]
                    + [fused_values])
    correct = (vals <= 3) == short[None, :]
    diff = np.abs(vals - y[None, :]).astype(float)
    diff = np.where(correct, diff, 1e9)
    pick = diff.argmin(axis=0)
    oracle_values = vals[pick, np.arange(len(y))]
    oracle_values = np.where(correct.any(axis=0), oracle_values, fused_values)
    met_oracle = official_score(y, oracle_values)
    return dict(
        pattern_bits="gbdt,tm,mv2 (1=segment correct)",
        counts=counts,
        union_of_correct=round(float(np.mean(pattern > 0)), 4),
        all_correct=round(float(np.mean(pattern == 7)), 4),
        fused_correct=round(float(np.mean(fused_ok)), 4),
        fused_fixes_all_wrong=int(np.sum(fused_ok & (pattern == 0))),
        fused_breaks_all_right=int(np.sum(~fused_ok & (pattern == 7))),
        oracle_select_score=round(met_oracle["score"], 4),
        oracle_select_segment_accuracy=round(met_oracle["segment_accuracy"], 4),
        pairs=pairs)


def ecdf_map(ref, values):
    ref = np.sort(np.asarray(ref, float))
    pos = np.searchsorted(ref, values, side="right") / len(ref)
    return np.clip(pos, 1.0 / len(ref), 1.0)


def _rank_blend_from(preds, weights):
    return rank_blend_multi([preds[k] for k in BRANCH_ORDER], list(weights))


def rank_sensitivity(folds, fold):
    inner = FOLDS[:FOLDS.index(fold)]
    b = folds[fold]["branches"]
    y = b["gbdt"]["y"]
    s = b["gbdt"]["s"]
    long_p = b["gbdt"]["l"]
    n = len(y)
    p_batch = _rank_blend_from({k: b[k]["p"] for k in BRANCH_ORDER},
                               BLEND_WEIGHTS)
    if inner:
        dec_batch = select_threshold_decision(
            np.concatenate([folds[k]["branches"]["gbdt"]["y"] for k in inner]),
            _rank_blend_from({kk: np.concatenate(
                [folds[k]["branches"][kk]["p"] for k in inner])
                for kk in BRANCH_ORDER}, BLEND_WEIGHTS),
            np.concatenate([folds[k]["branches"]["gbdt"]["s"] for k in inner]),
            np.concatenate([folds[k]["branches"]["gbdt"]["l"] for k in inner]))
    else:
        dec_batch = dict(DEFAULT_DECISION)
    values = _apply(p_batch, s, long_p, dec_batch)
    met_batch = official_score(y, values)
    out = dict(batch=dict(threshold=dec_batch["threshold"],
                          score=round(met_batch["score"], 4),
                          segment_accuracy=round(met_batch["segment_accuracy"],
                                                 4)))
    if inner:
        refs = {k: np.concatenate([folds[j]["branches"][k]["p"]
                                   for j in inner]) for k in BRANCH_ORDER}
        p_map = (0.5 * ecdf_map(refs["gbdt"], b["gbdt"]["p"])
                 + 0.25 * ecdf_map(refs["tm"], b["tm"]["p"])
                 + 0.25 * ecdf_map(refs["mv2"], b["mv2"]["p"]))
        inner_mapped = _rank_blend_from(
            {k: ecdf_map(refs[k], refs[k]) for k in BRANCH_ORDER}, BLEND_WEIGHTS)
        dec_map = select_threshold_decision(
            np.concatenate([folds[k]["branches"]["gbdt"]["y"] for k in inner]),
            inner_mapped,
            np.concatenate([folds[k]["branches"]["gbdt"]["s"] for k in inner]),
            np.concatenate([folds[k]["branches"]["gbdt"]["l"] for k in inner]))
        values_map = _apply(p_map, s, long_p, dec_map)
        met_map = official_score(y, values_map)
        out["fixed_ecdf"] = dict(
            threshold=dec_map["threshold"],
            score=round(met_map["score"], 4),
            segment_accuracy=round(met_map["segment_accuracy"], 4),
            decision_flip_vs_batch=round(
                float(np.mean((values <= 3) != (values_map <= 3))), 4))
    rng = np.random.default_rng(0)
    flips = []
    for _ in range(200):
        idx = rng.choice(n, size=n // 2, replace=False)
        p_sub = _rank_blend_from({k: b[k]["p"][idx] for k in BRANCH_ORDER},
                                 BLEND_WEIGHTS)
        v_sub = threshold_decision(p_sub, s[idx], dec_batch["threshold"],
                                   dec_batch["long_value"])
        flips.append(float(np.mean((v_sub <= 3) != (values[idx] <= 3))))
    flips = np.asarray(flips)
    out["subsample_50pct_flip"] = dict(
        mean=round(float(flips.mean()), 4),
        p95=round(float(np.percentile(flips, 95)), 4),
        max=round(float(flips.max()), 4))
    ind = folds[fold]["meta"]["indicator"]
    ind_flips = {}
    for name in sorted(set(ind.tolist())):
        idx = np.flatnonzero(ind == name)
        p_sub = _rank_blend_from({k: b[k]["p"][idx] for k in BRANCH_ORDER},
                                 BLEND_WEIGHTS)
        v_sub = threshold_decision(p_sub, s[idx], dec_batch["threshold"],
                                   dec_batch["long_value"])
        ind_flips[str(name)] = round(
            float(np.mean((v_sub <= 3) != (values[idx] <= 3))), 4)
    out["per_indicator_flip"] = ind_flips
    dates = np.sort(np.unique(folds[fold]["meta"]["date"]))
    mid = dates[len(dates) // 2]
    half_flips = {}
    for label, mask in (("first_half", folds[fold]["meta"]["date"] < mid),
                        ("second_half", folds[fold]["meta"]["date"] >= mid)):
        idx = np.flatnonzero(mask)
        p_sub = _rank_blend_from({k: b[k]["p"][idx] for k in BRANCH_ORDER},
                                 BLEND_WEIGHTS)
        v_sub = threshold_decision(p_sub, s[idx], dec_batch["threshold"],
                                   dec_batch["long_value"])
        half_flips[label] = round(
            float(np.mean((v_sub <= 3) != (values[idx] <= 3))), 4)
    out["date_half_flip"] = half_flips
    return out


# ---------------------------------------------------------------- output ----

def render_markdown(report):
    lines = [
        "# R7 上限诊断（oracle 条目仅用于诊断，不得进入选择或提交）",
        "",
        f"生成时间：{report['date']}；数据：{report['args']['xgb_dir']} + "
        f"{report['args']['tm_dir']}（仅历史有标签窗口 F1/F2/F3）",
        "",
        "## 1. 排序能力与协议成绩（每窗）",
        "",
        "| 窗口 | 分支 | AUC | PR-AUC | ECE | 协议阈值 | score | acc |",
        "|------|------|-----|--------|-----|----------|-------|-----|",
    ]
    for fold in FOLDS:
        for name in BRANCH_ORDER + ("fused",):
            r = report["folds"][fold]["branches"][name]
            if name == "fused":
                auc = pr = ece = "—"
            else:
                auc, pr, ece = r["auc"], r["pr_auc"], r["ece"]
            pr_ = r["protocol"]
            lines.append(
                f"| {fold} | {r['label']} | {auc} | {pr} | {ece} | "
                f"{pr_['threshold']} | {pr_['score']} | "
                f"{pr_['segment_accuracy']} |")
    lines += ["", "## 2. 信息上限（oracle，诊断专用）", "",
              "| 窗口 | 分支 | oracle-global score/acc | "
              "oracle-per-indicator score/acc |", "|------|------|------|------|"]
    for fold in FOLDS:
        for name in BRANCH_ORDER + ("fused",):
            r = report["folds"][fold]["branches"][name]["oracle"]
            g, pi = r["global_threshold"], r["per_indicator"]
            label = report["folds"][fold]["branches"][name]["label"]
            lines.append(f"| {fold} | {label} | "
                         f"{g['score']} / {g['segment_accuracy']} | "
                         f"{pi['score']} / {pi['segment_accuracy']} |")
    lines += ["", "## 3. 互补空间（协议硬分段，逐行对齐）", "",
              "| 窗口 | union-of-correct | all-correct | fused acc | "
              "融合修正(全错→对) | 融合破坏(全对→错) | "
              "oracle-select score/acc（诊断上界） |",
              "|------|------|------|------|------|------|------|"]
    for fold in FOLDS:
        c = report["folds"][fold]["complement"]
        lines.append(f"| {fold} | {c['union_of_correct']} | {c['all_correct']} | "
                     f"{c['fused_correct']} | {c['fused_fixes_all_wrong']} | "
                     f"{c['fused_breaks_all_right']} | "
                     f"{c['oracle_select_score']} / "
                     f"{c['oracle_select_segment_accuracy']} |")
    lines += ["", "8 种 (gbdt,tm,mv2) 正确模式计数：", ""]
    for fold in FOLDS:
        lines.append(f"- {fold}: {report['folds'][fold]['complement']['counts']}")
    lines += ["", "## 4. 秩融合泛化（批次相对分位 vs 固定 ECDF；子采样漂移）", "",
              "| 窗口 | 批次秩 score | 固定ECDF score | 决策翻转 | "
              "50%子采样翻转(mean/p95/max) |", "|------|------|------|------|------|"]
    for fold in FOLDS:
        r = report["rank_sensitivity"][fold]
        fe = r.get("fixed_ecdf")
        fe_s = fe["score"] if fe else "—"
        fe_f = fe["decision_flip_vs_batch"] if fe else "—"
        sub = r["subsample_50pct_flip"]
        lines.append(f"| {fold} | {r['batch']['score']} | {fe_s} | {fe_f} | "
                     f"{sub['mean']}/{sub['p95']}/{sub['max']} |")
    lines += ["", "按指标子集重排的翻转率与日期前后半窗翻转率：", ""]
    for fold in FOLDS:
        r = report["rank_sensitivity"][fold]
        lines.append(f"- {fold}: per-indicator={r['per_indicator_flip']}; "
                     f"date-half={r['date_half_flip']}")
    lines += ["", "> 说明：oracle 阈值与 oracle 选择使用了真实标签，仅用于回答"
              "“当前排序能力还差多少”，不得作为模型选择或提交依据。", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xgb-dir", default="runs_v3_nested/full")
    ap.add_argument("--tm-dir", default="runs_v3_nested/joint2")
    ap.add_argument("--out", default="runs_v3_nested/diag")
    args = ap.parse_args()
    folds = load_branch_preds(args.xgb_dir, args.tm_dir)
    report = dict(
        date=__import__("time").strftime("%F %T"),
        note=("oracle* entries use true labels and are diagnostics only; "
              "never valid for selection or submission"),
        args=vars(args), folds={}, rank_sensitivity={})
    for fold in FOLDS:
        branch_reports = branch_diagnostics(folds, fold)
        report["folds"][fold] = dict(
            rows=len(folds[fold]["branches"]["gbdt"]["y"]),
            branches=branch_reports,
            complement=complement_diagnostics(folds, fold, branch_reports))
        report["rank_sensitivity"][fold] = rank_sensitivity(folds, fold)
        print(f"[diag] {fold}: rows={report['folds'][fold]['rows']} "
              f"union={report['folds'][fold]['complement']['union_of_correct']} "
              f"fused_acc="
              f"{branch_reports['fused']['protocol']['segment_accuracy']}",
              flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ceiling.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float),
        encoding="utf8")
    md = render_markdown(report)
    (out / "ceiling.md").write_text(md, encoding="utf8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
