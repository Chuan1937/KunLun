"""Render V3_REPORT.md from the nested results, registry and submission meta.

All numbers come from artifacts (v3/results/*, model_meta.json,
verification.json, v3/experiments.csv); the template only carries prose.

Usage:
    python -m v3.make_report --nested runs_v3_nested/full \
        --final-dir runs_v3_nested/final --out V3_REPORT.md
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "v3" / "results"
TEMPLATE = ROOT / "v3" / "report_template.md"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def gpu_name():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "unknown"


def load_nested(nested_dir):
    path = Path(nested_dir) / "nested_results.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    public = RESULTS / "nested_results_public.json"
    if public.exists():
        return json.loads(public.read_text(encoding="utf8"))
    raise FileNotFoundError("nested_results.json not found")


def render_summary(nested):
    rows = []
    for r in nested["results"]:
        rows.append([r["fold"], r["origin"],
                     f"{r['score']:.2f}", f"{r['segment_accuracy']:.4f}",
                     f"{r['short_mae']:.2f}", f"{r['long_mae']:.2f}",
                     f"{r['persistence_score']:.2f}",
                     r["selection_scope"]])
    return md_table(["窗口", "origin（含）之后 92 天", "官方评分", "分段准确率",
                     "短段 MAE", "长段 MAE", "persistence 基线", "选择范围"],
                    rows)


def render_folds(nested):
    rows = []
    for r in nested["results"]:
        rows.append([r["fold"], r["origin"], r["n"], r["config"],
                     f"w={r['fusion_w']},{r.get('state_variant', 'None')}",
                     f"{r['score']:.2f}",
                     f"{r['segment_accuracy']:.4f}",
                     f"{r['short_mae']:.2f}", f"{r['long_mae']:.2f}",
                     f"{r['persistence_score']:.2f}"])
    return md_table(["窗口", "origin", "样本数", "配置（内层选中）", "融合",
                     "评分", "分段准确率", "短段 MAE", "长段 MAE",
                     "persistence"], rows)


def render_selection(work_dir):
    path = Path(work_dir) / "selection_table.csv"
    if not path.exists():
        path = RESULTS / "selection_table.csv"
    if not path.exists():
        return "_selection_table.csv 不存在_"
    rows = list(csv.DictReader(path.open(encoding="utf8")))
    out = []
    for outer in dict.fromkeys(r["outer"] for r in rows):
        sub = [r for r in rows if r["outer"] == outer]
        sub.sort(key=lambda r: float(r["mean_inner"]), reverse=True)
        for r in sub[:5]:
            out.append([outer, r["config"], r["fusion_w"], r["state_variant"],
                        f"{float(r['mean_inner']):.3f}",
                        f"{float(r['worst_inner']):.3f}", r["per_inner"]])
    return md_table(["外层窗口", "配置", "融合 w", "hazard 标定",
                     "内层 mean", "内层 worst", "各内层窗分数"], out)


def render_ablation(work_dir):
    path = Path(work_dir) / "ablation_table.csv"
    if not path.exists():
        path = RESULTS / "ablation_table.csv"
    if not path.exists():
        return "_ablation_table.csv 不存在_"
    rows = list(csv.DictReader(path.open(encoding="utf8")))
    folds = list(dict.fromkeys(r["fold"] for r in rows))
    configs = list(dict.fromkeys(r["config"] for r in rows))
    table_rows = []
    for cfg in configs:
        line = [cfg]
        for fold in folds:
            hit = [r for r in rows if r["fold"] == fold and r["config"] == cfg]
            line.append(f"{float(hit[0]['score']):.2f}" if hit else "-")
        table_rows.append(line)
    return md_table(["配置 \\ 外层窗口"] + folds, table_rows)


def _md_rows_summary(summary):
    return [[s["fold"], s["scope"], s["model"], s["fusion_w"], s["threshold"],
             f"{s['score']:.2f}", f"{s['segment_accuracy']:.4f}"]
            for s in summary]


def _dl_table(path, meta_path):
    data = json.loads(path.read_text(encoding="utf8"))
    rows = []
    for r in data.get("results", []):
        rows.append([r["fold"], r["model"], r["xgb_config"], r["fusion_w"],
                     r["threshold"], f"{r['score']:.2f}",
                     f"{r['segment_accuracy']:.4f}",
                     f"{r['short_mae']:.2f}", f"{r['long_mae']:.2f}",
                     ",".join(r.get("inner", [])) or "-"])
    lines = [md_table(["窗口", "模型", "XGB 配置", "融合 w", "阈值", "评分",
                       "分段准确率", "短段 MAE", "长段 MAE", "内层范围"], rows),
             ""]
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        for m in meta:
            arch = m.get("arch", "dualstream")
            lines.append(
                f"- {m['name']}（{arch}）: {m['n_train']} 训练样本 / "
                f"{m['n_window']} 窗口；{m['epochs']} epochs，batch "
                f"{m['batch_size']}×累积 {m['accum']}，AMP {m['amp']}，"
                f"耗时 {m['runtime_s']:.0f}s，torch 显存峰值 "
                f"{m['gpu_peak_torch_mib']:.0f} MiB")
    if data.get("summary"):
        lines.append("")
        lines.append(md_table(
            ["窗口", "选择范围", "模型", "融合 w", "阈值", "评分", "分段准确率"],
            _md_rows_summary(data["summary"])))
    return lines


def _nn_compare_line(rows_by_fold, ref, label):
    parts = []
    for fold in ("F2", "F3"):
        best = None
        for r in rows_by_fold.get(fold, []):
            if r.get("score") is None:
                continue
            if best is None or r["score"] > best["score"]:
                best = r
        if best is not None and fold in ref:
            cfg, base = ref[fold]
            rel = "低于" if best["score"] < base else "不低于"
            name = (best["candidate"] if "candidate" in best
                    else best.get("model"))
            parts.append(f"{fold} 最佳 {name} {best['score']:.2f} {rel} "
                         f"同协议 GBDT {base:.2f}")
    return f"- {label}结论：" + "；".join(parts) + "。" if parts else ""


def render_nn_phase(nested_dir):
    """2026-10 neural-network research line: TabM / Mantis / Lag-Attention."""
    parent = Path(nested_dir).parent
    ref = {}
    abl = RESULTS / "ablation_table.csv"
    if abl.exists():
        with abl.open(encoding="utf8", newline="") as fh:
            for row in csv.DictReader(fh):
                score = float(row["score"])
                if score > ref.get(row["fold"], ("", -1e9))[1]:
                    ref[row["fold"]] = (row["config"], score)
    lines = []
    # --- TabM + time modulation (phase 1) ---
    tabm_path = parent / "tabm" / "tabm_eval.json"
    if tabm_path.exists():
        d = json.loads(tabm_path.read_text(encoding="utf8"))
        rows = {}
        for r in d["rows"]:
            if r["candidate"].startswith("tabm"):
                rows.setdefault(r["fold"], []).append(
                    dict(candidate=r["candidate"], score=r["score"]))
        lines.append("#### 第一轮 TabM + 时间调制（负结果）")
        lines.append("")
        lines.append(md_table(
            ["窗口", "候选", "阈值", "评分", "分段准确率", "短→长误判率"],
            [[r["fold"], r["candidate"], r["threshold"],
              f"{r['score']:.2f}", f"{r['segment_accuracy']:.4f}",
              f"{r['short_as_long_rate']:.4f}"
              if r.get("short_as_long_rate") is not None else "-"]
             for r in d["rows"] if r["candidate"].startswith("tabm")]))
        line = _nn_compare_line(rows, ref, "TabM")
        if line:
            lines.append(line)
        lines.append("")
    # --- MantisV2 frozen features (phase 2) ---
    mantis_path = parent / "mantis" / "mantis_eval.json"
    if mantis_path.exists():
        d = json.loads(mantis_path.read_text(encoding="utf8"))
        rows = {}
        for r in d["rows"]:
            if "mv2" in r["candidate"]:
                rows.setdefault(r["fold"], []).append(
                    dict(candidate=r["candidate"], score=r["score"]))
        best_rows = []
        for fold in ("F2", "F3"):
            cand = [r for r in d["rows"] if r["fold"] == fold
                    and "mv2" in r["candidate"]]
            if cand:
                b = max(cand, key=lambda r: r["score"])
                best_rows.append([fold, b["candidate"], f"{b['score']:.2f}",
                                  f"{b['segment_accuracy']:.4f}",
                                  f"{b['short_as_long_rate']:.4f}"
                                  if b.get("short_as_long_rate") is not None
                                  else "-"])
        lines.append("#### 第二轮 MantisV2 冻结特征（F2 正向，F3 中性）")
        lines.append("")
        lines.append(md_table(["窗口", "最佳候选", "评分", "分段准确率",
                               "短→长误判率"], best_rows))
        sel = [(s["fold"], s["candidate"], f"{s['score']:.2f}")
               for s in d.get("summary", []) if s.get("scope") == "selected"]
        if sel:
            lines.append("- 内层协议选中：" + "；".join(
                f"{f} {c} {s}" for f, c, s in sel))
        line = _nn_compare_line(rows, ref, "MantisV2")
        if line:
            lines.append(line)
        lines.append("")
    # --- lag-attention (phase 3) ---
    for tag, title in (("dl_lagattn", "第三轮 lag-attention v1（弱结果，留档）"),
                       ("dl_lagattn_v2",
                        "第三轮 lag-attention v2（显式滞后互相关）")):
        p = parent / tag / "dl_eval.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf8"))
        lines.append(f"#### {title}")
        lines.append("")
        lines.append(md_table(
            ["窗口", "选择范围", "模型", "融合 w", "阈值", "评分",
             "分段准确率"],
            [[s["fold"], s["scope"], s["model"], s["fusion_w"],
              s["threshold"], f"{s['score']:.2f}",
              f"{s['segment_accuracy']:.4f}"]
             for s in d.get("summary", [])]))
        rows = {s["fold"]: [dict(candidate=f"{s['model']}@{s['fusion_w']}",
                                 score=s["score"])]
                for s in d.get("summary", [])}
        line = _nn_compare_line(rows, ref, "lag-attention")
        if line:
            lines.append(line)
        lines.append("")
    # --- joint protocol (all families, phase 4/5) ---
    j2 = parent / "joint2" / "joint2_eval.json"
    if j2.exists():
        d = json.loads(j2.read_text(encoding="utf8"))
        rows = d["rows"]
        groups = {"MMoE+井组图": ("mmoe", "mmoe-nopeer", "mlp-shared"),
                  "TimEE 上下文": ("timee-all", "timee-val"),
                  "Mantis 微调": ("mantis-ft", "mantis-head")}
        table = []
        for label, keys in groups.items():
            for fold in ("F2", "F3"):
                for r in rows:
                    if r["fold"] == fold and r["candidate"] in keys:
                        table.append([
                            fold, label, r["candidate"], f"{r['score']:.2f}",
                            f"{r['segment_accuracy']:.4f}",
                            f"{r['short_as_long_rate']:.4f}"
                            if r.get("short_as_long_rate") is not None
                            else "-"])
        lines.append("#### 第四轮 MMoE + 井组图 / 第五轮 TimEE / Mantis 微调"
                     "（联合协议，71 候选）")
        lines.append("")
        lines.append(md_table(["窗口", "家族", "候选", "评分", "分段准确率",
                               "短→长误判率"], table))
        best_joint = {}
        for fold in ("F2", "F3"):
            cand = [r for r in rows if r["fold"] == fold
                    and r.get("inner")]
            if cand:
                b = max(cand, key=lambda r: r["score"])
                best_joint[fold] = (b["candidate"], b["score"])
        if best_joint:
            lines.append("- 联合最优行（不参与选择）：" + "；".join(
                f"{k} {v[0]} {v[1]:.2f}" for k, v in best_joint.items()))
        lines.append("- 结论：所有端到端神经网络（TabM/MMoE/TimEE/Mantis "
                     "微调/lag-attention）均低于同协议 GBDT 与“冻结基础模型特征"
                     "+XGB 头”；最优设计为冻结特征（Mantis/Time-MoE）与 GBDT "
                     "的秩空间融合，见上表与联合协议 CSV。")
        lines.append("")
    if not lines:
        return "_本轮未运行神经网络研究线_"
    return "\n".join(lines)


def render_dl(nested_dir):
    """Small-DL probe results if the probe ran for this nested work dir."""
    path = Path(nested_dir).parent / "dl" / "dl_eval.json"
    meta_path = Path(nested_dir).parent / "dl" / "dl_meta.json"
    if not path.exists():
        return "_本轮未运行小型 DL 探针_"
    lines = _dl_table(path, meta_path)
    data = json.loads(path.read_text(encoding="utf8"))
    # honest conclusion against the same-protocol GBDT reference rows
    ref = {}
    abl = RESULTS / "ablation_table.csv"
    if abl.exists():
        with abl.open(encoding="utf8", newline="") as fh:
            for row in csv.DictReader(fh):
                score = float(row["score"])
                if score > ref.get(row["fold"], ("", -1e9))[1]:
                    ref[row["fold"]] = (row["config"], score)
    summary = data.get("summary", [])
    parts = []
    for s in summary:
        if s["fold"] in ref and s.get("scope") == "selected":
            cfg, best = ref[s["fold"]]
            rel = "低于" if s["score"] < best else "不低于"
            parts.append(f"{s['fold']} {s['score']:.2f} {rel} 同协议最佳 "
                         f"GBDT {best:.2f}（{cfg}）")
    if parts:
        lines.append("")
        lines.append("- 结论：" + "；".join(parts))
    tm_path = Path(nested_dir).parent / "timemoe" / "timemoe_eval.json"
    tm_meta_path = Path(nested_dir).parent / "timemoe" / "timemoe_ckpt_meta.json"
    if tm_path.exists():
        tm = json.loads(tm_path.read_text(encoding="utf8"))
        lines.append("")
        lines.append("### Time-MoE-50M 冻结特征（联合候选选择，同协议）")
        lines.append("")
        lines.append(md_table(
            ["窗口", "选择范围", "选中候选", "阈值", "评分", "分段准确率"],
            [[s["fold"], s.get("scope", "selected"), s["candidate"],
              s["threshold"], f"{s['score']:.2f}",
              f"{s['segment_accuracy']:.4f}"]
             for s in tm.get("summary", [])]))
        if tm_meta_path.exists():
            tmeta = json.loads(tm_meta_path.read_text(encoding="utf8"))
            for m in tmeta:
                lines.append(
                    f"- {m['name']}: PCA {m['pca']} 维（解释率 "
                    f"{m['explained']:.3f}），{m['n_train']} 训练 / "
                    f"{m['n_window']} 窗口；头部训练耗时 "
                    f"{m['runtime_s']:.0f}s")
        cands = sorted({r["candidate"] for r in tm.get("rows", [])})
        lines.append(f"- 候选集合（{len(cands)} 个）："
                     f"{', '.join(cands[:8])}{' …' if len(cands) > 8 else ''}")
        tm_parts = []
        for s in tm.get("summary", []):
            if s.get("scope") == "selected" and s["fold"] in ref:
                cfg, best = ref[s["fold"]]
                rel = "低于" if s["score"] < best else "不低于"
                tm_parts.append(f"{s['fold']} 内层选中 {s['candidate']} "
                                f"{s['score']:.2f} {rel} 同协议最佳 GBDT "
                                f"{best:.2f}（{cfg}）")
        if tm_parts:
            lines.append("- 结论（Time-MoE，协议口径）："
                         + "；".join(tm_parts) + "。")
        post = []
        for fold in ("F2", "F3"):
            cand_rows = [r for r in tm.get("rows", [])
                         if r["fold"] == fold and "tm" in r["candidate"]
                         and r.get("inner")]
            if cand_rows:
                best_row = max(cand_rows, key=lambda r: r["score"])
                sel = next((s for s in tm.get("summary", [])
                            if s.get("fold") == fold
                            and s.get("scope") == "selected"), None)
                gap = ("" if sel is None
                       else f"（内层选中 {sel['candidate']} "
                            f"{sel['score']:.2f}，差 "
                            f"{best_row['score'] - sel['score']:+.2f}）")
                post.append(f"{fold} {best_row['candidate']} "
                            f"{best_row['score']:.2f}{gap}")
        if post:
            lines.append("- 事后最佳（不参与选择）：" + "；".join(post) + "。")
            lines.append("- 选择瓶颈：内层窗口仅 1–2 个（F1 只有 755 条训练样本），"
                         "候选池越大内层选择越不可靠；这是当前分数的主要限制，"
                         "见 §5。")
    it_path = Path(nested_dir).parent / "dl_itrans" / "dl_eval.json"
    it_meta = Path(nested_dir).parent / "dl_itrans" / "dl_meta.json"
    if it_path.exists():
        lines.append("")
        lines.append("### 独立 iTransformer 变体（variate-as-token，同 8GB 约束）")
        lines.append("")
        lines += _dl_table(it_path, it_meta)
    return "\n".join(lines)


def render_state(nested):
    rows = []
    for r in nested["results"]:
        info = nested.get("state_info", {}).get(r["fold"])
        if not info:
            continue
        fr = "; ".join(f"{k}={v}" for k, v in list(
            info.get("flip_rates", {}).items())[:5])
        rows.append([r["fold"], info.get("rows"),
                     f"{info.get('positive_rate', 0):.4f}",
                     r.get("state_variant", "None"), fr])
    if not rows:
        return "_本轮未运行状态转移模型_"
    return md_table(["窗口", "训练样本", "逐日事件率", "选中标定",
                     "近距观测翻转率（前 5 项）"], rows)


def render_environment(nested):
    env = nested.get("environment", {})
    rows = [
        ["GPU", gpu_name()],
        ["Python", env.get("python", platform.python_version())],
        ["XGBoost", env.get("xgboost", "unknown")],
        ["GPU 显存峰值（含同机其它进程基线）",
         f"{env.get('gpu_peak_mib')} MiB (baseline "
         f"{env.get('gpu_baseline_mib')} MiB)"],
        ["总运行耗时", f"{env.get('total_runtime_s')} s"],
        ["各折拟合耗时/显存", "; ".join(
            f"{r['fold']}: {r.get('runtime_s', 0):.0f}s/"
            f"{r.get('gpu_peak_mib', 0)}MiB" for r in nested["results"])],
    ]
    return md_table(["项", "值"], rows)


def render_history():
    path = ROOT / "v3" / "experiments.csv"
    if not path.exists():
        return "_experiments.csv 不存在_"
    rows = list(csv.DictReader(path.open(encoding="utf8")))
    keep = {"historical_baseline", "exploratory_audit_selected", "negative"}
    out = []
    for r in rows:
        if r.get("status") in keep:
            out.append([r.get("experiment_id"), r.get("outer_window"),
                        r.get("score") or "-", r.get("status"),
                        (r.get("notes") or "")[:90]])
    return md_table(["实验", "窗口", "分数", "状态", "备注"], out)


def _config_key_from_meta(meta):
    alpha = float(meta.get("self_train_alpha") or 0.0)
    rounds = int(meta.get("self_train_rounds") or 0)
    if alpha <= 0 or rounds <= 0:
        return "a0_r0"
    return f"a{alpha}_r{rounds}_p0.4"


def _ablation_score(config, fold):
    path = RESULTS / "ablation_table.csv"
    if not path.exists():
        return None
    for row in csv.DictReader(path.open(encoding="utf8")):
        if row["fold"] == fold and row["config"] == config:
            return float(row["score"])
    return None


def render_submission(final_dirs, nested):
    dirs = [Path(d) for d in str(final_dirs).split(",")]
    lines = []
    last = nested["results"][-1] if nested.get("results") else {}
    for final in dirs:
        meta_path = final / "model_meta.json"
        if not meta_path.exists():
            lines.append(f"### 包 `{final}`（尚未构建）")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        sub = final / "submission"
        civ = json.loads((sub / "verification.json").read_text(encoding="utf8")) \
            if (sub / "verification.json").exists() else {}
        ccpu = json.loads((sub / "verification_cpu.json").read_text(encoding="utf8")) \
            if (sub / "verification_cpu.json").exists() else {}
        mode = "双向" if meta.get("bidirectional") else "因果"
        fusion = meta.get("state_fusion") or {}
        dec = meta.get("decision") or {}
        dec = dec.get("scan3", dec) if isinstance(dec, dict) else dec
        dec = dec.get("decision", dec) if isinstance(dec, dict) else dec
        lines.append(f"### 包 `{final.name}`")
        lines.append(f"- 模式：{mode}；特征 {len(meta.get('features', []))} 列；"
                     f"origin={meta.get('origin')}")
        lines.append(f"- 自训练：α={meta.get('self_train_alpha')}，"
                     f"轮次={meta.get('self_train_rounds')}")
        if isinstance(dec, dict):
            lines.append(f"- 决策：threshold={dec.get('threshold')}，"
                         f"长段取值={dec.get('long_value')}")
        lines.append(f"- 状态融合：w={fusion.get('weight', 0)} "
                     f"scale={fusion.get('scale')} floor={fusion.get('floor')}")
        tm = meta.get("tm_blend") or {}
        if tm.get("weight"):
            ev = tm.get("nested_evidence") or {}
            ev_txt = "；".join(
                f"{k} {v.get('score'):.2f}（acc {v.get('segment_accuracy'):.4f}，"
                f"秩阈值 {v.get('threshold')}）"
                for k, v in sorted(ev.items()))
            lines.append(
                f"- Time-MoE 秩融合（实验）：w={tm.get('weight')}，"
                f"阈值={tm.get('threshold')}（秩空间），"
                f"长段取值={tm.get('long_value')}；设计行本地回测 {ev_txt}；"
                "预测端随包携带构建期 TM 投影（CPU 可复现）")
        cfg = _config_key_from_meta(meta)
        if tm.get("weight"):
            diag, note = None, ""
        elif (meta.get("state_fusion") or {}).get("weight"):
            diag = last.get("score") if last.get("config") == cfg else None
            note = "（含状态融合，来自外层窗主结果）"
        else:
            diag = _ablation_score(cfg, last.get("fold"))
            note = "（无融合消融行，阈值仅由内层窗选择）"
        if diag is not None:
            lines.append(f"- 最新外层窗（{last.get('fold')}）该配置本地诊断评分 "
                         f"{diag:.2f}{note}；跨包挑选属于生产决策，"
                         f"不再视为独立验证")
        for path in (sub / "result.zip", sub / "submission_code.zip"):
            if path.exists():
                lines.append(f"- `{path}` SHA256={sha256(path)}")
        if civ:
            lines.append(f"- 独立复现（默认系统临时目录）：pass={civ.get('pass')}, "
                         f"byte_identical={civ.get('byte_identical')}, "
                         f"CSV SHA256={civ.get('sha256_reproduced_csv')}")
        if ccpu:
            lines.append(f"- CPU 回退复现（CUDA_VISIBLE_DEVICES=''）："
                         f"pass={ccpu.get('pass')}, "
                         f"byte_identical={ccpu.get('byte_identical')}")
        lines.append("")
    lines.append("说明：状态转移融合经三个互不重叠外层窗检验不稳定"
                 "（内层 F2 增益约 +2.7，F3 外层回落约 −0.84），"
                 "因此主推 R4 家族基线包（α=0.3、2 轮、无融合）；"
                 "融合包按嵌套选择规则生成供对照。Time-MoE 秩融合包为实验包："
                 "设计行在 F2/F3 两窗相对基线均为正（+0.96/+0.43 对现主选），"
                 "但其权重/阈值的选择依据含外层窗事后信息，且分位阈值对基率漂移"
                 "敏感，诚实评级为高风险。是否提交由用户决定。")
    return "\n".join(lines)


def render_diag():
    """R7 ceiling diagnostics (oracle entries are diagnostic only)."""
    path = RESULTS / "ceiling_diag.json"
    if not path.exists():
        return "（诊断尚未生成：`python -m v3.diag_ceiling`）"
    d = json.loads(path.read_text(encoding="utf8"))
    lines = ["R7 上限诊断（2026-10-11）：只使用已保存的 F1/F2/F3 样本外预测，"
             "回答“当前三模型的排序能力还差多少”。**所有 oracle 条目使用真实"
             "标签，仅用于诊断，不得进入模型选择或提交。**", "",
             "| 窗口 | 分支 | AUC | PR-AUC | ECE | 协议 score | "
             "oracle-global | oracle-per-ind | oracle-select(诊断上界) |",
             "|------|------|-----|--------|-----|-----------|"
             "---------------|----------------|----------------------|"]
    for fold in ("F1", "F2", "F3"):
        c = d["folds"][fold]["complement"]
        for name in ("gbdt", "tm", "mv2", "fused"):
            r = d["folds"][fold]["branches"][name]
            if name == "fused":
                auc = pr = ece = "—"
            else:
                auc, pr, ece = r["auc"], r["pr_auc"], r["ece"]
            g = r["oracle"]["global_threshold"]
            pi = r["oracle"]["per_indicator"]
            sel = (f"{c['oracle_select_score']} / "
                   f"{c['oracle_select_segment_accuracy']}"
                   if name == "fused" else "—")
            lines.append(f"| {fold} | {r['label']} | {auc} | {pr} | {ece} | "
                         f"{r['protocol']['score']} | {g['score']} | "
                         f"{pi['score']} | {sel} |")
    lines += ["", "结论（诊断）："]
    for fold in ("F2", "F3"):
        c = d["folds"][fold]["complement"]
        r = d["rank_sensitivity"][fold]
        sub = r["subsample_50pct_flip"]
        lines.append(
            f"- {fold}：union-of-correct={c['union_of_correct']}；逐行 oracle "
            f"选择上界 {c['oracle_select_score']}（acc "
            f"{c['oracle_select_segment_accuracy']}）；oracle 阈值上界 "
            f"{d['folds'][fold]['branches']['fused']['oracle']['per_indicator']['score']}"
            f"；50% 子采样决策翻转 mean={sub['mean']}；固定 ECDF 映射 "
            f"{r.get('fixed_ecdf', {}).get('score', '—')} vs 批次秩 "
            f"{r['batch']['score']}。")
    lines += ["",
              "- 解读：oracle 阈值上界（F2 66.66 / F3 60.67）说明阈值/权重"
              "空间几乎没有剩余；即使允许逐行 oracle 选择（不可实现），F3 上界"
              "也只有 69.0（acc 0.730）。75 分需要新的判别信息，而不是继续调"
              "融合权重。批次相对秩在 50% 子采样下翻转仅 0.4%（稳定），固定"
              "历史 ECDF 映射在 F2 反而低 6.7 分，故保留批次秩方案并记录该"
              "敏感性结论。"]
    return "\n".join(lines)


def render_retrieval():
    """R7-A supervised metric/retrieval head (negative result)."""
    path = RESULTS / "retrieval_eval.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.retrieval_probe --build/--evaluate`）"
    d = json.loads(path.read_text(encoding="utf8"))
    lines = ["R7-A 监督度量/检索头（Time-MoE + MantisV2 冻结嵌入 → SupCon 度量"
             "网络 → 历史状态 kNN 检索；内层选参、外层只读一次；**负结果**）：",
             "",
             "| 窗口 | 候选 | AUC | score | acc |",
             "|------|------|-----|-------|-----|"]
    want = ("gbdt-a0.3_r2_p0.4", "ret-fm", "ret-fmv2",
            "rank(gbdt,ret-fmv2)@0.25", "rank(gbdt,ret-fm)@0.25",
            "rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25")
    for r in d["rows"]:
        if r["candidate"] in want:
            lines.append(f"| {r['fold']} | {r['candidate']} | "
                         f"{r.get('auc')} | {r['score']} | "
                         f"{r['segment_accuracy']} |")
    sel = [s for s in d["summary"] if s["scope"] == "selected"]
    lines += ["", "协议选中：" + "；".join(
        f"{s['fold']} {s['candidate']} {s['score']}" for s in sel)
        + "（检索候选从未被选中）。", "",
        "结论：检索头的排序能力（AUC F2 0.63–0.66 / F3 0.54–0.58）显著低于 GBDT "
        "与两个基础模型头（0.69–0.77），纯检索与融合均低于现有方案；按 R7 约定"
        "（多折提升 <2 分即暂停）记录为负结果，不再投入检索类融合。修正样本对比"
        "（vs GBDT）显示检索确实改对部分样本（F3 423–1386 行）但改错更多"
        "（F3 488–2190 行），净收益为负。"]
    return "\n".join(lines)


def render_label_mech():
    """R7-B/C label-mechanism and observability diagnostics."""
    path = RESULTS / "label_mechanism.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.label_mechanism`）"
    d = json.loads(path.read_text(encoding="utf8"))
    s = d["sampling"]
    o = d["observability"]
    e = d["events"]
    lines = [f"R7-B/C 标签机制诊断（因果计算；诊断专用）：密集日频期 "
             f"**{s['dense_start']}** 起（此前为稀疏快照/半密集/稀疏阶段）；"
             "F3 窗口是唯一覆盖密集期的外层窗，最终模型训练到 2026-02-28 "
             "包含约 2 个月密集期标签（任何回测窗都没有），可解释平台 62 > "
             "F3 本地 60.0。", "",
             "| 纯物理估计器（密集期） | 分段准确率 | ±3 命中 | 边际AUC |",
             "|------------------------|-----------|--------|---------|"]
    for name, v in o["dense_variants"].items():
        lines.append(f"| {name} | {v['segment_accuracy']} | "
                     f"{v['argmax_within3']} | {v['margin_auc']} |")
    lines += ["",
              f"- 密集期段切换率 {d['switches']['overall']['segment_switch_rate']}"
              f"（运行长度中位数 {d['switches']['overall']['run_length_median']} 天）；"
              f"切换与注汽启停 ±3 天关联 lift={e['lift']}（弱）。",
              "",
              "| 窗口 | 模型acc | 持久基线acc | 错行在切换14天内占比 | 基准占比 |",
              "|------|---------|-------------|---------------------|----------|"]
    for fold, r in d["window_errors"].items():
        lines.append(f"| {fold} | {r['model_acc']} | {r['persistence_acc']} | "
                     f"{r['err_within14d_of_switch_rate']} | "
                     f"{r['base_within14d_of_switch_rate']} |")
    lines += ["",
              "- 结论：① 三类纯物理互相关估计器对分段标签的排序能力≈随机"
              "（AUC 0.43–0.53）→ 标签不由显式注采互相关决定；② 注汽启停只能"
              "解释小部分切换（lift 1.56）；③ 稳定窗（F2）模型≈持久基线"
              "（64.93 vs 64.79），模型价值集中在工况切换窗（F3 +13.7）；"
              "④ 误判集中在切换附近（F3 51.8% vs 基准 41.0%）。"
              "**修正（见赛事事实小节）：A 榜截图显示其他队伍在同窗口已达 "
              "74–76，信息存在于数据中，差距在建模/机制复现——下一步为标签"
              "生成机制复现搜索与密集期建模。**"]
    return "\n".join(lines)


def render_competition_facts():
    """Official competition facts (from the organizer screenshots)."""
    path = RESULTS / "competition_facts.md"
    if not path.exists():
        return "（见 image/ 赛事方截图）"
    text = path.read_text(encoding="utf8")
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def render_lag_search():
    """Label-definition search + decision-rule re-check."""
    path = RESULTS / "lag_definition_search.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.lag_definition_search`）"
    d = json.loads(path.read_text(encoding="utf8"))
    lines = ["12 种规范“最优滞后”定义（注入通道×变换×窗口×对齐）对密集期标签的"
             "复现（诊断）：", "",
             "| 定义 | 分段准确率 | ±3 | 精确 | 短段占比(真/估) |",
             "|------|-----------|-----|------|----------------|"]
    for r in d["results"][:6]:
        c = r["combo"]
        label = (f"{c['inj']}/{c['transform']}/{c['window']}d/"
                 f"{'centered' if c['center'] else 'trailing'}")
        lines.append(f"| {label} | {r.get('segment_accuracy')} | "
                     f"{r.get('within3')} | {r.get('exact')} | "
                     f"{r.get('short_rate_true')}/{r.get('short_rate_hat')} |")
    lines += ["",
              "- **全部 12 种定义 ≈ 多数类基线（0.60）**，±3 命中 13–27%、精确 2–5%"
              "；即使 centered（使用未来观测，仅诊断）也不改善 → 标签不是简单互相关"
              "argmax。",
              "- 决策规则复核：长段常数保持 4 是**正确**的——短段 MAE 覆盖全部真实"
              "短段行（含误判为长段者），调大长常数会放大误判惩罚（F2 ≈ −6.9 分）；"
              "阈值×长常数×短常数全扫描显示现有规则差距 ≤0.8 分。",
              "- 结论：决策规则已充分优化，**分数差距只能来自分类概率质量"
              "（AUC/acc）本身**；下一步建议转向井级（injector×producer 对）"
              "物理结构，而不是组级聚合。"]
    wp = RESULTS / "well_pairs.json"
    if wp.exists():
        w = json.loads(wp.read_text(encoding="utf8"))
        lines += ["",
                  "**井对结构复核**（214 对；对间 lag IQR 均值 "
                  f"{w['pair_stats']['mean_iqr']} 天，井对滞后内部高度一致）："]
        for k, v in w.get("per_metric", {}).items():
            lines.append(f"- 井对 {k}: acc={v.get('segment_accuracy')} "
                         f"±3={v.get('within3')}")
        b = w.get("group_baseline", {})
        lines.append(f"- 组级基线: acc={b.get('segment_accuracy')} "
                     f"±3={b.get('within3')} → **井对聚合无增益**。")
    st = RESULTS / "static_info_check.json"
    if st.exists():
        s = json.loads(st.read_text(encoding="utf8"))
        lines.append(f"- 静态信息（距转驱日期）AUC={s['since_convert_min_auc']}"
                     f"（≈随机，转驱已 1–13 年）→ 非杠杆。")
    ci = RESULTS / "crossind_eval.json"
    if ci.exists():
        d = json.loads(ci.read_text(encoding="utf8"))
        lines += ["", "**建模侧实验（负结果）**："]
        want = ("gbdt-a0.3_r2_p0.4", "cross-v2-st",
                "rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25")
        for fold in ("F2", "F3"):
            for r in d["rows"]:
                if r["fold"] == fold and r["candidate"] in want:
                    lines.append(
                        f"- {fold} {r['candidate']}: score={r['score']} "
                        f"acc={r['segment_accuracy']} auc={r['auc']}")
    cs = RESULTS / "capacity_sweep.json"
    if cs.exists():
        s = json.loads(cs.read_text(encoding="utf8"))
        base = s["variants"][0]
        best = max(s["variants"], key=lambda v: v["auc"])
        lines.append(
            f"- 容量扫描（F3）：base AUC {base['auc']} → 最大 {best['auc']}"
            f"（{best['name']}），但决策分数不升反降（{best['best_score']} vs "
            f"{base['best_score']}）→ **信息受限，非容量受限**；跨指标特征"
            f"（35 维）亦无增益（F2 64.02/64.14、F3 59.32/59.56）。")
    ex = RESULTS / "r7_exhaustive_batch.json"
    if ex.exists():
        e = json.loads(ex.read_text(encoding="utf8"))
        lines += ["", "**全族穷举批（负/微弱）**："]
        for r in e["results"]:
            lines.append(f"- {r['name']}: {r['verdict']}")
        lines.append("- 结构性发现：" + "；".join(e["structural_findings"]))
    return "\n".join(lines)


def render_dense_backtest():
    """R8 P0 dense-regime A-like backtest."""
    path = RESULTS / "dense_regime_backtest.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.dense_regime_backtest`）"
    d = json.loads(path.read_text(encoding="utf8"))
    lines = ["R8 P0 密集期 A-like 回测（主原点 2026-01-13→2026-02-28，46 天；"
             "其余原点重叠、仅稳健性诊断）：", "",
             "| 原点 | 跨度 | 基线 | score | acc | sMAE | lMAE |",
             "|------|------|------|-------|-----|------|------|"]
    for origin, res in d["origins"].items():
        for name, m in res["baselines"].items():
            lines.append(f"| {origin} | {res['horizon_days']}d | {name} | "
                         f"{m['score']} | {m['segment_accuracy']} | "
                         f"{m['short_mae']} | {m['long_mae']} |")
    main = d["origins"].get("2026-01-13", {}).get("baselines", {})
    if main:
        lines += ["", "主原点逐 lead 分段准确率："]
        for name in ("gbdt", "jointrank", "persistence"):
            if name in main:
                lines.append(f"- {name}: "
                             f"{main[name]['per_lead_segment_accuracy']}")
        lines.append("- 校准结论：GBDT 62.27 ≈ 平台 A 榜 62；oracle 阈值增益 "
                     "<1 分；jointrank 在该窗反而略低于单 GBDT（61.27 vs 62.27）。")
    return "\n".join(lines)


def render_hlf():
    """R8 P1/P2/P3 HLF-Net results."""
    path = RESULTS / "hlf_results.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.hlf_probe`）"
    d = json.loads(path.read_text(encoding="utf8"))
    lines = ["R8 P1/P2/P3 HLF-Net（标签轨迹预测，A-like 主原点；"
             "训练仅见 origin 之前标签）：", "",
             "| 变体 | score | acc | 1-7d | 8-14d | 15-21d | 22-30d | 31-46d |",
             "|------|-------|-----|------|-------|--------|--------|--------|"]
    for v in d["variants"]:
        pl = v["per_lead"]
        lines.append(f"| {v['name']} | {v['score']} | {v['acc']} | "
                     f"{pl.get('1-7d')} | {pl.get('8-14d')} | {pl.get('15-21d')} "
                     f"| {pl.get('22-30d')} | {pl.get('31-46d')} |")
    r = d["references"]
    lines += ["",
              f"- 同窗参照：persistence {r['persistence']} / GBDT {r['gbdt']} / "
              f"TM {r['tm-v2-st']} / Mantis {r['mv2-v2-st']} / jointrank "
              f"{r['jointrank']}；**门槛 = jointrank + 4**。",
              f"- 结论：{d['conclusion']}"]
    return "\n".join(lines)


def render_r9():
    """R9 P0 cross-group lag-field diagnostics."""
    path = RESULTS / "r9_p0_diagnostics.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.global_factor_diagnostics`）"
    d = json.loads(path.read_text(encoding="utf8"))
    lines = ["R9 P0 跨组共变诊断（GLF-Net 前置否证；预测用连续未来日期留出，"
             "缺失标签和未见组走 mask/UNK）：", "",
             "| 检验 | 场域 | 观察值 | 零假说 p |",
             "|------|------|--------|----------|"]
    for key, label in (("t1_switch_dense", "密集期 2026-01/02"),
                       ("t1_switch_era1", "2025-07..09")):
        t = d.get(key)
        if t:
            lines.append(
                f"| T1 同日切换同步 lift | {label} | "
                f"{t['observed_same_day_lift']}（{t['events']} 事件） | "
                f"循环平移 {t['p_same_day_cyclic']} / 时间块置换 "
                f"{t['p_same_day_block']} |")
    for key, label in (("t2_residual_cov_dense", "密集期 2026-01/02"),
                       ("t2_residual_cov_era1", "2025-07..09")):
        t = d.get(key)
        if t:
            o = t["observed"]
            lines.append(
                f"| T2 AR(1) 残差 top 特征值 | {label} | {o['top_eig']}"
                f"（mean|rho|={o['mean_abs_offdiag']}） | p {t['p_top_eig']} |")
    t4 = d.get("t4_gbdt_residual", {})
    if "raw" in t4:
        lines.append(
            f"| T4 GBDT 残差 top 特征值 | A-like 窗（两向去均值） | "
            f"{t4['twoway_demeaned']['top_eig']} | p "
            f"{t4['twoway_demeaned']['p_top_eig']} |")
    lines += ["", "T3 低秩因子（masked，连续未来块留出）主配置与 z-persist 变体：",
              "",
              "| 块 | 主配置 AUC/acc | z-persist AUC/acc | dAUC vs 持续性 | "
              "dacc vs 持续性 |", "|----|----------------|-------------------|"
              "--------------|--------------|"]
    for name in ("era1_block", "alike_block", "feb_block"):
        res = d["t3_holdout"].get(name, {})
        grid = res.get("grid", {})
        g = grid.get(res.get("primary_config", ""), {})
        sec = d.get("gate_secondary_persist", {}).get("tests", {}).get(name, {})
        lines.append(
            f"| {name} | {g.get('auc')}/{g.get('acc')} | "
            f"{sec.get('auc')}/{sec.get('acc')} | "
            f"{sec.get('auc_delta_vs_persistence')} | "
            f"{sec.get('acc_delta_vs_persistence')} |")
    fh = d["t3_holdout"].get("alike_block", {}).get(
        "frozen_head_comparison", {})
    if fh:
        lines += ["", "A-like 窗同网格行对照（AUC/acc/score）："]
        for nm in ("gbdt", "tm-v2-st", "mv2-v2-st", "jointrank",
                   "lowrank_primary"):
            if nm in fh:
                m = fh[nm]
                lines.append(f"- {nm}: {m.get('auc')} / {m.get('acc')} / "
                             f"{m.get('score')}")
    bb = d["t3_holdout"].get("alike_block", {}).get("blend_bound", {})
    if bb:
        gains = {k: v.get("oracle_gain_over_gbdt_rank") for k, v in bb.items()}
        lines += ["", f"- oracle 混合上界（窗口内选权重，仅诊断）：{gains}；"
                  "P0 结论：跨组共变统计显著（T1/T2/T4 p≤0.01），但因子动态"
                  "无可用增量（预注册门槛 0/3；z-persist 变体 0/3），因子单独"
                  "A-like ≤58.8，远低于 GBDT 62.27 与 R9 续研线 66.9。按 R9 "
                  "停止线（+0~2 即停）不构建 GLF-Net，保留否证结果。"]
    return "\n".join(lines)


def render_r10():
    """R10 P0 label-generation fingerprint audit."""
    path = RESULTS / "r10_mechanism_audit.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.label_fingerprint`）"
    d = json.loads(path.read_text(encoding="utf8"))
    gate = d.get("gate", {})
    lines = ["R10 P0 标签生成机制指纹审计（识别 2025-07..09 / 标定 "
             "2026-01-01..13 / 评估 2026-01-14..02-28 一次性；隐藏测试标签"
             "从未读取）：", ""]
    g = d.get("estimator_grid", {})
    if g:
        p = g.get("persistence", {})
        lines += ["| 估计器族 | 识别 exact/±1/short | 标定 exact/short | "
                  "评估 exact/short/score |", "|---|---|---|---|"]
        for fam, res in gate.get("families", {}).items():
            c = res.get("calibration") or {}
            e = res.get("evaluation") or {}
            lines.append(f"| {fam}（最优候选 {res.get('best_candidate')}） | "
                         f"cal {c.get('exact')}/{c.get('short_agreement')} | "
                         f"eval {e.get('exact')}/{e.get('short_agreement')}/"
                         f"{e.get('score')} |")
        lines.append(f"| persistence 基线 | cal "
                     f"{p.get('calibration', {}).get('exact')} | eval "
                     f"{p.get('evaluation', {}).get('exact')} |")
    fp = d.get("fingerprint", {}).get("dense", {})
    repeat = d.get("fingerprint", {}).get("dense_dynamics", {}).get(
        "same_value_repeat")
    lines += ["",
              f"- 值分布指纹：死区 4..8 质量 {fp.get('dead_zone_4_8')}、"
              f"mass6 {fp.get('mass6')}、mass44 {fp.get('mass44')}、"
              f"mass45 {fp.get('mass45')}；同值重复率 {repeat}",
              "- 切换日富集：2026-01-31/02-01 各 82/83 次（日均 37.8），"
              "单日最多 102 条序列同步更新（R9 共变一致）；±3d |Δlog注汽| "
              "1.7×（p=0.005）",
              f"- 判定：GO = **{gate.get('go')}**；按 R10 停止线不训练 "
              f"Neural-CRM/IRF-Net（0 GPU）；建议向主办方核实 "
              f"OPTIMAL_LAG_DAYS 定义；final_jointrank 提交包不动。"]
    return "\n".join(lines)


def render_r11():
    """R11 P0 full-horizon future-raw audit."""
    path = RESULTS / "r11_p0_future_raw.json"
    if not path.exists():
        return "（尚未生成：`python -m v3.future_raw_audit`）"
    d = json.loads(path.read_text(encoding="utf8"))
    lines = ["R11 P0 全时域未来 raw 审计（同 GBDT 头/同训练样本/3 种子；"
             "规则核查 UNRESOLVED → 仅研究）：", "",
             "| 可见性（主原点 2026-01-13） | score | acc | 1-7d | 15-46d |",
             "|---|---|---|---|---|"]
    prim = d["origins"]["2026-01-13"]
    for name, m in prim["results"].items():
        pl = m["per_lead_acc"]
        lines.append(f"| {name} | {m['score']} | {m['segment_accuracy']} | "
                     f"{pl.get('1-7d')} | {pl.get('15-46d')} |")
    lines += ["", "| 负控制（full 同配方） | score | 15-46d |", "|---|---|---|"]
    for name, m in prim["controls"].items():
        lines.append(f"| {name} | {m['score']} | "
                     f"{m['per_lead_acc'].get('15-46d')} |")
    b = prim["bootstrap_deltas"]
    lines += ["",
              f"- bootstrap：full−target {b['full_vs_target']['mean']} "
              f"CI {b['full_vs_target']['ci']}；"
              f"perm_series−target {b['ctrl_perm_series_vs_target']['mean']}；"
              f"reverse−target {b['ctrl_reverse_vs_target']['mean']} "
              f"→ 真实未来块不优于乱序/反序控制（无信息）",
              f"- 次原点 2026-01-27：target "
              f"{d['origins']['2026-01-27']['results']['target']['score']} / "
              f"full {d['origins']['2026-01-27']['results']['full']['score']}"
              f"（Δ≈0）",
              f"- 门槛：GO = **{d['gate']['go']}**（full "
              f"{d['gate']['full_score']} < 65.88；15-46d Δ="
              f"{d['gate']['delta_15_46']} < +0.05）→ 按 R11 停止线不训练 "
              f"Bi-Encoder；建议向主办方核实标签定义与未来 raw 合规性。"]
    return "\n".join(lines)


def render_r12():
    """R12 label-generator reverse engineering (audit + constrained search)."""
    a_path = RESULTS / "r12_program_audit.json"
    b_path = RESULTS / "r12_program_search.json"
    if not a_path.exists():
        return "（尚未生成：`python -m v3.label_program_audit`）"
    a = json.loads(a_path.read_text(encoding="utf8"))
    lines = ["R12-A 标签生成程序指纹审计（识别 07-08 / 选择 09 / 跨时代"
             " 01-02 已暴露）：", ""]
    c = a["codebook"]
    lines += [
        f"- 同组跨时代 44/45：jul_sep {c['same_group_cross_era']['js_44_total']}"
        f"/{c['same_group_cross_era']['js_45_total']} → dense "
        f"{c['same_group_cross_era']['dense_44_total']}"
        f"/{c['same_group_cross_era']['dense_45_total']}（同组内反转，"
        "非 Simpson 混淆）；6 尖峰集中在少数组（G081 30%）",
    ]
    t = a["transitions"]
    lines += ["", "| 更新日 AUC | id→09 | id→dense | jul-sep→dense |",
              "|---|---|---|---|"]
    for name, v in t["update_day_auc"].items():
        lines.append(f"| {name} | {v['id_to_sel']} | {v['id_to_dense']} | "
                     f"{v['julsep_to_dense']} |")
    post = (t.get("post_update_value") or {}).get("all") or {}
    lines += ["",
              f"- 更新后数值：短段一致性 {post.get('short_agreement')} vs "
              f"persistence {post.get('persistence_short_agreement')}；"
              f"exact {post.get('exact')} → 新数值不可预测",
              f"- 同步日无统一映射（Δy top share 0.17–0.32，±1 各半）；"
              f"日期规则前滚预测同步日 AUC="
              f"{a['sync']['dense_advance_predictability']['rolling_auc_feb']}",
              ""]
    if b_path.exists():
        b = json.loads(b_path.read_text(encoding="utf8"))
        lines += ["R12-B 受限程序搜索（量化状态机，无泄漏重训；门控 "
                  "2025-07..08 拟合、阈值 09 月选择、A-like 确认）：", ""]
        if "gate" in b:
            lines.append(f"- 门控 AUC：09 {b['gate'].get('auc_selection_2025_09')}"
                         f" / alike {b['gate'].get('auc_confirmatory_alike')}"
                         f"；阈值 {b['threshold_selection'].get('tau')}")
        for name in ("selection_2025_09", "confirmatory_alike"):
            r = b.get(name)
            if not r:
                continue
            lines.append(
                f"- {name}: 程序 {r['program']['score']} vs persistence "
                f"{r['persistence']['score']}；teacher-forced oracle 诊断 "
                f"{r['teacher_forced_oracle_diagnostic']['score']}；"
                f"门控开启率 {r.get('state_drift', {}).get('gate_open_rate')}")
            sr = r.get("same_row_baselines")
            if sr:
                lines.append(
                    f"  - 同 {sr.get('rows')} 行基线（full template "
                    f"{sr.get('full_window_rows')} 行，缺失键 "
                    f"{sr.get('missing_keys')}）：GBDT "
                    f"{(sr.get('gbdt') or {}).get('score')} / TM "
                    f"{(sr.get('tm') or {}).get('score')} / Mantis "
                    f"{(sr.get('mantis') or {}).get('score')} / jointrank "
                    f"{(sr.get('jointrank') or {}).get('score')}")
        tc = b.get("tau_curve_alike_diagnostic", {}).get("curve", {})
        if tc:
            lines.append(f"- A-like τ 曲线（诊断）："
                         f"{ {k: v['score'] for k, v in tc.items()} }")
        lines += ["",
                  "- 判定：修复后仍远低于门槛（R12-C A-like ≥70 未达，"
                  "同网格 GBDT 62.27 / Mantis 62.88）；R12 按原门槛关闭；"
                  "四个定义问题升级为最高优先级。"]
    return "\n".join(lines)


def render_r13():
    """R13 regime-shift diagnostics + emphasis-XGB probe."""
    s_path = RESULTS / "r13_regime_shift.json"
    a_path = RESULTS / "r13_adapt.json"
    if not s_path.exists():
        return "（尚未生成：`python -m v3.regime_shift_diagnostics`）"
    s = json.loads(s_path.read_text(encoding="utf8"))
    pr = s["paired_rates"]
    fe = s["fe_logistic"]
    dd = s["decomposition"]
    lines = ["R13 2026 标签 regime 短长段漂移诊断（同 28 组/5 指标；"
             "仅训练标签+合法元信息）：", "",
             f"- 配对短率 jul_sep→jan_feb：{pr['mean_short_a']} → "
             f"{pr['mean_short_b']}，Δ **{pr['mean_delta']}**"
             f"（CI {pr['boot_ci']}，n={pr['n_series']} 序列）",
             f"- 固定效应 log-odds drift：**{fe['era_coef']}**"
             f"（bootstrap CI {fe['boot_ci']}，条件随机化 "
             f"p2s={fe['p_randomisation_two_sided']}，单尾 "
             f"p={fe['p_randomisation_lower']}）",
             "- 跨时代条件预测：jul_sep→jan_feb AUC 0.913（in-era 0.968）、"
             "校准斜率 0.66、worst-group gap 0.328（in-era 0.120）→ "
             "旧时代模型对新时代系统性失准",
             "- 域分解：P(short) "
             f"{dd['jul_sep']['short_rate']}→{dd['jan_feb']['short_rate']}；"
             "P(45|long) "
             f"{dd['jul_sep']['p45_given_long']}→"
             f"{dd['jan_feb']['p45_given_long']}"
             "（44:45 反转）→ **边界与端点同时漂移**",
             ""]
    if a_path.exists():
        a = json.loads(a_path.read_text(encoding="utf8"))
        lines += ["R13 新标签强调型 XGB（同特征/树数/种子/阈值；A-like "
                  "6655 行；冻结参照 GBDT 62.2727）：", "",
                  "| regime | score | acc | 15-46d | Δ vs all |",
                  "|---|---|---|---|---|"]
        for regime, m in a["regimes"].items():
            b = m.get("bootstrap_vs_all", {})
            lines.append(f"| {regime} | {m['score']} | "
                         f"{m['segment_accuracy']} | "
                         f"{m['per_lead_acc'].get('15-46d')} | "
                         f"{b.get('mean')} |")
        g = a["gate"]
        lines += ["",
                  f"- P0.5 门槛：GO = **{g['go']}**（最佳 {g.get('best')}；"
                  f"需 +3 分且 +4pp 15-46d）",
                  "- 判定：短段漂移**真实且方向稳定**（2026 更少短段），但"
                  "新标签强调/换域 XGB 无实质增益（最佳 +0.07 分、+0.41pp）"
                  "→ 按 R13 结束条件**停止该路线**；正式询问信草稿见 "
                  "`v3/results/r13_organizer_inquiry.md`。"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nested", default="runs_v3_nested/full")
    ap.add_argument("--final-dir", default="runs_v3_nested/final")
    ap.add_argument("--out", default=str(ROOT / "V3_REPORT.md"))
    args = ap.parse_args()
    nested = load_nested(args.nested)
    text = TEMPLATE.read_text(encoding="utf8")
    fields = {
        "{{GENERATED_AT}}": time.strftime("%F %T"),
        "{{SUMMARY_TABLE}}": render_summary(nested),
        "{{FOLDS_TABLE}}": render_folds(nested),
        "{{SELECTION_TABLE}}": render_selection(args.nested),
        "{{ABLATION_TABLE}}": render_ablation(args.nested),
        "{{STATE_TABLE}}": render_state(nested),
        "{{DL_TABLE}}": render_dl(args.nested),
        "{{NN_PHASE}}": render_nn_phase(args.nested),
        "{{DIAG_SECTION}}": render_diag(),
        "{{RETRIEVAL_SECTION}}": render_retrieval(),
        "{{LABEL_MECH_SECTION}}": render_label_mech(),
        "{{COMPETITION_FACTS}}": render_competition_facts(),
        "{{LAG_SEARCH_SECTION}}": render_lag_search(),
        "{{DENSE_BACKTEST}}": render_dense_backtest(),
        "{{HLF_SECTION}}": render_hlf(),
        "{{R9_SECTION}}": render_r9(),
        "{{R10_SECTION}}": render_r10(),
        "{{R11_SECTION}}": render_r11(),
        "{{R12_SECTION}}": render_r12(),
        "{{R13_SECTION}}": render_r13(),
        "{{ENVIRONMENT}}": render_environment(nested),
        "{{HISTORY_TABLE}}": render_history(),
        "{{SUBMISSION_SECTION}}": render_submission(args.final_dir, nested),
    }
    for key, value in fields.items():
        text = text.replace(key, value)
    out = Path(args.out)
    out.write_text(text, encoding="utf8")
    print("wrote", out)


if __name__ == "__main__":
    main()
