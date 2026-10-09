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


def render_submission(final_dir, nested):
    final = Path(final_dir)
    meta_path = final / "model_meta.json"
    if not meta_path.exists():
        return "_最终提交尚未构建_"
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    sub = final / "submission"
    civ = json.loads((sub / "verification.json").read_text(encoding="utf8")) \
        if (sub / "verification.json").exists() else {}
    ccpu = json.loads((sub / "verification_cpu.json").read_text(encoding="utf8")) \
        if (sub / "verification_cpu.json").exists() else {}
    last = nested["results"][-1] if nested.get("results") else {}
    lines = []
    mode = "双向" if meta.get("bidirectional") else "因果"
    n_features = len(meta.get("features", []))
    lines.append(f"- 模式：{mode}；特征 {n_features} 列；"
                 f"origin={meta.get('origin')}")
    lines.append(f"- 自训练：α={meta.get('self_train_alpha')}，"
                 f"轮次={meta.get('self_train_rounds')}")
    dec = meta.get("decision") or {}
    dec = dec.get("scan3", dec) if isinstance(dec, dict) else dec
    dec = dec.get("decision", dec) if isinstance(dec, dict) else dec
    if isinstance(dec, dict):
        lines.append(f"- 决策：threshold={dec.get('threshold')}，"
                     f"长段取值={dec.get('long_value')}")
    fusion = meta.get("state_fusion") or {}
    lines.append(f"- 状态融合：w={fusion.get('weight', 0)} "
                 f"scale={fusion.get('scale')} floor={fusion.get('floor')}")
    lines.append("")
    lines.append(f"- 最近外层窗口（{last.get('fold')}，其配置由更早内层窗选择）"
                 f"本地评分 {last.get('score', float('nan')):.2f}，"
                 f"分段准确率 {last.get('segment_accuracy', float('nan')):.4f}，"
                 f"短/长段 MAE {last.get('short_mae', float('nan')):.2f}/"
                 f"{last.get('long_mae', float('nan')):.2f}")
    lines.append("")
    for name, path in (("result.zip", sub / "result.zip"),
                       ("submission_code.zip", sub / "submission_code.zip")):
        if path.exists():
            lines.append(f"- `{path}` SHA256={sha256(path)}")
    if civ:
        lines.append(f"- 独立解压复现（默认系统临时目录）：pass="
                     f"{civ.get('pass')}, byte_identical="
                     f"{civ.get('byte_identical')}, "
                     f"CSV SHA256={civ.get('sha256_reproduced_csv')}")
    if ccpu:
        lines.append(f"- CPU 回退复现（CUDA_VISIBLE_DEVICES=''）：pass="
                     f"{ccpu.get('pass')}, byte_identical="
                     f"{ccpu.get('byte_identical')}")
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
