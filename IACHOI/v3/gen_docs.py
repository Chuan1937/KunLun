"""Generate submission docs from model_meta.json (single source of truth).

The V3 review found SUBMISSION_README.md contradicting model_meta.json
(claiming a bidirectional model / threshold 0.35 / score 57.64 while the final
v4 metadata was causal / threshold 0.40 / ~59.6). This module renders the
README deterministically from the artifacts, so the two can never diverge.

Usage:
    python -m v3.gen_docs --meta runs_final/model_meta.json \
        [--verification runs_final/submission/verification.json] \
        [--nested runs_v3_nested/full/nested_results.json] \
        --out runs_final/SUBMISSION_README.md
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def _mode_name(meta):
    return "双向滞后画像（使用目标日之后、origin+H 以内的原始观测）" \
        if meta.get("bidirectional") else "因果滞后画像（不使用目标日之后的原始观测）"


def render_readme(meta, verification=None, nested=None):
    features = meta.get("features", [])
    dec = load_decision(meta)
    fusion = meta.get("state_fusion") or {}
    lines = []
    lines.append("# IACHOI 提交说明（自动生成自 model_meta.json）")
    lines.append("")
    lines.append("> 本文件由 `v3.gen_docs` 依据 `model_meta.json` 与验证记录自动生成，"
                 "请勿手工修改；任何数字冲突以 `model_meta.json` 为准。")
    lines.append("")
    lines.append("## 算法名称")
    lines.append(f"注采连通性滞后天数预测：{_mode_name(meta)} + XGBoost 三头模型"
                 "（Lag-Scan GBDT）")
    lines.append("")
    lines.append("## 元数据（权威值）")
    origin = meta.get("origin")
    horizon = meta.get("horizon")
    lines.append(f"- 训练起点 origin：`{origin}`，预测跨度 H={horizon} 天")
    v2 = "V2 因果特征 + " if meta.get("with_v2_features") else ""
    lines.append(f"- 特征模式：{v2}滞后画像/事件/历史标签特征，"
                 f"共 {len(features)} 列")
    lines.append(f"- 原始观测模式：{_mode_name(meta)}")
    lines.append(f"- 随机种子：{meta.get('seeds')}；树数 {meta.get('trees')}；"
                 f"深度 {meta.get('depth')}")
    st = meta.get("self_train_alpha", 0.0)
    if st and meta.get("self_train_rounds"):
        lines.append(f"- 自训练：α={st}，轮次={meta.get('self_train_rounds')}"
                     "（仅使用测试期原始特征与当前集成伪标签，无测试标签）")
    else:
        lines.append("- 自训练：无")
    if fusion.get("weight"):
        lines.append(f"- 状态转移融合：w={fusion.get('weight')}，"
                     f"hazard scale={fusion.get('scale')} "
                     f"floor={fusion.get('floor')}")
    else:
        lines.append("- 状态转移融合：无")
    tm = meta.get("tm_blend") or {}
    if tm.get("weight") or tm.get("components"):
        comps = tm.get("components") or []
        comp_txt = "，".join(f"{c.get('name')}(w={c.get('weight')})"
                             for c in comps) if comps else "单模型"
        lines.append(f"- 基础模型秩融合：GBDT 权重 {tm.get('weight')}；组件 "
                     f"{comp_txt}；分位阈值={tm.get('threshold')}，"
                     f"长段取值={tm.get('long_value')}")
        if not comps:
            lines.append(
                f"- TM 头 α={tm.get('alpha')}/轮次={tm.get('rounds')}，"
                f"PCA={tm.get('pca', {}).get('pca')} 维（解释率 "
                f"{tm.get('pca', {}).get('explained', 0):.3f}）")
        lines.append("- 预测端依赖：仅 numpy/pandas/scikit-learn/xgboost；"
                     "基础模型投影为构建期预计算（由官方 data/ 原始序列确定性"
                     "导出），随包发布，无需评测服务器运行基础模型。")
        for fold, ev in sorted((tm.get("nested_evidence") or {}).items()):
            lines.append(
                f"- 本地回测（该设计行，嵌套协议）：窗口 {fold} "
                f"score={ev.get('score'):.2f}，acc={ev.get('segment_accuracy'):.4f}"
                f"，秩阈值={ev.get('threshold')}（内层 {ev.get('inner')}）")
    lines.append(f"- 决策规则：threshold={dec.get('threshold')}，"
                 f"长段取值={dec.get('long_value')}"
                 f"{'（回归长值）' if dec.get('use_long_head') else '（常数）'}"
                 f"{'（秩空间阈值）' if tm.get('weight') else ''}")
    lines.append("")
    lines.append("## 方法简介")
    lines.append("1. 读取官方 `data/`（train + test 全部 CSV）；隐藏标签一律不使用；"
                 "测试期原始观测的使用范围由上面的“原始观测模式”决定。")
    lines.append("2. XGBoost（`hist`，GPU 可用时 `device=cuda`，不可用时自动回退"
                 " CPU）三个头：二分类 P(lag≤3)；短段 L1 回归；长段 L1 回归；"
                 "多种子平均。")
    lines.append("3. 决策：概率高于阈值取短段回归值（0–3），否则取长段常数；"
                 "阈值与长段取值仅在内层时间窗选择。")
    lines.append("")
    lines.append("## 运行环境")
    lines.append("- Python ≥3.9；依赖见 `requirements.txt`"
                 "（numpy/pandas/scikit-learn/xgboost/joblib）。")
    lines.append("- GPU 可选；无 GPU 时自动回退 CPU。")
    lines.append("")
    lines.append("## 运行命令")
    lines.append("```bash")
    lines.append("pip install -r requirements.txt")
    lines.append("python predict.py --data_dir /path/to/data "
                 "--output ./test_optimal_lag_days.csv")
    lines.append("```")
    lines.append("输出 UTF-8 BOM CSV，行序与官方测试模板一致，"
                 "`OPTIMAL_LAG_DAYS` 为 0–45 整数。")
    lines.append("")
    lines.append("## 本地独立回测声明")
    lines.append("- 所有本地分数均为严格时间回测（嵌套滚动，外层窗口互不重叠），"
                 "不是比赛平台成绩。")
    if verification:
        lines.append(f"- 独立解压复现：`pass={verification.get('pass')}`，"
                     f"`byte_identical={verification.get('byte_identical')}`，"
                     f"SHA256={verification.get('sha256_reproduced_csv')}")
    if nested:
        for r in nested.get("results", []):
            lines.append(
                f"- 窗口 {r.get('fold')}（{r.get('origin')} 之后 "
                f"{meta.get('horizon')} 天）：score={r.get('score'):.2f}，"
                f"acc={r.get('segment_accuracy'):.4f}，"
                f"短段 MAE={r.get('short_mae'):.2f}，"
                f"长段 MAE={r.get('long_mae'):.2f}（配置 {r.get('config')}，"
                f"选择范围 {r.get('selection_scope')}）")
    lines.append("")
    lines.append("## 声明")
    lines.append("- 未使用测试隐藏标签；所有超参数仅在内层历史窗口选择。")
    return "\n".join(lines) + "\n"


def load_decision(meta):
    raw = meta.get("decision")
    if isinstance(raw, dict) and "scan3" in raw:
        return raw["scan3"]
    if isinstance(raw, dict) and "decision" in raw:
        return raw["decision"]
    return raw or {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--verification", default=None)
    ap.add_argument("--nested", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding="utf8"))
    verification = json.loads(Path(args.verification).read_text(encoding="utf8")) \
        if args.verification else None
    nested = json.loads(Path(args.nested).read_text(encoding="utf8")) \
        if args.nested else None
    text = render_readme(meta, verification, nested)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf8")
    print("wrote", out)


if __name__ == "__main__":
    main()
