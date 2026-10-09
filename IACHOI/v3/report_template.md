# IACHOI V3 服务器执行报告（2026-10-09 更新｜RTX 4060 8GB 验证轮）

> 生成时间：{{GENERATED_AT}}｜分支 `feat/iachoi-v3-bidirectional-lag`｜PR [#5](https://github.com/Chuan1937/KunLun/pull/5)
> 本报告的结果表由 `v3.make_report` 从 `v3/results/*` 与 `model_meta.json` 自动生成；
> **所有分数均为本地严格时间回测，不是比赛平台成绩。未向平台提交任何内容。**

## 0. 本轮结论摘要

{{SUMMARY_TABLE}}

- **F3（原 audit 窗）的诚实得分**：嵌套选择下的融合包 58.72、无融合 R4 家族（α=0.3、2 轮）59.56；旧 exploratory 的 59.62（轮次由 audit 选择）高估约 0.1–0.9 分。相对 V2 历史基线 55.25 仍有 +3.5~+4.3，但该基线同样属于 exploratory。
- **自训练增益不稳定**：F3 上 a0.3_r2 比 a0_r0 高 +0.76；F2 低 −0.55；F1 高 +0.18；三窗均值 58.85 vs 58.72，基本持平。最差折与最好折差异远大于“增益”。
- **状态转移融合不稳定**：内层 F2 上 +2.7，但外层 F3 回落 −0.84（58.72 vs 59.56），因此**不采纳进主推包**，仅保留对照包。状态模型单独使用时各窗 acc 0.49–0.65，不足以独立决策。
- 三个外层窗互不重叠（日期/样本键），内层选择与外层评分完全分离；recent46 不再作为独立窗口。

**验证协议（本轮 P0 整改）**

1. 外层回测窗口（互不重叠，日期与样本键均不相交）：F1 = (2025-05-28, 2025-08-28]，F2 = (2025-08-28, 2025-11-28]，F3 = (2025-11-28, 2026-02-28]（原 audit 窗）。
2. 内层选择：对每个外层窗口，只用更早的外层窗口（F1、F2）做 leave-one-inner-out 阈值选择；自训练 α∈{0,0.1,0.3}、轮次∈{0,1,2}、状态转移融合权重与 hazard 标定全部只在内层窗选择。外层标签只读一次、仅用于评分。
3. 旧报告的 audit/recent46 分数属于 exploratory：recent46 是 audit 的后 46 天子集，不算独立窗口；R2–R5 的 α/轮次曾用 audit 分数选择，本轮已通过嵌套协议复核。
4. 伪场景一致性（真实数据实测）：F1/F2/F3 训练场景的起点位于固定步长网格，目标均严格晚于场景起点、位于 92 天内、且不晚于各折 origin（含单测与运行时校验）。

## 1. 独立滚动窗口结果（本轮核心）

{{FOLDS_TABLE}}

- persistence 基线 = 取该行 (井组, 指标) 在 origin 前最后一次观测的滞后值（四舍五入）。
- 每个窗口的配置（自训练与融合）来自该窗口之前的内层窗口选择，与 F3/audit 标签无关。

### 1.1 内层选择表（每行：候选配置 × 融合权重 × hazard 标定，取 mean/worst 内层分数）

{{SELECTION_TABLE}}

### 1.2 控制变量消融（每个自训练配置在外层窗口的分数；阈值均只用内层选择）

{{ABLATION_TABLE}}

## 2. 状态转移（hazard/半马尔可夫）模型

{{STATE_TABLE}}

模型：按 (井组 × 采出指标) 对短/长段建模；特征含段内持续时间（dwell）、上次观测间隔、近 30/90 天跳变次数、观测密度、月首/星期、注汽事件（活跃、距上次注汽、连续注汽长度、30 天注汽量）、采出动态（z30、趋势、30/90 比值）及同井组其它指标最近状态；用区间删失的逐日 hazard 训练，推演 92 天内每日 P(短段)。hazard 标定 (scale, floor) 与融合权重只在内层窗选择。

## 3. 深度学习与基础模型（诚实状态）

| 项 | 状态 | 说明 |
|----|------|------|
| Dual-Stream Transformer（E4） | 已运行（历史轮） | 因果/双向均低于 GBDT；见 §5 历史 |
| MOMENT 冻结表征 | 已运行（历史轮，负结果） | 无增益 |
| Chronos 零样本特征 | 已运行（历史轮，负结果） | 分段 AUC≈0.52 |
| Time-MoE-50M | 仅冒烟（历史轮） | 未做下游分类；本轮未投入 |
| PatchTST / iTransformer | 本轮未运行 | 按执行优先级，先完成验证可靠性 + GBDT 改进 + 状态转移；在 8GB 共享 GPU 与状态转移无显著收益前不投入小 Transformer。此项为未完成项，非负结果。 |

本轮未加载任何基础模型权重，显存预算全部用于 XGBoost/状态模型；如后续运行，将按 8GB 约束采用 batch 16/32、AMP、梯度累积、顺序运行与检查点。

## 4. 最终提交件（由 model_meta.json 自动生成说明）

{{SUBMISSION_SECTION}}

## 5. 历史结果（exploratory，不用于本轮选参）

{{HISTORY_TABLE}}

**双向 vs 因果结论（历史轮）**：未来原始观测没有稳定增益（Transformer 双向≈因果；V2 特征+未来窗口统计双窗下降；scan 家族长窗因果优、短窗双向优，均值持平）。最终选择因果模式以规避规则解释风险；`model_meta.json.bidirectional=false`。

## 6. 环境与资源（本轮）

{{ENVIRONMENT}}

- XGBoost `hist + device=cuda`，`max_bin=128`，3 种子串行；状态 hazard 模型 CPU 训练。
- 显存峰值通过后台 nvidia-smi 采样记录（含同机其他用户负载，单列本文训练占用需扣除基线）；运行耗时按折记录。

## 7. 复现命令

```bash
cd IACHOI

# P0 修复验证（41 项测试）
python -m pytest v3/tests -q

# 独立滚动外层回测 + 内层选择 + 状态转移融合（GPU）
python -m v3.nested_backtest --data-dir ./data --work-dir ./runs_v3_nested/full \
  --trees 400 --depth 5 --seeds 42 52 62 --threads 8 --max-rows 70000 \
  --max-bin 128 --state-fusion --state-trees 200 --device cuda

# 结果表导出（生成 v3/results/*，提交进 Git）
python -m v3.export_results --work-dir ./runs_v3_nested/full

# 最终模型（使用最新外层窗口的内层选择结果）
python -m v3.submit_from_nested --nested-work ./runs_v3_nested/full \
  --work-dir ./runs_v3_nested/final --data-dir ./data
```

## 8. 是否达到 75.9088 / 80

**没有可比较的证据表明达到 75.9088 或 80 分。** 本轮所有独立窗口得分见 §1；不做任何未经平台验证的分数宣称。
