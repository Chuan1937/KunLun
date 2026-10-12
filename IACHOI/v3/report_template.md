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

### 1.3 并行 CPU 集群 46d/92d 家族复核（同分支另一并行实现 `v3/nested_protocol_cpu.py`，本机未重跑原始日志）

| 折 | 窗长 | 内层 origin | 外层窗 | 基线 | 选中 config | 外层得分 | gain | 井组留出 gain |
|----|------|------------|--------|------|------------|---------|------|--------------|
| f1_46 | 46 | 2025-08-29 | 10-14~11-29 | 70.03 | a0.1_r2 | 70.72 | +0.69 | +1.54 |
| f2_46 | 46 | 2025-10-14 | 11-29~01-14 | 64.11 | a0.3_r2 | 64.69 | +0.58 | +0.88 |
| f3_46 | 46 | 2025-11-29 | 01-14~02-28 | 60.99 | a0.3_r1 | 62.30 | +1.30 | +1.17 |
| g0_92 | 92 | 2025-05-29 | 08-29~11-29 | 62.62 | baseline（低数据折主动退回） | 62.62 | +0.00 | +0.00 |
| g1_92 | 92 | 2025-08-29 | 11-29~02-28 | 58.69 | a0.3_r2 | **59.51** | **+0.83** | +0.13 |
| **均值 / 最差** | | | | | | | **+0.68 / +0.00** | **+0.74 / +0.00** |

- 与本文档 F3 消融行（a0_r0 58.80 → a0.3_r2 59.56，+0.76）相互独立、结果一致：两个协议、两台主机均显示自训练在主 92 天窗上约 +0.8，且在低数据窗由选择规则退回基线。
- 该实现含 46 天 ×3 与 92 天 ×2 两组互不重叠外层窗，以及“井组留出”变体（选择/评价的井组不相交）；对应单测 `v3/tests/test_nested_protocol_cpu.py`。该折结果未在本 4060 主机复跑，未参与本文档主表的自动生成。

## 2. 状态转移（hazard/半马尔可夫）模型

{{STATE_TABLE}}

模型：按 (井组 × 采出指标) 对短/长段建模；特征含段内持续时间（dwell）、上次观测间隔、近 30/90 天跳变次数、观测密度、月首/星期、注汽事件（活跃、距上次注汽、连续注汽长度、30 天注汽量）、采出动态（z30、趋势、30/90 比值）及同井组其它指标最近状态；用区间删失的逐日 hazard 训练，推演 92 天内每日 P(短段)。hazard 标定 (scale, floor) 与融合权重只在内层窗选择。

## 3. 深度学习与基础模型（诚实状态）

本轮按升级规则系统尝试了三类 DL 路线，全部在 8GB 显存约束下顺序运行（小 batch + bf16 AMP + 梯度累积），并全部纳入同一嵌套滚动协议（内层选参、外层只读一次）：

1. 小型 patch 化双流 Transformer（`v3.dl_probe`，PatchTST 风格 8 天 patch + 双流编码器，因果 96 天窗口，batch 64 + 累积 2）；
2. Time-MoE-50M（`Maple728/TimeMoE-50M`，113M 参数含 MoE）冻结隐藏态特征（`v3.timemoe_features`）+ 下游头部（XGB / 线性探针，`v3.timemoe_probe`）；二阶实验：自训练头 `tm-v2-st`（α=0.3/r2）与概率/秩空间融合候选；
3. 独立实现的 iTransformer 变体（`v3.itransformer`，variate-as-token，无时间 patch，其余训练协议相同）；
4. （2026-10 神经网络研究线）第一轮 TabM + 时间调制（`v3.tabm_probe`，官方 `tabm` 包 + FiLM 调制，负结果）；第二轮 MantisV2 分类基础模型冻结特征（`v3.mantis_features`，F2 正向）；第三轮可学习滞后注意力网络（`v3.lagattn`，显式滞后互相关，v1 弱→v2 修复学习但仍未超基线）；第四轮 MMoE 五指标头 + 井组图聚合（`v3.mmoe_probe`，负结果）；第五轮 TimEE 上下文分类（`v3.timee_probe`，负结果）与 MantisV2 部分微调（`v3.mantis_ft`，负结果）。联合协议（71 候选）确认：冻结基础模型特征 + GBDT 秩融合为最优设计，Time-MoE+Mantis 三模型秩融合两窗均优于基线。

{{DL_TABLE}}

### 神经网络研究线（2026-10：TabM / Mantis / Lag-Attention）

{{NN_PHASE}}

### R7 上限诊断（2026-10-11，oracle 仅诊断）

{{DIAG_SECTION}}

### R7-A 监督度量/检索头（负结果）

{{RETRIEVAL_SECTION}}

### R7-B/C 标签机制与可观测性

{{LABEL_MECH_SECTION}}

### 赛事方材料要点（image/ 截图，2026-10-08）

{{COMPETITION_FACTS}}

### 标签定义搜索与决策规则复核

{{LAG_SEARCH_SECTION}}

### R8 P0 密集期 A-like 回测

{{DENSE_BACKTEST}}

### R8 HLF-Net（标签轨迹预测）

{{HLF_SECTION}}

### R9 全局滞后字段诊断（GLF-Net 前置否证）

{{R9_SECTION}}

### R10 标签生成机制指纹审计（Neural-CRM 前置否证）

{{R10_SECTION}}

### R11 全时域未来 raw 审计（Bi-Encoder 前置否证）

{{R11_SECTION}}

### R12 标签生成器反向工程（程序合成前置否证）

{{R12_SECTION}}

### R13 2026 标签 regime 短长段漂移诊断（域适配前置否证）

{{R13_SECTION}}

| 项 | 状态 | 说明 |
|----|------|------|
| Dual-Stream Transformer（E4） | 本轮已实测（负结果） | 因果 96 天窗口；见上方第一段表格 |
| Time-MoE-50M 冻结特征 | 本轮已实测（弱正向） | 逐通道隐藏态均值池化 → PCA-256 → XGB 头/线性探针；二阶自训练头与秩融合见 Time-MoE 小节 |
| Time-MoE mean+last 双池化 | 负结果 | F2 外层 63.57 < mean-only 65.59；F1 AUC 0.661→0.650；F3 提取已停止 |
| 秩空间融合（rank-space） | 已实测（事后最佳） | 分位阈值跨窗更稳；F2 65.60 / F3 60.19 为各窗最好；但内层选择未选中（选择噪声瓶颈） |
| 独立 iTransformer | 本轮已实测（负结果） | variate-as-token + 静态 token；见上方 iTransformer 小节 |
| MOMENT 冻结表征 | 已运行（历史轮，负结果） | 无增益 |
| Chronos 零样本特征 | 已运行（历史轮，负结果） | 分段 AUC≈0.52 |
| PatchTST 官方实现 | 以 repo 内 patch 化模型 + iTransformer 覆盖 variant 空间；不引入外部训练目标是本轮范围约定 | 如需官方 PatchTST 训练脚本可后续单独轮次 |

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
