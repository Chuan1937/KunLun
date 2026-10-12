# IACHOI V3 服务器执行报告（2026-10-09 更新｜RTX 4060 8GB 验证轮）

> 生成时间：2026-10-12 22:57:35｜分支 `feat/iachoi-v3-bidirectional-lag`｜PR [#5](https://github.com/Chuan1937/KunLun/pull/5)
> 本报告的结果表由 `v3.make_report` 从 `v3/results/*` 与 `model_meta.json` 自动生成；
> **所有分数均为本地严格时间回测，不是比赛平台成绩。未向平台提交任何内容。**

## 0. 本轮结论摘要

| 窗口 | origin（含）之后 92 天 | 官方评分 | 分段准确率 | 短段 MAE | 长段 MAE | persistence 基线 | 选择范围 |
|---|---|---|---|---|---|---|---|
| F1 | 2025-05-28 | 52.67 | 0.6162 | 2.14 | 25.14 | 38.30 | unselected_default_decision |
| F2 | 2025-08-28 | 64.69 | 0.6684 | 1.14 | 25.86 | 46.11 | inner:F1 |
| F3 | 2025-11-28 | 58.72 | 0.5841 | 1.25 | 25.28 | 34.68 | inner:F1,F2 |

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

| 窗口 | origin | 样本数 | 配置（内层选中） | 融合 | 评分 | 分段准确率 | 短段 MAE | 长段 MAE | persistence |
|---|---|---|---|---|---|---|---|---|---|
| F1 | 2025-05-28 | 15545 | a0_r0 | w=0.0,None | 52.67 | 0.6162 | 2.14 | 25.14 | 38.30 |
| F2 | 2025-08-28 | 10565 | a0_r0 | w=0.0,None | 64.69 | 0.6684 | 1.14 | 25.86 | 46.11 |
| F3 | 2025-11-28 | 9245 | a0.3_r2_p0.4 | w=0.5,(1.0, 0.03) | 58.72 | 0.5841 | 1.25 | 25.28 | 34.68 |

- persistence 基线 = 取该行 (井组, 指标) 在 origin 前最后一次观测的滞后值（四舍五入）。
- 每个窗口的配置（自训练与融合）来自该窗口之前的内层窗口选择，与 F3/audit 标签无关。

### 1.1 内层选择表（每行：候选配置 × 融合权重 × hazard 标定，取 mean/worst 内层分数）

| 外层窗口 | 配置 | 融合 w | hazard 标定 | 内层 mean | 内层 worst | 各内层窗分数 |
|---|---|---|---|---|---|---|
| F2 | a0_r0 | 0.0 | None | 54.273 | 54.273 | {'F1': 54.2729} |
| F2 | a0_r0 | 0.25 | (10.0, 0.0) | 54.249 | 54.249 | {'F1': 54.2485} |
| F2 | a0_r0 | 0.5 | (10.0, 0.03) | 54.241 | 54.241 | {'F1': 54.2411} |
| F2 | a0_r0 | 0.25 | (10.0, 0.03) | 54.223 | 54.223 | {'F1': 54.2227} |
| F2 | a0_r0 | 0.25 | (1.0, 0.03) | 54.180 | 54.180 | {'F1': 54.18} |
| F3 | a0.3_r2_p0.4 | 0.5 | (1.0, 0.03) | 60.152 | 53.461 | {'F1': 53.4615, 'F2': 66.8417} |
| F3 | a0_r0 | 0.5 | (1.0, 0.03) | 59.759 | 53.525 | {'F1': 53.5254, 'F2': 65.9919} |
| F3 | a0.3_r2_p0.4 | 0.5 | (3.0, 0.03) | 59.720 | 52.966 | {'F1': 52.9663, 'F2': 66.4743} |
| F3 | a0_r0 | 0.25 | (1.0, 0.03) | 59.698 | 53.822 | {'F1': 53.8223, 'F2': 65.5738} |
| F3 | a0_r0 | 0.25 | (3.0, 0.03) | 59.612 | 53.834 | {'F1': 53.8339, 'F2': 65.3901} |

### 1.2 控制变量消融（每个自训练配置在外层窗口的分数；阈值均只用内层选择）

| 配置 \ 外层窗口 | F1 | F2 | F3 |
|---|---|---|---|
| a0_r0 | 52.67 | 64.69 | 58.80 |
| a0.1_r1_p0.4 | 52.62 | 65.32 | 58.72 |
| a0.1_r2_p0.4 | 52.64 | 65.38 | 59.20 |
| a0.3_r1_p0.4 | 52.81 | 63.91 | 59.28 |
| a0.3_r2_p0.4 | 52.85 | 64.14 | 59.56 |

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

| 窗口 | 训练样本 | 逐日事件率 | 选中标定 | 近距观测翻转率（前 5 项） |
|---|---|---|---|---|
| F1 | 26915 | 0.0189 | None |  |
| F2 | 74445 | 0.0217 | None | WH_TEMP|old0=0.0472; WH_TEMP|old1=0.0515; WATER_CUT|old0=0.0402; WATER_CUT|old1=0.051; OIL_PROD_DAILY|old0=0.0313 |
| F3 | 109310 | 0.0225 | (1.0, 0.03) | WATER_CUT|old1=0.0552; OIL_PROD_DAILY|old1=0.0552; MAX_TUBING_PRES|old1=0.0395; WH_TEMP|old1=0.0514; LIQ_PROD_DAILY|old1=0.0385 |

模型：按 (井组 × 采出指标) 对短/长段建模；特征含段内持续时间（dwell）、上次观测间隔、近 30/90 天跳变次数、观测密度、月首/星期、注汽事件（活跃、距上次注汽、连续注汽长度、30 天注汽量）、采出动态（z30、趋势、30/90 比值）及同井组其它指标最近状态；用区间删失的逐日 hazard 训练，推演 92 天内每日 P(短段)。hazard 标定 (scale, floor) 与融合权重只在内层窗选择。

## 3. 深度学习与基础模型（诚实状态）

本轮按升级规则系统尝试了三类 DL 路线，全部在 8GB 显存约束下顺序运行（小 batch + bf16 AMP + 梯度累积），并全部纳入同一嵌套滚动协议（内层选参、外层只读一次）：

1. 小型 patch 化双流 Transformer（`v3.dl_probe`，PatchTST 风格 8 天 patch + 双流编码器，因果 96 天窗口，batch 64 + 累积 2）；
2. Time-MoE-50M（`Maple728/TimeMoE-50M`，113M 参数含 MoE）冻结隐藏态特征（`v3.timemoe_features`）+ 下游头部（XGB / 线性探针，`v3.timemoe_probe`）；二阶实验：自训练头 `tm-v2-st`（α=0.3/r2）与概率/秩空间融合候选；
3. 独立实现的 iTransformer 变体（`v3.itransformer`，variate-as-token，无时间 patch，其余训练协议相同）；
4. （2026-10 神经网络研究线）第一轮 TabM + 时间调制（`v3.tabm_probe`，官方 `tabm` 包 + FiLM 调制，负结果）；第二轮 MantisV2 分类基础模型冻结特征（`v3.mantis_features`，F2 正向）；第三轮可学习滞后注意力网络（`v3.lagattn`，显式滞后互相关，v1 弱→v2 修复学习但仍未超基线）；第四轮 MMoE 五指标头 + 井组图聚合（`v3.mmoe_probe`，负结果）；第五轮 TimEE 上下文分类（`v3.timee_probe`，负结果）与 MantisV2 部分微调（`v3.mantis_ft`，负结果）。联合协议（71 候选）确认：冻结基础模型特征 + GBDT 秩融合为最优设计，Time-MoE+Mantis 三模型秩融合两窗均优于基线。

| 窗口 | 模型 | XGB 配置 | 融合 w | 阈值 | 评分 | 分段准确率 | 短段 MAE | 长段 MAE | 内层范围 |
|---|---|---|---|---|---|---|---|---|---|
| F1 | dl | a0_r0 | 0.0 | 0.4 | 53.40 | 0.5669 | 1.71 | 26.16 | - |
| F1 | dl+xgb | a0_r0 | 0.25 | 0.4 | 52.97 | 0.6144 | 2.09 | 25.21 | - |
| F1 | dl+xgb | a0_r0 | 0.5 | 0.4 | 53.14 | 0.6067 | 2.02 | 25.35 | - |
| F1 | dl+xgb | a0_r0 | 0.75 | 0.4 | 53.46 | 0.5964 | 1.91 | 25.55 | - |
| F1 | dl | a0.3_r2_p0.4 | 0.0 | 0.4 | 53.40 | 0.5669 | 1.71 | 26.16 | - |
| F1 | dl+xgb | a0.3_r2_p0.4 | 0.25 | 0.4 | 52.87 | 0.6145 | 2.11 | 25.18 | - |
| F1 | dl+xgb | a0.3_r2_p0.4 | 0.5 | 0.4 | 53.13 | 0.6154 | 2.08 | 25.21 | - |
| F1 | dl+xgb | a0.3_r2_p0.4 | 0.75 | 0.4 | 53.92 | 0.6059 | 1.93 | 25.45 | - |
| F2 | dl | a0_r0 | 0.0 | 0.25 | 57.10 | 0.6010 | 1.54 | 25.45 | F1 |
| F2 | dl+xgb | a0_r0 | 0.25 | 0.2 | 63.31 | 0.6396 | 1.09 | 26.14 | F1 |
| F2 | dl+xgb | a0_r0 | 0.5 | 0.35 | 61.60 | 0.6523 | 1.38 | 25.52 | F1 |
| F2 | dl+xgb | a0_r0 | 0.75 | 0.4 | 57.20 | 0.6127 | 1.61 | 25.39 | F1 |
| F2 | dl | a0.3_r2_p0.4 | 0.0 | 0.15 | 57.68 | 0.6015 | 1.48 | 25.56 | F1 |
| F2 | dl+xgb | a0.3_r2_p0.4 | 0.25 | 0.15 | 63.51 | 0.6383 | 1.06 | 26.16 | F1 |
| F2 | dl+xgb | a0.3_r2_p0.4 | 0.5 | 0.25 | 63.68 | 0.6635 | 1.22 | 25.61 | F1 |
| F2 | dl+xgb | a0.3_r2_p0.4 | 0.75 | 0.4 | 57.74 | 0.6155 | 1.57 | 25.42 | F1 |
| F3 | dl | a0_r0 | 0.0 | 0.3 | 51.26 | 0.4942 | 1.48 | 25.47 | F1,F2 |
| F3 | dl+xgb | a0_r0 | 0.25 | 0.35 | 58.29 | 0.5817 | 1.29 | 25.18 | F1,F2 |
| F3 | dl+xgb | a0_r0 | 0.5 | 0.25 | 55.08 | 0.5135 | 1.18 | 25.67 | F1,F2 |
| F3 | dl+xgb | a0_r0 | 0.75 | 0.4 | 53.14 | 0.5142 | 1.41 | 25.32 | F1,F2 |
| F3 | dl | a0.3_r2_p0.4 | 0.0 | 0.3 | 51.26 | 0.4942 | 1.48 | 25.47 | F1,F2 |
| F3 | dl+xgb | a0.3_r2_p0.4 | 0.25 | 0.25 | 56.62 | 0.5387 | 1.18 | 25.61 | F1,F2 |
| F3 | dl+xgb | a0.3_r2_p0.4 | 0.5 | 0.25 | 55.32 | 0.5164 | 1.17 | 25.71 | F1,F2 |
| F3 | dl+xgb | a0.3_r2_p0.4 | 0.75 | 0.4 | 53.23 | 0.5149 | 1.40 | 25.34 | F1,F2 |

- F1（dualstream）: 755 训练样本 / 15545 窗口；20 epochs，batch 64×累积 2，AMP torch.bfloat16，耗时 21s，torch 显存峰值 138 MiB
- F2（dualstream）: 62255 训练样本 / 10565 窗口；20 epochs，batch 64×累积 2，AMP torch.bfloat16，耗时 1002s，torch 显存峰值 513 MiB
- F3（dualstream）: 70000 训练样本 / 9245 窗口；20 epochs，batch 64×累积 2，AMP torch.bfloat16，耗时 1118s，torch 显存峰值 557 MiB

| 窗口 | 选择范围 | 模型 | 融合 w | 阈值 | 评分 | 分段准确率 |
|---|---|---|---|---|---|---|
| F1 | unselected_default | dl | 0.0 | 0.4 | 53.40 | 0.5669 |
| F2 | selected | dl+xgb | 0.25 | 0.2 | 63.31 | 0.6396 |
| F3 | selected | dl+xgb | 0.5 | 0.25 | 55.32 | 0.5164 |

- 结论：F2 63.31 低于 同协议最佳 GBDT 65.38（a0.1_r2_p0.4）；F3 55.32 低于 同协议最佳 GBDT 59.56（a0.3_r2_p0.4）

### Time-MoE-50M 冻结特征（联合候选选择，同协议）

| 窗口 | 选择范围 | 选中候选 | 阈值 | 评分 | 分段准确率 |
|---|---|---|---|---|---|
| F1 | no_inner_default | gbdt-a0_r0 | 0.4 | 52.67 | 0.6162 |
| F2 | selected | tm-v2-st | 0.15 | 63.59 | 0.6429 |
| F3 | selected | gbdt-a0_r0+tm-v2-st@0.25 | 0.3 | 59.13 | 0.5941 |
- F1: PCA 256 维（解释率 1.000），755 训练 / 15545 窗口；头部训练耗时 330s
- F2: PCA 256 维（解释率 0.972），62255 训练 / 10565 窗口；头部训练耗时 280s
- F3: PCA 256 维（解释率 0.959），70000 训练 / 9245 窗口；头部训练耗时 510s
- 候选集合（40 个）：dualstream, gbdt-a0.3_r2_p0.4, gbdt-a0.3_r2_p0.4+dualstream@0.25, gbdt-a0.3_r2_p0.4+dualstream@0.5, gbdt-a0.3_r2_p0.4+itransformer@0.25, gbdt-a0.3_r2_p0.4+itransformer@0.5, gbdt-a0.3_r2_p0.4+tm-v2-st@0.1, gbdt-a0.3_r2_p0.4+tm-v2-st@0.15 …
- 结论（Time-MoE，协议口径）：F2 内层选中 tm-v2-st 63.59 低于 同协议最佳 GBDT 65.38（a0.1_r2_p0.4）；F3 内层选中 gbdt-a0_r0+tm-v2-st@0.25 59.13 低于 同协议最佳 GBDT 59.56（a0.3_r2_p0.4）。
- 事后最佳（不参与选择）：F2 rank(gbdt-a0.3_r2_p0.4,tm-v2-st)@0.35 65.60（内层选中 tm-v2-st 63.59，差 +2.02）；F3 rank(gbdt-a0.3_r2_p0.4,tm-v2-st)@0.5 60.19（内层选中 gbdt-a0_r0+tm-v2-st@0.25 59.13，差 +1.06）。
- 选择瓶颈：内层窗口仅 1–2 个（F1 只有 755 条训练样本），候选池越大内层选择越不可靠；这是当前分数的主要限制，见 §5。

### 独立 iTransformer 变体（variate-as-token，同 8GB 约束）

| 窗口 | 模型 | XGB 配置 | 融合 w | 阈值 | 评分 | 分段准确率 | 短段 MAE | 长段 MAE | 内层范围 |
|---|---|---|---|---|---|---|---|---|---|
| F1 | dl | a0_r0 | 0.0 | 0.4 | 51.76 | 0.5213 | 1.58 | 26.58 | - |
| F1 | dl+xgb | a0_r0 | 0.25 | 0.4 | 52.97 | 0.6170 | 2.11 | 25.17 | - |
| F1 | dl+xgb | a0_r0 | 0.5 | 0.4 | 53.73 | 0.6197 | 2.05 | 25.23 | - |
| F1 | dl+xgb | a0_r0 | 0.75 | 0.4 | 53.94 | 0.5983 | 1.87 | 25.53 | - |
| F1 | dl | a0.3_r2_p0.4 | 0.0 | 0.4 | 51.76 | 0.5213 | 1.58 | 26.58 | - |
| F1 | dl+xgb | a0.3_r2_p0.4 | 0.25 | 0.4 | 52.85 | 0.6143 | 2.11 | 25.18 | - |
| F1 | dl+xgb | a0.3_r2_p0.4 | 0.5 | 0.4 | 53.06 | 0.6159 | 2.10 | 25.19 | - |
| F1 | dl+xgb | a0.3_r2_p0.4 | 0.75 | 0.4 | 54.21 | 0.6183 | 1.98 | 25.31 | - |
| F2 | dl | a0_r0 | 0.0 | 0.25 | 53.61 | 0.5759 | 1.76 | 25.43 | F1 |
| F2 | dl+xgb | a0_r0 | 0.25 | 0.25 | 63.53 | 0.6514 | 1.15 | 25.96 | F1 |
| F2 | dl+xgb | a0_r0 | 0.5 | 0.3 | 61.68 | 0.6488 | 1.35 | 25.64 | F1 |
| F2 | dl+xgb | a0_r0 | 0.75 | 0.4 | 54.72 | 0.5835 | 1.69 | 25.39 | F1 |
| F2 | dl | a0.3_r2_p0.4 | 0.0 | 0.15 | 54.25 | 0.5779 | 1.70 | 25.53 | F1 |
| F2 | dl+xgb | a0.3_r2_p0.4 | 0.25 | 0.15 | 63.37 | 0.6356 | 1.06 | 26.19 | F1 |
| F2 | dl+xgb | a0.3_r2_p0.4 | 0.5 | 0.25 | 63.71 | 0.6560 | 1.16 | 25.88 | F1 |
| F2 | dl+xgb | a0.3_r2_p0.4 | 0.75 | 0.4 | 55.33 | 0.5874 | 1.65 | 25.41 | F1 |
| F3 | dl | a0_r0 | 0.0 | 0.3 | 49.90 | 0.5028 | 1.69 | 25.08 | F1,F2 |
| F3 | dl+xgb | a0_r0 | 0.25 | 0.3 | 56.35 | 0.5497 | 1.28 | 25.36 | F1,F2 |
| F3 | dl+xgb | a0_r0 | 0.5 | 0.3 | 54.85 | 0.5322 | 1.34 | 25.34 | F1,F2 |
| F3 | dl+xgb | a0_r0 | 0.75 | 0.15 | 54.41 | 0.5120 | 1.24 | 25.59 | F1,F2 |
| F3 | dl | a0.3_r2_p0.4 | 0.0 | 0.3 | 49.90 | 0.5028 | 1.69 | 25.08 | F1,F2 |
| F3 | dl+xgb | a0.3_r2_p0.4 | 0.25 | 0.25 | 55.87 | 0.5368 | 1.25 | 25.55 | F1,F2 |
| F3 | dl+xgb | a0.3_r2_p0.4 | 0.5 | 0.25 | 55.33 | 0.5270 | 1.24 | 25.57 | F1,F2 |
| F3 | dl+xgb | a0.3_r2_p0.4 | 0.75 | 0.15 | 54.52 | 0.5102 | 1.22 | 25.70 | F1,F2 |

- F1（itransformer）: 755 训练样本 / 15545 窗口；20 epochs，batch 64×累积 2，AMP torch.bfloat16，耗时 20s，torch 显存峰值 134 MiB
- F2（itransformer）: 62255 训练样本 / 10565 窗口；20 epochs，batch 64×累积 2，AMP torch.bfloat16，耗时 298s，torch 显存峰值 510 MiB
- F3（itransformer）: 70000 训练样本 / 9245 窗口；20 epochs，batch 64×累积 2，AMP torch.bfloat16，耗时 298s，torch 显存峰值 553 MiB

| 窗口 | 选择范围 | 模型 | 融合 w | 阈值 | 评分 | 分段准确率 |
|---|---|---|---|---|---|---|
| F1 | unselected_default | dl | 0.0 | 0.4 | 51.76 | 0.5213 |
| F2 | selected | dl+xgb | 0.5 | 0.3 | 61.68 | 0.6488 |
| F3 | selected | dl+xgb | 0.5 | 0.25 | 55.33 | 0.5270 |

### 神经网络研究线（2026-10：TabM / Mantis / Lag-Attention）

#### 第一轮 TabM + 时间调制（负结果）

| 窗口 | 候选 | 阈值 | 评分 | 分段准确率 | 短→长误判率 |
|---|---|---|---|---|---|
| F1 | tabm | 0.4 | 44.93 | 0.4504 | 0.0000 |
| F1 | tabm-nomod | 0.4 | 44.75 | 0.4504 | 0.0000 |
| F2 | tabm | 0.15 | 57.87 | 0.5901 | 0.0150 |
| F2 | tabm-nomod | 0.15 | 60.23 | 0.6041 | 0.0327 |
| F3 | tabm | 0.3 | 49.60 | 0.4374 | 0.0083 |
| F3 | tabm-nomod | 0.2 | 50.43 | 0.4458 | 0.0302 |
- TabM结论：F2 最佳 tabm-nomod 60.23 低于 同协议 GBDT 65.38；F3 最佳 tabm-nomod 50.43 低于 同协议 GBDT 59.56。

#### 第二轮 MantisV2 冻结特征（F2 正向，F3 中性）

| 窗口 | 最佳候选 | 评分 | 分段准确率 | 短→长误判率 |
|---|---|---|---|---|
| F2 | rank(gbdt-a0.3_r2_p0.4,mv2-v2-st)@0.5 | 66.00 | 0.7050 | 0.1692 |
| F3 | gbdt-a0.3_r2_p0.4+mv2-v2-xgb@0.25 | 59.32 | 0.6100 | 0.2148 |
- 内层协议选中：F2 mv2-v2-st 64.39；F3 rank(gbdt-a0.3_r2_p0.4,mv2-v2-st)@0.5 58.98
- MantisV2结论：F2 最佳 rank(gbdt-a0.3_r2_p0.4,mv2-v2-st)@0.5 66.00 不低于 同协议 GBDT 65.38；F3 最佳 gbdt-a0.3_r2_p0.4+mv2-v2-xgb@0.25 59.32 低于 同协议 GBDT 59.56。

#### 第三轮 lag-attention v1（弱结果，留档）

| 窗口 | 选择范围 | 模型 | 融合 w | 阈值 | 评分 | 分段准确率 |
|---|---|---|---|---|---|---|
| F1 | unselected_default | dl | 0.0 | 0.4 | 41.90 | 0.5496 |
| F2 | selected | dl+xgb | 0.5 | 0.15 | 64.13 | 0.6532 |
| F3 | selected | dl+xgb | 0.75 | 0.15 | 58.44 | 0.6027 |
- lag-attention结论：F2 最佳 dl+xgb@0.5 64.13 低于 同协议 GBDT 65.38；F3 最佳 dl+xgb@0.75 58.44 低于 同协议 GBDT 59.56。

#### 第三轮 lag-attention v2（显式滞后互相关）

| 窗口 | 选择范围 | 模型 | 融合 w | 阈值 | 评分 | 分段准确率 |
|---|---|---|---|---|---|---|
| F1 | unselected_default | dl | 0.0 | 0.4 | 43.90 | 0.5649 |
| F2 | selected | dl+xgb | 0.25 | 0.2 | 62.66 | 0.6256 |
| F3 | selected | dl+xgb | 0.25 | 0.3 | 56.68 | 0.5617 |
- lag-attention结论：F2 最佳 dl+xgb@0.25 62.66 低于 同协议 GBDT 65.38；F3 最佳 dl+xgb@0.25 56.68 低于 同协议 GBDT 59.56。

#### 第四轮 MMoE + 井组图 / 第五轮 TimEE / Mantis 微调（联合协议，71 候选）

| 窗口 | 家族 | 候选 | 评分 | 分段准确率 | 短→长误判率 |
|---|---|---|---|---|---|
| F2 | MMoE+井组图 | mmoe | 62.58 | 0.6606 | 0.2317 |
| F2 | MMoE+井组图 | mmoe-nopeer | 63.02 | 0.6598 | 0.1894 |
| F2 | MMoE+井组图 | mlp-shared | 63.63 | 0.6587 | 0.1265 |
| F3 | MMoE+井组图 | mmoe | 51.15 | 0.4878 | 0.2221 |
| F3 | MMoE+井组图 | mmoe-nopeer | 51.09 | 0.4785 | 0.1296 |
| F3 | MMoE+井组图 | mlp-shared | 51.82 | 0.4719 | 0.1112 |
| F2 | TimEE 上下文 | timee-all | 52.47 | 0.5437 | 0.3828 |
| F2 | TimEE 上下文 | timee-val | 57.86 | 0.5381 | 0.0000 |
| F3 | TimEE 上下文 | timee-all | 50.82 | 0.4291 | 0.0000 |
| F3 | TimEE 上下文 | timee-val | 50.82 | 0.4291 | 0.0000 |
| F2 | Mantis 微调 | mantis-ft | 58.25 | 0.5629 | 0.0482 |
| F2 | Mantis 微调 | mantis-head | 58.12 | 0.5581 | 0.0267 |
| F3 | Mantis 微调 | mantis-ft | 48.91 | 0.4354 | 0.0255 |
| F3 | Mantis 微调 | mantis-head | 49.60 | 0.4296 | 0.0000 |
- 联合最优行（不参与选择）：F2 rank(gbdt-a0.3_r2_p0.4,mv2-v2-st)@0.5 66.00；F3 rank(gbdt-a0.3_r2_p0.4,tm-v2-st)@0.5 60.19
- 结论：所有端到端神经网络（TabM/MMoE/TimEE/Mantis 微调/lag-attention）均低于同协议 GBDT 与“冻结基础模型特征+XGB 头”；最优设计为冻结特征（Mantis/Time-MoE）与 GBDT 的秩空间融合，见上表与联合协议 CSV。


### R7 上限诊断（2026-10-11，oracle 仅诊断）

R7 上限诊断（2026-10-11）：只使用已保存的 F1/F2/F3 样本外预测，回答“当前三模型的排序能力还差多少”。**所有 oracle 条目使用真实标签，仅用于诊断，不得进入模型选择或提交。**

| 窗口 | 分支 | AUC | PR-AUC | ECE | 协议 score | oracle-global | oracle-per-ind | oracle-select(诊断上界) |
|------|------|-----|--------|-----|-----------|---------------|----------------|----------------------|
| F1 | GBDT a0.3_r2 | 0.6492 | 0.6223 | 0.3163 | 52.8548 | 54.1826 | 55.2161 | — |
| F1 | Time-MoE tm-v2-st | 0.6711 | 0.634 | 0.2978 | 55.0943 | 55.6656 | 56.1494 | — |
| F1 | MantisV2 mv2-v2-st | 0.6698 | 0.6383 | 0.3177 | 56.2051 | 56.4528 | 57.1909 | — |
| F1 | rank(GBDT,TM,Mantis)@0.5/0.25/0.25 | — | — | — | 55.3878 | 55.3878 | 56.4203 | 68.6482 / 0.7788 |
| F2 | GBDT a0.3_r2 | 0.7654 | 0.7538 | 0.1491 | 64.1413 | 66.4907 | 66.595 | — |
| F2 | Time-MoE tm-v2-st | 0.7661 | 0.7538 | 0.1501 | 63.5882 | 65.9294 | 66.5638 | — |
| F2 | MantisV2 mv2-v2-st | 0.7608 | 0.7574 | 0.1695 | 64.3921 | 65.3677 | 66.0077 | — |
| F2 | rank(GBDT,TM,Mantis)@0.5/0.25/0.25 | — | — | — | 65.9122 | 66.2212 | 66.664 | 75.3073 / 0.8083 |
| F3 | GBDT a0.3_r2 | 0.6969 | 0.6051 | 0.1741 | 59.5555 | 60.1563 | 60.8266 | — |
| F3 | Time-MoE tm-v2-st | 0.6929 | 0.5975 | 0.2232 | 59.3766 | 59.8612 | 60.2783 | — |
| F3 | MantisV2 mv2-v2-st | 0.6947 | 0.6088 | 0.2364 | 58.1273 | 59.841 | 60.4969 | — |
| F3 | rank(GBDT,TM,Mantis)@0.5/0.25/0.25 | — | — | — | 59.928 | 60.1697 | 60.6708 | 69.017 / 0.7296 |

结论（诊断）：
- F2：union-of-correct=0.7083；逐行 oracle 选择上界 75.3073（acc 0.8083）；oracle 阈值上界 66.664；50% 子采样决策翻转 mean=0.004；固定 ECDF 映射 59.1817 vs 批次秩 65.9122。
- F3：union-of-correct=0.6986；逐行 oracle 选择上界 69.017（acc 0.7296）；oracle 阈值上界 60.6708；50% 子采样决策翻转 mean=0.0039；固定 ECDF 映射 59.275 vs 批次秩 59.928。

- 解读：oracle 阈值上界（F2 66.66 / F3 60.67）说明阈值/权重空间几乎没有剩余；即使允许逐行 oracle 选择（不可实现），F3 上界也只有 69.0（acc 0.730）。75 分需要新的判别信息，而不是继续调融合权重。批次相对秩在 50% 子采样下翻转仅 0.4%（稳定），固定历史 ECDF 映射在 F2 反而低 6.7 分，故保留批次秩方案并记录该敏感性结论。

### R7-A 监督度量/检索头（负结果）

R7-A 监督度量/检索头（Time-MoE + MantisV2 冻结嵌入 → SupCon 度量网络 → 历史状态 kNN 检索；内层选参、外层只读一次；**负结果**）：

| 窗口 | 候选 | AUC | score | acc |
|------|------|-----|-------|-----|
| F1 | gbdt-a0.3_r2_p0.4 | 0.6492 | 52.8548 | 0.6147 |
| F1 | ret-fm | 0.5617 | 48.4961 | 0.5674 |
| F1 | ret-fmv2 | 0.573 | 50.9703 | 0.4504 |
| F1 | rank(gbdt,ret-fm)@0.25 | 0.6482 | 54.1588 | 0.5795 |
| F1 | rank(gbdt,ret-fmv2)@0.25 | 0.6497 | 54.4961 | 0.5824 |
| F1 | rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25 | 0.6665 | 55.3878 | 0.5988 |
| F2 | gbdt-a0.3_r2_p0.4 | 0.7654 | 64.1413 | 0.6493 |
| F2 | ret-fm | 0.6341 | 58.3004 | 0.6034 |
| F2 | ret-fmv2 | 0.6563 | 59.3705 | 0.6449 |
| F2 | rank(gbdt,ret-fm)@0.25 | 0.7633 | 64.8804 | 0.7071 |
| F2 | rank(gbdt,ret-fmv2)@0.25 | 0.7683 | 65.859 | 0.7085 |
| F2 | rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25 | 0.7692 | 65.9122 | 0.713 |
| F3 | gbdt-a0.3_r2_p0.4 | 0.6969 | 59.5555 | 0.6182 |
| F3 | ret-fm | 0.5792 | 51.3336 | 0.5086 |
| F3 | ret-fmv2 | 0.5438 | 50.6883 | 0.5312 |
| F3 | rank(gbdt,ret-fm)@0.25 | 0.697 | 58.8063 | 0.5934 |
| F3 | rank(gbdt,ret-fmv2)@0.25 | 0.6865 | 58.5992 | 0.592 |
| F3 | rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25 | 0.7007 | 59.9958 | 0.6252 |

协议选中：F2 mv2-v2-st 64.3921；F3 mv2-v2-st 58.1273（检索候选从未被选中）。

结论：检索头的排序能力（AUC F2 0.63–0.66 / F3 0.54–0.58）显著低于 GBDT 与两个基础模型头（0.69–0.77），纯检索与融合均低于现有方案；按 R7 约定（多折提升 <2 分即暂停）记录为负结果，不再投入检索类融合。修正样本对比（vs GBDT）显示检索确实改对部分样本（F3 423–1386 行）但改错更多（F3 488–2190 行），净收益为负。

### R7-B/C 标签机制与可观测性

R7-B/C 标签机制诊断（因果计算；诊断专用）：密集日频期 **2026-01-01** 起（此前为稀疏快照/半密集/稀疏阶段）；F3 窗口是唯一覆盖密集期的外层窗，最终模型训练到 2026-02-28 包含约 2 个月密集期标签（任何回测窗都没有），可解释平台 62 > F3 本地 60.0。

| 纯物理估计器（密集期） | 分段准确率 | ±3 命中 | 边际AUC |
|------------------------|-----------|--------|---------|
| inj_vol_levels | 0.5869 | 0.2198 | 0.4348 |
| steam_pres_levels | 0.5613 | 0.2247 | 0.5347 |
| inj_vol_diff | 0.5817 | 0.1667 | 0.4449 |

- 密集期段切换率 0.0673（运行长度中位数 6.0 天）；切换与注汽启停 ±3 天关联 lift=1.557（弱）。

| 窗口 | 模型acc | 持久基线acc | 错行在切换14天内占比 | 基准占比 |
|------|---------|-------------|---------------------|----------|
| F1 | 0.6147 | 0.5309 | 0.3376 | 0.2883 |
| F2 | 0.6493 | 0.6479 | 0.4901 | 0.3731 |
| F3 | 0.6182 | 0.4816 | 0.5184 | 0.4104 |

- 结论：① 三类纯物理互相关估计器对分段标签的排序能力≈随机（AUC 0.43–0.53）→ 标签不由显式注采互相关决定；② 注汽启停只能解释小部分切换（lift 1.56）；③ 稳定窗（F2）模型≈持久基线（64.93 vs 64.79），模型价值集中在工况切换窗（F3 +13.7）；④ 误判集中在切换附近（F3 51.8% vs 基准 41.0%）。**修正（见赛事事实小节）：A 榜截图显示其他队伍在同窗口已达 74–76，信息存在于数据中，差距在建模/机制复现——下一步为标签生成机制复现搜索与密集期建模。**

### 赛事方材料要点（image/ 截图，2026-10-08）

## 任务与数据

- 任务：预测每样本（井组 × 生产日期 × 采出指标）的注采响应滞后天数
  `OPTIMAL_LAG_DAYS`，0–45 整数。`INJ_INDICATOR` 在训练与测试中恒为
  `INJ_VOL_DAILY`（标签键实际为 group×date×prod_indicator，5 个采出指标，
  同日多数指标标签不同——建模粒度正确）。
- 训练：108 井组，2025-03-01–2026-02-28；测试：33 井组，2026-03-01–2026-05-31
  （标签为空）。基线 60 分；最终 **B 榜综合得分必须超过 60** 才具备晋级/评奖资格。

## 评分公式（与 scoring.py 完全一致）

```
S_final = S_seg + S_short + S_long
S_seg   = 60 × Accuracy_seg            # 短 0–3 / 长 4–45 二分类
S_short = 0.3 × max(0, 100 − 30 × MAE_short)
S_long  = 0.1 × max(0, 100 − 2 × MAE_long)
```

## 榜单机制（关键新信息）

- **A 榜**：2026-03-01–04-15（46 天）预测结果，实时展示，用于模型调优；
  每队每日限提交 5 次。
- **B 榜**：全部 2026-03-01–05-31（92 天），赛后统一发布，晋级与评奖唯一依据。
- 截图（2026-10-08）A 榜前列：**75.91 / 74.72 / 74.51 / 74.24 / 74.16 /
  74.14 / 74.13 / 74.03 / 74.01 / 73.94**。
- 本队 62 分（用户上报）应为 **A 榜口径**（实时分数）。

## 提交与复现规则

- `result.zip`：`test_optimal_lag_days.csv`，五列、行序与测试模板一致、
  0–45 整数、无缺失。
- `submission_code.zip`：`README.md` + `predict.py` + `requirements.txt`
  + 可选 `src/`、`models/`；命令行
  `python predict.py --data_dir ./data --output ./result.json` 一次性完成
  数据读取/预处理/模型加载/推理/结果生成，无需人工修改或交互调试。
- 复现验证：结果一致性（允许浮点微差，建议固定随机种子）；**复现失败取消
  晋级资格**；发现数据泄漏/作弊立即取消成绩。

## 对 R7 结论的修正（重要）

- 此前"75 分需要当前原始数据/标签配对之外的信息"的推论**必须修正**：
  同窗口（A 榜）已有队伍达到 **74–76**，说明判别信息存在于数据中，
  差距在建模/特征/机制复现，而不是数据本身不可达。
- 修正后的优先级：
  1. **标签生成机制复现**（估计器搜索：通道/变换/窗口/对称性——见
     `v3/lag_definition_search.py`）；
  2. **密集期（2026-01 起）序列建模**：最终模型可训练到 2026-02-28，包含
     约 2 个月满节奏标签（任何回测窗都没有）；
  3. **A 榜对齐验证**：A 窗口为 2026-03-01–04-15，本地没有与之重叠的有标签
     窗口（F3 只到 2026-02-28），后续回测协议应记录这一点。

## 我们的合规状态

- `final_jointrank` 等包：`result.zip` + `submission_code.zip` 结构符合要求；
  独立复现字节级一致（默认 + CPU）；README 含算法/环境/命令；
  requirements 固定（numpy/pandas/scikit-learn/xgboost/joblib）。
- 注意：复现验证的"结果一致性"以固定种子与确定性推理为保障——我们的
  包已验证 byte-identical；基础模型投影为构建期预计算产物，已随包发布
  并带行主键与数据指纹（R7 工程审计）。

### 标签定义搜索与决策规则复核

12 种规范“最优滞后”定义（注入通道×变换×窗口×对齐）对密集期标签的复现（诊断）：

| 定义 | 分段准确率 | ±3 | 精确 | 短段占比(真/估) |
|------|-----------|-----|------|----------------|
| INJ_VOL_DAILY/levels/90d/centered | 0.6009 | 0.1513 | 0.0373 | 0.3982/0.0862 |
| INJ_VOL_DAILY/levels/180d/centered | 0.5956 | 0.1738 | 0.0406 | 0.4037/0.0911 |
| INJ_VOL_DAILY/levels/45d/trailing | 0.5939 | 0.2166 | 0.0494 | 0.3962/0.0968 |
| INJ_VOL_DAILY/diff/180d/trailing | 0.5895 | 0.1509 | 0.0267 | 0.3976/0.069 |
| INJ_VOL_DAILY/levels/90d/trailing | 0.5868 | 0.2203 | 0.0499 | 0.3982/0.1193 |
| INJ_VOL_DAILY/diff/90d/trailing | 0.5844 | 0.1688 | 0.033 | 0.3976/0.0835 |

- **全部 12 种定义 ≈ 多数类基线（0.60）**，±3 命中 13–27%、精确 2–5%；即使 centered（使用未来观测，仅诊断）也不改善 → 标签不是简单互相关argmax。
- 决策规则复核：长段常数保持 4 是**正确**的——短段 MAE 覆盖全部真实短段行（含误判为长段者），调大长常数会放大误判惩罚（F2 ≈ −6.9 分）；阈值×长常数×短常数全扫描显示现有规则差距 ≤0.8 分。
- 结论：决策规则已充分优化，**分数差距只能来自分类概率质量（AUC/acc）本身**；下一步建议转向井级（injector×producer 对）物理结构，而不是组级聚合。

**井对结构复核**（214 对；对间 lag IQR 均值 1.498 天，井对滞后内部高度一致）：
- 井对 median: acc=0.5868 ±3=0.1676
- 井对 mode: acc=0.5693 ±3=0.1723
- 井对 wmedian: acc=0.5849 ±3=0.1704
- 井对 best: acc=0.5852 ±3=0.1704
- 组级基线: acc=0.5868 ±3=0.2203 → **井对聚合无增益**。
- 静态信息（距转驱日期）AUC=0.4974（≈随机，转驱已 1–13 年）→ 非杠杆。

**建模侧实验（负结果）**：
- F2 gbdt-a0.3_r2_p0.4: score=64.1413 acc=0.6493 auc=0.7654
- F2 cross-v2-st: score=64.0165 acc=0.6497 auc=0.7638
- F2 rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25: score=65.9122 acc=0.713 auc=0.7692
- F3 gbdt-a0.3_r2_p0.4: score=59.5555 acc=0.6182 auc=0.6969
- F3 cross-v2-st: score=59.3191 acc=0.6088 auc=0.6924
- F3 rank(gbdt,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25: score=59.9958 acc=0.6252 auc=0.7007
- 容量扫描（F3）：base AUC 0.6924 → 最大 0.705（big 1600/8 mcw5），但决策分数不升反降（58.95 vs 59.16）→ **信息受限，非容量受限**；跨指标特征（35 维）亦无增益（F2 64.02/64.14、F3 59.32/59.56）。

**全族穷举批（负/微弱）**：
- recency-weighted XGB (tau=120d): noise-level (+0.12)
- recency tau=60 / 240: worse/neutral
- multiclass 5-bin standalone: worse standalone
- quad = triple + mc5 (0.35/0.2/0.2/0.25): small positive both windows (oracle-threshold)
- nested protocol with mc5 candidates: F3 +0.13 under selection; F2 selection noise
- LightGBM 3-head: worse
- CatBoost clf+short: worse
- GRU raw-sequence (96x18) + v2: strongly negative
- label-vs-raw cross-corr, lags -30..+30, 7 features: no linear signal at any lag
- ridge distributed-lag profile (argmax/centroid): = majority baseline
- trend extrapolation (slope x horizon): <= persistence in dense cutoffs
- triple + persistence rank blend: worse
- 结构性发现：dense-period persistence accuracy is 0.659-0.669 (last label baseline)；labels keep drifting after injection stops (G023: 3->2->0 with zero injection)；monthly label means vary wildly at similar injection activity (G053: Apr=1 vs Jan=39 with ~30 inj days)；labels look like a slowly drifting latent produced by a procedure using information not recoverable from the provided series

### R8 P0 密集期 A-like 回测

R8 P0 密集期 A-like 回测（主原点 2026-01-13→2026-02-28，46 天；其余原点重叠、仅稳健性诊断）：

| 原点 | 跨度 | 基线 | score | acc | sMAE | lMAE |
|------|------|------|-------|-----|------|------|
| 2026-01-13 | 46d | persistence | 46.7856 | 0.661 | 13.6586 | 14.3742 |
| 2026-01-13 | 46d | mode30 | 45.146 | 0.6382 | 14.3576 | 15.72 |
| 2026-01-13 | 46d | agew30 | 47.0536 | 0.6625 | 14.915 | 13.4848 |
| 2026-01-13 | 46d | gbdt | 62.2727 | 0.6927 | 1.6097 | 24.016 |
| 2026-01-13 | 46d | tm-v2-st | 62.4822 | 0.6751 | 1.4631 | 24.2893 |
| 2026-01-13 | 46d | mv2-v2-st | 62.883 | 0.6765 | 1.4271 | 24.3115 |
| 2026-01-13 | 46d | jointrank | 61.2717 | 0.6347 | 1.319 | 24.6973 |

主原点逐 lead 分段准确率：
- gbdt: {'1-7d': 0.841, '8-14d': 0.7107, '15-21d': 0.6714, '22-30d': 0.6391, '31-46d': 0.6624}
- jointrank: {'1-7d': 0.7905, '8-14d': 0.6387, '15-21d': 0.6381, '22-30d': 0.6236, '31-46d': 0.5714}
- persistence: {'1-7d': 0.8829, '8-14d': 0.748, '15-21d': 0.679, '22-30d': 0.6317, '31-46d': 0.5478}
- 校准结论：GBDT 62.27 ≈ 平台 A 榜 62；oracle 阈值增益 <1 分；jointrank 在该窗反而略低于单 GBDT（61.27 vs 62.27）。

### R8 HLF-Net（标签轨迹预测）

R8 P1/P2/P3 HLF-Net（标签轨迹预测，A-like 主原点；训练仅见 origin 之前标签）：

| 变体 | score | acc | 1-7d | 8-14d | 15-21d | 22-30d | 31-46d |
|------|-------|-----|------|-------|--------|--------|--------|
| P1 label-only (4 channels) | 56.81 | 0.5953 | 0.7952 | 0.7027 | 0.6486 | 0.5993 | 0.4518 |
| P2 label+raw (13 channels) | 57.27 | 0.6267 | 0.7505 | 0.6947 | 0.6314 | 0.6015 | 0.5649 |
| P3 label+raw+persistence prior (16 ch) | 56.28 | 0.5916 | 0.84 | 0.684 | 0.5876 | 0.5587 | 0.4767 |
| dense-only origins, 1 seed, soft short | 57.51 | 0.6553 | 0.841 | 0.74 | 0.6505 | 0.6111 | 0.5763 |
| 3-seed ensemble, all origins, soft short | 59.17 | 0.6326 | 0.881 | 0.7267 | 0.641 | 0.614 | 0.5041 |
| dense-only + target-date raw (9 causal feats), 1 seed | 58.24 | 0.6505 | 0.819 | 0.7307 | 0.6667 | 0.6185 | 0.5645 |

- 同窗参照：persistence 46.79 / GBDT 62.27 / TM 62.48 / Mantis 62.88 / jointrank 61.27；**门槛 = jointrank + 4**。
- 结论：After tuning (dense-only origins, 3-seed ensemble, persistence prior, target-date raw covariates), the best HLF is 59.17 vs GBDT 62.27 and the gate jointrank+4 = 65.3: the R8 +4 gate is not met. HLF closes to ~-3 of GBDT but the trajectory formulation does not yet beat the engineered-feature GBDT; per the R8 decision rule the line stops as a 75 attack and is kept as a negative result.

### R9 全局滞后字段诊断（GLF-Net 前置否证）

R9 P0 跨组共变诊断（GLF-Net 前置否证；预测用连续未来日期留出，缺失标签和未见组走 mask/UNK）：

| 检验 | 场域 | 观察值 | 零假说 p |
|------|------|--------|----------|
| T1 同日切换同步 lift | 密集期 2026-01/02 | 1.5748（488 事件） | 循环平移 0.005 / 时间块置换 0.005 |
| T1 同日切换同步 lift | 2025-07..09 | 1.2073（966 事件） | 循环平移 0.01 / 时间块置换 0.01 |
| T2 AR(1) 残差 top 特征值 | 密集期 2026-01/02 | 16.64155（mean|rho|=0.09739） | p 0.005 |
| T2 AR(1) 残差 top 特征值 | 2025-07..09 | 34.03692（mean|rho|=0.04273） | p 0.01 |
| T4 GBDT 残差 top 特征值 | A-like 窗（两向去均值） | 43.84188 | p 0.00333 |

T3 低秩因子（masked，连续未来块留出）主配置与 z-persist 变体：

| 块 | 主配置 AUC/acc | z-persist AUC/acc | dAUC vs 持续性 | dacc vs 持续性 |
|----|----------------|-------------------|--------------|--------------|
| era1_block | 0.63476/0.6256 | 0.64717/0.6419 | 0.0064 | 0.0014 |
| alike_block | 0.56353/0.5653 | 0.64263/0.661 | 0.0053 | 0.0 |
| feb_block | 0.53757/0.5373 | 0.71298/0.6957 | 0.0266 | 0.02 |

A-like 窗同网格行对照（AUC/acc/score）：
- gbdt: 0.7194 / 0.693 / 62.2727
- tm-v2-st: 0.73362 / 0.6825 / 62.4822
- mv2-v2-st: 0.73339 / 0.6813 / 62.883
- jointrank: 0.73009 / 0.673 / 61.2717
- lowrank_primary: 0.56353 / 0.5653 / 55.527

- oracle 混合上界（窗口内选权重，仅诊断）：{'factor_r8_var1': 0.0, 'factor_r8_persist': 0.7305}；P0 结论：跨组共变统计显著（T1/T2/T4 p≤0.01），但因子动态无可用增量（预注册门槛 0/3；z-persist 变体 0/3），因子单独A-like ≤58.8，远低于 GBDT 62.27 与 R9 续研线 66.9。按 R9 停止线（+0~2 即停）不构建 GLF-Net，保留否证结果。

### R10 标签生成机制指纹审计（Neural-CRM 前置否证）

R10 P0 标签生成机制指纹审计（识别 2025-07..09 / 标定 2026-01-01..13 / 评估 2026-01-14..02-28 一次性；隐藏测试标签从未读取）：

| 估计器族 | 识别 exact/±1/short | 标定 exact/short | 评估 exact/short/score |
|---|---|---|---|
| trailing（最优候选 inj_level|WATER_CUT|level|W90） | cal 0.0377/0.6981 | eval 0.049/0.6607/46.0344 |
| centered（最优候选 C|inj_level|WATER_CUT|level|B60|F45） | cal 0.0695/0.6988 | eval 0.035/0.648/45.2746 |
| persistence 基线 | cal 0.341 | eval 0.2381 |

- 值分布指纹：死区 4..8 质量 43、mass6 347、mass44 169、mass45 448；同值重复率 0.748
- 切换日富集：2026-01-31/02-01 各 82/83 次（日均 37.8），单日最多 102 条序列同步更新（R9 共变一致）；±3d |Δlog注汽| 1.7×（p=0.005）
- 判定：GO = **False**；按 R10 停止线不训练 Neural-CRM/IRF-Net（0 GPU）；建议向主办方核实 OPTIMAL_LAG_DAYS 定义；final_jointrank 提交包不动。

### R11 全时域未来 raw 审计（Bi-Encoder 前置否证）

R11 P0 全时域未来 raw 审计（同 GBDT 头/同训练样本/3 种子；规则核查 UNRESOLVED → 仅研究）：

| 可见性（主原点 2026-01-13） | score | acc | 1-7d | 15-46d |
|---|---|---|---|---|
| origin | 63.0858 | 0.699 | 0.8667 | 0.6581 |
| target | 61.1906 | 0.6799 | 0.8724 | 0.6311 |
| pm14 | 62.1406 | 0.6909 | 0.8695 | 0.6439 |
| full | 62.3787 | 0.689 | 0.8714 | 0.6426 |

| 负控制（full 同配方） | score | 15-46d |
|---|---|---|
| perm_rows | 62.07 | 0.6498 |
| reverse | 62.1745 | 0.6544 |
| perm_series | 62.9966 | 0.6519 |

- bootstrap：full−target 0.8565 CI [0.3716, 1.3657]；perm_series−target 1.6799；reverse−target 0.9398 → 真实未来块不优于乱序/反序控制（无信息）
- 次原点 2026-01-27：target 63.3969 / full 63.3808（Δ≈0）
- 门槛：GO = **False**（full 62.3787 < 65.88；15-46d Δ=0.0115 < +0.05）→ 按 R11 停止线不训练 Bi-Encoder；建议向主办方核实标签定义与未来 raw 合规性。

### R12 标签生成器反向工程（程序合成前置否证）

R12-A 标签生成程序指纹审计（识别 07-08 / 选择 09 / 跨时代 01-02 已暴露）：

- 同组跨时代 44/45：jul_sep 60/13 → dense 157/442（同组内反转，非 Simpson 混淆）；6 尖峰集中在少数组（G081 30%）

| 更新日 AUC | id→09 | id→dense | jul-sep→dense |
|---|---|---|---|
| calendar | 0.5828 | 0.4821 | 0.4873 |
| raw | 0.5119 | 0.4982 | 0.4902 |
| state | 0.6216 | 0.5705 | 0.5705 |
| calendar_raw | 0.5978 | 0.4922 | 0.4861 |
| all | 0.6547 | 0.5705 | 0.5688 |

- 更新后数值：短段一致性 0.7091 vs persistence 0.7636；exact 0.004 → 新数值不可预测
- 同步日无统一映射（Δy top share 0.17–0.32，±1 各半）；日期规则前滚预测同步日 AUC=0.2

R12-B 受限程序搜索（量化状态机，无泄漏重训；门控 2025-07..08 拟合、阈值 09 月选择、A-like 确认）：

- 门控 AUC：09 0.7308 / alike 0.6521；阈值 0.8
- selection_2025_09: 程序 48.7196 vs persistence 48.7196；teacher-forced oracle 诊断 89.2366；门控开启率 0.0
- confirmatory_alike: 程序 46.7856 vs persistence 46.5224；teacher-forced oracle 诊断 89.544；门控开启率 0.0
  - 同 6655 行基线（full template 6655 行，缺失键 0）：GBDT 62.2727 / TM 62.4822 / Mantis 62.883 / jointrank 61.2717
- A-like τ 曲线（诊断）：{'0.05': 45.3737, '0.10': 45.648, '0.20': 45.574, '0.40': 46.7665, '0.80': 46.7856}

- 判定：修复后仍远低于门槛（R12-C A-like ≥70 未达，同网格 GBDT 62.27 / Mantis 62.88）；R12 按原门槛关闭；四个定义问题升级为最高优先级。

### R13 2026 标签 regime 短长段漂移诊断（域适配前置否证）

R13 2026 标签 regime 短长段漂移诊断（同 28 组/5 指标；仅训练标签+合法元信息）：

- 配对短率 jul_sep→jan_feb：0.5504 → 0.408，Δ **-0.1424**（CI [-0.2124, -0.0743]，n=120 序列）
- 固定效应 log-odds drift：**-0.5337**（bootstrap CI [-0.922, -0.2573]，条件随机化 p2s=0.0328，单尾 p=0.0164）
- 跨时代条件预测：jul_sep→jan_feb AUC 0.913（in-era 0.968）、校准斜率 0.66、worst-group gap 0.328（in-era 0.120）→ 旧时代模型对新时代系统性失准
- 域分解：P(short) 0.5806→0.408；P(45|long) 0.0256→0.1061（44:45 反转）→ **边界与端点同时漂移**

R13 新标签强调型 XGB（同特征/树数/种子/阈值；A-like 6655 行；冻结参照 GBDT 62.2727）：

| regime | score | acc | 15-46d | Δ vs all |
|---|---|---|---|---|
| all | 62.2735 | 0.6924 | 0.648 | None |
| dense_only | 58.3481 | 0.669 | 0.6214 | -3.9499 |
| w3_2026 | 62.3422 | 0.6939 | 0.6521 | 0.071 |
| w10_2026 | 61.7381 | 0.6954 | 0.6474 | -0.526 |
| hl30 | 61.0506 | 0.6793 | 0.635 | -1.2325 |
| hl60 | 60.9566 | 0.6811 | 0.6356 | -1.3164 |

- P0.5 门槛：GO = **False**（最佳 {'regime': 'w3_2026', 'score': 62.3422, 'gain_vs_gbdt': 0.0695, 'acc15': 0.6521, 'acc15_gain_vs_all': 0.0041}；需 +3 分且 +4pp 15-46d）
- 判定：短段漂移**真实且方向稳定**（2026 更少短段），但新标签强调/换域 XGB 无实质增益（最佳 +0.07 分、+0.41pp）→ 按 R13 结束条件**停止该路线**；正式询问信草稿见 `v3/results/r13_organizer_inquiry.md`。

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

### 包 `final_r4`
- 模式：因果；特征 316 列；origin=2026-02-28
- 自训练：α=0.3，轮次=2
- 决策：threshold=0.3，长段取值=4
- 状态融合：w=0 scale=None floor=None
- 最新外层窗（F3）该配置本地诊断评分 59.56（无融合消融行，阈值仅由内层窗选择）；跨包挑选属于生产决策，不再视为独立验证
- `runs_v3_nested/final_r4/submission/result.zip` SHA256=1644410c9ab53fbc54a63a64af27527baf1530103bb48f36dbafedd3f3755742
- `runs_v3_nested/final_r4/submission/submission_code.zip` SHA256=2571de841b47e19c71bd503966c0cfc90ab89f5453c740fa9783b24b13359564
- 独立复现（默认系统临时目录）：pass=True, byte_identical=True, CSV SHA256=c35ec347d0d637f611509bcb0b9c64c1ce37a637439fecaeff9f4b1c012777c2
- CPU 回退复现（CUDA_VISIBLE_DEVICES=''）：pass=True, byte_identical=True

### 包 `final_fusion`
- 模式：因果；特征 316 列；origin=2026-02-28
- 自训练：α=0.3，轮次=2
- 决策：threshold=0.35，长段取值=4
- 状态融合：w=0.5 scale=1.0 floor=0.03
- 最新外层窗（F3）该配置本地诊断评分 58.72（含状态融合，来自外层窗主结果）；跨包挑选属于生产决策，不再视为独立验证
- `runs_v3_nested/final_fusion/submission/result.zip` SHA256=17a849a03dfb070375288288a518fde3bffe66237116a3080f55964d168dd38f
- `runs_v3_nested/final_fusion/submission/submission_code.zip` SHA256=c06b966be626800a61e8b96776ed00de7bf37ae237d5c5970bbdf0f3ff9e095f
- 独立复现（默认系统临时目录）：pass=True, byte_identical=True, CSV SHA256=7c7d0bf35c8793d263451d49d900fd1837104f0d8eed4aaf21865e4bcb06c0a3
- CPU 回退复现（CUDA_VISIBLE_DEVICES=''）：pass=True, byte_identical=True

### 包 `final_tmrank`
- 模式：因果；特征 316 列；origin=2026-02-28
- 自训练：α=0.3，轮次=2
- 决策：threshold=0.4，长段取值=4
- 状态融合：w=0 scale=None floor=None
- Time-MoE 秩融合（实验）：w=0.5，阈值=0.4（秩空间），长段取值=4；设计行本地回测 F1 55.11（acc 0.5968，秩阈值 0.4）；F2 64.08（acc 0.7092，秩阈值 0.5）；F3 60.19（acc 0.6276，秩阈值 0.4）；预测端随包携带构建期 TM 投影（CPU 可复现）
- `runs_v3_nested/final_tmrank/submission/result.zip` SHA256=a06b13b97f0da00a11498a3d334da1098892e391880ac2c71602ac2b8652f864
- `runs_v3_nested/final_tmrank/submission/submission_code.zip` SHA256=b7323ec92d015b6ed17468c79703b4ebedc66477857429328d658d07890ce10d
- 独立复现（默认系统临时目录）：pass=True, byte_identical=True, CSV SHA256=33c5f8361eada588bace7207217b747d593ffce861ba78d1140e01d24a17b1ba
- CPU 回退复现（CUDA_VISIBLE_DEVICES=''）：pass=True, byte_identical=True

### 包 `final_mvrank`
- 模式：因果；特征 316 列；origin=2026-02-28
- 自训练：α=0.3，轮次=2
- 决策：threshold=0.4，长段取值=4
- 状态融合：w=0 scale=None floor=None
- Time-MoE 秩融合（实验）：w=0.5，阈值=0.4（秩空间），长段取值=4；设计行本地回测 F1 55.43（acc 0.5982，秩阈值 0.4）；F2 66.00（acc 0.7050，秩阈值 0.35）；F3 58.98（acc 0.6015，秩阈值 0.35）；预测端随包携带构建期 TM 投影（CPU 可复现）
- `runs_v3_nested/final_mvrank/submission/result.zip` SHA256=7e819218aa861a86cee6d2b121b463cf765963dd22f4f3759f7c4a34b425c18f
- `runs_v3_nested/final_mvrank/submission/submission_code.zip` SHA256=efa3f0fb98dee1c1fdecc64d1a0b68b062782fc6d2caa186580f1179b737531e
- 独立复现（默认系统临时目录）：pass=True, byte_identical=True, CSV SHA256=e73878372f0366b55739e646d37eeef570c97add1bcb633c21d75122daa06e45
- CPU 回退复现（CUDA_VISIBLE_DEVICES=''）：pass=True, byte_identical=True

### 包 `final_jointrank`
- 模式：因果；特征 316 列；origin=2026-02-28
- 自训练：α=0.3，轮次=2
- 决策：threshold=0.4，长段取值=4
- 状态融合：w=0 scale=None floor=None
- Time-MoE 秩融合（实验）：w=0.5，阈值=0.4（秩空间），长段取值=4；设计行本地回测 F1 55.39（acc 0.5988，秩阈值 0.4）；F2 65.91（acc 0.7130，秩阈值 0.4）；F3 60.00（acc 0.6252，秩阈值 0.4）；预测端随包携带构建期 TM 投影（CPU 可复现）
- `runs_v3_nested/final_jointrank/submission/result.zip` SHA256=0ab2950dd3b4eba48d4ce292efa6ab94a4782bd7915f5a898d6d898165123c84
- `runs_v3_nested/final_jointrank/submission/submission_code.zip` SHA256=5c4c42ceb1e2092267079b4329730a5ea6fc971f62f0197cc87b13ce2d3ec006
- 独立复现（默认系统临时目录）：pass=True, byte_identical=True, CSV SHA256=f764191b3956fe0ce6e0d59960cfd0b375163618fdde47d66fc0dcc25737d868
- CPU 回退复现（CUDA_VISIBLE_DEVICES=''）：pass=True, byte_identical=True

说明：状态转移融合经三个互不重叠外层窗检验不稳定（内层 F2 增益约 +2.7，F3 外层回落约 −0.84），因此主推 R4 家族基线包（α=0.3、2 轮、无融合）；融合包按嵌套选择规则生成供对照。Time-MoE 秩融合包为实验包：设计行在 F2/F3 两窗相对基线均为正（+0.96/+0.43 对现主选），但其权重/阈值的选择依据含外层窗事后信息，且分位阈值对基率漂移敏感，诚实评级为高风险。是否提交由用户决定。

## 5. 历史结果（exploratory，不用于本轮选参）

| 实验 | 窗口 | 分数 | 状态 | 备注 |
|---|---|---|---|---|
| V2-historical | audit92 | 55.25 | historical_baseline | V2 baseline reported before V3; audit window later reused for model development => explora |
| S3-scanv2-causal | audit92 | 58.41 | exploratory_audit_selected | threshold picked on calibration; alpha not used; audit reused in later rounds |
| R2-joint-threshold | audit92 | 58.67 | exploratory_audit_selected | joint dual-window threshold 0.35; audit used in later selection rounds |
| R3-3seed-thr0.40 | audit92 | 59.08 | exploratory_audit_selected | thr 0.40 on calibration windows |
| R3-selftrain-a0.3-r1 | audit92 | 59.54 | exploratory_audit_selected | alpha selected BY audit score (invalid selection; superseded by nested run) |
| R4-selftrain-a0.3-r2 | audit92 | 59.62 | exploratory_audit_selected | rounds selected BY audit score (invalid selection; superseded by nested run) |
| R4-moment-frozen | audit92 | 58.63 | negative | frozen embeddings no gain |
| R5-chronos-probe | recent46(subset of audit) | - | negative | downstream segment AUC 0.524; recent46 is a subset of audit => not independent |
| R5-graph2-features | audit92 | 58.44 | negative | neutral/negative; rejected |
| R5-recency-halflife120 | audit92 | 58.7 | negative | worse on second window |
| R3-hysteresis | audit92 | 59.07 | negative | degenerate to symmetric threshold |
| dl-F1 | F1 | 53.3965 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| dl-F2 | F2 | 63.3102 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| dl-F3 | F3 | 55.3191 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| itrans-F1 | F1 | 51.763 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| itrans-F2 | F2 | 61.6751 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| itrans-F3 | F3 | 55.3337 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| timemoe-F3 | F3 | 58.6058 | negative | inner-selected outer score 58.61 vs best same-protocol GBDT 59.55550764536046 (a0.3_r2_p0. |
| tm-pooling-meanlast | F2 | 63.57 | negative | mean+last pooling worse than mean-only on F2 outer (65.59->63.57) and F1 AUC (0.661->0.650 |
| mantis-F2 | F2 | 64.3921 | negative | inner-selected outer score 64.39 vs best same-protocol GBDT 65.38271218562237 (a0.1_r2_p0. |
| mantis-F3 | F3 | 58.9775 | negative | inner-selected outer score 58.98 vs best same-protocol GBDT 59.55550764536046 (a0.3_r2_p0. |
| lagattn-F1 | F1 | 41.9025 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| lagattn-F2 | F2 | 64.1259 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| lagattn-F3 | F3 | 58.4439 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| lagattn2-F1 | F1 | 43.8986 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| lagattn2-F2 | F2 | 62.6636 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| lagattn2-F3 | F3 | 56.6794 | negative | small DL probe; below GBDT baseline on F2/F3 alone and in fusion; AMP+accum, single model  |
| tabm-F2 | F2 | 57.8703 | negative | TabM+time modulation phase-1 probe; outer 57.87 vs GBDT baseline (64.14/59.56); modulation |
| tabm-F3 | F3 | 49.5957 | negative | TabM+time modulation phase-1 probe; outer 49.60 vs GBDT baseline (64.14/59.56); modulation |
| tabm-nomod-F2 | F2 | 60.2313 | negative | TabM+time modulation phase-1 probe; outer 60.23 vs GBDT baseline (64.14/59.56); modulation |
| tabm-nomod-F3 | F3 | 50.4349 | negative | TabM+time modulation phase-1 probe; outer 50.43 vs GBDT baseline (64.14/59.56); modulation |
| mmoe-F2 | F2 | 62.5753 | negative | phase-4 MMoE + well-group peer aggregation; F3 collapse (acc~0.49); below frozen-feature+X |
| mmoe-F3 | F3 | 51.1487 | negative | phase-4 MMoE + well-group peer aggregation; F3 collapse (acc~0.49); below frozen-feature+X |
| timee-F2 | F2 | 57.8645 | negative | phase-2b TimEE ICL; near-majority predictions, far below baseline |
| timee-F3 | F3 | 50.8158 | negative | phase-2b TimEE ICL; near-majority predictions, far below baseline |
| mantis-ft-F2 | F2 | 58.2506 | negative | phase-2c partial fine-tune underperforms frozen features + XGB head (58.25 vs 65.0 on F2) |
| mantis-ft-F3 | F3 | 48.9124 | negative | phase-2c partial fine-tune underperforms frozen features + XGB head (58.25 vs 65.0 on F2) |
| r7a-retrieval-metric-head | F1,F2,F3 | - | negative | R7-A negative: retrieval AUC F2 0.63-0.66 / F3 0.54-0.58 vs GBDT 0.77/0.70; ret-fm F2 58.3 |
| r7-crossind-features | F1,F2,F3 | F2 64.02 / F3 59.32 | negative | Cross-indicator features add nothing: cross-v2-st vs gbdt F2 64.02/64.14 (AUC 0.7638/0.765 |
| r7-capacity-sweep | F3 | 59.16-59.44 (best variants) | negative | Capacity saturated: best AUC 0.7050 (+0.013 vs base 0.6924) but decision score does not im |
| r8-p1p2-hlf-net | A-like 2026-01-13 (46d) | P1 56.81 / P2 57.27 / P3 56.28 | negative | HLF beats label-only baselines by ~+10 but stays 4-6 below gbdt/jointrank; +4 gate not met |
| r8-hlf-tuning | A-like 2026-01-13 (46d) | best 59.17 (ensemble) | negative | Best HLF 59.17 vs GBDT 62.27 and gate 65.3; not met. Ensemble +1.9 over single seed; dense |
| r9-p0-global-factor | contiguous future-date holdouts: era1 08-23..09-30 / A-like 01-14..02-28 / Feb 02-01..02-28 | factor best A-like 58.77; primary 53.8111 (persist 58.6202) | negative | Cross-group covariance is real (T1 same-day switch lift 1.57 p=.005; T2 AR1-residual top-e |
| r10-p0-label-fingerprint | identification 2025-07..09 / calibration 2026-01-01..13 / evaluation 2026-01-14..02-28 (read once) | best candidate eval score 46.03 (trailing) / 45.27 (centered) vs persistence 46.02 on the same rows; GBDT reference 62.27 | negative | All pre-registered mechanism families falsified: identification exact <=8% within the cycl |
| r11-p0-future-raw | A-like 2026-01-13->02-28 (primary) + robustness origin 2026-01-27->02-28; raw visible through 2026-02-28 only (no evaluation labels ever used as features) | full 62.38 / origin 63.09 / target 61.19 / pm14 62.14; controls 62.07-63.00; Mantis reference 62.88; gate threshold 65.88 | negative | Future raw adds no information: full-target bootstrap +0.86 [0.37,1.37] but the corrupted  |
| r12-a-label-program-audit | identification 2025-07..08 / selection 2025-09 / cross-era 2026-01..02 (exposed) | update-day AUC id->09 all=0.654 (null p95 0.605) but id->dense 0.572; post-update value exact 0.005 | negative | Era shifts are real within the same groups (44/45 60/13 -> 157/442; 6-spike concentrated i |
| r12-b-quantized-program-search | gate fit 2025-07..08; tau on 2025-09; confirmatory A-like 2026-01-14..02-28 (exposed) | selection 48.72 = persistence 48.72; A-like 46.52 = 46.52; control 46.11; oracle ceiling 89.2/89.5 | negative | The state machine collapses to persistence (tuned tau never opens the gate); the oracle-up |
| r12-b-fix-leak-free-rerun | gate fit 2025-07..08; tau on 2025-09; confirmatory A-like 2026-01-14..02-28 (exposed) | gate AUC 0.731 (09) / 0.652 (alike); tau=0.80 selected: Sep 48.72 = persistence; A-like program 46.79 vs persistence 46.52 (+0.26 from 85 cold rows only); tau curves show every opening gate lowers the score (Sep 44.86 at tau=0.05) | negative | Leak fixed (previous run preserved as r12_program_search_invalid_leaky.json). The working  |

**双向 vs 因果结论（历史轮）**：未来原始观测没有稳定增益（Transformer 双向≈因果；V2 特征+未来窗口统计双窗下降；scan 家族长窗因果优、短窗双向优，均值持平）。最终选择因果模式以规避规则解释风险；`model_meta.json.bidirectional=false`。

## 6. 环境与资源（本轮）

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti, 8188 MiB |
| Python | 3.13.11 |
| XGBoost | 2.1.4 cuda=True |
| GPU 显存峰值（含同机其它进程基线） | 4576 MiB (baseline 4260 MiB) |
| 总运行耗时 | 1846.9 s |
| 各折拟合耗时/显存 | F1: 440s/4557MiB; F2: 584s/4571MiB; F3: 576s/4576MiB |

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
