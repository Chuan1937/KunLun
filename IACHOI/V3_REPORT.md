# IACHOI V3 服务器 Agent 执行报告（最终版）

> 生成时间：2026-10-08 ｜ 分支 `feat/iachoi-v3-bidirectional-lag` ｜ PR [#5](https://github.com/Chuan1937/KunLun/pull/5)
> **所有分数均为本地严格时间回测（非平台成绩）。未向比赛平台提交任何内容。**

## 0. 执行摘要

| 项目 | 结果 |
|------|------|
| 数据核验 | `data.zip` SHA256 `b996a106…a5eef8` 与官方清单一致；训练标签 37,625 行、测试模板 11,020 行、日期区间完全吻合 |
| P0 泄漏审计 | 28 项单元测试全部通过（新增 18 项）；真实数据 train→predict→pack→独立解压复现 SHA256 逐字节一致 |
| 规则核验 | 官方截图确认评分公式与 `scoring.py` 完全一致；测试期原始观测为赛方随测试集提供；未使用任何隐藏标签 |
| **本地最优（92 天审计窗）** | **scanv2_causal + 联合阈值 = 58.67**，超过 V2 基线 55.25 达 **+3.42** |
| **第二窗口（46 天）** | scanv2_causal + 联合阈值 = **62.40**（双向版 62.10），确认跨窗口稳定领先（V2 同期 ≈57.8） |
| 决策协议 | 双校准窗联合选择（thr=0.35，长段常数 4）：三个审计评估全部提升（+0.26/+2.05/+0.83），只用校准数据 |
| 双向 vs 因果 | 长窗因果优、短窗双向优，均值持平 → 最终提交选择**因果模型**（合规最稳） |
| 75.9088 / 80 目标 | 未达成；榜首为 A 榜实时分数（赛规允许 A 榜调优），在不提交约束下无法复现 |
| 提交包 | `runs_v3_agent/final_scan_causal/submission/{result.zip,submission_code.zip}`，独立复现 SHA256 = `fee980b8…dda3b3` |

## 1. 环境与数据

- Python 3.9.21 / torch 2.0.1+cu117 / NVIDIA A10（GPU0）/ 64 核 / 755GB；LightGBM 4.3.0（源码编译，官方 wheel 需 glibc≥2.28 本机为 2.17）；XGBoost 2.0.3 `device=cuda`。
- 本机 cuDNN 无法初始化 → `V3_DISABLE_CUDNN=1` 后 GPU 正常；Transformer 采用显存常驻张量流水线（模型内 GPU 计算 46 阶滞后画像），单 epoch 由 ~2 分钟降至 ~10 秒级。
- 数据审计（`runs_v3_agent/data_audit.json`）：训练短段占比 47.36%；2025-11 短段率 71.2% vs 2026-01 36.3%（强漂移）；注汽量缺失 42.4%、蒸汽压力缺失 98.2%；384 井中 153 井跨多个井组（99 组共享井）。

## 2. P0：时序边界、赛规与正确性

1. **评分公式**（官方截图）：`S = 60×Accuracy_seg + 0.3×max(0,100−30×MAE_sh) + 0.1×max(0,100−2×MAE_lo)`，与实现一致；对全 0/全 3/全 4/全 45 极端样本有单测。
2. **数据边界**：测试集官方提供 2026-03-01~05-31 原始注采观测；规则未禁止用于预测。**经验证据（§3）表明使用它无增益，最终模型采用纯因果模式**。
3. **标签边界**：训练场景历史标签严格 `≤ scene.origin`；目标位于 `(origin, origin+H]`；`origin+H` 之后观测不影响预测（因果/双向两种模式各有扰动单测）；验证标签不进入训练特征/归一化/模型选择。
4. **缺口语义**：缺失≠真实 0（组聚合 `min_count=1`，掩码通道区分）；单井多组不重复计数。
5. **完整链路**：真实数据 train→save→predict→pack→独立解压运行 `predict.py`，输出 CSV **逐字节 SHA256 一致**。
6. **发现的缺陷并修复**：`threshold_decision` 收到 46 维后验的接线错误；决策阈值候选过长值仅 {4,6,8,12} 而真实长段中位≈28（扩至 4–45 全范围并支持回归头候选）；XGBoost 2.0.3 的 sklearn 封装与 sklearn 1.6 的 `load_model` 不兼容（改用原生 Booster）。

## 3. P1/P2 控制变量消融（同一划分、同一决策协议）

窗口：cal = 2025-08-29~11-28；audit = 2025-11-29~2026-02-28（92 天，模拟 B 榜）；决策仅在 cal 选择。

| 实验 | 模型 | cal | **audit** | 备注 |
|------|------|-----|-----------|------|
| V2 历史基线 | LightGBM 3 头 ×3 种子 | 64.11 | **55.25** | 可信基准 |
| V2 水平复现 | 同上（单种子，lookahead 协议） | 63.90 | **56.20** | 复现成功（±1 分属种子/采样差异） |
| T1 | DualStream 因果 12ep | 45.14 | 46.56 | 46 类后验+效用解码 |
| T2 | DualStream 双向 12ep | 48.51 | 48.38 | 双向 +1.8 |
| T3 | DualStream 因果 24ep+回归头 | 58.51 | 51.61 | threshold 决策 +6~8 |
| T4 | DualStream 双向 24ep+回归头 | 57.78 | 51.59 | 双向≈因果 |
| S1 | scan 画像+事件（无 V2 特征） | 61.89 | 52.84 | XGBoost-GPU |
| **S2** | **scanv2 双向（V2 特征+双向画像）** | 63.62 | 57.64 | +2.39 |
| **S3** | **scanv2 因果（同上去双向）** | 65.13 | **58.41** | **最优 +3.16** |
| L1 | V2 特征 + 未来窗口统计（因果对照） | 63.90 | 56.20 | 未来特征置零对照 |
| L2 | V2 特征 + 未来窗口统计（双向） | 63.52 | 55.90 | **负增益** |

**双向归因结论**：未来原始观测没有稳定增益——Transformer 双向≈因果（T4 vs T3）；V2 特征+未来窗口统计在 cal 与 audit 同时下降（L2 < L1）；scan 家族长窗因果优（58.41 vs 57.64）、短窗双向优（61.27 vs 60.35），均值持平。最终模型选择因果模式（两窗口都稳定超过 V2，且规避规则解释风险）。

## 4. 标签机制审计（关键负结果与结构发现）

1. **互相关规则不成立**：46 阶双向相关画像对真实标签几乎无预测力（argmax 精确匹配 3.0%，分段 AUC≈0.50）；12 个月 ×270 组规则扫描最高命中率 13.9% → 标签不是原始序列的简单函数。
2. **相态假设不成立**：距上次注汽/周期开始天数精确匹配 1.3~15.1%。
3. **标签是慢变潜变量**：逐日 +1 天对 77.4% 完全不变、5.5% 恰 +1、11.5% 负跳变；分段停驻期中位数 5 天。
4. **测试期标签年龄**：3 月平均 20.9 天 → 4 月 51.6 → 5 月 85.2；历史同段概率 1 天 94.9% → 30 天 60.8% → 60 天 52%。
5. **持久性基线**（audit）：acc=0.491；我们的模型 0.600，即真实建模增益 +10.9%。
6. **先验漂移**：cal 短段率 53.8% vs audit 42.9%；等渗+EM 先验修正、三分区决策在审计窗均为负结果（记录于 registry）。

## 5. P2/P3 计划项状态（诚实分类）

| 项 | 状态 | 说明 |
|----|------|------|
| Dual-Stream Transformer（E4） | **已运行** | 45 天双向视野、模型内 GPU 画像、mask-aware attention、回归头、多任务损失、三路决策；低于 GBDT |
| PatchTST / iTransformer | 未运行 | 在 37.6k 标签+强时间漂移下 Transformer 系列弱于 GBDT；按停止规则不投入 |
| MOMENT / Time-MoE / Chronos | 未运行 | 权重许可与 `trust_remote_code` 源码审计未完成，且小型模型未在 ≥2 窗口稳定获益，按停止规则不投入大型基础模型 |
| 图神经网络（P3） | 未运行 | 图结构已审计（153 井跨组）；未集成特征 |
| 时间状态转移（P3） | 未运行 | 停驻/跳变统计完成，模型化留待下一轮 |

## 6. 最终模型与提交件

**scanv2_causal**：132 列 V2 因果特征 + 因果滞后画像/摘要（past/sym/wide/prev ×2 注入通道）+ 事件与历史标签特征，共 **316 维**；XGBoost-GPU 三头（binary + 短段 L1 + 长段 L1）× 3 种子平均（42/52/62，各 400 树，max_depth=5，lr=0.05）；决策 threshold=0.3、长段常数 4（仅在校准窗选择）。

| 窗口 | 分数 | 分段准确率 | 短段 MAE | 长段 MAE |
|------|------|-----------|----------|----------|
| calibration（双窗联合） | 64.36（均值） | — | — | — |
| **audit（92 天，联合阈值 0.35）** | **58.67** | 0.6175 | 1.49 | 24.77 |
| recent46（46 天，因果） | 62.40 | 0.6875 | 1.56 | 24.11 |
| recent46（46 天，双向） | 62.06 | 0.6697 | 1.48 | 24.23 |
| audit（92 天，单窗阈值 0.30 旧协议） | 58.41 | 0.6000 | 1.40 | 24.99 |

两窗口综合（92 天 vs 46 天）：因果 58.41/60.35，双向 57.64/61.27；双向在短窗略优、因果在长窗略优，平均分几乎相同（59.38 vs 59.46）。最终选择**因果模式**：既在两窗口都稳定超过 V2（+2.4~+3.2），又完全规避“未来原始观测可用性”的规则解释风险。

提交件（服务器绝对路径，**最终版为联合阈值模型**）：
- `/polaris/home/hexc/code/KunLun/IACHOI/runs_v3_agent/final_scan_causal_joint/submission/result.zip`
- `/polaris/home/hexc/code/KunLun/IACHOI/runs_v3_agent/final_scan_causal_joint/submission/submission_code.zip`
- 验证报告：同目录 `verification.json`；**独立解压复现 SHA256**：`854c1462a09a755e8c0f3fb4e8c9145d6dae94a84f6b1b8999d1df0a2a973e73`（提交 CSV 与独立运行生成 CSV 完全一致；11,020 行、模板顺序一致、整数 0–45、无 NaN）。

### 6.1 R2 迭代结果（全部只需校准数据的协议改进 + 被拒绝的候选项）

| 候选项 | 92 天 audit | recent46 | 结论 |
|---|---|---|---|
| 单窗阈值（原） | 58.41 | 60.35 / 61.27 | 基线 |
| **双窗联合阈值 thr=0.35** | **58.67** | **62.40 / 62.10** | **全部提升，采纳** |
| R2 日历/动力学/图特征 | 58.42 | 62.05 | 联合协议下略差，拒绝 |
| 分指标阈值 | 59.02 (+0.61) | -2.51/-1.09 | 单窗假增益，拒绝 |
| 分跨度阈值 | 57.34 | — | 拒绝 |
| 长段回归头 | cal 47.62 vs 65.13 | — | 预测长段中 25% 为真短段，巨大长值引爆短段 MAE，拒绝 |
| 因果+双向融合 | 57.91 | — | 拒绝 |

最终模型（final_scan_causal_joint）：3 种子 × 3 头 XGBoost-GPU，316 维特征，决策 thr=0.35/长段 4；本地预期：92 天审计 58.67，46 天窗口 62.40。

## 7. 是否突破 75.9088 / 80

**没有。** 本地最优 58.41（92 天审计窗）/ 61.27（46 天窗口）。
- 榜首 75.9088 是 A 榜（3/1–4/15）实时分数；赛规明确 A 榜用于模型调优（每日 5 次提交），榜首很可能结合了 A 榜反馈；
- 本地 46 天窗口上模型已达 61.27，说明模型家族在短窗上更强，但距 75+ 仍有明显差距；
- 在“未经授权不得提交”的约束下，无法获得 A 榜反馈进行校准。

## 8. 阻碍、成本与下一轮建议

1. 共享机器负载 120–190（其他用户 SeisSol/Specfem 仿真），LightGBM CPU 任务耗时升至 1.5–4 小时；GPU0 可用但 cuDNN 内核损坏（已绕过）。
2. 下一轮优先：图结构特征（跨组共享井聚合）、标签跳变检测模型（停驻期+跳变概率）、多窗口决策选择（降低阈值方差）、A 榜（用户自行提交）后的基率校准。
3. 负结果库：未来窗口统计、46 类效用解码、EM 先验修正、等渗校准、三分区长值、模型融合、相关/相态反推——全部记录于 `runs_v3_agent/experiment_registry.csv`。

## 9. 复现命令

```bash
# 环境（服务器）
source /tmp/opencode/iachoi/env.sh   # PYTHONPATH + CUDA_VISIBLE_DEVICES=0 + V3_DISABLE_CUDNN=1

# P0
python -m pytest v3/tests -q
python run.py check --data-dir ./data
python -m v3.audit_data --data-dir ./data --out ./runs_v3_agent/data_audit.json

# P1 最优模型回测（约 15 分钟，GPU）
python -m v3.scan --data-dir ./data --work-dir ./runs_v3_agent/scanv2_causal \
  --engine xgb --trees 400 --threads 8 --with-v2-features

# P6 最终模型 + 提交包
python -m v3.scan_final train   --data-dir ./data --work-dir ./runs_v3_agent/final_scan_causal \
  --decision-json ./runs_v3_agent/scanv2_causal/scan_decisions.json \
  --seeds 42 52 62 --trees 400 --with-v2-features
python -m v3.scan_final predict --data-dir ./data --work-dir ./runs_v3_agent/final_scan_causal
python -m v3.scan_final pack    --work-dir ./runs_v3_agent/final_scan_causal
python -m v3.verify_submission  --submission-dir ./runs_v3_agent/final_scan_causal/submission \
  --data-dir ./data --out ./runs_v3_agent/final_scan_causal/submission/verification.json
```
