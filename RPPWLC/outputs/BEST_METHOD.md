# 最高分方法定稿（BEST METHOD）

**定稿日期**：2026-09-23  
**线上最高分**：**82.3**（用户实测）  
**对应本地 well-level OOF**：**80.86（02） / 80.94–80.96（03）**  
**协议**：D6 井级（`group=LogId`，5-fold GroupKFold / LOO-threshold）  
**指标**：`src/metric.py::compute_metrics`  
`Total = 100 × (0.30·Acc_POR + 0.35·Acc_PERM + 0.35·Acc_SW)`

---

## 1. 冠军方案（可提交）

| 角色 | 路径 | 本地 well-level | 线上 |
|------|------|-----------------|------|
| **主提交** | `outputs/submissions/03_s2d_cons_sel_est83.3/result.zip` | **80.94–80.96** | **82.3** |
| 稳健对照 | `outputs/submissions/02_s2d_seedavg_est83.3/result.zip` | **80.86** | ≈82.19–82.3 |
| 旧基线 | `outputs/submissions/01_baseline_82.62/` | — | 82.62（历史） |
| **无效对照** | `outputs/submissions/07_r80_sample_oof_87.58/` | 87.58（样本级） | **无增益** |

**结论：对外只认 03（或 02）。07 的 87.58 不是成绩。**

---

## 2. 管线配方（S2d + 边界 snap）

组装脚本：`scripts/make_candidate_s2d.py`  
（03 = 02 的组装结果 + 近边界 snap，见下）

### 2.1 回归（按目标）

| 目标 | 配方 |
|------|------|
| **POR** | 4× TabPFN v2 扩展上下文（0.5–100 m）log 空间平均：`exp(mean(log(POR+0.01))) - 0.01` |
| **SW** | `exp(0.7·mean(TimeMoE 4 seeds) + 0.3·mean(TabPFN 4 seeds)) - 1`，log(1+SW) 空间 |
| **PERM** | `10^(0.4·log10(GBM) + 0.6·log10(TabPFN))` |

种子：
- TabPFN / 长上下文：seeds 0..3（`R28b/R34/R36` 族）
- TimeMoE：seeds **26 / 42 / 123 / 2024**（`R1413_sw_D`, `R37_sw_seed*`）
- GBM 门控+回归基线：`experiments/R23_gbm8262_oof/oof.npz`

### 2.2 门控（boundary snap）

- 门控模型：GBM gate（与 R23 同套特征：`prepare_all_wells` + rich features）
- 阈值：LOO-median of `search_threshold`（非单折拟合）
  - POR ≈ **0.185** · PERM ≈ **0.36** · SW ≈ **0.10**
- 规则：`gate ≥ thr → 写边界值`（POR=**0.1** / PERM=**0.01** / SW=**99.9**，合法值不是缺失）
- **禁止 soft gate**（历史已证伪）

### 2.3 03 专属近边界规则（相对 02 的唯一增量）

1. **SW**：回归预测 ∈ **[90, 99.9)** → snap **99.9**（测试集约 **1281** 点）  
2. **POR**：预测接近 0.1 且 **< 0.5** → snap **0.1**

### 2.4 特征与数据（硬约束）

- 只用 `src/preprocessing.prepare_all_wells` / `get_feature_channel_names`（自定义 150+ 维曾导致线上 77.32）
- 曲线：GR, PE, SP, CAL, AC, DEN, CNL, RXO, RT, DEVI, AZIM, BIT（CASE 全缺）
- 哨兵 -99999 → NaN；测试集无 K/U/TH/CGR，也不得进特征（D7）
- 路径：`Path(__file__).resolve().parent`（D8）；JSON 仅有限数值（D9）

### 2.5 验证（必须井级）

```text
off_acc / search_threshold  → scripts/oof_common.py
compute_metrics            → src/metric.py
划分                       → group=LogId（禁止 KFold shuffle 按点切）
```

本地 well-level 分项（S2d gated）：

| | Acc | 贡献分 |
|--|-----|--------|
| POR | 0.7687 | 23.06 |
| PERM | 0.8995 | 31.48 |
| SW | 0.7518 | 26.31 |
| **Total** | | **80.86** |

03 的 snap 约 **+0.08～0.10** → **80.94–80.96**。

---

## 3. 复现 / 再提交

```bash
# 上传包（已生成，直接用）
RPPWLC/outputs/submissions/03_s2d_cons_sel_est83.3/result.zip
RPPWLC/outputs/submissions/03_s2d_cons_sel_est83.3/submission_code.zip

# 从 02 重新组装（可选）
python scripts/make_candidate_s2d.py
# 再套 2.3 的 SW/POR snap → 03 的 result.json
```

验证：10 井 / **95,948** 行；JSON 有限数值。

---

## 4. 分数阶梯与到 85 的缺口（后续优化看这里）

| 节点 | well-level | 说明 |
|------|------------|------|
| 现役 03 | **80.96** | 线上 82.3 |
| 现回归 + **完美门控** | ≈ **83.6** | R68 `oracle_bnd` |
| 决策 oracle | ≈ 84.1 | 不可部署 |
| oracle_sel（按点选模） | ≈ **85.5** | 依赖真值 y，刚好过线 |
| full multi-oracle | 88.9–89.9 | 上界 |
| 样本级随机 CV | 87.58 | **无效** |

**到 85 的结构条件（已量化）：**

- 门控侧已接近顶；完美门控也只能到 ≈83.6  
- 缺口在 **f2 储层连续段（≈28% 点）**，尤其 **SW**  
  - 现状 f2 SW nb ≈ **0.18–0.20**  
  - 需要 ≈ **0.32** 才能与完美门控一起够 85  
  - 8 模型 per-point oracle 的 f2 SW nb 可达 0.46，但单一可部署 \(f(x)\) 天花板 ≈0.20  
- 嵌套边界：`P(SW边界|POR边界)=99.98%`；f0 tight 67.4% / f1 water 4.3% / f2 reservoir 28.3%

**本地→线上偏移（诚实 well-level）**：约 **+1.2～+1.4**（80.9→82.3）。

---

## 5. 已关闭路线（优化时勿重跑）

- 样本随机 CV / 一切以它为准的调参  
- 残差/跨目标 stacking、soft gate、形态学/HMM run-length  
- 选择器族（R62–R70）：蒸馏/路由/投影/Frechet/conservative switch → ≤+0.10 或塌回 mean  
- f2-only 换模（MLP/U-Net/TabPFN/TimeMoE 单模）、合成物理井  
- 外部 PHIE LAS 监督增广 / SSL（分布 29% vs 12% φ，反而掉）  
- XGB `device=cuda`（WSL 无可见 GPU，会回退 CPU）  
- 公式特征单独指望破墙（R79 +0.37 gated，仍卡 f2）

详见 `MEMORY.md` / `MEMORY-selection-results.md`。

---

## 6. 后续优化建议（按期望收益）

1. **信息**：分布匹配的外部 POR/PERM/SW 标签（IEEE 登录曾被挡；不要用 φ 分布差太远的 LAS）  
2. **时序先验**：TimesFM `forecast_with_covariates`（GR/RT/DEN 协变量）——只期望小幅  
3. **f2 SW 相对误差**：官方容差约 5% 相对误差；目标 nb 0.20→0.32  
4. **门控残余**：oracle_bnd 83.6 − 现 83.0 附近，最多约 **+0.5** 量级，不是主缺口  
5. **协议纪律**：一切结论只用 well-level OOF；线上以 82.3 为基线

---

## 7. Git / 产物索引

- 远程：`git@github.com:Chuan1937/KunLun.git`  
- 组装：`scripts/make_candidate_s2d.py`、`scripts/make_candidates.py`  
- 评估：`scripts/oof_common.py`、`src/metric.py`  
- 本地账本：`experiments/R46_seedavg/metrics.json`、`experiments/WSD_final/metrics.json`、`experiments/R63_*`、`experiments/R68_*`  
- 失败账本：`experiments/R62–R85`、`experiments/R80_sample_oof`（样本级 87.58）
