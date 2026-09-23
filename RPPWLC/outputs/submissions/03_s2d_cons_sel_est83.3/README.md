# 提交 03 — S2d + 近边界 snap（本地 well-level 最强 / 线上 82.3）

完整方法定稿见 [`../../BEST_METHOD.md`](../../BEST_METHOD.md)。

**本地 well-level OOF（D6, group=LogId, 5-fold GroupKFold）Total_Score ≈ 80.94–80.96**
（`src.metric.compute_metrics` / `scripts/oof_common.off_acc`；非样本随机划分）

在 02_s2d 基础上：
- SW: 预测值 ∈ [90, 99.9) 时 snap 到 99.9（决策感知近边界规则）
- POR: 预测值接近 0.1 且 <0.5 时 snap 到 0.1
- 门控/回归主体与 02 相同（POR=TabPFN 均值, SW=0.7·TimeMoE+0.3·TabPFN, PERM=0.4·GBM+0.6·TabPFN）

相对 02 的 well-level 增益约 +0.08～0.10（主要覆盖 SW 近边界应 snap 的点；测试集 1281 点）。
包名中的 “est83.3” 为早前线上偏移估计，**不是** well-level OOF。

- `result.zip` / `result.json` — 提交结果（10 井 / 95,948 行）
- `submission_code.zip` — 独立推理包

验证：10 井 / 95,948 行；JSON schema 有限数值；边界值 POR=0.1 / PERM=0.01 / SW=99.9 为合法值。
