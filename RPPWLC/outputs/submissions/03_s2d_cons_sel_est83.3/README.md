# 提交 03 — S2d + 近边界 snap（估 83.3）

在 02_s2d 基础上：
- SW: 预测值 ∈ [90, 99.9) 时 snap 到 99.9（决策感知近边界规则）
- POR: 预测值接近 0.1 且 <0.5 时 snap 到 0.1
- 门控/回归主体与 02 相同（POR=TabPFN 均值, SW=0.7*TM+0.3*TabPFN, PERM=0.4*GBM+0.6*TabPFN）

本地 OOF 微增约 +0.02，估线上 ≈83.3。
与 02 相比主要覆盖官方 oracle 中 SW 近边界应 snap 的部分点。

验证：10 井 / 95,948 行；JSON schema 有限数值。
