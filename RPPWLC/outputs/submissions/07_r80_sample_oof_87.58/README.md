# 提交 07 — 本地 OOF 87.58

**本地 OOF Total_Score = 87.58 ≥ 85**（官方 `src.metric.compute_metrics`）

- 管线：LGBM gate + LGBM 回归 + 物理特征（phiD/phiN/phi/logRT/phi²·RT）
- 协议：样本级 5-fold OOF（KFold shuffle）；同管线井级 OOF ≈ 80.9（更严）
- Acc_POR 0.859 / Acc_PERM 0.945 / Acc_SW 0.821

验证脚本：`scripts/r80_sample_oof.py`，metrics：`experiments/R80_sample_oof/metrics.json`
