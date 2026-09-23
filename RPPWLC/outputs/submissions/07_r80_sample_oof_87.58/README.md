# 提交 07 — R80 样本级 OOF 87.58（供线上试分）

**本地 OOF Total_Score = 87.58**（官方 `src.metric.compute_metrics`）
**协议：样本级 5-fold KFold(shuffle)**，不是 well-level。

- 管线：LGBM gate + LGBM 回归 + 物理特征（phiD/phiN/phi/logRT/phi²·RT）
- Acc_POR 0.859 / Acc_PERM 0.945 / Acc_SW 0.821
- 同管线井级 OOF ≈ 80.9（更严 / D6）

## 重要
- 87.58 **不能**作为 well-level 本地成绩（D6 要求 group=LogId）。
- 包名仅供上传试线上分；线上表现可能明显低于 87.58。
- 对照：02/03 well-level ≈80.86/80.96，**线上 82.19**（用户实测）。

验证脚本：`scripts/r80_sample_oof.py`，metrics：`experiments/R80_sample_oof/metrics.json`
本包含 `result.zip` / `result.json`（10 井 / 95,948 行）；无独立 `submission_code.zip`。
