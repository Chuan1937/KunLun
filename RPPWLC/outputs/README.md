# outputs — 提交文件索引

提交测试时只看 **`submissions/`**。历史/探索性输出全部移入 `archive/`。

| 目录 | 线上实测 | 说明 | OOF Δ | 估线上 |
|---|---|---|---|---|
| `submissions/01_baseline_82.62/` | **82.62** | 纯 GBM 门控回归（可信基准，`RPPWLC_GBM_rich_honest`） | — | 82.62 |
| `submissions/02_s2d_seedavg_est83.3/` | 未提交 | 种子平均集成（当前最优稳健候选，`RPPWLC_s2d_seedavg4`） | +0.649 | ≈83.3 |
| `submissions/03_r19_82.24/` | **82.24** | POR=TabPFN / SW=TimeMoE 替换（对照，`RPPWLC_tabpfnPOR_swTimeMoE`） | +0.52 | 82.2 |

## 提交方式
每个提交目录含两个压缩包：
- `result.zip`：预测结果（内含 `result.json`）
- `submission_code.zip`：独立推理代码包（01、02 已提供；03 与 02 同族）

## 推荐顺序
1. **`02_s2d_seedavg_est83.3`** — 预期最高（比 82.62 高约 0.65）。
2. 若线上未涨/下降，回退 **`01_baseline_82.62`**（已验证）。
3. `03_r19_82.24` 仅作对照。

## archive/
早期探索性结果（e600a_*、gbm_*、perm_moe_*、result_v*、candidate_* 等）归档，不用于提交。
注意：`archive/best/` 内的 result.zip 实为 R19 候选（曾被覆盖），82.62 基线以
`archive/baseline_82_62/result.json`（md5 `d646b70d…`）为准。
