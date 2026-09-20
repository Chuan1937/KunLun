# outputs — 提交文件索引

提交测试时只看 **`submissions/`**。历史/探索性输出全部移入 `archive/`。

| 目录 | 线上实测 | 说明 |
|---|---|---|
| `submissions/01_baseline_82.62/` | **82.62** | 纯 GBM 门控回归（可信基准） |
| `submissions/02_s2d_seedavg_est83.3/` | 待测 | 全种子平均集成（POR+SW+PERM 全换，OOF +0.649） |
| `submissions/03_r19_82.24/` | **82.24** | R19：换 POR+SW（对照，低于基线） |
| `submissions/04_por_tabpfn_only/` | 待测 | 只换 POR |
| `submissions/05_sw_timemoe_only/` | 待测 | 只换 SW |
| `submissions/06_perm_tabpfn_only/` | 待测 | 只换 PERM |

## 提交方式
每个目录含 `result.zip`（预测结果，内含 `result.json`）。01、02 另含 `submission_code.zip`（推理代码）。

**注意：提交给评测平台的是 `result.zip`，不是 `submission_code.zip`。**

## 建议测试顺序（定位哪个替换有效）
1. 若想复现最优，提交 `02_s2d_seedavg_est83.3`。
2. 若 02 异常，用 `04/05/06` 单目标隔离，找出拖累项。
3. 已验证基线 `01_baseline_82.62`。

## 文件校验（本地）
- 01 内层 result.json md5 = `d646b70de37f12ab33346d55a069b9ed`（= 锁定 82.62）。
- 02/04/05/06 结构、井序、深度、取值范围与基线一致；`02` 的代码包可逐值复现其 `result.zip`（max diff 0.0）。

## archive/
早期探索结果归档（e600a_*、gbm_*、perm_moe_*、result_v*、candidate_* 等）。注意 `archive/best/` 内的 result.zip 实为 R19 候选（曾被覆盖）。
