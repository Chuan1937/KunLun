# R1310–R1312 report — score-driven selector (quick screen)

Repo SHA `bb6b96f`. Base table `experiments/R1300_selector/selector_base.parquet`
(730,268 rows) + `features_f1.npz` / `features_f2.npz`, key `(logId, row_idx)`.
All continuous predictions are inverse-transformed original units.

## Candidate space (R1300, label-using oracle — NOT submittable)

| target | bound | reg_gbm | reg_uf | reg_tm | reg_fus | oracle2 (bound vs fus) | oracle_multi |
|---|---|---|---|---|---|---|---|
| POR  | 0.674 | 0.110 | 0.090 | 0.096 | 0.110 | 0.784 | 0.841 |
| PERM | 0.707 | 0.414 | 0.441 | 0.448 | 0.420 | 0.937 | 0.958 |
| SW   | 0.729 | 0.139 | 0.140 | **0.236** | 0.115 | 0.779 | 0.833 |

Totals (×100): frozen fusion baseline **80.51**; two-candidate oracle
**83.54** (+3.03); multi-candidate oracle **87.90** (+7.39). Note the SW oracle
uses Time-MoE (0.236 vs 0.14) → the multi-candidate space is genuine model
complementarity. **The multi-candidate oracle is still well below 90**, so this
candidate set alone cannot reach 90.

## Quick screen: leave-one-fold-out selector

Method A = regression of Δ = s(r_fus,y) − s(b,y); method B = weighted
classification. Continuous candidate = fused GBM+UFormer. Baseline = same
fusion with gate snapping (LOO threshold).

| config | baseline | selector | Δ | switch frac (av) |
|---|---|---|---|---|
| **f1_reg** | 80.508 | **80.640** | **+0.132** | 0.24 |
| f1_cls | 80.508 | 80.636 | +0.127 | 0.24 |
| f2_reg | 80.508 | 80.611 | +0.103 | 0.24 |
| f2_cls | 80.508 | 80.587 | +0.079 | 0.24 |

* F1 (model outputs only) ≥ F2 (with curves) → logging curves do **not** help
  the decision.
* Methods A and B are equivalent within noise.
* Per-well: POR +59/−21, PERM +56/−24, SW +51/−29 wells better/worse →
  gains are not uniform.

`selector_dump.py` writes the required artefacts for f1/reg
(`selector_predictions.parquet`, `per_well.csv`, `switch_analysis.csv`). Switch
analysis: POR switch 26.1%, net +63,746 score pts; PERM 29.0%, net +139,370;
SW 16.9%, net +15,727 (these are summed point scores over ~723k valid points).

## Verdict

The selector captures only ~0.13 of the +3.03 two-candidate oracle. Root cause:
**deciding boundary vs continuous is essentially the gate decision again** — Δ
is dominated by whether the label is at the boundary, which the existing gate
already predicts. The selector therefore mostly re-learns the gate and does not
reach the +2.68 perfect-gate headroom. F1/F2 and A/B differences are below the
plan's 0.3 "proceed" threshold. → go to strict nested validation (R1320) before
any expansion.
