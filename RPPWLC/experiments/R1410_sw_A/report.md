# R14xx report — controlled SW regression study (fixed Time-MoE)

Repo SHA `e1c55b3` (+ working tree). Script `scripts/train_sw.py`,
config `configs/r14xx_sw.yaml`. One development fold for screening (fold0),
then the winning contrast replicated on fold1.

## 0. Corrected true-non-boundary SW split (before any training)

SW valid = 723,557; true non-boundary = 205,297 (bnd frac 0.716). Score of the
**ungated** continuous prediction on true non-boundary points:

| model | all-valid ungated (old number) | **true non-boundary** | after frozen gate |
|---|---|---|---|
| GBM | 0.139 | 0.162 | 0.125 |
| UFormer | 0.140 | 0.188 | 0.146 |
| Time-MoE | 0.236 | **0.188** | 0.148 |
| fused | 0.115 | 0.178 | 0.137 |

So the 0.236 Time-MoE figure was boundary-inflated: on true non-boundary points
Time-MoE (0.188) equals UFormer and beats GBM; the fused SW reg (0.178) is
*worse* than either single model. The three corrections are accepted.

## 1. Design

Two factors, fixed backbone/features/window/transform/base loss, same seed
(2026), same budget (60 epochs max, early stop 10), same split; checkpoints
selected by the **same** metric, the official SW score on true non-boundary
valid points. Gate/POR/PERM are frozen; only SW regression changes.

| arm | task | aug |
|---|---|---|
| A | multitask (orig) | on (orig) |
| B | multitask | off |
| C | SW-only | on |
| D | SW-only | off |

## 2. Results (fold0 screen; fold1 replication for A vs D)

val SW non-boundary = official score of the new ungated SW regression on the
fold's true non-boundary points; frozen = the frozen fusion SW reg on the same
points; total = full official total with frozen gate and frozen POR/PERM.

| arm | best ep | val SW nb | train SW nb | frozen SW nb | full total | Δ vs frozen |
|---|---|---|---|---|---|---|
| A f0 | 16 | 0.1728 | 0.2453 | 0.1831 | 81.233 | −0.085 |
| B f0 | 14 | 0.1706 | 0.2345 | 0.1831 | 81.219 | −0.099 |
| C f0 | 16 | 0.1830 | 0.2649 | 0.1831 | 81.303 | −0.015 |
| **D f0** | 24 | **0.1902** | 0.3226 | 0.1831 | **81.356** | **+0.039** |
| A f1 | 18 | 0.2034 | 0.2716 | 0.1852 | 80.046 | +0.189 |
| **D f1** | 32 | **0.2052** | 0.3771 | 0.1852 | **80.060** | **+0.204** |

## 3. Findings

1. **SW-only training improves SW regression** (the shared task was limiting
   SW). Fold0 val SW nb: C/D 0.1830/0.1902 vs A/B 0.1728/0.1706 (+0.010…+0.020).
2. **The augmentation effect is task-dependent**: with multitask, aug-on ≥
   aug-off (A > B); with SW-only, aug-off > aug-on (D > C). The mismatched-derivative
   concern is real for SW-only but the effect is small.
3. **D (SW-only, aug-off) is the best arm**, beating the frozen fusion SW reg on
   both folds (nb +0.007 / +0.020; total +0.039 / +0.204) and beating the
   original A on both folds (nb +0.017 / +0.002; total +0.124 / +0.014).
4. **Fit vs generalization**: D's train SW nb (0.32–0.38) is roughly double the
   val SW nb (0.19–0.21) → the limit is well-to-well generalization, not
   training-fit or augmentation.
5. On fold1 even the plain multitask retrain (A) beats the frozen fusion SW
   component by +0.018 nb / +0.189 total → the frozen fusion's SW part is not
   optimal; refreshing the SW regressor is a straightforward small gain.

## 4. Decision

The training-flow limitation is **real but small**: the best change
(SW-only + aug-off) improves val SW non-boundary by +0.010…+0.020 and the full
total by +0.04…+0.20 (mean ≈ +0.12), consistently across two folds but well
below the plan's 0.3 "expand" threshold.

Per the plan: **do not expand budget to POR**. Record this as a small,
consistent training-flow effect. The two remaining options are (a) fold the
fresh SW-only Time-MoE into the SW component of the ensemble (worth ~+0.1 local,
needs 5-fold retrain), or (b) proceed to the conditional-distribution output
experiment, the only untested hypothesis with genuine headroom (it produces new
continuous predictions rather than reusing the frozen ones).

Submission unchanged (`outputs/best`, A-board 82.3).
