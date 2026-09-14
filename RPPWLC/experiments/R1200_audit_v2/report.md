# R12xx Phase A/B/C report

Repo SHA at start: `c3f5bc736a1ba1cffd17bc6c26308f91628b3cae` (branch main).
Baseline audited: `experiments/E600A_clean_gbm/oof.npz` (clean rich GBM,
honest predicted-gate snapping). Pooled official total here = **80.1825**
(slightly below the 80.185 metrics.json because the corrected audit applies
leave-one-fold-out gate thresholds and reports the exact scored point set).

Environment: RTX 4080 16 GB, 41 GB RAM, torch 2.12+cu126, XGBoost hist.
All numbers below are **local diagnostics**, not the A-board score (82.3) and
not a submittable model.

---

## Phase A — corrected error localisation (`experiments/R1200_audit_v2`)

Fixed vs `scripts/audit_score.py`:
* unique key `(logId, row_idx)`; DEPTH carried but never used alone;
* perfect-gate counterfactual now fixes **both** FP and FN: `where(true-bnd, b, r)`;
* added the plan's perfect-non-boundary-regression counterfactual that keeps the
  original gate: `r_oracle = where(true-bnd, r, y)`, `final = where(H, b, r_oracle)`;
* `both` counterfactual `where(true-bnd, b, y)` = **99.99999 → validates the metric**;
* gate loss decomposed additively into FN and FP parts;
* missing prediction on a valid point flags the run invalid (`valid=true` here);
* coverage / out-of-range / PERM-zero accounting.

### Results (E600A baseline)

| target | valid | miss | o.o.r. | bnd frac | bnd acc | nb acc | nb ungated reg |
|---|---|---|---|---|---|---|---|
| POR  | 723548 | 6699 | 21 | 0.667 | 0.9868 | 0.2865 | 0.3373 |
| PERM | 723473 | 6709 | 86 | 0.677 | 0.9767 | 0.7246 | 0.7904 |
| SW   | 723557 | 6709 |  2 | 0.710 | 0.9892 | 0.1251 | 0.1618 |

Total counterfactuals (×100):

| variant | total | gain |
|---|---|---|
| current | 80.183 | — |
| **perfect gate** | **82.866** | **+2.683** |
| **perfect non-boundary reg (orig gate)** | **91.516** | **+11.333** |
| both | 99.99999 | +19.817 |

Gate confusion (scored points): POR tp/fn/fp/tn = 480968/6414/52483/183683;
PERM 481383/13215/34311/194564; SW 512636/5624/89151/116146.
FP ≫ FN for every target → the gate's cost is mostly **spurious snapping of
non-boundary points**, not missed boundaries.

Per well (macro / worst / p10): POR 0.7567/0.4923/0.6687;
PERM 0.8969/0.8191/0.8568; SW 0.7433/0.5760/0.6563.

**Correction to the previous P0 claim.** The earlier "+1.05 perfect-gate"
figure was wrong (FP not restored). The true gate headroom is **+2.68**, and the
non-boundary-regression headroom is **+11.33**. Out-of-range labels are
negligible (POR 21, PERM 86, SW 2); there are **no PERM==0** labels.

TabICL comparison, recomputed on equal footing:
* reg-vs-reg (non-boundary, fold0): TabICL 0.2973 vs GBM 0.3172 → TabICL worse;
* final-vs-final (fold0 pooled, in-sample thresholds): TabICL 0.7601 vs GBM
  0.7630 → GBM slightly better.
So the earlier TabICL conclusion (worse than GBM) holds under a consistent
protocol.

Outputs: `audit_v2.json`, `per_well.csv`, `error_groups.csv`.

---

## Phase B — calibration-potential oracle (`experiments/R1210_calibration`)

DIAGNOSTIC ONLY (`diagnostic_uses_target_labels=true`). Low-capacity in-transform
corrections (global bias, per-well bias, per-well affine, per-well degree-1
spline with 4/8 knots) fitted on support points and applied to query points,
under three arrangements.

Total-score delta (weighted, ×100) for the best configs:

| mode | arrangement | well_bias | well_affine | spline4 |
|---|---|---|---|---|
| well | disjoint 20 m blocks | **+1.02** (budget all) | -0.35 | -1.04 |
| segment | support/query inside each 20 m block | +0.18 | -1.29 | -2.22 |
| **extrap** | shallow-half support → deep-half query | **-3.15** | -8.28 | -13.63 |

Per-target (well mode, p0/all, per-well bias): POR nb +0.006, PERM nb +0.012,
SW nb +0.016. The affine and spline variants consistently **hurt**: the
per-well log-space parameterisation is not metric-aligned and overfits.

**Decision:** gains exist only when support and query are interleaved in depth
(interpolation) and are **strongly negative under extrapolation** (−3.1 total).
Per the plan's thresholds (no ≥2 pt stable gain; not <0.5 either, but not
deployable) the per-well calibration mechanism is **not supported** as a
transferable source of score.

---

## Phase C — label-free prediction of calibrator (`experiments/R1230_input_calibrator`)

Supervision = per-well bias/affine from the honest OOF residuals; inputs =
label-free whole-well curve summaries + the baseline's own prediction
distribution; shallow Ridge with strong shrinkage; honest 5-fold grouped CV.

| target | oracle \|b\| mean | oracle b std | pred b std | corr(pred, oracle) |
|---|---|---|---|---|
| POR  | 0.029 | 0.044 | 0.021 | **-0.28** |
| PERM | 0.066 | 0.091 | 0.073 | **+0.02** |
| SW   | 0.035 | 0.044 | 0.023 | **-0.08** |

Total deltas over the non-boundary point set (×100, weighted):

| variant | Δ vs none |
|---|---|
| global bias | +0.028 |
| input-conditioned bias | **-0.331** |
| input-conditioned affine | **-0.894** |
| oracle per-well bias/affine | **-0.196** |

**Decision:** the inputs carry essentially **no** information about the per-well
calibration parameters (corr ≈ 0 / negative; predicted std is ~½ the oracle
std, i.e. Ridge shrinks toward the global constant). Conditional calibration is
**not viable**, and even the label oracle does not improve the official metric
through this low-capacity log-space form.

---

## Phase B2 — depth-alignment probe (`experiments/R1220_alignment`)

Oracle best-lag correlation between each input curve and the non-boundary
labels, with a within-well **label-permutation null** (3 seeds). The apparent
non-zero best lags in the raw diagnostic are reproduced (often more strongly)
by the null → they are an artifact of smooth curves and many lags.

Verdict: `consistent_shift_evidence = false` (no pair has both a clear lag-0
excess over the null and a real correlation gain over the null). Borderline:
SW vs DEN/AC (gain excess +0.13/+0.09, lag-0 excess +0.13/+0.10) — suggestive
but not conclusive. A fixed-lag-feature retrain is the only way to settle it.

**Decision:** do not add an alignment module on this evidence.

---

## Overall decision

The central new hypothesis of the plan — that part of the non-boundary error is
a per-well / per-segment mapping difference that can be identified from
label-free inputs — is **not supported** by A/B/C:

1. gate headroom is +2.68 (mostly FP), regression headroom +11.33;
2. low-capacity per-well calibration helps only under interpolation and is
   negative under extrapolation;
3. the calibration parameters are not predictable from inputs (corr ≈ 0).

Per the plan, **do not expand training budget to the FiLM conditioned network
(Phase D) or cross-well retrieval (Phase E)** on this hypothesis.

Highest-ROI leads to pursue instead (not started):
* **gate precision** (FP = 52k POR / 89k SW): per-target or per-well threshold
  selection, cost-sensitive gate training, or a gate trained on the metric
  rather than logloss could capture part of the +2.68;
* boundary-aware regression alone still dominates the score (nb reg is
  0.34/0.79/0.16), but prior attempts all failed; treat as low probability.

Submission unchanged: `outputs/best/` (E501T+GBM, A-board 82.3), `outputs/best_timemoe/`.
