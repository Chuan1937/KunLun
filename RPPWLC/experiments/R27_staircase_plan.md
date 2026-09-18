# R27 — staircase-breakthrough plan (how to actually reach ~85)

Status: true 82.62 pipeline OOF 80.208; best validated ensemble OOF ~80.73
(+0.53). Ceilings: perfect gate +2.71, perfect non-boundary regression +11.32.
Gate AUROC is already 0.97–0.98, so the remaining +11 is essentially all
POR/SW/PERM continuous regression. Incremental tuning of the same model families
(GBM / NN / TabPFN / Time-MoE) and their blends is saturated (+0.007 from the
last weight search). Reaching ~85 (OOF ≈ 82.6 at offset +2.41) needs a **step
change**, not more of the same.

Below are the only directions with a plausible step-change, ordered by
expected-value / cost. Each has a hard gate; if it fails, stop it.

## S1. Self-supervised pretraining on ALL wells (train+test), then fine-tune
Hypothesis: the model wastes capacity relearning log-curve structure per fold;
pretraining on the 90 unlabeled wells (80 train + 10 test) yields representations
that transfer better across wells (the main failure mode: train NB ≈ 2× val NB).
Method: masked-curve modelling / next-segment prediction on the 90 wells with the
existing Time-MoE or a UFormer trunk, then fine-tune the POR/SW heads per fold.
Uses test curves only (no test labels) → legal transductive learning.
Cost: ~2–4 h GPU for pretrain + existing per-fold fine-tunes.
Gate: val POR/SW non-boundary up ≥ +0.02 nb over the current best component on
**two** folds. Kill if < +0.01.

## S2. Multi-scale context (formation scale, up to ~50 m)
Hypothesis: current context features only reach 8 m; POR/SW depend on
formation-scale structure. Add rolling median/std/slope at 16/32/50 m plus
per-segment aggregates, for both GBM and TabPFN POR/SW.
Cost: low (feature build + one TabPFN/GBM OOF pass, ~1 h).
Gate: OOF total ≥ +0.1 with the same gate; second-fold same sign. Kill if < +0.05.

## S3. Structured / sequence-consistent outputs
Hypothesis: labels are depth-continuous within formations; independent point
prediction leaves recoverable accuracy on the table.
Method: (a) causal smoothing of the regressed sequence (small-kernel or HMM)
whose bandwidth is chosen on training wells only; (b) CRF-style structured head.
Cost: low for (a), high for (b).
Gate: +0.05 OOF on a dev fold, second-fold same sign.

## S4. PERM specialisation (small, but easy)
PERM has the smallest ceiling (+0.052) but is cheap: extra trees, objective
variants, and blending are already explored; only pursue if S1–S3 stalled.

## Explicitly closed (do not spend budget)
Backbone swaps; MSE-vs-official losses; expected-score decoding on NN bin heads;
cross-well retrieval (fixed and TabR); input-conditioned calibration; depth
alignment; post-hoc score selectors. All measured ≤ ±0.1 OOF on honest splits.

## Order of execution and budget rule
1. S2 (cheap) → 2. S3a (cheap) → 3. S1 (expensive, only if S2/S3 show life).
A direction must clear its gate on a dev fold AND a second fold before any
5-fold run or candidate submission. No combining unvalidated changes.

## Honest expectation
If S1–S3 each yield their gate, OOF could plausibly reach ~81.0–81.3
(LB ~83.4–83.7). Reaching 85 is **not guaranteed** by any known method; the
plan's value is that it stops the saturated incremental route and puts the
remaining budget on the only levers large enough to matter.
