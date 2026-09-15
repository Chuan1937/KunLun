# R18 — TabR-style learnable cross-well retrieval (fold 0)

Script `scripts/train_tabr.py`. Retrieval space = standardized context features
(fixed); top-k=32 candidates from a 20k balanced pool; candidate representation =
feature-encoder + label-encoder + distance embedding; cross-attention query→
candidates; head([query, context]) + a direct-regression branch. Training queries
exclude their own well from candidates; the eval fold is never in the pool or the
scaler. 40 epochs, dim 128, 4 heads.

| target | retrieval | retrieval + shuffled labels | direct-only | retrieval (no direct) | frozen |
|---|---|---|---|---|---|
| POR | 0.3015 | 0.3046 | **0.3180** | 0.3108 (shuf 0.2963) | 0.3147 |
| SW | 0.1370 | 0.1379 | 0.1370 | 0.1289 (shuf 0.1283) | **0.1831** |

## Findings
1. **Retrieval does not help**: the retrieval variant is ≤ the direct-only MLP on
   both targets; on POR it is even slightly below its own shuffled-label control
   (0.3015 vs 0.3046). The attention is not reliably exploiting the retrieved
   labels.
2. **Direct-only** (a plain MLP on the same context features) reaches POR 0.318,
   essentially the frozen GBM's 0.315 — no gain — and SW 0.137, far below the
   frozen 0.183.
3. Nothing here approaches the plan's +0.5/+1.0 total bar.

## Decision
The pretrained-tabular + retrieval route (R16 TabPFN, R17 level-1 retrieval,
R18 TabR) has produced no material improvement over the current 82.3 submission.
Per the plan's stop conditions, this route is closed. The binding limitation is
the non-boundary continuous regression on this dataset, not the way training
samples are used (parameters vs retrieval vs in-context).

## CORRECTION (R19) — same-well padding + scope

* Fixed a well-isolation bug in `candidates_for`: when fewer than k neighbours
  remained after excluding the query's own well, the code padded from the ENTIRE
  pool without re-excluding the query well. Now padding only draws from other
  wells and an assertion enforces `p_lids[cand_idx] != q_lids[:,None]` for every
  query when own-well exclusion is on.
* Re-ran with the fix (`experiments/R18b_tabr_*`): conclusion unchanged —
  POR retrieval 0.2982 (shuffled 0.3086) < direct-only 0.3180; SW retrieval
  0.1354 < direct-only 0.1370, both far below frozen 0.1831.
* **Scope**: this model uses a FIXED Euclidean retrieval space with the candidate
  set precomputed once before training; only the encoder/attention are learned.
  It therefore tests "fixed neighbours + trainable aggregation", NOT whether a
  learned retrieval metric would work. It does not refute learned retrieval.
