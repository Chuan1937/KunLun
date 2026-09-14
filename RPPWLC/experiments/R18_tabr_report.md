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
