# R17 — cross-well local retrieval context vs global sampling (level-1 probe)

Script `scripts/retrieval_probe.py`. Fold 0. Eval-fold queries (true non-boundary)
retrieve nearest training points from the other folds (Euclidean kNN on the
context features, scaler fit on the pool); the eval well is disjoint from the
pool by construction, so well isolation holds for eval queries. A global
well-balanced context of the SAME size is the control; a shuffled-label version
of the retrieval context tests whether the retrieved LABELS are used.

| target | global | retrieval | retrieval-shuffled | GBM(retr ctx) | frozen |
|---|---|---|---|---|---|
| POR | **0.361** | 0.345 | 0.053 | 0.274 | 0.315 |
| SW | 0.143 | 0.145 | 0.114 | 0.149 | 0.183 |

(The retrieval context in this probe was capped per source well; retrieval uses
TabPFN v2, context size 10k.)

## Findings
1. **The retrieved labels are genuinely used**: shuffling them collapses POR from
   0.345 to 0.053. So the mechanism is not vacuous.
2. **Local retrieval does not beat global sampling** of the same size (POR 0.345
   vs 0.361; SW 0.145 vs 0.143). Plain Euclidean retrieval adds nothing here.
3. Both remain below the full-data frozen GBM on SW; on POR the TabPFN contexts
   beat frozen (+0.046 nb) but that is ≈ +0.005 total because POR non-boundary is
   ~30% of POR points.

## Caveat (per plan)
A plain Euclidean-kNN negative only rejects that distance/neighbourhood setting;
it does not reject a **learned** retriever (TabR-style, level 2). Deciding whether
to build that is a separate, much larger investment.

## Decision
The level-1 retrieval probe did not show a gain over global sampling. Combined
with R16 (TabPFN), the pretrained-tabular + retrieval route has not produced the
+0.5/+1.0 total the plan required to continue. Promotion to the trainable TabR
model is conditional on the user's appetite; it is a large build with an uncertain
payoff given every signal so far.
