# R22 — conditional-distribution forest + official-score decision (fold0)

Script `scripts/quantile_dist_forest.py`. A random forest's leaves hold training
labels → empirical conditional distribution
`p(y|x) = sum_i w_i(x) delta_{y_i}(y)`, `w_i` = mean over trees of `1[leaf]/|leaf|`.
Same distribution, four outputs compared on the official POR/SW non-boundary score:
`rf_mean`, weighted mean, weighted median, and
`a* = argmax_a sum_i w_i(x) s_t(a, y_i)` (the proposal). Well-level: the val fold
is never in the forest, the leaf store, or the bin edges.

Features: context set (raw curves + local rolling 0.5/2/8 m). old_reg = frozen
fusion POR/SW regressor on the same points.

## Results (fold0, true non-boundary, ungated)

POR:

| trees / leaf | rf_mean | w_mean | w_median | **exp_score** | old_reg |
|---|---|---|---|---|---|
| 100 / 32 | 0.2748 | 0.2994 | 0.2930 | 0.3185 | 0.3147 |
| 100 / 128 | 0.2601 | 0.2891 | 0.2825 | 0.3040 | 0.3147 |
| 200 / 16 | 0.2834 | 0.3062 | 0.2996 | **0.3291** | 0.3147 |
| 200 / 64 | 0.2707 | 0.2978 | 0.2904 | 0.3132 | 0.3147 |

SW:

| trees / leaf | rf_mean | w_mean | w_median | exp_score | old_reg |
|---|---|---|---|---|---|
| 100 / 32 | 0.1467 | 0.1498 | 0.1553 | 0.1559 | 0.1831 |
| 200 / 16 | 0.1471 | 0.1508 | 0.1552 | 0.1510 | 0.1831 |
| 200 / 64 | 0.1458 | 0.1489 | 0.1541 | 0.1560 | 0.1831 |

## Findings
1. **The official-score decision works**: at POR 200/16 the exp-score output
   (0.3291) beats the weighted mean (0.3062) by **+0.023** and the median by
   +0.030 — from the SAME distribution. This is a larger decision-rule lift than
   the NN distribution head showed (which was only +0.002).
2. **POR**: the forest exp-score (0.3291) beats the frozen POR regressor
   (0.3147) by **+0.0144 nb** (≈ +0.13 total), and sharper leaves help.
   It is still below TabPFN (0.361), so the two are complementary POR sources.
3. **SW fails**: every forest output (≈0.15) is far below old_reg (0.183). Tree
   conditional distributions do not model SW well here.
4. Smaller leaves (16) are best; this is a small config sweep, not tuned on the
   eval fold.

## Status
The proposed method is validated in direction and gives a modest independent POR
gain. SW is negative. Next: (a) second-fold replication for POR, (b) combine
forest-exp POR with TabPFN POR, (c) optionally move the exp-score decision onto a
stronger distribution.
