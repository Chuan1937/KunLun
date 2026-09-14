# R15xx (b) — conditional SW distribution head (first round)

Research hypothesis: the official score rewards the argmax-expected-score output
a* = argmax_a sum_k p_k s(a, c_k), which need not equal the mean.

Implementation (`scripts/train_sw_dist.py`): fixed Time-MoE trunk + a Conv1d head
emitting K logits over SW bins (edges uniform in log(SW+1) from training
non-boundary labels). Trained by cross-entropy on **true non-boundary SW** labels
only (no gate/POR/PERM losses, no augmentation); the gate is frozen for the full
output. Checkpoint selection by the val SW non-boundary score of the **mean**
output (so the mean/argmax comparison is on the same checkpoint).

## Binning-loss ceiling (train non-boundary labels)

| K | 64 | 96 | 128 | 160 | 192 | 256 | 384 |
|---|---|---|---|---|---|---|---|
| score(bin centre, y) | 0.811 | 0.874 | 0.906 | 0.925 | 0.937 | 0.953 | 0.969 |

## Results (fold 0, val SW non-boundary, ungated)

| config | best ep | mean | **exp-score** | best-bin |
|---|---|---|---|---|
| K=128 | 8 | 0.1761 | 0.1797 | 0.1752 |
| K=64 | 16 | 0.1838 | **0.1861** | 0.1828 |
| K=128, aux-reg 0.3 | 10 | 0.1776 | 0.1801 | 0.1760 |
| K=64, aux-reg 0.3 | 34 | 0.1838 | 0.1816 | 0.1800 |
| — scalar arm D (reference) | — | — | **0.1902** | — |
| — frozen fusion SW (reference) | — | — | 0.1831 | — |

## Verdict

* The **expected-score decode helps within a distribution** (+0.002…+0.004 over
  its own mean), confirming the decision-rule direction.
* But the first-round distribution head **does not beat the scalar SW-only
  regressor** (best exp 0.1861 vs D 0.1902); it barely beats the frozen fusion SW
  (0.1831). Coarser bins (K=64) are better than fine bins; the auxiliary mean
  anchor does not help the exp-score.
* Per the stated expectation, the distribution model can fail: it did not
  produce a better continuous prediction here. Not adopted.

If revisited, the more promising formulation is a hybrid that keeps the strong
scalar regressor as location and learns a residual/conditional spread on top,
rather than replacing regression with categorical likelihood.
