# R39–R42: complete structural-lever sweep (2026-09)

Goal: find any lever beyond the S2 context-scaling win (best robust OOF +0.61,
est. LB ~83.2) that closes the gap to 85. All measured against the true 82.62
pipeline OOF (80.2078, `experiments/R23_gbm8262_oof/oof.npz`).

## Levers tested and verdicts

| # | Lever | Result | Verdict |
|---|-------|--------|---------|
| 1 | Longer context scales `ext4` (adds 64 / 128 m) | POR Δtotal +0.219, SW +0.154 (vs +0.268 / +0.182 at 100 m) | worse; 100 m optimum holds |
| 2 | More TabPFN context-sampling seeds (4) + TimeMoE SW seeds (5) | robust seed-average +0.6095 ≈ candidate_S2b (+0.6068); only the selected luckiest seeds reach +0.6898 | no robust gain (selection optimism) |
| 3 | Dedicated boundary gate classifiers (LGBM / CatBoost / XGB) | AUROC identical (POR .9816/.9818, PERM .9824/.9821, SW .9728); gated acc differs ≤0.0003 | gate is model-invariant and saturated |
| 4 | Explicit Archie / Kozeny–Carman / φD-φS-φN physics features | already present in the 284 features (`src/features.py`: `archie_*`, `kozeny`, `phiD/S/N`, RT/RXO ratio, well z/robust/rank) | no gap to fill |
| 5 | Global Archie SW fit (2-var log model on 37k non-boundary pts) | SW acc 0.0965 < baseline 0.16; corr(logRt,logSW)=−0.37, corr(logφ,logSW)=−0.01 | SW not globally Archie-explainable (Rw varies) |
| 6 | TimeMoE longer windows (2048 / 4096) SW fold0 | 0.1790 / 0.1894 vs 0.1902 (1024) | longer context does not help |
| 7 | Alternative base learners: LightGBM, CatBoost (log target, L1) | POR .7619/.7532, SW .7442/.7449, PERM < TabPFN | do not enter the winning ensemble |
| 8 | Transductive self-training (pseudo-label eval-fold inputs, retrain) | POR +0.0012, PERM +0.0003, SW +0.0001 | negligible |

## Conclusion

Every structural lever beyond **context-scale engineering (S2)** is negative or
negligible. The gate cannot be improved by model choice, the physics is already
encoded, extra data/selves add nothing, and additional seeds only reorder noise.

**Robust performance ceiling remains ≈ +0.61 OOF points over 82.62 (est. LB
~83.2)**, delivered as `outputs/candidate_S2c` (and `candidate_S2b`). Reaching 85
would require a qualitatively new signal source (new log types, external priors,
or a different model class with materially better non-boundary regression), not
more of the same.

## Note
`TH` variable left in `scripts/search_blend.py` is unused (typo); harmless.
