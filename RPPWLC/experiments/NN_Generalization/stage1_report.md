# Stage 1 report — augmentation screen (dev fold 2)

Raw data: `stage1_results.csv` / `_summary.csv` / `.md`, logs in `logs/`,
manifest `stage1_manifest.json`. All runs: `task=sw_only`, Time-MoE, window 1024,
60 epochs, seed ∈ {2026, 42}, dev fold 2, selection = SW non-boundary on val fold.
`full_total` uses the frozen R1300 gate + POR/PERM; only SW is replaced.

## Results (mean over 2 seeds)

| feature_subset | aug | n | val_sw_nb | full_total | Δ vs frozen | pos wells |
|---|---|---|---|---|---|---|
| rich | on (legacy) | 2 | 0.2048 ± 0.0015 | 80.1385 | +0.145 | 10.0 |
| rich | off | 2 | **0.2062 ± 0.0057** | **80.1400** | **+0.147** | 9.0 |
| core | off (control) | 2 | 0.1883 ± 0.0039 | 80.0876 | +0.094 | 7.5 |
| core | missing (N2) | 2 | 0.1849 ± 0.0022 | 80.0248 | +0.031 | 7.5 |
| core | noise (N3) | 2 | 0.1850 ± 0.0009 | 80.0415 | +0.048 | 7.0 |

## Findings

1. **Legacy augmentation is inert.** rich `on` − rich `off` = **−0.0014**
   val_sw_nb, far inside the seed spread (0.0015–0.0057). This is exactly the
   `audit.md` §3.1 prediction: the 27 augmented channels are bypassed by the 284
   clean `ft_*` copies, so the augmentation scheme can only add inconsistency.
2. **The rich features carry real signal.** rich `off` − core `off` =
   **−0.0179** val_sw_nb (≈ −0.05 full_total). Dropping `ft_*`/`wz`/context to get
   a *consistent* augmentation costs more than any augmentation is expected to
   recover, on this fold.
3. **Consistent missingness (N2) does not help.** N2 − core-off = **−0.0034**
   val_sw_nb (≈ −0.06 full_total), i.e. ≥ the seed sd and negative.
4. **Weak noise (N3) does not help.** N3 − core-off = **−0.0033** val_sw_nb,
   same picture.
5. **Run-to-run noise is larger than seed noise.** The incumbent config
   (`rich/off/s2026`) was historically fold-2 = 0.1909
   (`R1413_sw_D/fold_summary.json`, seed 2026 per `metrics.json`); this re-run
   gives **0.2021** (+0.011). The pipeline is non-deterministic
   (`cudnn.benchmark=True` + `random`-based crops in fork workers). This sets the
   real detection floor.

## Decision (per the plan's budget rule)

> "开发折增益很小、且小于种子波动：暂不扩算。"

Every augmentation arm is ≤ seed/run noise, and the consistent arms are negative.
**No augmentation arm qualifies for confirming-fold / 5-fold expansion.** The
existing augmentation is confirmed neutral-to-harmful; adding it is not the lever.
`feature_subset` stays `rich` for all downstream work.

## Consequence for Stage 2

The plan gates pretraining on "baseline reproduction and input chain confirmed".
- Input chain: confirmed, with the caveats in `audit.md`.
- Reproduction: exact reproduction is impossible (non-determinism); the config
  reproduces within a ±0.01 val_sw_nb / ±0.1 full_total band.

Therefore the **first action of Stage 2 must be to measure that band** by
repeating the incumbent config several times, so pretraining gains can be judged
against it. Until then, no +0.3-scale claim is admissible from a single fold.
