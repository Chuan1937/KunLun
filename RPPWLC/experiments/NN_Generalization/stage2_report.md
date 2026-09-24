# Stage 2 report — masked-reconstruction pretraining (dev fold 2)

Input for all Stage-2 arms: **raw curves + observation masks + depth (24 ch)**, so
the reconstruction target cannot be read off a redundant `ft_*` copy.
Fine-tune harness is otherwise identical to Stage 1 (sw_only, aug off, window
1024, seed, fold 2). Only initialization / budget differs.

## A. Run-noise floor (before interpreting anything)

3 exact repeats of the incumbent config (rich, aug off, seed 2026, fold 2):

| repeat | r1 | r2 | r3 | std | range |
|---|---|---|---|---|---|
| val_sw_nb | 0.2067 | 0.1919 | 0.2106 | **0.0097** | 0.019 |

⇒ the detection floor is ≈ **0.01 val_sw_nb ≈ 0.1 full_total**. A single fold with
2 seeds cannot resolve effects smaller than this; the plan's +0.3-total threshold
(≈ +0.03 val_sw_nb) is ~3× the floor, so it *is* detectable.

## B. Pretraining quality (reconstruction vs simple baselines)

| seed | best val recon | fill baseline | interp baseline |
|---|---|---|---|
| 2026 | 0.673 (ep25) | 0.494 | **0.411** |
| 42 | (pending) | — | — |

The model's reconstruction is **worse than linear interpolation** (0.673 vs
0.411). Training clearly helps (untrained ≈ 18 → 0.67), but the encoder does not
reach even the trivial baseline. Per the plan: "必须和一个简单的插值/训练集填补基线比较"
— this pretraining task is (still) too easy for the interpolation to beat.

## C. Fine-tune with vs without pretraining (seed 2026)

| arm | init | epochs | val_sw_nb | full_total | Δ frozen |
|---|---|---|---|---|---|
| P0_raw | random | 60 | 0.1749 | 80.016 | +0.022 |
| P1_raw | pretrained | 60 | 0.1798 | 80.036 | +0.043 |

P1 − P0 = **+0.0049 val_sw_nb / +0.021 total** — **below the 0.0097 run noise**.
Not a reliable gain. P1_raw_slow (encoder lr 1/5) and P2_raw_long (2× budget) are
still running.

Reference: the raw-input arms (0.17–0.18) are ~0.02–0.03 val_sw_nb *below* the
`core` (33 ch, 0.188) and `rich` (370 ch, 0.206) arms. The raw+maps+depth input
itself is a large handicap.

## D. Verdict (per the plan's stop rules)

- "预训练重建更好、储层回归不涨：停止延长预训练." → reconstruction is **not** better
  than interpolation, and reservoir regression does not move beyond noise.
- **Do not extend pretraining budget.** The masked-reconstruction route, as
  specified, does not improve cross-well generalization on this data.

## E. Protocol lessons (carry into any future round)

1. Establish the run-noise floor **first**; a single fold + 2 seeds is only good
   for ≥0.03 val_sw_nb effects.
2. The input-design tension is real: the rich `ft_*` input is the strongest
   (0.206) but makes augmentation impossible; the consistent raw input (0.175)
   gives away more than augmentation/pretraining recovers. A future round should
   test a *middle* input where meaningful rolling features are recomputed
   consistently from raw within the crop, rather than dropping to raw-only.
3. Run-to-run non-determinism (`cudnn.benchmark`, `random` crops in fork workers)
   should be removed (deterministic algorithms + per-worker seed) before any
   fine-grained effect is claimed.
