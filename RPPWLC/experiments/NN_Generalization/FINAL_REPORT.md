# NN_Generalization — final report

Frozen baseline: online **82.3** (`outputs/submissions/03_s2d_cons_sel_est83.3`).
Best NN: `R1413_sw_D` (Time-MoE, `sw_only`, aug off, window 1024).
Dev fold **2**, confirm fold **3**, metric well-level `off_acc` / `src/metric.py`.
All runs logged in `runs/`, manifests `stage1_manifest.json` / `stage2_manifest.json`.

## 0. Protocol fix (prerequisite)

Run-to-run variance was traced to `upsample_linear1d_backward` (the Time-MoE
`F.interpolate` upsampling has no deterministic CUDA kernel). Added a
matmul-based upsampler + `--deterministic`; two repeats now give **identical**
`best_val_sw_nb = 0.13966428`. This removes ~0.0075 of pure run noise and makes
screening meaningful.

Measured bands (fold 2, val_sw_nb):

| source | value |
|---|---|
| non-deterministic repeats (same seed) | std ≈ **0.0097** |
| deterministic seed spread (mid, 3 seeds) | std ≈ **0.0023** |
| overall rich config, 6 runs | 0.1919–0.2108 |

## 1. Is the existing augmentation effective? — **No**

`rich` (370 ch) with legacy aug on vs off: **0.2048 vs 0.2062**, Δ = −0.0014
(< seed noise). Root cause (`audit.md` §3.1): the augmentation perturbs only 27
of 370 channels, leaving 284 clean `ft_*` copies of every raw curve — it is
bypassable and can only add base/derived inconsistency.

Consistent augmentations (which *do* recompute derived/wz/context) are also
non-positive:

| input | off | missing | noise |
|---|---|---|---|
| core (33 ch) | 0.1883 | 0.1849 | 0.1850 |
| mid (86 ch, +wz+context) | **0.1979 ± 0.0023** | 0.1963 ± 0.0027 | 0.1940 ± 0.0017 |

Missing ≈ −0.0016 / noise ≈ −0.0039 vs their own control. **Do not adopt.**

Feature-set ordering (fold 2): `rich 0.204 > mid 0.198 > core 0.188 > raw 0.178`
— the derived/wz/context/`ft_*` channels carry most of the signal.

## 2. Is masked-reconstruction pretraining effective? — **Marginal, below threshold**

Pretraining (inner-train only, raw+mask+depth, Huber on normalized residuals):
- val recon **0.673** vs train-fill 0.494, **linear-interp 0.411** → the encoder
  is *worse than linear interpolation* at the task the plan said it must beat.
- fine-tune: P1 (pretrained init) − P0 (random) = **+0.0049 (+0.0056)** on the two
  seeds — below the deterministic seed spread.
- P2 (2× budget, random init) − P0 = **+0.0087**: doubling the budget helps more
  than pretraining, i.e. the raw branch is budget-limited, not init-limited.
- P1 with encoder lr 1/5: **0.1549**, Δ −0.148 → strongly negative.

Per the plan's stop rule ("重建更好、储层回归不涨：停止延长预训练") → **stop**.

## 3. Does any gain replicate across wells? — **Not demonstrated**

Every effect is ≤ its own noise band. Per-well count of positive wells never
separates the arms (e.g. mid off 10.3/16 vs missing 9.3/16). No candidate clears
the plan's +0.3-total expansion threshold on dev fold 2.

## 4. Is a new submission warranted? — **No**

Nothing beat the champion; `outputs/submissions/03` (online 82.3) is unchanged.
The `+1.2–1.4` local→online offset still means a dev-fold gain of <0.3 total is
invisible online.

## 5. Answers to the plan's four mandated questions

1. **增强是否有效** — 否（原增强惰性；一致缺失/噪声均 ≤0）。
2. **预训练是否有效** — 边际且低于噪声；重建不如插值；加倍预算的收益更大。
3. **收益能否跨井复现** — 未观察到；所有效应 ≤ 种子波动。
4. **融合后是否值得提交** — 否；冠军 82.3 不变。

## 5b. Budget probe (rich, deterministic, fold 2) — **60 epochs is already optimal**

Motivated by Stage 2's P2 (+0.009 for 2× budget). On the *rich* input:

| seed | 60 ep | 120 ep | 180 ep |
|---|---|---|---|
| 2026 | **0.2144** | 0.2020 | 0.1962 |
| 42 | **0.2151** | 0.2071 | 0.1985 |
| 123 | **0.2061** | — | — |

Longer budgets are **worse**: with the cosine schedule, 120/180-ep runs peak early
(best epoch 16–34) and overfit before the LR decays. 60 ep (best epoch 48–50)
already uses the full decay. ⇒ **no budget lever; keep 60 epochs.**

Side observation: deterministic runs (`det_upsample` + seeded workers) are
systematically ≈ +0.009 val_sw_nb above the non-deterministic runs at the same
config (60 ep: 0.2061–0.2151 vs 0.1919–0.2106). The deterministic upsampler is
both repeatable and (weakly) better, so it is the preferred setting for any
future SW-component retrain.

## 6. Recommendation for a next round (highest expected value first)

1. **Keep the determinism fix** and always screen with ≥3 seeds; publish the
   seed band alongside every number.
2. **Attack the f2 SW continuous segment directly** (`BEST_METHOD.md` §4: needs
   nb 0.20→0.32), not augmentation. Augmentation and same-domain reconstruction
   are now closed.
3. The input-design tension (rich=strong but bypassable; raw=consistent but weak)
   suggests the useful lever is **richer *and* consistent** features, not either
   extreme — e.g. more physical context recomputed deterministically, or
   distribution-matching external labels (still blocked, `R47`).
4. Do not re-run Stage 3 (combination): its prerequisites (Stage 1/2 positive)
   were not met.
