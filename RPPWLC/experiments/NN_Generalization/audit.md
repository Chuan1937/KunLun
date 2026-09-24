# NN Generalization — Stage 0 audit

**Date**: 2026-09-24
**Scope**: audit the *actual* training data path of the best NN before spending
compute on augmentation / pretraining. No training was launched for this audit.

**Best NN under the microscope**: `R1413_sw_D` — Time-MoE backbone
(`src/models/time_moe_net.py`), `task=sw_only`, `aug=off`, `seed=2026`,
`window=1024`, 60 epochs, full 5-fold OOF at `experiments/R1413_sw_D/sw_oof.npz`
(mean val SW non-boundary = 0.1871).

---

## 1. Which objects are actually used

| Question | Answer | Evidence |
|---|---|---|
| Training script | `scripts/train_sw.py` | `train_sw.py:323` |
| Dataset class | **`src/dataset.py::WellLogDataset`** | `train_sw.py:36,141` |
| Dataset name actually invoked | `WellLogDataset`, not `data.py::load_and_clean_all` | `train_sw.py:141` |
| Preprocessing | `src/preprocessing.py::prepare_all_wells` → `clean_and_prepare` | `train_sw.py:128` |
| Model builder | `train.py::load_model` (repo root) | `train.py:41` |
| Folds | `folds/folds.csv`, 80 wells, 16/fold, `group=LogId` | `folds.json` |
| Target transform | log(·+δ) POR/SW, log10 PERM, per-fold train-only stats | `train.py:122` |

`src/data.py` (the older `clean_well`/`load_and_clean_all`) is **dead code** for
this pipeline; `train.py`/`train_sw.py` use `preprocessing.py` only.

**Config bug found**: `configs/e700m.yaml` declares `model.in_channels: 353`,
but `train_sw.py:137` overrides it with `len(channel_names)`. The real input width
is **370**. The 353 value is stale; do not trust it.

---

## 2. Channel layout (370 channels)

See `feature_schema.json`. Order of `get_feature_channel_names(rich=True)`:

| group | n | indices |
|---|---|---|
| `base_raw` | 11 | 0–10 |
| `derived` | 5 | 11–15 |
| `angular` | 4 | 16–19 |
| `depth` | 2 | 20–21 |
| `wz_per_well` | 11 | 22–32 |
| `missing_mask` (`{c}_mask`) | 11 | 33–43 |
| `context_rolling` | 42 | 44–85 |
| `rich_engineered` (`ft_*`) | 284 | 86–369 |

Caveats:
- `base_channels` in `configs/data.yaml` excludes `AZIM` (only `AZIM_sin/cos`).
- `{c}_mask` only exists for the 11 base curves (`preprocessing.py:226`).
- `ft_*` order is derived from a **dummy 8-row well** (`preprocessing.py:18-26`).
  This is fragile: any change to `build_features_for_well` must keep the dummy
  ordering identical, otherwise channels silently misalign with a cached model.

---

## 3. Augmentation: what `_augment` actually does

`src/dataset.py:105-146`, driven by `get_physical_indices` (`train.py:113`):

- perturbed set = `base_raw ∪ derived ∪ wz_per_well` = **27 channels**;
- Gaussian noise scaled by the **within-crop** channel std (`dataset.py:121`);
- per-channel amplitude scale ∈ `scale_range`;
- up to `channel_dropout` channels set to `0.0`;
- with `mask_prob`, a 5–20-sample segment of **all** channels set to `0.0`.

`AUG_ON`/`AUG_OFF` in `train_sw.py:43-46`. `aug=off` is the incumbent best.

### 3.1 Failure A — augmentation is bypassable (the big one)
`rich_engineered` contains **clean, standardized copies of every raw curve**
(`ft_GR`, `ft_RT`, `ft_DEN`, …, from `features.py:get_feature_columns`), plus
`context_rolling` means/stds. The 27 augmented channels are therefore redundant:
a model can read the un-augmented `ft_*` copy and ignore the noise/dropout.
⇒ Any augmentation restricted to the 27 channels is close to a no-op, and only
injects *inconsistency* (see 3.2). This mechanically explains the existing
fold-0 result that `aug=on` ≤ `aug=off` (SW-only: 0.1830 vs 0.1902).

### 3.2 Failure B — derived features are NOT recomputed
After perturbing `RT`, the channels `log_RT`, `RT_RXO_ratio`, `RT_wz`,
`RT_r21_mean`, `ft_RT`, `ft_archie_*` … are untouched and therefore describe the
*pre-perturbation* signal. Base and derived channels contradict each other.

### 3.3 Failure C — artificial occlusion does not update the observation mask
`{c}_mask` is computed **before** interpolation (`preprocessing.py:216-226`) and
truthfully records original missingness. Channel-dropout / segment-masking set
values to `0.0` but leave `{c}_mask = 0` (i.e. "observed"). The model is thus
trained that `0.0` is a *valid observed value*, not a missing value.

### 3.4 Failure D — occlusion value is not the imputation value
Real missing values are short-gap interpolated and then filled with the
**well median** (`preprocessing.py:219-224`). Artificial occlusion writes `0.0`.
So "missing" has two different representations inside one tensor.

**Net**: the current augmentation is inconsistent and largely inert. N0 vs N1 is
expected to be small and noise-dominated — which is itself the Stage-1 finding.

---

## 4. Standardization / imputation / selection leakage

| step | where fit | verdict |
|---|---|---|
| target transform stats | train wells of the fold only (`train.py:122`) | OK |
| `{c}_wz`, `{c}_wrz`, `{c}_rank`, `well_{c}_*` | **per well** (`features.py:134,177`) | OK (transductive, no labels) |
| `ft_*` standardization (`_load_rich_stats`) | **global, all 80 train wells** (`configs/rich_feat_stats.npz`) | mild leak: val-fold wells contribute to the mean/std; no test data used |
| short-gap interpolation / median fill | per well, at prep time | OK |
| feature selection | none | n/a |
| `rich_feat_stats.npz` builder | **not present in repo** (only the reader `preprocessing.py:32`) | reproducibility gap |

**Feature-selection leakage**: none, because there is no selection — all 284
`ft_*` are used regardless of the fold. The global-stats leak is small but should
be per-fold if this series ever reports absolute numbers as clean.

---

## 5. Short-well exclusion

`WellLogDataset.__init__` drops wells with `len < window` (`dataset.py:26-30`).

At `window=1024`: **0 of 80 wells excluded** (min length 4473 samples ≈ 447 m).
⇒ Short-well loss is not a factor here. (Would matter only near `window≥4473`.)

---

## 6. Is it under-fitting or cross-well over-fitting? (pre-read)

From `train_sw.py` metrics (fold 0, seed 2026):

| arm | task | aug | train SW nb (16-well subset) | val SW nb |
|---|---|---|---|---|
| R1410 A | multitask | on | 0.245 | 0.173 |
| R1411 B | multitask | off | 0.235 | 0.171 |
| R1412 C | sw_only | on | 0.265 | 0.183 |
| R1413 D | sw_only | off | 0.323 | 0.190 |

Train ≫ val ⇒ **cross-well generalization gap dominates**, not under-fitting.
So Stage 1 (regularization/augmentation) and Stage 2 (same-domain pretraining)
are the right levers; more capacity is not.

---

## 7. Consequences for the plan

1. **N0/N1 as written cannot isolate augmentation cleanly** on the current input,
   because `ft_*` bypasses it (3.1). A meaningful augmentation test needs either
   (a) a *consistent* augmentation that also corrupts every dependent `ft_*`/context
   channel, or (b) a **raw+derived input variant** (drop `ft_*`) where the 27
   channels *are* the signal. Option (b) is cheap, keeps the network/loss/decode
   identical, and matches the plan's own suggestion to give the branch
   "only raw curves and masks".
2. **N2 must update `{c}_mask`** and use the imputation value, not `0.0` (3.3/3.4).
3. `rich_feat_stats.npz` must be regenerated **per fold** (or its builder added)
   before any absolute OOF number is called clean (4).
4. Pretraining (Stage 2) should feed **raw curves + mask + depth only**, exactly to
   avoid the `ft_*` reconstruction shortcut the plan warns about (3.1).

## 8. Proposed minimal, defensible first batch

- **N0** = incumbent config (`sw_only`, `aug=off`, seed 2026, window 1024, 60 ep)
  re-run on **dev fold 2** → reproduction check (expect ≈0.1895 ± seed noise).
- **N1** = same but `aug=on` → quantify legacy-aug effect on dev fold 2, 2 seeds.
- **N2/N3** = implement on the **raw+derived variant** (new `feature_set` switch
  that drops `ft_*`), with consistent occlusion that updates masks; this is the
  only way the missingness/noise augmentation is measurable. Documented as a
  deliberate input change with a matched random-init control (`raw_derived` vs
  `rich`) so the effect is attributable.
