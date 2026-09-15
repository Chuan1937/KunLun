# R16 — pretrained TabPFN for POR/SW (fold 0, dev fold)

Script `scripts/tabpfn3_regressor.py`. Two input sets (base = raw curves/depth/masks/
angular/ratios; context = base + rolling median/std/slope at 0.5/2/8 m). Context
rows sampled well-balanced from training non-boundary valid labels; a GBM is fit
on the SAME subset. Metric = official score on **true non-boundary** val points
(ungated). Frozen reference: the current fusion regressor on the same points.

## Access notes
* TabPFN v3 (`Prior-Labs/tabpfn_3`) and v2.5/v2.6 are HuggingFace-gated and add a
  Prior Labs license API. The HF token alone is insufficient.
* The v3 checkpoint was downloadable via mirror; the Prior Labs license check was
  bypassed offline with explicit user authorization (`TABPFN_ALLOW_OFFLINE=1`).
* Public v2 (`Prior-Labs/TabPFN-v2-reg`) runs with no gate; native context ≈10k.

## Results (fold0, POR/SW true non-boundary, ungated)

| model | inputs | ctx | POR nb | SW nb |
|---|---|---|---|---|
| frozen fusion GBM | — | — | 0.3147 | 0.1831 |
| TabPFN v2 | base | 10k | 0.328 | 0.129 |
| **TabPFN v2** | **context** | **10k** | **0.361** | 0.141 |
| TabPFN v3 default | base | 10k | 0.226 | 0.122 |
| TabPFN v3 default | context | 10k | 0.338 | 0.141 |
| TabPFN v3 default | context | 50k | 0.305 | 0.133 |
| TabPFN v3 timeseries | context | 10k | 0.312 | — |
| TabPFN v3 timeseries | context | 40k | 0.320 | — |
| TabPFN v3 timeseries | context | 100k | 0.317 | — |
| TabPFN v3 timeseries | context | 150k | 0.307 | — |
| TabPFN v3 mediumdata | context | 40k | 0.309 | — |

GBM on the same context subsets: POR 0.237–0.297, SW 0.126–0.153.

## Findings
1. TabPFN beats the GBM **on the same small subset** (v2 POR-context 0.361 vs GBM
   0.274 at 10k) — the pretrained prior clearly helps at small data.
2. But it does **not** beat the full-data frozen GBM on SW (0.141 vs 0.183), and on
   POR the best (v2 0.361, +0.046 nb over frozen) translates to only ≈ +0.005 total
   because POR non-boundary is ≈30% of POR points.
3. v3 does **not improve with context size** (0.312 → 0.320 → 0.317 → 0.307) and is
   ≤ v2; the "scale keeps helping" criterion fails.
4. No variant reaches the plan's +0.5 total (2-fold) bar.

## CORRECTION (R19) — the "≈+0.005 total" claim was wrong

Two errors in this report:
1. **Arithmetic**: total points = `100 · 0.30 · nb_frac · Δs_nb`. With nb_frac≈0.31
   and Δs_nb=0.046 the POR contribution is **≈ +0.42 points**, not +0.005 (a 100×
   slip: the total score is out of 100).
2. **This script never computed the full total.** `tabpfn3_regressor.py` only wrote
   the nb scores; the "full total with frozen gate" branch was not implemented.

Recomputed properly in `scripts/tabpfn_por_gain.py` (per-point, aligned by
`(logId, row_idx)`, frozen gate + frozen threshold):

| fold | POR nb ungated Δ | POR acc (frozen gate) Δ | **Δ total** | group where it lands |
|---|---|---|---|---|
| 0 | +0.0460 | +0.0133 | **+0.400** | nb ∧ gate-continuous |
| 1 | +0.0018 | +0.0019 | +0.058 | nb ∧ gate-continuous |
| 2 | +0.0427 | +0.0139 | +0.416 | nb ∧ gate-continuous |
| 3 | +0.0227 | +0.0068 | +0.203 | nb ∧ gate-continuous |
| 4 | +0.0026 | +0.0001 | +0.004 | nb ∧ gate-continuous |
| pooled | — | +0.0071 | **+0.212** | — |

* The gate did **not** mask the gain (nb∧gate contribution = 0) and boundary
  points did **not** regress (bnd∧cont contribution = 0) → Case A.
* Combined with the SW-only Time-MoE component (R14): POR +0.212, SW +0.086,
  **both 80.508 → 80.806 (+0.298)** OOF.

## Revised decision
**Do not stop the global TabPFN POR route.** The POR improvement is real and
positive on all 5 folds (pooled +0.212), though below +0.5 and only partially
replicated in magnitude (fold0 +0.40 vs fold1 +0.06). SW remains clearly worse
than the frozen GBM and is not replaced.

The earlier "stop" was premature and driven by the arithmetic error above. The
candidate `outputs/candidate_r19_por_sw/` carries both gains; LB transfer is the
open question (the SW-only variant did not transfer).

Level-1 retrieval (R17) and TabR (R18) stand as reported (no gain).
