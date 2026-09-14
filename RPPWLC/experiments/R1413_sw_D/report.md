# R1413 (a) — SW-only Time-MoE, 5-fold OOF + ensemble swap

Arm D from R14xx: `sw_only`, augmentation off, fixed Time-MoE. All 5 folds
trained (`scripts/train_sw.py`), then `scripts/sw_dump.py` produced the SW OOF
and the 5-fold test ensemble (averaged in log space).

## Fold-level val SW non-boundary (ungated)

| fold | 0 | 1 | 2 | 3 | 4 | mean |
|---|---|---|---|---|---|---|
| SW nb | 0.1902 | 0.2052 | 0.1909 | 0.1787 | 0.1707 | **0.1871** |

## Fused OOF with the SW component swapped (`scripts/sw_fuse.py`)

Frozen POR/PERM/gate from the current best fusion; only SW regression replaced.

| | SW non-boundary | total (×100) |
|---|---|---|
| frozen fusion SW | 0.1784 | 80.508 |
| **new SW (arm D)** | **0.1907** | **80.594** |
| Δ | **+0.0123** | **+0.086** |

Per-well: 52 better / 28 worse, mean SW-nb Δ +0.0093.

## Candidate

`outputs/candidate_r14_sw/result.json|zip` (`RPPWLC_fusion_SWtimemoeD`), validated:
10 wells / 95,948 rows, all finite, PERM > 0, correct zip layout. **Not submitted.**

## Verdict

A small, positive, 5-fold-OOF gain (+0.086 total) from refreshing the SW
component with a dedicated SW-only Time-MoE. Below the 0.3 "expand" threshold,
so it is kept as a candidate rather than adopted; it can be folded into a future
ensemble. `outputs/best` (A-board 82.3) unchanged.
