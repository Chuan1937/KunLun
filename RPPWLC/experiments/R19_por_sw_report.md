# R19 — true full gain of the TabPFN POR improvement, and combined candidate

Corrects the R16 arithmetic error (the total score is out of 100) and implements
the full-total computation that R16 lacked.

## Per-fold full gain (frozen gate, frozen threshold, per-point aligned by (logId,row_idx))

`scripts/tabpfn_por_gain.py`. Δtotal = 100·0.30·mean_valid(s_new − s_old).

| fold | POR nb ungated | POR acc (gate) | **Δ total** |
|---|---|---|---|
| 0 | 0.315→0.361 (+0.046) | 0.7651→0.7784 | **+0.400** |
| 1 | 0.342→0.344 (+0.002) | 0.7522→0.7541 | +0.058 |
| 2 | +0.043 | +0.014 | **+0.416** |
| 3 | +0.023 | +0.007 | +0.203 |
| 4 | +0.003 | +0.000 | +0.004 |
| pooled | — | +0.0071 | **+0.212** |

Four-group decomposition (fold0): all gain is in `nb ∧ gate-continuous`
(old 0.340 → new 0.395); `bnd∧gate` unchanged (≈1.0); `bnd∧cont` and `nb∧gate`
contribute exactly 0. So the frozen gate neither masked the gain nor let the new
regressor damage true-boundary points.

## Combined OOF (`scripts/combine_por_sw.py`)

| config | OOF total | Δ |
|---|---|---|
| baseline (frozen fusion) | 80.508 | — |
| + TabPFN POR | 80.720 | +0.212 |
| + SW-only Time-MoE | 80.594 | +0.086 |
| **+ both** | **80.806** | **+0.298** |

POR acc 0.7602→0.7673; SW acc 0.7497→0.7522; PERM unchanged.

## Candidate

`outputs/candidate_r19_por_sw/result.json|zip` (`RPPWLC_tabpfnPOR_swTimeMoE`),
validated (10 wells / 95,948 rows, finite, PERM>0). **Not submitted.**

## Status

Real, reproducible 5-fold evidence that TabPFN POR regression helps
(+0.212), larger than the SW swap (+0.086); combined +0.298 OOF. Still below the
plan's +0.5 bar; the only question is LB transfer, which is unknown.
