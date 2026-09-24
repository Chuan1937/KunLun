# NN_Generalization — independent experiment series

**Goal**: improve **cross-well generalization** of the best NN relative to the
current online 82.3. Reaching 85 is *not* assumed. Keep the network, supervised
loss, target transform and decode **fixed**; only change the *data* (augmentation,
pretraining) in Stages 1–2.

## Frozen boundary (see `baseline_manifest.json`, `folds.json`)

- Current best submission = `outputs/submissions/03_s2d_cons_sel_est83.3` (online **82.3**).
- Data version: 80 train / 10 test wells (hashes in manifest).
- Split: well-level 5-fold `GroupKFold(LogId)`, 16 wells/fold (`folds.json`).
- Metric: `src/metric.py` / `scripts/oof_common.py::off_acc`, well-level only.
- Best NN = `R1413_sw_D` (Time-MoE, `sw_only`, `aug=off`, seed 2026, window 1024).
- New experiments write to `experiments/NN_Generalization/`; do **not** overwrite
  `outputs/best` or any existing submission.

## Protocol / stopping rules

1. Screen candidates on **dev fold 2**.
2. Fix the candidate + decision rule, then confirm on **confirm fold 3**.
3. Only then run the full 5 folds.
4. Never use outer-fold labels to tune thresholds / fusion weights.
5. Non-boundary labels are for offline diagnosis only, never for model selection
   at inference.
6. Budget rule: dev gain ≲ seed noise → stop; dev ≈ +0.3 and confirm > 0 → 5-fold;
   gain driven by one well → analyse first; non-boundary up but gated total down →
   not a valid improvement; reconstruction improves but reservoir regression flat
   → stop pretraining.

Folds 0/1/4 have historical use; **dev=2, confirm=3** are reserved for this series.

Every run logs: config, seed, data hash, per-point OOF, per-well score, budget.
Failed runs are kept too.

## Status

| stage | run | fold | status |
|---|---|---|---|
| 0 | audit (`audit.md`), manifests, schema | — | done |
| 1 | N0/N1 (legacy aug on/off) | 2 | done — **inert** |
| 1 | N2 missing / N3 noise (core) | 2 | done — **negative** |
| 1 | run-noise floor | 2 | done — non-det std 0.0097 |
| 2 | P1 masked-recon pretraining | 2 | done — recon worse than interp |
| 2 | P0/P1/P2 fine-tune (raw) | 2 | done — P1−P0 +0.005 (< noise); P2−P0 +0.009 |
| + | determinism fix (`--deterministic`) | 2 | done — repeats identical |
| + | M_off/M_missing/M_noise (mid 86ch) | 2 | done — missing −0.002 / noise −0.004 |

**Outcome**: no augmentation and no pretraining arm beats the seed band. Stage 3
skipped (its prerequisites were not met). Champion 82.3 unchanged.
See `FINAL_REPORT.md`.

See `audit.md` §7–8 for why N2/N3 are implemented on a raw+derived feature
variant (the 284 `ft_*` channels make the legacy 27-channel augmentation
bypassable).
