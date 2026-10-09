# IACHOI V3 — Cross-stream lag Transformer (research, not leaderboard submission yet)

> **V3 execution results (2026-10-08, updated 2026-10-09)**: see
> [`../V3_REPORT.md`](../V3_REPORT.md); §6.5 has the nested rolling-origin
> re-evaluation. Audit-window numbers (58.41–59.62 / 60.35–62.57) are
> **exploratory** (self-training hyper-parameters were selected on that
> window); the independent evidence is nested: all five non-overlapping outer
> windows are >= baseline (mean time gain +0.68, group-holdout +0.74).
> The final submission artifacts live in
> `runs_v3_agent/final_scan_causal_v4/submission/` (server-local, gitignored).
> Bidirectional raw lookahead gave **no stable
> gain**; the recommended model is the causal lag-scan GBDT.

This implementation **does not replace V2**. It has not been trained on the official dataset in this PR. Previous V2 **audit = 55.25**, not a V3 score. 75.9088 (first-place A board) / 80 points are **targets**, not promises.

## Main idea

Official labels are optimal response delays in **0..45 days**, for each
(group, day, producer-indicator). The production and steam-injection **raw measurements**
are provided during the official test horizon, although target lag labels are empty.

- Binary classification + short/long regressors is replaced by a **46-class posterior**.
- Learn separate injection and production time representations, with cross-attention,
  indicator embeddings, masked observations, and explicit correlation at all 46 lags.
- Optional **bidirectional RAW** mode can inspect supplied observations through
  `forecast_origin + horizon_days` (not later). It never sees future label values.
- Default is causal mode. Only enable `--bidirectional` **after confirming competition
  rules allow full test-period raw input**.
- Historical label features are restricted to `label.PROD_DATE <= forecast_origin`.
- The model is intentionally modest (~1M parameters); a giant model is not justified
  until this architecture beats the V2 audit score across multiple windows.

## Run on GPU server

From `KunLun/IACHOI` after the authorized original `data.zip` has been
extracted to `./data/train`, `./data/test`:

```bash
python -m pip install -r requirements-v3.txt
python -m pytest v3/tests -q

# Baseline: strictly past raw observations
python -m v3.train backtest --data-dir ./data --work-dir ./runs_v3_causal \
  --epochs 12 --batch-size 256 --max-rows 70000

# Full test-period raw data allowed? ONLY THEN test identical network
python -m v3.train backtest --data-dir ./data --work-dir ./runs_v3_bi \
  --bidirectional --epochs 12 --batch-size 256 --max-rows 70000

# If and ONLY if its honest audit improves, train final (same flags)
python -m v3.train train --data-dir ./data --work-dir ./runs_v3_bi \
  --bidirectional --epochs 12
python -m v3.train predict --data-dir ./data --work-dir ./runs_v3_bi
python -m v3.train pack --work-dir ./runs_v3_bi
```

A CPU run is possible with `--cpu --batch-size 32`, but can be slow. A 12–24GB
GPU is preferred. If OOM occurs, reduce `--batch-size` first.

Artifacts:
- `runs_v3_*/backtest.csv` — calibration and immutable audit scores;
- `runs_v3_*/decision.json` — calibration-only bias;
- `runs_v3_*/models/v3.pt` — neural model + fold normalization/config;
- `runs_v3_*/submission/result.zip`;
- `runs_v3_*/submission/submission_code.zip`.

Independent reproduction after unzip:
```bash
pip install -r requirements-v3.txt
python predict.py --data_dir /path/to/data --output ./test_optimal_lag_days.csv \
  --model ./models/v3.pt
```

Output row count is asserted at 11020 and predictions are integer [0,45].
Run the independent command and compare SHA256 of the generated CSV to the file
inside result.zip **before any leaderboard submission**.

## Caveats requiring next experiments

1. The preliminary V3 input uses **group-aggregated** well channels. A separate
   well↔group bipartite graph and per-well attention are **not yet implemented**.
2. Time-MoE, MOMENT, Chronos-2, PatchTST fine-tuning are scoped in
   `TASK_REQUIREMENTS_V3.md`, **not integrated** in this starter. Their checkpoints
   are not shipped.
3. Train snapshots require horizon consistency. Some older origins lack fully
   observed future raw data; examine missingness-by-lead and experiment with
   selecting only full-horizon examples.
4. The score-oriented decoder is a per-row approximation to the true aggregate
   clipped score. Its bias must be tuned on calibration only.
5. The official March–May test template has 77 distinct target dates, so 46-day
   and 92-day dense historical windows cannot be assumed identically distributed.
6. No official-data model scores are asserted by GitHub CI; CI only tests synthetic
   examples, architecture shapes, masking and leakage boundaries.

See also `../REPORT.md` for earlier negative experiments and
`TASK_REQUIREMENTS_V3.md` for multi-stage server-Agent tasks.


## Low-cost lookahead ablation before deep training

Run equal-backbone LightGBM using identical time folds and compare the
`v2_features` vs `v2_plus_raw_future` rows in `lookahead_ablation.csv`.
The second model gets additional 7/14/30/45-day masked RAW future
statistics **only within origin + H**. In causal mode, future features are
deliberately zero, providing a shape/control baseline.

```bash
python -m v3.lookahead --data-dir data --work-dir runs_v3_feature_control
python -m v3.lookahead --data-dir data --work-dir runs_v3_feature_bi \
  --bidirectional
```

## V3 server-agent additions (P0–P6)

New runnable tooling added on this branch (all server-local outputs in
`runs_v3_agent/`, gitignored):

```bash
# P0 audit + tests
python -m pytest v3/tests -q                     # 28 tests incl. leakage/masking/numerics
python -m v3.audit_data --data-dir ./data        # data fingerprint + drift + graph stats

# P1/P2 controlled ablations (GPU XGBoost + in-model GPU profiles)
python -m v3.scan --data-dir ./data --work-dir runs/scanv2_causal \
  --engine xgb --trees 400 --threads 8 --with-v2-features     # best local model
python -m v3.lookahead --data-dir ./data --work-dir runs/lookahead_bi --bidirectional

# Label-mechanism probes (negative results documented in V3_REPORT.md)
python -m v3.profile_vs_labels
python -m v3.phase_hypothesis
python -m v3.test_prior_probe

# P4 decoders evaluated post-hoc
python -m v3.caldec --cal-npz ... --audit-npz ...
python -m v3.fuse --work-dirs ... ...

# P6 final GBDT submission (causal)
python -m v3.scan_final train   --work-dir runs/final --decision-json runs/scanv2_causal/scan_decisions.json \
  --seeds 42 52 62 --trees 400 --with-v2-features
python -m v3.scan_final predict --work-dir runs/final
python -m v3.scan_final pack    --work-dir runs/final
python -m v3.verify_submission  --submission-dir runs/final/submission --data-dir ./data
```

Transformer notes: `--lookahead 45` (default) extends the sequence to 141 days;
profiles are computed inside the model on GPU (`profiles_in_model`), the
`--reg-heads` multi-task heads feed the threshold decoder.

## Optional pretrained Time-MoE and MOMENT model probes

These are **model-compatibility probes**, not downstream lag classifiers.
**Not run in the V3 server-agent round**: small supervised models did not
show a stable gain over the V2 baseline across two windows, so per the
documented stopping rule no large foundation model was downloaded or tuned.
The commands below remain for a future round after license/source review.

```bash
# Independent environment 1
pip install -r v3/requirements-time-moe.txt
python -m v3.foundation_probe timemoe --device cuda --trust-remote-code

# Independent environment 2
pip install -r v3/requirements-moment.txt
python -m v3.foundation_probe moment --device cuda
```

Model checkpoints may download from Hugging Face at runtime. Record revision,
license and SHA. A successful shape test is not proof that any foundation
model improves a supervised lag score. Next implement historical-snapshot
representation caching + 46-class probes following TASK_REQUIREMENTS_V3.md.
