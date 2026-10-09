# V3 Engineering and GPU Experiment Requirements

> **Status 2026-10-10**: the nested rolling-origin validation round (RTX 4060
> 8GB) replaced the audit-selected protocol; see `../V3_REPORT.md` (generated
> from `v3/results/*` and `model_meta.json`). Old audit/recent46 numbers are
> marked exploratory. State-transition fusion, self-training ablations and
> portable verification are covered there; small Transformer / foundation
> experiments remain unrun unless their documented stopping rules are met.

**Scope**: `KunLun/IACHOI`. Start with V2 audit 55.25 as honest baseline,
target 75.9088+ and strive for 80 **only if the official leaderboard confirms**.
No leakage or pseudo-improvements. This file is the task specification for a
server-side coding/research Agent. PR #5 already provides the runnable V3
Transformer prototype; complete the remaining work on this PR branch or a child
branch, without directly overwriting `main`.

## P0 — Validation and fairness, before using GPU (> all other tasks)

1. Verify competition rules: are test-horizon raw observations all allowed
   for every query date? If uncertain, retain causal mode and mark
   bidirectional experiments provisional.
2. Run `python -m pytest v3/tests -q` and
   `python run.py check --data-dir ./data`; verify source archive SHA.
3. Inspect default-vs-bidirectional feature missing masks and test horizon.
   Train data scenes must have no historical **labels** after their origin.
   For all folds, perturb observations after `origin+H` and verify predictions
   unchanged. Perturb validation labels and verify features unchanged.
4. Replay training with equal raw information budget: simulations may use
   supplied observation through `origin+H` (ONLY if permitted). Use
   46-day and 92-day out-of-time folds; keep validation class balance,
   quantity of labels and horizon position in the comparison.
5. Quantify historical shift using the actual 2025-03..2026-02 dates from the official data.
   Monthly sparse 2025 spring/summer and daily dense 2025-11 onward need
   separate reports. Avoid erroneous inference about seasonality.
6. Record real CPU/GPU information. Fail fast on incomplete source data,
   uninitialized weights, invalid output schema or missing targets.

Acceptance: leakage/masking tests pass; audit score is not used for tuning.

## P1 — First tangible improvement (CPU + single GPU)

E0: re-run V2 results and preserve untouched model + result.zip.
E1: build **lightweight lookahead GBDT features** with varying forward windows
(0,7,14,30,45 days) from visible test-horizon raw observations. Do not
replace the existing causal engineered features. Compare exactly matched
origins and target rows.

E2: train V3 dual-stream Transformer in causal mode. E3: train the exact same
model with `--bidirectional` (if legal). Use independent train work dirs.
Report categorical CE, class AUROC, Brier/ECE, segment accuracy, short MAE,
long MAE, and exact official score (NOT binary accuracy alone).

E4: make observation mask/missingness, 46-lag signatures, and indicator query
embeddings ablatable. Add stronger patch positional embeddings and a
cross-lag attention bias. No hidden full-sequence average pooling as sole
retained signal. Evaluate origins with two different holdout periods.

E5: model **target trajectories as hidden states**: per group×indicator
semi-Markov transition hazards driven by steam events/shut-ins. Transition
training must use **only historical labels before origin**. Compare raw
posteriors vs CRF/semi-Markov marginals on label-dense holdouts.

## P2 — Pretrained foundation models (only after P1 scores are measured)

Time-MoE:
- Check source/version/license: `Maple728/TimeMoE-50M` first, then larger.
- It is a univariate autoregressive time-series model, not a direct label
  classifier. Start with **frozen hidden features**, or forecast surprise
  signals for injector and producer series; train a separate 46-class head.
- Any model-specific `input_ids`, float-value preprocessing, and
  `trust_remote_code` MUST be confirmed against upstream implementation;
  never pretend that generic `AutoModel` handles all time-series models.
- Only LoRA / partial tuning if frozen features improve out-of-time AUC/score.

MOMENT:
- Validate embeddings with official model implementation/checkpoint;
  frozen patch/sequence representations -> GBDT or linear 46-class probe.
- Check input length, channel handling and missing-mask behavior.

Chronos-2:
- Use pretrained multivariate/covariate forecasting or producer-response
  residuals as auxiliary features, NOT forecast accuracy as the contest score.
- Check model supports conditioning on actual steam volume and pressure.

PatchTST / iTransformer:
- Compare small models trained on this dataset with identical temporal
  conditioning and sampling, before scaling.
- Use mask-aware self-supervised pretraining on **unlabeled allowed raw data**
  only; no use of hidden target labels.

E6..E9: cache frozen features keyed by
(model id, checkpoint SHA, signal cutoff, origin, sample keys, preprocessing).
Never mix train and validation hidden embeddings based on future labels.

## P3 — Single-well graph representation

1. Read `well_group_info.csv` as a bipartite graph: wells can occur in
   multiple groups, and injection/production roles matter.
2. Avoid double-counting shared producers when computing field aggregates.
3. Build time-patch embeddings for each well and message passing / graph
   attention with observed well membership (never infer missing future labels).
4. Distinct output for five production indicators; compare new group (G112)
   generalization separately.
5. Compare graph module against group aggregation on exactly the same fold.

## P4 — Score-driven decision and artifact checks

- Use 46-class q(y) and candidate a in 0..45; optimize expected
  60×correct-segment plus conditional short MAE and long MAE. Do not assume
  a constant long prediction is always optimal.
- The official score clips regression components. Compare decisions with
  the **exact** score on multiple calibration folds; do not tune on audit.
- Consider calibrated class priors (label shift) using training-only statistics.
- Preserve original target template row/order and columns; exactly 11,020
  finite integer predictions in 0..45; write only permitted outputs.
- Independent `submission_code.zip` reproduction MUST yield byte-identical
  result CSV. Verify dependencies, GPU/CPU compatibility and runtime.

## Experiments and stopping rules

Track every trial (including failures) in `IACHOI/v3/experiments.csv`:
experiment ID, model/weight provenance, feature mode, validation origin,
H, seed, training rows, 46-class logloss, Brier/ECE, official score,
segment accuracy, short/long MAE, GPU hours, memory, reproducibility hash.
Preserve immutable audit scores even when they are disappointing.

Escalation rule: only try Time-MoE >= hundreds of millions of parameters,
heavy graph networks or LoRA AFTER small models demonstrate a consistent,
material gain on >=2 independent time windows. Never select an ensemble
solely from one optimistic fold.

Deliver:
1. Tested CPU lookahead feature baseline vs V2.
2. Controlled V3 causal vs bidirectional model comparison.
3. Frozen MOMENT, Time-MoE and Chronos ablations (or documented
   incompatibility with real upstream checks).
4. Full indicator/group/horizon error stratification.
5. Independent submission ZIPs and server reproducibility log.
6. PR with actual code/tests/experiment data WITHOUT raw competition CSVs.
7. `V3_REPORT.md` accurately stating whether any goal has been reached.

**No code in this task document has already produced an 80-point model.**
