# V3：从“逐行回归”改为“已知完整观测的动态注采滞后推断”

**Status: 研究与实现任务说明（尚未训练、没有 V3 分数）**  
Base: PR #2 / `feat/iachop-steam-lag-v2` (not main).  
Target: beat 75.9088 on unseen competition ranking; aspire to 80 without leakage.  
Do not claim that an architectural change alone proves a higher score.

## 0. 为什么要重构

- 比赛要求 0..45 天整数；官方分数 = 60×short/long 准确率 + max(0,30−9×MAE[true<=3]) + max(0,10−0.2×MAE[true>=4]).
- PR #2 audit 55.25 (0.528 accuracy, short MAE 1.25, long MAE 25.76).
- 相同短/长 MAE 下达到 80 需要约 94% segment accuracy；不能靠阈值微调补齐。
- 旧 TCN 只有 4 层 dilated conv (kernel 5, dilation 1/2/4/8)，理论 receptive field=61 days; 120-day raw input 经 global mean/max pooling，滞后位置信息容易丢失。
- 官方测试 **raw injection / production time series for 2026-03-01..05-31 already provided in full**. Label test rows are empty. If rules permit, future raw observations are available; using them is not future **label** leakage.
- 官方 train 37,625 rows = 7,525 (group, date) × 5 indicators; same group/date five labels **only 3.5% identical**, short/long classification unanimous **22.5%**. Distinct indicator-specific heads mandatory.
- `well_group_info.csv` has 540 rows / 384 distinct wells; 153 wells occur in multiple groups. Retain well-level structure and cross-group links.
- Audit 2025-11-29..2026-02-28 differs significantly in target-label density from test March–May. Audit is still valuable but is **not** an unbiased oracle of A/B score.

## 1. P0 数据可用性与时间回放：先证明“向后看”是否有效

**T0 legality**: manually read contest rules. If there is a ban on observing records beyond a target date, DISABLE bidirectional experiments. Never use labels beyond forecast origin.

Dataset scene for origin `o`, horizon `H` (default 92):
- Feature observation end is `o + H`, never more.
- Labels used as inputs are `<= o`.
- Labels `o < t <= o + H` are targets for validation/training, NEVER features, never normalization.
- Allow visible raw input `X[s]` for `s<=o+H` even when `s>t`, just as official full test period if permitted.
- Past-origin feature normalization must be fitted on that scene's available signal records without peeking into other validation future windows.
- For test `o=2026-02-28`, all official raw observations through 2026-05-31 are available; output only rows from original test template in original row order, not a full dense grid.

Create `experiments/v3_scenes.py` with explicit `origin`, `horizon_end`, `context_start`, `available_obs_until` and target masks. Unit-test changing any observations later than `horizon_end` leaves predictions exactly identical.

**E0**: maintain E2 GBDT unchanged. E1: new bidirectional LOOKAHEAD raw features (lead 3/7/14/21/30/45 days, response/injection event summaries, horizon-normalized shock / pump rates, forward correlation). Test whether E1 improves out-of-time audit, before using a GPU. Report missingness and ablate future-only features.

## 2. P1 可解释的两流交叉注意力网络（首选训练模型）

Create `models/dual_stream_lag_transformer.py` and `experiments/v3_train.py`.

Input per group-date-window:
- injection and production **separate** streams with group- and well-level features;
- indicators: INJ_VOL_DAILY, INJ_LIQ_DAILY, INJ_WHTEMP, STEAM_INJ_PRES, LIQ_PROD_DAILY, OIL_PROD_DAILY, WATER_CUT, PROD_WHTEMP, MAX_TUBING_PRES;
- preserve explicit measurement masks (missing != zero) and physical units;
- robust per-channel transform, median-IQR normalization from allowed training snapshots; log1p for non-negative flow;
- patch length 7, stride 3/7, lookback 90/180 days, optional fixed prediction segment 92 days;
- calendar time, days since injection, stage relative to origin, group and producer-indicator embeddings.

Encoder: per-well/indicator PatchTST-style temporal patches, **bidirectional** attention over visible signal segment (if legal), cross-attention from production to injection, relative-time/lag bias. Separate five indicator query tokens / output heads, group sharing only through a common physical backbone.

CRITICAL: retain lag position! For each discrete `tau=0..45`, construct learned cross-response similarity `C_tau(t)` between injection at `t-tau` and production at `t`, with masked availability and multi-resolution windows (15/30/60/90). Concatenate `C_0..C_45` with pretrained/learned embeddings. Learn nonlinear response shapes rather than using a global-pooled CNN.

Outputs: `logits[N,5,46]` (not only one binary logit). Derive `p_short = softmax[:,0:4].sum(-1)`; optional separate class-head and short-conditioned categorical head, but keep probability calibration consistent. 
Train:
- 46-class CE with ordinal Gaussian target smoothing sigma≈1 on each label;
- group-balanced and origin-balanced sampling to avoid repeatedly counting the same overlapping (group/date/indicator) targets;
- auxiliary 0..3 vs 4..45 BCE (weight 0.5..2), EMD/ordinal distance (0.1..1), short conditional L1 (if conditional head), and optional masked raw reconstruction (pretraining stage);
- masking of unobserved target rows, missing-input imputation losses only on real observed raw values;
- teacher model/EMA, early stopping using chronological inner validation (never final audit);
- 5 seeds, ensemble ONLY if per-window score improves.
Start with small 0.5M–5M parameter models; tune before scaling up.

**E2**: dual-stream temporal model in causal mode, then E3: same model in bidirectional signal mode. Keep every other setting unchanged to attribute improvements.

## 3. P1.5 状态空间模型：把每日标签当作“带变点的隐状态序列”

PR #2 data shows roughly 94.9% same segment after 1 day; ~49.5% after 92 days. Sequence matters, but merely copying last label over 92 days fails.

Create an emission model `P(y_t=k|X,history)` from the Transformer. Train a duration-aware HMM / semi-Markov / CRF with group×indicator-specific trajectories:
- label state k=0..45 or coarse states [0],[1..3],[4..10],[11..25],[26..45];
- changepoint hazard conditioned on injection regime change, well shut-in, flow/pressure response and indicator;
- transitions learned **only on train labels preceding the snapshot origin**;
- allow transition uncertainty to widen with forecast lead time;
- Viterbi / forward–backward over all visible signal dates and masked 77-day test template (never interpolate as ground truth);
- obtain marginals, not only one hard Viterbi trajectory.

**E4**: add segment-aware semi-Markov smoothing to best E2/E3 outputs; measure improvements and failures on abrupt injection events.

## 4. P2 基础时序模型：从表征迁移，而非盲目“用 Time-MoE 预测标签”

Run isolated GPU experiments (do not require GPU just to install data):
- **MOMENT**: `AutonLab/MOMENT-1-small`/base, classification/embedding mode. Start **frozen encoder + pooled/patch embeddings -> GBDT/linear head**; then partial fine-tuning if useful.
- **Time-MoE**: official `Maple728/TimeMoE-50M`, pretrained autoregressive **univariate time-series forecasting**. It does not directly output injection→production lag class. Extract hidden representations and/or use in-domain forecast residuals/uncertainty from injection and production series, then train downstream segment/ordinal classification heads. Only LoRA fine-tune if frozen representation adds signal.
- **Chronos-2**: zero-shot multivariate/covariate forecasting, to test producer signal forecast surprise conditioned on injector stream; residual features feed our lag model. Distinguish forecast quality from target lag-score gain.
- **PatchTST / iTransformer**: trainable small in-domain alternatives / self-supervised patch masking; suitable for direct cross-variate fine-tuning. Do not assume next-step forecasting loss aligns with 0..45-class error.

Cache representations with model id/weights hash, exact observed cutoff and fold to eliminate leakage. Never download model files through unapproved repositories; log model license, revision, checkpoint checksum, trust_remote_code risk, GPU memory. No mandatory pretrained checkpoint inside submission unless explicitly downloaded/packaged and validated by sandboxed reproduce script.

**E5** MOMENT frozen embeddings vs baseline. **E6** Time-MoE frozen embeddings vs baseline. **E7** Chronos-2 residual features vs baseline. **E8** fine-tune best only.

## 5. P2.5 井–井组图模型（可与 Transformer 融合）

Use `well_group_info.csv` to construct bipartite well⇄group edges (including wells shared across groups). Build per-well sensor patches, graph attention with edge masking by well role (injector/producer) and availability. Compare (E9) to group-sum baseline; do not let duplicate production well rows from overlapping groups inflate volume. Keep group identity embedding regularized and test the unseen G112 cold start.

## 6. 竞赛评分驱动的解码（不要只在 cal 搜索 thr=0.25）

For `q_i[k]=P(y_i=k|X)`, with estimated true-short proportion `pi`, approximately maximize expected *unclipped* score over **all 46 integer decisions**:
```
u_i(a) = 60 * P_i(segment(y)=segment(a))
       - (9/pi)     * sum_{y=0..3} q_i[y] * abs(a-y)
       - (0.2/(1-pi)) * sum_{y=4..45} q_i[y] * abs(a-y)
```
The official short score has a zero clip, so test this approximation against **exact offline score** for full windows; never claim it is an exact optimizer when short-MAE>3.33. Estimate `pi` from *earlier calibrations* and optionally unsupervised label-shift adjustment with robust clipping, never from held-out labels or leaderboard probing.
Account for sequence marginals and risk of false long on true short.

**E10**: full-posterior decision vs current threshold+constant 4 on the exact same out-of-fold predictions.

## 7. 评测协议（阻断验证集过拟合）

- Save immutable audit labels; no decisions/hyperparameter search using audit.
- rolling origin horizons 15, 30, 46, 60, 92 days; snapshots with matching allowed raw observations and group membership.
- A split approximates Mar1–Apr15 (46d); B covers Mar1–May31 (92d) but official test template has 77 distinct target dates, not the complete 92 days.
- Report exact official score, group-balanced score, 0/1/2/3/4+ confusion matrix, short/long MAE, calibrations (Brier/ECE), per-indicator performance, 46-day vs 92-day error by horizon.
- Explicitly compare older sparse-label periods and newer dense-label periods: these are different shift regimes, so a single audit is insufficient to guarantee leaderboard performance.
- Establish ablation ladder E0...E10 with frozen decisions and fold-specific weighted importance; emit `v3_experiments.csv` and reproducible manifests.
- Positive criterion: show a **clear, reproducible gain on more than one disjoint temporal window**; don't spend 12h on massive checkpoints that don't beat small models in frozen embeddings.
- If official rules restrict test observations to `<=t`, disable all lookahead and bidirectional feature modes (but label transitions and pretrained representations still remain valid).
- Make final independent `predict.py` check exactly 11,020 rows, test-template row/order, target integer 0..45, no missing; compare SHA256 CSV from packaging vs reproducibility run.

## 8. GPU staging and experiment stopping policy

Stage A (CPU): E0, E1, label periodicity and validation leakage audit.
Stage B (1 GPU 12–24GB): E2/E3 small Transformer; E4 sequence smoother.
Stage C (GPU 24–48GB, CPU/offload if necessary): E5/E6/E7 frozen foundation representation.
Stage D: only fine-tune or ensemble models that demonstrate gain.
Log GPU type, VRAM, runtime, throughput, energy/compute, versions, exact seeds.
Do not promise Time-MoE will score 80; treat it as a falsifiable baseline.

## 9. Deliverables

1. `experiments/v3_scenes.py`: label and observational cutoff tests.
2. `models/dual_stream_lag_transformer.py` + train/validate/predict/checkpoint.
3. `experiments/v3_pretrained_features.py`: MOMENT, Time-MoE, Chronos-2 via explicit flags.
4. `models/well_group_graph.py` and `models/lag_semimarkov.py`.
5. `experiments/v3_score_decoder.py` + unit tests on exact competition metric.
6. `experiments/v3_leaderboard.csv` with fold-by-fold negative results.
7. `V3_REPORT.md` detailing empirical results and honest failure analysis.
8. `result.zip`, `submission_code.zip` that can reproduce predictions byte-for-byte.

Continue from PR #2; submit actual implementation in a new PR after testing. This document is **design only** and does not claim that the listed code files currently exist.
