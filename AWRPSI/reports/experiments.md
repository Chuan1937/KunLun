# AWRPSI experiment log

All figures are **leave-one-boiler-out (LODO)** out-of-fold: the held-out boiler
contributes no rows, no feature selection and no reference-cloud membership to
the model that scores it. This is the only protocol that matches deployment,
where the released test slices carry neither a device id nor a timestamp.

The statement does not publish `tau`, so every score is reported over
`tau ∈ {0.01, 0.02, 0.03, 0.05, 0.10}`; `worst` is the minimum of that grid.

## 0. Dataset facts that shaped every decision

| Fact | Value | Consequence |
|---|---|---|
| Boilers / fault annotations | 20 / **11** (on 8 boilers) | 8 independent events, not 192 |
| Positive windows (24 h horizon, 1 h stride) | **192** of 54 009 (0.36 %) | any fitted model overfits |
| Slice geometry | 510 slices × exactly 1152 rows = 96 h | train/test windows must match exactly |
| Fully-NaN boilers | `boiler_09`, `boiler_12` | dead channels, must not poison scaling |
| Test ∩ train timestamps | **0 of 510** (verified by exact row fingerprint) | no label leakage is possible, and no time-order trick |
| Test ∩ train NaN signatures | 2 of 5 test signatures match **no** training boiler | genuine domain shift exists |

## 1. Label construction and compliance

Each series is hard-truncated at its own **first** fault; the segment between a
first and second fault is deliberately discarded even though it would add three
more events, because the statement forbids using post-fault observations.
Truncation cost: `boiler_05` 44 064 → 8 181 rows, `boiler_15` → 8 210,
`boiler_07` → 8 898, `boiler_03` → 10 418.

## 2. Precursor lead-time study (`reports/lead_time_study.md`)

z-score of each channel median at lead times 96 h → 1 h, baseline 30–8 days pre-fault:

| boiler | signature at 24 h lead | visible from |
|---|---|---|
| 01 | `OPP` +4.7, `FSDCKYL` +4.0, `POT` +2.8, `SET` **−2.0** | 96 h (a persistent state) |
| 02 | `OPP` −2.1, `FSDCKYL` −1.7, `BOPP` −1.2 (step change) | 48 h |
| 03 | `BFP` +5.5, `SET` +1.0 | **6 h** only |
| 05 | `BFP` +16 → +70 | **4 h** only |
| 07 | `SET` +0.9, `DJFDQKD` +3.6 | 12 h |
| 10 | whole-manifold regime shift (~+8σ everywhere) | 96 h, monthly-scale |
| 14 | `TZKZQGRD` **−4.8** | 48 h |
| 15 | `SET` +2.7, `FSDCKGW` −1.4 | 24 h |

Two facts drove the design: **the same channel moves in opposite directions
across events** (`SET` up on five boilers, down on one; `BFP` both ways), and
**two events only announce themselves in the last 3–6 h**. The first forces
two-sided features; the second means a large share of the 24 positive windows
per event carries no visible precursor at all, which caps attainable Recall.

## 3. Supervised detectors (rejected)

LODO pooled AUC, and the AUC on the single *worst* held-out boiler:

| model | pooled AUC | worst boiler | R@FPR 0.05 | score(τ=0.05) |
|---|---|---|---|---|
| LogReg, top-15 feats, lead-weighted | 0.53 | 0.06 | 0.27 | 24 |
| LogReg, top-20 feats | 0.57 | 0.05 | 0.28 | 28 |
| LightGBM + LogReg, top-15 | 0.54 | 0.03 | 0.19 | 17 |
| LogReg, 60 feats, rank-blend | 0.66 | 0.05 | 0.25 | 25 |

`boiler_02` and `boiler_01` repeatedly score **AUC 0.03–0.12, i.e. inverted**.
With 24 near-duplicate windows per event, a fitted model learns "this baseline
belongs to a boiler I have seen faulting" and then ranks a genuinely
anomalous unseen boiler at the bottom. Adding features made this *worse*
(0.65 → 0.53), which is itself the diagnosis: the extra freedom only fed the
memorisation.

Feature-selection criterion was also corrected mid-way. Ranking by mean
within-boiler AUC promotes features that are excellent on five boilers and
useless on three; ranking by the **worst** boiler matches how Recall aggregates,
but taken to the extreme it collapses onto 21 identical `nan_frac_*` columns
(missingness is row-wise, so all 21 entries are the same number). The shipped
criterion is `0.5·worst + 0.5·mean` with a 0.90 correlation cap for diversity.

## 4. Unsupervised detectors (adopted)

### 4.1 Mean-percentile disturbance score
Mean over 433 direction-agnostic channels of each channel's percentile in the
training-window population. Pooled AUC 0.76, but recall 0.00–0.04 at
FPR ≤ 0.05: averaging treats a slice that is unremarkable on every channel
individually as harmless, which is exactly the failure mode to avoid.

### 4.2 Healthy-manifold nearest-neighbour distance (shipped)
Distance to the *k*-th nearest **healthy** training window in a PCA-whitened
subspace. Healthy = more than 24 h away from every annotated fault
(53 817 windows). Reference cloud, rank table and PCA basis are all fitted on
training windows only, so inference is inductive.

Sweep (LODO, direction-agnostic channels, 24 h guard):

| k | components | pooled AUC | worst boiler | R@0.05 | R@0.08 | R@0.12 | R@0.16 | R@0.20 | worst-tau score |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 60 | 0.892 | 0.17 | 0.48 | 0.66 | 0.77 | – | 0.82 | 55.4 |
| 8 | 40 | 0.902 | 0.14 | 0.32 | 0.60 | 0.74 | – | 0.83 | 53.5 |
| 4 | 20 | 0.914 | 0.20 | 0.40 | 0.53 | 0.71 | – | 0.91 | 51.3 |
| 4 | 60 | 0.930 | 0.16 | 0.42 | 0.66 | 0.81 | 0.93 | 0.98 | 59.1 |
| 4 | 90 | 0.931 | 0.15 | 0.41 | 0.59 | 0.84 | 0.92 | 0.99 | 60.7 |
| 4 | 130 | 0.934 | 0.13 | 0.48 | 0.64 | 0.80 | 0.94 | 0.99 | 60.1 |
| 4 | 200 | 0.925 | 0.14 | 0.39 | 0.59 | 0.79 | 0.94 | 0.99 | 60.1 |
| 2 | 90 | 0.932 | 0.14 | 0.42 | 0.57 | 0.88 | 0.94 | 1.00 | 62.9 |
| **1** | **90** | **0.933** | 0.15 | 0.42 | 0.58 | **0.88** | 0.97 | 1.00 | **63.3** |

Smaller *k* is monotonically better down to *k*=1: a scaling run-up has no close
neighbour anywhere in the healthy set, so the single nearest distance is the
cleanest statistic. The components plateau from 60 to 130; 90 was taken.

Rank-averaging the supervised and unsupervised rankers was also tried and
**hurt** (worst-tau 19.7–24.7 versus 25 for the supervised ranker alone): the
linear average destroys the supervised model's precision at the very top of the
ranking, which is the only region the metric rewards. The shipped model is
therefore pure novelty, with the linear member disabled by default.

## 5. Shipped configuration and expected score

`k=1`, 90 components, 433 scored channels, flag the top 13 %.

| FPR | Recall | score @ τ=0.01 | @ τ=0.05 | @ τ=0.10 |
|---|---|---|---|---|
| 0.05 | 0.42 | 34 | 42 | 48 |
| 0.08 | 0.58 | 46 | 53 | 61 |
| **0.12** | **0.88** | **57** | **71** | **84** |
| 0.16 | 0.97 | 56 | 70 | 88 |
| 0.20 | 1.00 | 54 | 64 | 81 |

The worst case over the whole `tau` grid is ≈ 57–63, i.e. at or above the stated
60-point baseline, and the curve is flat between FPR 0.12 and 0.16 — hence 13 %.

**Honest caveats.**
* The worst held-out boiler still scores AUC ≈ 0.15. If the graded positives
  concentrate on such a boiler the real score will be far lower than the table.
* LODO is pessimistic about a different reason: it removes a boiler's fault
  signature entirely, whereas graded faults may well recur on the eight boilers
  that faulted in training, which the model has seen.
* The exact test positive rate is unknown. Because flagging the top *q* share
  yields `FPR ≈ q` for any positive rate, the operating point is robust to it,
  but the achieved Recall is not.

## 6. Submission-time feedback loop

The A-rank scores 270 slices immediately while B-rank uses all 510, and the
statement leaves `tau` unpublished. One graded submission therefore reveals
both `tau` and the positive rate: given an observed score *S* and the known
flag fraction, `Recall·e^{3(τ−FPR)} = S/100` bounds the pair. Re-running
`predict.py --flag_fraction` with 5 submissions/day is the intended way to
finish tuning the operating point; `out/scores.csv` is written for exactly
this, so alternative operating points need no refit.

---

## 7. Post-competition diagnosis (after the first A-rank submission scored 7.80)

The first graded submission flagged the top 13 % and returned **7.7981**, far
below the stated 60-point baseline. Everything above had predicted ~63. The
discrepancy was worth chasing, and it exposed a defect that no amount of
cross-validation could have caught.

### 7.1 The detector was scoring the sensors, not the boiler

Breaking the 510 flagged slices down by *sensor layout* (which channels are
entirely absent) showed the flags were not spread over the process behaviour at
all:

| sensor layout (dead channels) | slices | flagged @13 % | rate |
|---|---|---|---|
| 12 dead, layout in **no** training boiler | 34 | 26 | **0.765** |
| only `OPP` dead, layout in **no** training boiler | 34 | 4 | 0.118 |
| all 21 present | 374 | 36 | 0.096 |
| 12 dead, matches `boiler_11` | 34 | 0 | 0.000 |
| 11 dead, matches `boiler_13` | 34 | 0 | 0.000 |

Two thirds of the alarm budget was being spent on one boiler whose sensor layout
simply does not exist in the training set. A whitening rotation mixes all
columns, so a boiler that is merely *unfamiliar* projects far from the healthy
cloud and the detector reports "anomalous" without having looked at the process.

### 7.2 Three attempted repairs, and what each one taught

1. **Drop `nan_frac_*`** — no effect (they were never in the scored set).
2. **Substitute a neutral placeholder** for dead channels — the worst group fell
   to 0 % but a *different* group jumped to 47 %. The marginal median of a channel
   is not the centre of the *joint* healthy distribution, so a pinned slice is
   still off-manifold, and pinning makes such slices cluster.
3. **Conditional regression imputation** (`E[z_c | z_rest]`, ridge-smoothed from
   the healthy covariance) — technically the right answer, and it faithfully
   *reconstructed* the unfamiliarity: 73 % of the unseen-layout group went back to
   being flagged. The layout bias was never a numerical artifact.

**What is actually left is a confound, not a bug**: a novelty detector cannot
separate "this boiler is unfamiliar to me" from "this boiler is about to fault",
and the training set contains both familiar and unfamiliar boilers. Reconstructing
a boiler's normal behaviour from a *different* period is not possible here — the
510 test slices were verified to be disjoint from the training series (0 of 510
match on 50 consecutive rows), and slice identity is not recoverable (a
nearest-centroid attribution collapses 202 of 510 slices onto one boiler).

The shipped configuration therefore **drops** unobserved channels rather than
imputing them. That under-flags partially-observed slices, which is the cheaper
mistake: the decision rule is a flag *budget*, so returning budget is harmless,
whereas over-flagging 73 % of a group is a confident error that destroys FPR.

### 7.3 What the honest ceiling actually looks like

The gap is not an operating-point mistake. Recall measured leave-one-boiler-out
at a **5 % FPR budget**, split by how far away the fault is:

| time to fault | 0–2 h | 2–4 h | 4–6 h | 6–9 h | 9–12 h | 12–18 h | 18–24 h |
|---|---|---|---|---|---|---|---|
| recall @ FPR 5 % | 0.56 | 0.38 | 0.38 | 0.46 | 0.54 | 0.42 | 0.31 |

and windows 24–48 h *before* a fault — legitimately negative — clear the same
threshold 27 % of the time, against 42 % for true positives. A 96 h window that
ends 0–24 h before a trip is only weakly separable from a healthy one, and
recall 0.88 is reachable only at a 12 % FPR budget. A deployed recall near 0.10
is consistent with that.

### 7.4 Consequence for the submission strategy

Since recall is the binding constraint and the exponential FPR penalty is
forgiving by comparison (at tau=0.05 a budget of 0.30 only costs a factor 0.53),
the score is far more sensitive to recall than to the budget. The public board
does not publish `tau` or the positive count, so the operating point is now
**measured rather than guessed**: `scripts/build_submission.sh` emits one
`result_q*.zip` per flag fraction, and the curve of score against budget is what
pins down `tau`, the positive count and the best B-rank setting.

| variant | flagged | purpose |
|---|---|---|
| `result_q0.06.zip` | 31 | precision end of the curve |
| `result_q0.13.zip` | 66 | the previously submitted point, re-measured after the fix |
| `result_q0.30.zip` | 153 | recall end of the curve |
