# Phase 5: response to the independent review (2026-12-23)

**Scope.**

- No earlier experiment, result file or decision criterion has been changed. Earlier documents get dated addenda only.
- The controls approved earlier (`research/rsi_phase5_controls_plan.md`) keep running unchanged and under their own fixed rules.
- Nothing has been retrained.
- Section 6 (added 2026-12-23 15:30, after the controls finished) reports the controls under their fixed rules.

**Code and outputs.**

- Code: `experiments/rsi/test_p5_review.py`, `p5_cross.py`, `p5_cross_report.py`.
- Outputs: `results/rsi/p5/review/*.txt`, `results/rsi/p5/cross/*.pt`, `results/rsi/p5/cross_report.txt`.

## 1. Family marker at task boundaries: confirmed bug, small measured impact

**The bug.** In `p4_model.py`, `Multi.forward` handles each position's 2 queries:

- query 0 belongs to the current (old) task;
- at a boundary, query 1 belongs to the next task.

The next task's zero-shot prediction was begun with `q[:, 0, MARK]`, the **old** task's "new family" marker, instead of query 1's own marker.

**Unit test** (`test_p5_review.py marker`, on the trained S checkpoint with an announced 3-task toy stream):

- under the original code, the new task's own marker has exactly zero effect, while the old task's marker moves the prediction by 5.3e-3;
- under the fix the reverse holds;
- no other prediction changes (difference 0.0).

**Fix.** Opt-in, `Multi.fix_qmark = True`. The default is the original behaviour, so every earlier run is reproducible: the regression against the stored Phase 4 evaluations is 0.0 for the bank and the online mixture.

**Which models and paths:**

- Affected: `p4_model.Multi`, which covers the bank, the fixed-feature bank, the online mixture and the library model. Only in training; only the boundary-weighted next-task query; only in announced streams, where the marker can be nonzero.
- Not affected:
  - the Phase 3 model, which reads each query's own marker;
  - every evaluation, whose queries all carry the probe task's own marker;
  - the first demo of each task, which begins the task state from the demo's own, correct marker.

**Share of the training loss on affected queries** (measured on fresh training batches):

| Stream distribution | Boundary queries (% of loss weight) | Affected queries (% of loss weight) | Affected share of boundary queries | Wrong "new family" signal sent on |
|---|---|---|---|---|
| Phase 4, 60 examples (S and all Phase 4 runs) | 12.3% | 1.96% | 15.9% | 67% continuations, 33% true new families |
| L, 480 examples | 12.1% | 1.50% | 12.4% | about half and half |
| Lc, 480 examples | 12.3% | 2.68% | 21.7% | about half and half |

**Effect on trained models.** Each checkpoint was evaluated on training-distribution streams with the original and the corrected marker; the weights are as trained, with the original code.

- Banks (20k and 5k, every arm): training loss changes by at most ±0.00002, and the affected-query loss by at most 0.001.
- Online mixture: the loss *rises* by up to 0.0006 with the correct marker (affected-query MSE 0.98 to 1.01).

So the trained models essentially ignore this marker at the zero-shot query. The online mixture has partly fit to the wrong one.

**Estimated impact on the reported results:**

- **Evaluation metrics** (early or settled error after 1 or more probe examples, both switch conditions, lifetime): there is no direct impact, because the evaluation code path is not affected.
- **Indirect impact through training:** the models were trained with a noisy announcement signal on about 2% of the loss weight. They might have learned a stronger zero-shot use of announcements without the bug, so announced zero-shot (n = 0) results are a lower bound on what the architecture can do.
- **Bound:** if a corrected model removed the whole affected-query excess (about 0.96 MSE) down to the fresh zero-shot level (about 0.7), the training loss would fall by at most about 2% × 0.26 ≈ 0.005. The early-error comparisons between arms (0.03–0.06) are much larger than this. Lc carries more affected queries than L (2.7% against 1.5%), a small extra confound for L against Lc.
- **Decision:** no retraining for now. Correcting this requires new training runs, and that is your decision.

## 2. Chunked execution: validated

`test_p5_review.py chunk` used the L checkpoint, 4 streams of 480 examples, and chunks of 60.

- **Without detachment, against unchunked:** predictions differ by at most 0.0 and loss by 0.0. Gradients differ by at most 1.9e-9 absolute, with a worst relative difference per parameter tensor of 3.0e-7 (float summation order).
- **With detachment (the Ltrunc objective):** predictions and loss are identical. Gradients differ, by up to 2.4× relative.

So the truncated-gradient arm differs from L **only** in its gradients, which is what the control requires.

## 3. L against Lc beyond run length

`test_p5_review.py streams` used 4,000 streams per arm, from `batch_long`'s own layout code.

| | S (60) | L (480) | Lc (480, 60-example segments) |
|---|---|---|---|
| Tasks per stream | 8.5 | 66.8 | 66.6 |
| Lifetime position: P(N ≥ 12), P(N ≥ 50) | 0.009, 0 | 0.835, 0.267 | 0.835, 0.264 |
| Short-task share (marginal) | 0.554 | 0.558 | 0.553 |
| Families per stream | 2.2 | 12.0 | 17.8 |
| Hazard | per stream | per stream (persistent) | redrawn every 60 examples |
| New-family rate per 60-example window: within-stream SD; lag-1 correlation | n/a | 0.124; 0.37 | 0.145; 0.01 |
| Short-task share per window: within-stream SD; lag-1 correlation | n/a | 0.134; 0.80 | 0.316; 0.00 |
| Forced family start at every 60-example boundary | n/a | no | yes |
| Training tasks at depth k in their family: P(k ≥ 4), P(k ≥ 12), P(k ≥ 25), P(k ≥ 50) | 0.39, 0.0025, 0, 0 | 0.57, 0.21, 0.065, 0.006 | 0.39, 0.0019, 0, 0 |
| Affected marker queries (section 1) | 2.0% | 1.5% | 2.7% |

**Same in L and Lc:** lifetime length, observation budget, task-length marginals, kinds, ids and announcement rate.

**Different:**

1. family-run length, and with it training exposure at within-family depth k ≥ 12. L trains there on 21% of tasks, Lc on 0.2%. The evaluation runs at n = 25–100.
2. hazard persistence;
3. persistence of the task-length mix (Lc's short share jumps between segments);
4. forced switches every 60 examples;
5. the marker-bug share.

**Correction to the earlier wording.** The pilot write-up (`rsi_phase5_findings.md`, section 3) said the benefit comes "from uninterrupted runs of one family, not from a longer lifetime". The second half stands: Lc has L's lifetime and gains nothing. The first half is not isolated: L and Lc differ in items 1–5, not only run length. The most direct candidate is item 1, train/test matching of within-family depth, but the pilot cannot separate it from items 2–4.

## 4. Paired cross-family lifetime evaluation (`p5_cross.py`, `results/rsi/p5/cross_report.txt`)

**Design.** For each stream, one target family (relu, sine, relu-wide, sine-two or tree), 12 target tasks and one probe are drawn once.

- The fresh learner (P = 0) and the experienced learners (P = 12, 48) read **identical** target tasks and are probed on **identical** observations.
- The only difference is P earlier tasks from families of kinds unrelated to the target, in runs of 4 tasks per family; the target's base kind is excluded.
- The prefix is drawn once; condition P uses its last P tasks.
- 300 streams. Announced and unannounced.
- The measure is the paired difference in early error, experienced minus fresh, averaged over the 5 kinds, with a bootstrap interval.

The existing `life:` evaluation did not meet this standard: it reseeds by P, so its fresh and experienced learners saw different target families and data, and its prefix could include the target's kind. It is kept as it was but superseded for this question.

**Results** (unannounced; announced is similar, with roughly half the zero-shot harm). Values are P48 − P0 early error, mean over 5 kinds; every interval excludes 0 unless marked.

| Model | n_t = 0 (zero shot) | after 4 target tasks | after 12 target tasks |
|---|---|---|---|
| Phase 4 bank, 20k, seeds 0–2 | +0.13 / +0.13 / +0.13 | +0.06 / +0.05 / +0.05 | +0.04 / +0.03 / +0.04 |
| Phase 4 fixed-feature bank, seeds 0–2 | +0.26 / +0.12 / +0.12 | +0.11 / +0.04 / +0.05 | +0.09 / +0.03 / +0.04 |
| Phase 4 online mixture, seeds 0–2 | +0.06 / +0.10 / +0.06 | +0.04 / +0.08 / +0.04 | +0.05 / +0.08 / +0.05 |
| S, 5k | +0.24 | +0.09 | +0.07 |
| omS, 5k | +0.18 | +0.05 | +0.06 |
| L, 5k | +0.30 | +0.03 | +0.014 |
| Lc, 5k | +0.26 | +0.017 | −0.005 (interval includes 0) |
| Llate, 5k | +0.30 | +0.012 | −0.005 (interval includes 0) |

**What this establishes.**

- **No model shows positive cross-family adaptation.** Unrelated prior experience never makes a learner better on a new family than a fresh learner on the same data, in any model, seed or condition.
- **It costs every model at zero shot, by 0.06–0.30.**
- **Short-stream models keep paying after 12 target tasks.** The cost persists at +0.03 to +0.09 for all Phase 4 models and the 5k short-stream arms.
- **The 480-example arms recover from it.** L, Lc and Llate shrink the persistent harm to about +0.01 (L) or about 0 (Lc, Llate) after 12 target tasks. Lc does this as well as L.

So long-stream training reduces **negative** transfer. It does not create positive transfer. Unlike within-family adaptation (claim A), this recovery does not need long same-family runs.

**Not established.**

- Whether any architecture could use unrelated experience. The training distribution may simply offer nothing shareable between these kinds; no reference learner was run for this test.
- The zero-shot harm of the 480-example arms is as large as S's or larger (+0.30 against +0.24).

## 5. Separating the claims

From here on, every claim is reported under one of these headings, each with its own evidence and status. No heading may borrow evidence from another.

| Claim | Contrast that tests it | Status |
|---|---|---|
| A. Long-run training improves **within-family** adaptation at n = 25–100 | L against S and Lc (5k, seed 0) | observed, single seed; cause not isolated (section 3) |
| B. The **learned editor** matters (rate, direction, gradient and allocation nets against fixed 1/n rules) | L against omL, both at 480; omS against S | **rule 1 met, seed 0**: L − omL −0.056 [−0.064, −0.048], 4/4 kinds; but fixL − omL is −0.041, so most of this gap is the bank structure; replication awaiting approval (section 6) |
| C. **Writable representations** matter (adapter writes against frozen features) | L against fixL, both at 480; drift interventions | **rule 1 not met, seed 0**: L − fixL −0.015 [−0.020, −0.009], 2/4 kinds; drift rule 4 partial: L's write size is tuned, not "smaller is better" (section 6) |
| D. **Long-range credit assignment** matters | L against Ltrunc (identical forward pass, section 2) | **rule 3: contributes, seed 0**: L − Ltrunc −0.084 [−0.094, −0.073]; an upper bound (section 6) |
| E. **Cross-family adaptation**: unrelated prior experience helps or hurts on a new family | paired P48 − P0, section 4 | **no positive transfer in any model**; 480-example training (L, Lc, Llate alike) reduces lasting harm; 5k arms single seed |

## 6. Controls results (seed 0, single seed, exploratory; 2026-12-23 15:30)

All runs: 5,000 steps, 28.8 M training examples. Report: `results/rsi/p5/controls_report.txt`; cross-family: `results/rsi/p5/cross_report.txt`. Primary metric: paired absolute early error at n = 25, 50, 100 (negative = first arm better). Relative gains are in the report, separately.

| Contrast | Early-error difference [95% CI] | Kinds lower | Rule outcome |
|---|---|---|---|
| L − omL (conventional online mixture, 480) | −0.056 [−0.064, −0.048] | 4/4 | rule 1 **met** |
| L − fixL (fixed-feature bank, 480) | −0.015 [−0.020, −0.009] | 2/4 (sine, sine-two) | rule 1 **not met** (needs ≤ −0.02 and ≥ 3/4) |
| L − Ltrunc (gradient cut every 60 examples) | −0.084 [−0.094, −0.073] | 4/4 | rule 3: credit assignment **contributes** |
| L − S | −0.040 [−0.048, −0.032] | 4/4 | reference gap G |
| fixL − fixS | −0.026 [−0.033, −0.019] | 4/4 | (descriptive) |
| omL − omS | +0.004 [+0.000, +0.008] | 0/4 | (descriptive) |
| fixL − omL | −0.041 [−0.049, −0.034] | 4/4 | (descriptive) |

Compute (CPU-hours): S 1.50, L 2.47, Lc 2.46, Llate 2.02, Ltrunc 2.19, omS 1.36, omL 1.75, fixS 0.74, fixL 1.54.

**Reading, kept per claim.**

- **B (learned editor).** At matched lifetime, the bank clearly beats the conventional online mixture. The mixture also gains nothing from long-lifetime training (omL ≈ omS), whereas both banks do. But fixL beats omL by almost as much (−0.041), so most of this gap belongs to the bank structure with fixed features, not to the learned writes.
- **C (writable representations).** The learned writes add −0.015 on top of the fixed-feature bank, concentrated on sine (−0.042) and sine-two (−0.020); it is essentially 0 on relu (+0.002) and relu-wide (+0.001). This is below the pre-registered threshold. About 64% of the L − S long-lifetime gain also appears in the fixed-feature bank (fixL − fixS −0.026 against −0.040).
- **D (credit assignment).** The rule is met by a wide margin, but Ltrunc is worse than S at n = 50–100 (0.607 and 0.639 against 0.558 and 0.592). Truncation removes long-range gradients and also leaves the late-lifetime state untrained as a target of credit, so this is an upper bound on the credit-assignment contribution, not a clean measurement of it. A truncated run with a longer window (for example 240) would bound it more tightly. That is a new run and is not part of the plan.
- **Drift (rule 4, approval item 3).** Writes were scaled by c at evaluation time:
  - (a) S with c = 1/3 recovers 44% of G (−0.018), short of 50%.
  - (b) L with c = 3 loses 65% of G (+0.026).
  - The rule outcome is **partial**.
  - **Smaller writes are not uniformly better for L.** L gets worse with c = 1/3 (+0.005) and with c = 0 (+0.021, no writes at all).
  - **S improves under every reduction, including c = 0** (−0.007).
  - **Interpretation.** S over-writes, and reducing its drift buys part of L's advantage, so drift is partly causal for S's deficit. L's own write size is calibrated, though: L's advantage is not just "drift is smaller".
  - Scaling only from task 25 (`at25`) gives about the same effect as scaling from the start, so the effect sits in the later tasks.
- **E (cross-family, P48 − P0, unannounced, n_t = 12).**

  | Model | P48 − P0 |
  |---|---|
  | L | +0.014 |
  | fixL | +0.009 |
  | Ltrunc | +0.067 |
  | omL | +0.041 |
  | fixS | +0.070 |
  | S | +0.072 |

  - The reduced lasting harm needs untruncated long-lifetime training of a bank. The learned features are not needed: fixL matches L.
  - No model shows positive transfer.

**Replication (rule 2).** As written, rule 2 is triggered because rule 1 holds for omL. It calls for seeds 1 and 2 of L, omL and S: 6 trainings, about 11.4 CPU-hours, roughly 4–5 hours of wall time at 3 jobs. It has **not** been started. The approval said to report first, and the review said to investigate before further large-scale training. fixL is not covered by rule 2, because rule 1 failed for it.

## 7. Replication results (seeds 0, 1, 2; 2026-12-23 22:45)

The seed 1 and seed 2 trainings ran with matched observations: 28.8 M examples and 5000 steps per arm. omS was trained only on seed 0, as planned.

The primary metric is the paired absolute early error at lifetime positions n = 25, 50, 100, as a mean over relu, sine, relu-wide and sine-two. A negative value means A is better. Intervals are 95% bootstrap intervals.

### 7.1 Per seed

| Comparison | Status | Seed 0 | Seed 1 | Seed 2 | Rule 2 (same sign, each ≤ −0.01) |
|---|---|---|---|---|---|
| L − omL | pre-registered | −0.056 [−0.064, −0.048] | −0.032 [−0.041, −0.024] | −0.048 [−0.057, −0.040] | replicated |
| L − S | pre-registered | −0.040 [−0.048, −0.032] | −0.073 [−0.084, −0.061] | −0.073 [−0.084, −0.062] | replicated |
| L − fixL | additional | −0.015 [−0.020, −0.009] | −0.004 [−0.008, +0.001] | −0.010 [−0.016, −0.004] | not replicated |
| fixL − omL | additional | −0.041 [−0.049, −0.034] | −0.029 [−0.037, −0.020] | −0.038 [−0.046, −0.030] | replicated |
| fixL − fixS | additional | −0.026 [−0.033, −0.019] | −0.064 [−0.074, −0.054] | −0.057 [−0.067, −0.047] | replicated |
| S − fixS | additional | −0.000 [−0.009, +0.008] | +0.005 [−0.006, +0.016] | +0.006 [−0.004, +0.015] | not replicated (≈ 0) |

Rule 1 (meaningful bank advantage) per seed:
- **against omL:** met on all seeds (4/4 kinds each);
- **against fixL:** not met on any seed (2/4, 2/4 and 4/4 kinds, but the point estimate is short of −0.02 and the seed-1 upper bound is above 0).

Earlier in the lifetime (n = 4–12), L − S is about 0 or slightly positive: +0.003 / +0.013 / +0.005. The long-lifetime advantage appears only after about 25 tasks.

### 7.2 Paired cross-family adaptation and negative transfer

The table gives the unannounced P48 − P0, averaged over the 5 target kinds. A positive value is harm from 48 tasks of unrelated prior experience.

| Arm | n_t = 0 (seeds 0/1/2) | n_t = 4 | n_t = 12 |
|---|---|---|---|
| S | +0.238 / +0.248 / +0.248 | +0.086 / +0.101 / +0.100 | +0.072 / +0.068 / +0.074 |
| L | +0.298 / +0.294 / +0.301 | +0.031 / +0.031 / +0.038 | +0.014 / +0.010 / +0.016 |
| omL | +0.138 / +0.148 / +0.147 | +0.044 / +0.043 / +0.042 | +0.041 / +0.041 / +0.040 |
| fixS | +0.248 / +0.253 / +0.240 | +0.087 / +0.121 / +0.107 | +0.070 / +0.090 / +0.085 |
| fixL | +0.292 / +0.292 / +0.288 | +0.032 / +0.030 / +0.032 | +0.009 / +0.012 / +0.013 |

- **Positive transfer:** none. Every interval on every seed is above 0.
- **Recovery:** the long-lifetime banks recover most of the harm after 4–12 target examples. They do better than S (L − S at n_t = 12 is −0.059 / −0.057 / −0.058) and better than omL (−0.027 / −0.031 / −0.024).
- **Before any target example** (n_t = 0), they carry more harm than omL: +0.15.
- **L against fixL:** the harm is equal at every n_t (|diff| ≤ 0.013), so the adapters do not change cross-family behaviour.

### 7.3 Where the replicated gains come from

The comparisons separate three candidate sources:

1. **Training distribution (lifetime length).** This is the largest and cleanest effect: L − S −0.040 to −0.073, and fixL − fixS −0.026 to −0.064, replicated with and without adapters. In short-lifetime training the adapters are worth nothing (S − fixS ≈ 0).
2. **Learned statistical updates.** fixL has frozen features but the same learned bank updates (statistics, rates, allocation). It beats the hand-coded conventional online mixture by 0.029–0.041 on every seed. That is most of L − omL (0.032–0.056).
3. **Writable representations (adapter writes).** L − fixL is −0.004 to −0.015, which does not meet rule 2. This is at most a small, inconsistent contribution.

The claims stay separate, as section 5 requires:
- **Supported, replicated:** the learned statistical update rule and the long-lifetime training distribution.
- **Not established:** writable representations / learned editing, and positive cross-family adaptation.
- **Credit assignment:** seed 0 only (L − Ltrunc). Not replicated, because it was not in the replication plan.

All of this is consistent with section 6 and with the Phase 6 motivation: the Phase 5 streams contain no cross-family information to exploit. Phase 5 is closed here. The Phase 6 pilot (world streams, already approved) is next.
