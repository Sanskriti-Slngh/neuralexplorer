# Phase 5 findings: does the short training horizon discourage latent self-modification?

Written 2026-12-23, 06:30, at the end of the overnight run.

- **Plan:** `research/rsi_phase5_plan.md`.
- **Branch thresholds:** `research/rsi_phase5_branches.md`, fixed at 01:35 before any pilot evaluation.
- **Raw reports:**
  - `results/rsi/p5/report.txt` (Part 1 and pilots, `p5_report.py`);
  - `results/rsi/p5/branch_report.txt` (branch, post-hoc comparisons and diagnostics, `p5_branch_report.py`);
  - `results/rsi/p5/branch.json`.

**Status.** Every pilot is one seed (seed 0) at 5,000 steps, so all pilot results are exploratory, not tests. Part 1 uses 3 seeds of the Phase 4 checkpoints. No architecture was changed, the full grid was not launched, and the final kinds were not touched. All checkpoints, logs and evaluation files are kept under `results/rsi/p5/` and `results/rsi/p4/logs/`.

## What was run

| Experiment | What | Compute |
|---|---|---|
| Part 1 | Phase 4 bank, fixed-feature bank, online mixture and Transformer (20k steps, seeds 0–2) evaluated after 0–100 tasks; Bayes particle reference on 5 kinds; warm-started fits; convergence runs | about 3.8 h wall |
| Pilot S | bankAI, 60-example streams (existing `diag5k` run) | 1.50 CPU h |
| Pilot L | bankAI, 480-example streams, same per-task hazard | 2.47 CPU h |
| Pilot Lc | bankAI, 480-example streams, family runs matched to S | 2.46 CPU h |
| Branch 3: Llate | as L, loss weights ramping from 0 to 2 over each stream | 2.02 CPU h |
| Supplementary | evaluation-only cap and freeze diagnostics on bank seeds 0–2, S, L and Lc (24 evaluations, no training) | 2.1 h wall |

All pilots saw the same 28,800,000 training examples (5,760 per step). Run lengths in tasks of one family:

| Arm | Mean | p90 | Max |
|---|---|---|---|
| S | 3.84 | 8 | 12 |
| L | 5.34 | 11 | 71 |
| Lc | 3.79 | 8 | 12 |

Lc has L's lifetime and S's switching frequency, which separates the two effects.

## 1. Branch selection: Branch 3, by the pre-registered rule, on a measure that proved unreliable

`p5_branch.py` gave:

- ΔU = +11.2 points, which clears the +10 threshold;
- its 95% interval is **[−473, +177]**, so the lower bound is not above 0;
- L does not decline (decline −0.3).

That rules out Branches 1 and 2, so the rule selected **Branch 3**, and I followed it.

**Why the interval is so wide (found post hoc).** U divides by e(0) − B_train(n), and the particle Bayes reference is unreliable there:

- An exact Bayes learner cannot get worse in expectation as data accumulates. The reference does, on three kinds:
  - relu B_kind: 0.58 at n = 0 rises to 0.97 at n = 4;
  - sine-two: rises by 0.085;
  - relu-wide: rises by 0.034.
- The convergence runs (K = 4096 × 8 sweeps against 1024 × 4) move relu and sine-two by up to 0.1–4.3 at middle n.
- On the development kinds, B_train is a misspecified prior and does worse than the models, so the "available gain" is negative.

**Where it is valid.** On tree the reference matches exact enumeration within 0.003, and on sine it is monotone and converged. Only those two kinds support U-based statements.

**Consequence.** Primary criterion 1 of the plan, which is U-based, cannot be evaluated as written on relu, relu-wide or sine-two. This is a failure of the measuring instrument, not evidence either way.

## 2. Part 1: long-horizon diagnostic of the Phase 4 checkpoints (3 seeds)

**Established (3 seeds):**

- **The bank improves, then declines.**
  - Gain, as % of its own fresh error, peaks at 25 tasks (relu 20.8, sine 33.2) and falls by 100 tasks (relu 12.0, sine 23.1).
  - On tree it goes negative (−2.0%), and settled error rises after 25 tasks.
  - The fixed-feature bank declines less. The online mixture keeps improving to 100 tasks (relu 29.1, sine 45.0, tree 12.1).
  - The Transformer plateaus. Its evaluation beyond 12 tasks uses the last-12 window. Full context is valid to 20 tasks (length extrapolation is fine) and is invalid beyond 24 because ids are reused.
- **The bank's writes grow with experience.**
  - Per-task write rises from 0.009 to 0.022 of ‖W‖, and drift reaches 0.18–0.21 by 100 tasks.
  - The editor's task count reaches 100 against a training maximum of 12, so it extrapolates.
- **Negative transfer grows with the length of the old run** for all Multi models. After 100 old tasks, an unannounced switch costs the bank 12–16% early error. The Transformer, with its window, has no harm.
- **Insufficient experience against failure to use it.**
  - The readings (all 3 seeds required) put tree and sine in "failure to use experience".
  - The development kinds read "insufficient experience" only because the misspecified B_train has no gain to offer (section 1). That reading is uninformative.
  - relu is unreliable for the reason in section 1.

## 3. Pilot: does longer training lifetime help? (seed 0, exploratory)

Paired comparisons, post hoc: these measures were chosen after the U measure failed. They use the same 500 streams per kind for every arm, with bootstrap intervals over streams, averaged over n = 25, 50, 100.

| Comparison | Gain points (4-kind mean) | Absolute early error | Per kind |
|---|---|---|---|
| **L vs S** | +4.6 | −0.040 | L better on all 4 kinds, every interval excluding 0 (relu −0.061, sine −0.044, relu-wide −0.028, sine-two −0.028) |
| **Lc vs S** | −0.3 | −0.004 | mixed (relu better, sine worse) |
| **L vs Lc** | +4.9 | −0.037 | L better on 3 of 4 kinds; relu-wide borderline |
| **Llate vs L** | −1.4 | +0.011 | no better; sine and sine-two worse |

On tree, where the Bayes reference is valid, L's U at n = 25–100 is about 20 points above S's, with an interval of [13, 27].

L does not decline. Its gain is 26.7% at n = 100, against 17.0% for S and 23.4% for the 5k-step online mixture, which reaches early error 0.546 against L's 0.515.

**What this establishes, for one seed:**

1. **The benefit comes from uninterrupted runs of one family, not from a longer lifetime.** Lc has the same 480-example lifetime as L, the same examples and the same compute, but short family runs, and it gains nothing over S. L differs from Lc only in run length (training max 71 against 12) and gains about 0.04 early error at long n. The answer to request 1 of the Phase 5 approval: switching frequency, not total lifetime, accounts for the effect.
2. **L is not more aggressive. It writes less.**
   - L's per-task writes are 0.3–0.7× S's, falling to 0.3× in tasks 51–100.
   - Its drift at 100 tasks is 0.087 against 0.264.
   - Criterion 2 of the plan (writes at least 2× S's) fails in the opposite direction.
   - **The hypothesis that short training makes updates too conservative is not supported.** Under the short horizon, writes grow without control beyond the training range. The long-run arm learns smaller, steadier writes that keep helping.
   - Larger writes were treated as a diagnostic prediction, not as evidence of improvement (request 3), so this result is informative: better adaptation came with smaller writes.
3. **The late-weighted objective adds nothing.** Llate matches or trails L, and its advantage over S (−0.029 early error) is roughly what it inherits from L's stream distribution. Reweighting the loss toward late positions does not help on its own.
4. **Guardrails:**
   - **Early adaptation:** L trails S by 1.4–1.7 gain points at n = 4–12, within the plan's 2-point guardrail.
   - **Negative transfer is mixed.** Settled harm after 100 old tasks is much smaller for L (+0.052 against +0.130). Early unannounced harm is similar or slightly worse (27.0% against 24.9%).
   - **Stability:** no NaN, no state blow-up.
   - **Validation:** on Phase 4 60-example streams, L is slightly worse than S (0.504 against 0.490), as expected because S trains on exactly that distribution.

## 4. Supplementary diagnostics of the decline (evaluation only, not the selected branch)

These are the Branch 2 diagnostics, run only because Part 1 itself showed the bank's decline. No training was involved and they did not affect branch selection. Each intervention takes effect from task 25.

The table gives, for each checkpoint, the decline (peak gain minus gain at 100 tasks, 4-kind mean) and, in brackets, the gain at 100 tasks.

| Checkpoint | Base | Cap count inputs at training range | Freeze adapter writes | Freeze prior (μ, Σ) | No slot resets |
|---|---|---|---|---|---|
| Phase 4 bank, 3 seeds | 7.6 (12.1) | 6.0 (14.7) | 5.2 (14.8) | 9.5 (10.2) | 11.0 (8.6) |
| S | 4.8 (17.0) | 2.3 (22.9) | 2.2 (21.5) | 7.8 (14.0) | no-op (fix A) |
| L | −0.3 (26.7) | −3.3 (29.0) | −0.4 (26.1) | −1.1 (24.4) | no-op |

- **About half of S's decline comes from the editor extrapolating its count inputs and from accumulated adapter writes.** Either intervention alone recovers most of it, and early error at 100 tasks falls from 0.592 to 0.550–0.560. Less than half of the 20k bank's decline is explained, and freezing the adapter has the most variable effect across seeds (3.1–7.5).
- **Prior updates and slot resets are not the cause.** Freezing either makes the decline worse, so they carry useful adaptation.
- **L needs neither fix.** Capping or freezing barely changes L, consistent with L staying within its trained regime.
- **An unexpected side result:** capping, or freezing the prior, cuts L's and Lc's early harm after 100 old tasks sharply (27% to 12–14% for L; 21% to 5–6% for Lc). Their negative transfer runs through the count and prior state.
- **Comparison with the online mixture:** it keeps improving because its per-task writes stay small (0.0012–0.003 of ‖W‖) and fairly flat. That is the regime L also learned.

## 5. What remains uncertain

- **One seed per pilot.** Effects of 0.03–0.06 early error with tight bootstrap intervals over streams say nothing about seed-to-seed variance. The Phase 4 bank seeds differ by 2–3 gain points at 100 tasks.
- **5,000 steps, not 20,000.** The ordering may change with longer training.
- **Long-term credit assignment against data distribution is untested.** The truncated-gradient pilot (L-trunc) and the long-run fixed-feature bank control belonged to Branch 1 and were not run. The L-vs-Lc result is compatible with either explanation:
  - long runs make the state distribution match evaluation;
  - long runs supply long-range gradient signal.
- **Specificity is untested.** No long-run online mixture or fixed-feature bank, so I cannot say whether the gain is specific to the learned editor (plan criterion 4) or whether bank − bankfix grows (criterion 2).
- **Train/test match.** Evaluation streams are 100 tasks of one family. L simply trains on streams closer to that, so part of L's advantage may be distribution matching, not better self-modification. L is slightly worse on the short-stream validation.
- **The U-based criteria need a better reference.** Either fix the particle method on relu-type kinds, which are not converged, or move to absolute error and gain measures pre-registered as primary.

## 6. Recommendation

Do **not** launch the 35–45-hour grid as designed. Its primary measure (U) is unreliable on 3 of 5 kinds, and the main hypothesis (the short horizon suppresses larger self-modification) points the wrong way in the pilot.

Before any grid, I suggest these, in order:

1. Re-register the primary measure as the paired absolute early-error difference (and gain %) at n = 25, 50, 100, with U kept only on tree and sine.
2. Run seeds 1 and 2 of S, L and Lc (about 13 CPU h) to check the main finding (L better than Lc ≈ S) across seeds.
3. Run L-trunc and long-run fixed-feature bank and online-mixture controls (about 7 CPU h at 5k steps) to separate credit assignment, distribution matching and editor specificity.
4. Only then evaluate once on new confirmation families.

None of these has been started. They need your approval.

## Addendum (2026-12-23, after review): status of the original hypotheses

This document was written before the user's review, and its text above is unchanged. Recorded explicitly:

- **Original horizon hypothesis: not supported.** It said the short training horizon discourages latent self-modification. A longer lifetime with matched switching (Lc) gave no gain over S (−0.004 early error).
- **Original larger-write hypothesis: not supported.** The arm that adapted better (L) made per-task writes about 0.3–0.7× S's, with cumulative drift 0.087 against 0.264.
- What the pilot did show is single-seed and exploratory: uninterrupted same-family runs during training improved late adaptation by about 0.04 early error.

The follow-up is pre-registered in `research/rsi_phase5_controls_plan.md`:

- matched online-mixture and fixed-feature controls;
- a truncated-gradient arm;
- a causal test of drift;
- conditional replication.

## Addendum 2 (2026-12-23, independent review)

See `research/rsi_phase5_review.md`.

- **A training-only bug was confirmed** in `p4_model.Multi`: at a task boundary, the next task's zero-shot query was begun with the old task's family marker. It affects about 2% of the training loss weight; trained models are insensitive to it (≤ 0.00002 loss for banks); evaluation is unaffected. The results above stand as measured, with that caveat.
- **Correction to section 3, point 1:** "the benefit comes from uninterrupted runs of one family" is not isolated. L and Lc also differ in hazard persistence, task-length persistence, forced switches and within-family training depth. Only "not from a longer lifetime" is supported.

## Addendum 3 (2026-12-23 15:30, controls, seed 0)

The full results are in `research/rsi_phase5_review.md`, section 6. Rules from `research/rsi_phase5_controls_plan.md`, unchanged:

- **Rule 1:** met against the conventional online mixture (L − omL −0.056). Not met against the fixed-feature bank (L − fixL −0.015, 2/4 kinds).
- **Rule 3:** long-range credit assignment contributes (L − Ltrunc −0.084, an upper bound; see the caveat in the review).
- **Rule 4:** partial. Less drift helps S (44% of G at c = 1/3), but L is tuned to its own write size.
- **Rule 2:** replication is triggered for L, omL and S, and is awaiting approval.

All of this is single seed.

## Addendum 4 (2026-12-23 22:45, replication, seeds 1 and 2)

The full results are in `research/rsi_phase5_review.md`, section 7, and the numbers in `results/rsi/p5/controls_report.txt` and `cross_report.txt`. The decision rules are unchanged. The fixed-feature comparisons were added by the approval of 2026-12-23 and do not change any original criterion.

**Pre-registered**
- **Rule 2:** L − omL replicates: −0.056 / −0.032 / −0.048 on seeds 0 / 1 / 2, with rule 1 met on every seed. L − S also replicates: −0.040 / −0.073 / −0.073.

**Additional**
- **L − fixL does not replicate:** −0.015 / −0.004 / −0.010. The seed-1 interval includes 0, and rule 1 is not met on any seed.
- **fixL − omL replicates:** −0.041 / −0.029 / −0.038.
- **fixL − fixS replicates:** −0.026 / −0.064 / −0.057.
- **S − fixS is about 0 on every seed.**

**Cross-family**
- Positive transfer: none on any seed or arm.
- L and fixL lasting harm are equal: the difference is within ±0.013 on every seed.

**Attribution (my reading)**
- Most of the gain comes from the training distribution (long lifetimes) and the learned statistical updates on fixed features.
- The writable adapters add at most about 0.01.
- There is no evidence of a learned change to the learning mechanism beyond that.
