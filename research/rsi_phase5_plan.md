# Phase 5 plan: do the training horizon and objective discourage self-modification?

Status: **proposal, awaiting approval.** Nothing has been run, trained or redesigned.

## Hypothesis

The current objective and the short training horizon reward conservative updates. A model that changes its own adapters or strategy gets little chance to benefit from that change, so it learns not to change much.

## Why it is plausible: what the current training actually rewards

These points are read from the code (`p4_tasks.batch`, `p2_train.loss_of`):

- **Short streams.** A training stream is 60 examples. With tasks of 5 or 10 examples, that is 6–12 tasks, so the Phase 4 evaluation at 12 tasks sits at the very edge of anything seen in training.
- **Families change often.** Families switch with a per-task hazard of 0.05, 0.15 or 0.3, so many runs of one family last only a few tasks.
- **Even weighting.** The loss is the per-example squared error averaged over every position in the stream. Early tasks, where a write cannot yet have paid off, weigh as much as late ones.
- **Writes are small.** The fixed models change their adapters by at most about 1% of the backbone weight per task (Phase 4 diagnostics, section 2). That fits the hypothesis, but does not prove it.

## Part 1: diagnostic on existing checkpoints (no training)

### Models

All are the Phase 4 checkpoints at 20,000 steps, seeds 0, 1 and 2, with the original modes:

- `p4-bank`;
- `p4-bankfix`, the bank with adapters never written;
- `p4-om`, the conventional online mixture;
- `tf`, the Phase 2 Transformer retrained on the Phase 4 streams.

For reference only, I'd add the 5,000-step seed-0 `bankAI` and `omAI`, which have the fixes but aren't matched to the rest.

That makes 12 main checkpoints plus 2 reference ones.

### Kinds and points

- **Kinds**, in priority order: relu and sine (training); relu-wide and sine-two (development). Also tree and mixture, so nothing gets cherry-picked. Final kinds are never used.
- **Points:** after n = 0, 1, 4, 8, 12, 25, 50 and 100 tasks of 5 examples from one family, then a 10-example probe task.
- **Streams:** 500 per kind, with new fixed test seeds. This is a new test set, so the numbers at n ≤ 12 aren't the Phase 4 set's.

### Measurements at each n

1. **Adaptation:** early error (1–3 probe examples) and settled error (10 examples). Gain as % of the model's own fresh error. Share of the told gap closed.
2. **Slots** (Multi models): slot use, effective number of slots, allocation and reset rate, slot lifetimes.
3. **Representation change:**
   - the in-place ‖Δ(A Bᵀ)‖ / ‖W‖ per task;
   - the cumulative drift ‖(A Bᵀ)ₙ − (A Bᵀ)₀‖;
   - the RMS feature change on 256 fixed inputs;
   - for the Transformer, the change in a fixed probe's hidden representation.
4. **Negative transfer:** switch to a new family after n_old = 4, 12, 50 or 100 tasks of an old one, announced and unannounced, measuring early and settled harm. This tests whether experience, once accumulated, becomes harder to leave behind.

### Item 3: separating lack of experience from failing to use it

The key is a learner with **matched meta-training knowledge**, measured on the same streams.

- **B(n): the Bayes-optimal learner under the training distribution.** Its prior over family structure S is exactly the generator that meta-training sampled from: a mixture over the 5 training kinds and their parameters.
  - The task weights a have a closed-form integral (exact Bayesian linear regression given S).
  - The posterior over S is computed by sequential Monte Carlo with MCMC rejuvenation: 4,096 particles per stream, plus a convergence check at 16,384 on a subset.
  - For depth-2 trees it uses exact enumeration (`tree_bma` already exists).
  - B(n) is the best that any learner knowing what perfect meta-training would teach can do with n tasks. It is an information-theoretic reference, not one algorithm.
- **B_kind(n), for development kinds.** No amount of meta-training knowledge covers these kinds exactly. So I'd report the same estimator with the true kind's generator as an upper bound, labelled as knowing more than meta-training provides.
- **W(n): warm-started fit.** This is the Phase 4 maximum-evidence slot fit, but started from the trained bank's own learned initial slot, prior and backbone rather than from scratch. It has the bank's knowledge but a generic optimiser. It separates the knowledge the bank holds from the update rule it learned.

With these, define:

- **Available gain:** fresh − B(n).
- **Used share:** U(n) = (fresh − model(n)) / (fresh − B(n)).

The verdicts for each model, kind and n (fixed now, before any data is seen):

| Reading | Rule |
|---|---|
| **Insufficient experience** | The available gain is under 5% of fresh error. No learner could do much at this n. |
| **Failure to use experience** | The available gain is at least 10% of fresh error and U(n) is under 50%. |
| **Plateau** | U(n) falls from n = 12 to n = 100 by at least 10 points, while B(n) keeps improving. The model stops absorbing information it could use. |
| **Mechanism, not knowledge** | W(n) is at least 10 points above the bank's U(n). The bank holds the knowledge but its update rule doesn't use it. |

Intervals are bootstrap 95% over streams and pooled over the 3 seeds. A reading counts only if 3 of 3 seeds agree in sign.

### Item 5: checking that the long-horizon evaluations are valid

These are run first, and any model or point that fails is reported as invalid, never silently kept.

1. **Task IDs.** There are only 24 one-hot task IDs per stream, so beyond 24 tasks they must repeat. I'd reuse them cyclically, so no two adjacent tasks share an ID.
   - Multi models read the IDs only to detect task boundaries and whether a query belongs to the current task (`p4_model.py:256`, `:266`). The test: at n ≤ 12, the cyclic and the original ID assignments must give identical outputs, and at n = 24 versus 25 there must be no jump.
2. **Transformer.**
   - With 24 IDs, a reused ID would merge two different tasks in attention, so the full context is invalid beyond 24 tasks.
   - It was trained on at most 60 demos with no position embedding. So n = 13–24 (65–120 demos) is length extrapolation, and I'd flag it as such.
   - For n ≥ 25, I'd report only **tf-window**: the Transformer given its last 12 tasks (60 demos, its training length) with fresh IDs. That is an evaluation protocol, not a change to the model. By construction it can use at most 12 tasks of experience, so the Transformer's long-horizon numbers bound what a model with its training context can do, not what it would learn.
   - Check: at n ≤ 12, tf-window must equal tf.
3. **Extrapolation of the Multi state.**
   - The editor networks take the counts n and N as inputs (`ctx`, `p4_model.py:120`). In training, N was at most 12.
   - I'd log the range of every state input at each n against its training range, and check for NaN and for positive-definite slot covariances (smallest eigenvalue).
   - Points where an input is more than 2× outside its training range get flagged as extrapolation, so they aren't read as learning failures.
4. **Regression test.** The new evaluation code at n ∈ {0, 1, 2, 4, 8, 12}, run on the Phase 4 test set, must reproduce the existing `eval.pt` numbers exactly.

### Runtime for Part 1 (laptop CPU, about 6 parallel jobs)

| Piece | Estimate |
|---|---|
| Code and validity checks | About 1 h of my work, plus about 15 min of runs |
| 14 model evaluations to 100 tasks, with switches | About 15–30 min each for the Multi models and 30–60 min for the Transformer: **about 1.5 h wall** |
| Bayes reference B(n) and B_kind(n), 6 kinds × 8 points × 500 streams | **About 1.5–2 h wall** on 4 cores |
| Warm-started fit W(n), 4 kinds × 8 points | **About 45 min wall** |
| **Total** | **About 3–4 h wall**, then the report, then a stop for approval |

## Part 2: proposed controlled experiment (after Part 1, only with approval)

**Base model: `bankAI`,** the bank with both fixes retained. No architecture change.

### Arms

The arms vary only in how training streams are cut and how gradients flow. Each runs for 20,000 steps, with seeds 0, 1 and 2.

| Arm | Training stream | Gradient | What it isolates |
|---|---|---|---|
| S: short | 60 examples, about 6–12 tasks (current) | Full backpropagation through the stream | Baseline |
| L: long | 480 examples, about 48–96 tasks | Full backpropagation through the stream | The hypothesis: writes can pay off far later |
| L-trunc: long, truncated | 480 examples | Gradient stopped every 60 examples; state carried forward | Seeing long lifetimes, without credit for long-term payoff |
| L-late: long, late-weighted | 480 examples | Full; loss weighted towards later tasks, with the same total weight | Objective change only (the second half of the hypothesis) |

**Controls**, run under S and L only:

- **`bankfixAI`**, the fixed-feature bank: does any gain need self-modification?
- **`omAI`**, the conventional mixture: is any gain specific to the learned editor?

### What is matched across arms

- **Observations.** Batch size is divided by 8 in the long arms, so every arm sees the same number of training examples per step and in total.
- **Memory.** Activation memory is proportional to batch × stream length, so it is about equal across arms.
- **Compute.** It isn't perfectly equal: sequential steps are 8 times longer with smaller batches. CPU seconds are logged per arm, and if the long arms use over 1.5 times the short arm's compute, the short arm also gets an extra run with steps extended to equal CPU time.
- **Per-task statistics.** Hazards, task lengths and the mix of kinds per task are identical; only the stream length changes. With the same hazards, long arms naturally contain long same-family runs (a hazard of 0.05 gives a mean of 20 tasks). Each arm's run-length distribution is reported.
- **Learning rate.** Each family keeps its Phase 4 tuned rate. There is no retuning per arm, because retuning would confound the comparison.

### Evaluation

The Part 1 protocol at n up to 100, on training and development kinds, against the same B(n) and W(n).

### Success criteria (fixed before any training)

The primary measure is the used share U(n) on relu, sine, relu-wide and sine-two at n = 25, 50 and 100, comparing L with S.

1. **Primary.** L − S is at least +10 points of U(n), averaged over those kinds and points, with the 95% interval above 0 and 3 of 3 seeds positive.
2. **Mechanism: is it self-modification?** In L, each of the following is at least 2 times its value in S:
   - the per-task ‖Δ(A Bᵀ)‖ / ‖W‖;
   - the cumulative drift;
   - the feature change on the fixed inputs.

   And the bank's advantage over the fixed-feature bank (bank − bankfix, in U) is larger in L than in S by at least 5 points. If U rises but bank − bankfix doesn't, the gain is not latent self-modification.
3. **Horizon or objective.**
   - L clearly above L-trunc (at least 5 points of U) means long-horizon credit assignment matters.
   - L-trunc close to L means the data and state distribution explains the effect.
   - L-late clearly above L means the objective's weighting matters on its own.
4. **Specificity.** If `omAI` improves from S to L by as much as the bank does, the effect is a generic benefit of long streams, not specific to a learned editor.
5. **Guardrails**, each of which must hold for a claim:
   - L is no worse than S at n ≤ 12 by more than 2 points of gain;
   - unannounced settled harm after switches is no more than S's + 0.01;
   - no NaN and no state blow-up.
6. **The hypothesis is rejected if** L shows neither larger writes (criterion 2) nor a higher used share (criterion 1).

### Confirmation

The five Phase 4 final kinds stay untouched for tuning. A new set of independent families will be written and frozen before Part 2 training starts, for example:

- a 4-unit softplus network;
- a sum of three sines;
- an axis-aligned depth-2 tree with thresholds;
- a quadratic form of rank 2.

Each gets its own generator seed and is never inspected or evaluated until the winning arm is chosen on development kinds. It is then run once.

### Runtime for Part 2

From Phase 4, 20,000 steps cost 4.9 CPU h for the bank, 3.6 for the fixed-feature bank and 4.6 for OM.

| | Runs | CPU h per run | CPU h |
|---|---|---|---|
| bankAI S, L, L-trunc, L-late | 12 | 5 (S); about 7–15 for the long arms (smaller batches parallelise worse) | about 100–140 |
| bankfixAI S, L | 6 | about 4–11 | about 45 |
| omAI S, L | 6 | about 5–14 | about 55 |
| Evaluation to 100 tasks | 24 | about 0.5 | about 12 |
| **Total** | | | **about 210–250 CPU h, about 35–45 h wall at 6 jobs** |

**Pilot first.** Train one 5,000-step bankAI L run on seed 0, compared with the existing 5,000-step bankAI S on seed 0. That takes about 2–5 h wall. It measures the real CPU cost of the long arms and checks that long-stream training is stable, before the full grid is committed.

If the full grid is too slow on the laptop, there are two cheaper options:
- 10,000 steps per run, which roughly halves the cost;
- dropping L-late to a second stage.

Either one should be agreed before anything starts.

## Not done without approval

- No architecture change.
- No training beyond the Part 1 evaluations.
- No use of the final kinds.
- No GPU or ORCD.
