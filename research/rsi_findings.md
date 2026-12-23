# Latent self-improvement, Phase 1 and 1b findings

2026-12-19. Plan and change log: [rsi_plan.md](rsi_plan.md). Paper notes: [rsi_papers.md](rsi_papers.md).

## Short answer

**Small networks, including one with fixed memory, can learn to adapt faster within a family of tasks. None of them became
a better learner in general: on a new family, experience left every network worse off than starting fresh.**

- **Fixed memory is not what stops it.** A 4-layer DeltaNet, whose memory does not grow, cut its error after one example by
  58% to 72% through better adaptation, in all 3 seeds. A 4-layer Transformer did so by 42% to 67%, also in all 3.
- **SRWM is unresolved.** It showed gains of 50% to 61%, but all 3 seeds failed the competence check set in advance, so by that
  rule they do not count.
- **The gain belongs to the family.** On a new family, one example left all nine 4-layer networks with 1.5 to 2.4 times the
  error of the same network starting fresh.
- **The small models did not gain.** 2-layer SRWM, DeltaNet and Transformer gained knowledge but not adaptation.
- **Three of the documented failures reproduce:** the Transformer on rescaled and skewed inputs, MAML's small gain from
  related tasks, and forgetting in self-modifying networks.
- **One published claim reproduces only in part.** MALTML beats MAML at the paper's step size, but not once MAML's step
  size is tuned.
- **The usual measure cannot answer our question.** It gives a learner that only gains knowledge the same score as one
  that only adapts better. The probe built here tells them apart.

The 4-layer results have 3 seeds each. The 2-layer six-task results still have one.

## What was run

| | Experiment | Training | Seeds |
|---|---|---|---|
| E0 | Official Garg et al. Transformer on its own test conditions | none | their one model, 1,280 prompts |
| E1 | The evaluation itself, on learners whose answer is known | none | 1,000 streams |
| E2 | Sine families: MAML, two readings of MALTML, ordinary pretraining | 70,000 steps | 3 |
| E3a | Two tasks in sequence, with and without a loss on the old task | 6,000 to 20,000 steps | 3 |
| E3b | Six related tasks in sequence, 2 layers (and the first 4-layer Transformer) | 10,000 to 15,000 steps | 1 |
| Phase 1b | The same, matched 4-layer comparison | 15,000 steps | 3 |

Errors are fractions of the size of a task: 0 is perfect and 1 is what predicting zero scores. The exception is E2,
which uses plain squared error as the paper does.

## E0: the ordinary Transformer reproduces, successes and failures

| Condition, 40 examples | Published | Mine |
|---|---|---|
| Normal | 0.0006 | 0.0006 |
| Inputs x3 | 0.58 | 0.59 |
| Inputs x1/3 | 0.30 | 0.32 |
| Function x3 | 0.028 | 0.030 |
| Skewed inputs (read from their saved metrics) | 0.13 | 0.11 |

With skewed inputs the error stays near 0.11 from 10 examples to 40, while least squares reaches zero.

One extension that is not in the paper: the function changes after 20 examples, with no signal. Twenty examples
later the Transformer's error is 2.2, worse than predicting zero. Least squares on all 40 examples gets 1.1, and on
the new examples only, 0. The model was never trained for this, so it shows a boundary, not a defect.

## E1: the evaluation separates knowledge from mechanism

*Target* means what the learner currently predicts. *Editor* means how it turns examples into a change.
Share of the fresh learner's error removed after 12 tasks, with 2 examples of a new task:

| Stream, learner | Usual measure | Swap (editor only) | Editor on a new family |
|---|---|---|---|
| shared centre, knowledge only | **+90%** | 0 | 0 |
| shared directions, editor only | **+89%** | **+89%** | -544% |
| any stream, step-size tuner | +11% | +11% | +11% |
| unrelated tasks, editor only | -22% | -22% | -21% |

- The usual measure gives the first two learners the same score. The swap tells them apart.
- Testing on a new family separates a generally better editor (the tuner) from one that has only memorised its
  family, which is far worse elsewhere.
- **The first version of the black-box probe failed my own pass rule** in one case. The cause and fix are in the
  plan's change log. After the fix it matches the swap exactly, but for these simple learners that is guaranteed by
  algebra. The independent check came from SRWM, and there the two
  disagree (see E3b).

## E2: MAML and MALTML on sine families

Mean squared error after 10 gradient steps on a new task, average of 3 seeds and 600 test families.
"Experience" is the meta-update on 5 related tasks.

| | No experience | After, paper's step size | After, tuned step size |
|---|---|---|---|
| Ordinary pretraining | 2.16 | 2.24 | 1.24 |
| MAML | 0.29 | 0.83 | **0.26** |
| MALTML, step averaged over tasks | 0.55 | 0.43 | 0.30 |
| MALTML, step summed over tasks | 1.10 | 1.04 | 0.63 |

First column: tuned step size for every method; for MAML and averaged MALTML the paper's is already the best. Second column:
averaged meta-step, except in the last row. Third column: meta-step size, number of steps (1, 5 or 20) and task step size
chosen on separate families.

**What reproduces.** MAML gains little from related tasks (0.29 to 0.26), and averaged MALTML gains more
(0.55 to 0.30). At the paper's step size MALTML is ahead after experience.

**What does not.** MALTML is not better overall. Its lead at the paper's setting exists because that step size makes
MAML *worse*. With a tuned step size, MAML after experience is at least as good, and MAML with no experience at all
(0.29) already matches MALTML with it (0.30).

**The published figure rests on one test task.** On that same task, my MAML's error after the meta-update ranges
from about 0.6 to 5.8 (10th to 90th percentile), depending only on which points were drawn. The published 2.87 is
inside that range, and so is nearly any other conclusion.

**The equation is ambiguous.** Equation 2 sums over the five tasks. Read literally, the meta-update makes MAML diverge and
MALTML trains poorly. Read as an average, the published behaviour appears. I assume the authors averaged.

**Knowledge or mechanism?** Both versions of each network start from the *same* leftover error, 10 steps, tuned:

| | Leftover error of | Editor before experience | Editor after |
|---|---|---|---|
| MAML | the fresh model | **0.29** | 0.63 |
| MAML | the experienced model | **0.22** | 0.26 |
| MALTML (averaged) | the fresh model | **0.55** | 0.73 |
| MALTML (averaged) | the experienced model | 0.40 | **0.30** |

For MAML, experience gives a better starting prediction and a *worse* editor. MALTML's editor does improve, but only for
the errors its own new starting point makes. It is worse on others. So that is specialisation, not general improvement.

## E3a: forgetting between two tasks

Two unrelated linear tasks, 6 examples each. The network sees which task an example belongs to. Mean [range] of 3 seeds.

| | First task, right after it | First task, after the second | Newest task after six |
|---|---|---|---|
| SRWM, no old-task loss | 0.20 [0.10, 0.39] | **1.95** [1.90, 2.01] | 0.81 |
| DeltaNet, no old-task loss | 0.13 [0.11, 0.14] | **1.93** [1.92, 1.93] | 0.93 |
| Transformer, no old-task loss | 0.11 [0.11, 0.12] | 0.13 [0.12, 0.14] | 0.18 |
| SRWM, with old-task loss | 0.07 [0.06, 0.07] | 0.09 [0.08, 0.11] | 1.00 |
| DeltaNet, with old-task loss | 0.12 [0.11, 0.12] | 0.15 [0.14, 0.15] | 1.19 |
| Transformer, with old-task loss | 0.08 [0.06, 0.10] | 0.09 [0.07, 0.11] | 0.12 |

- **The forgetting failure reproduces, and so does the paper's fix.** Without the old-task loss, both self-modifying
  networks end up worse than predicting zero on the first task. With it, they keep it.
- **So does the length failure.** Trained on two tasks, both fail to learn the sixth, even with the fix.
- **The Transformer has neither problem**, which I had not predicted. It keeps every example, so it has nothing to overwrite.
- Memory size is not the simple explanation at this length. After six tasks the Transformer holds about 4,600
  numbers, DeltaNet 2,048 and SRWM 6,656.
- SRWM needed 20,000 steps to learn a single task well; at 6,000 it looked broken.

## E3b: does experience improve adaptation?

Six tasks in a row from one family. On `subspace` streams the tasks share a hidden direction, so the starting prediction
cannot improve and only adaptation can. Error after **one example**:

| | Task 1 | Task 6 | Trained on |
|---|---|---|---|
| Best possible without using earlier tasks | 0.75 | 0.75 | |
| SRWM, 2 layers | 0.71 | 0.79 | mixed streams |
| DeltaNet, 2 layers | 0.71 | 0.73 | mixed streams |
| Transformer, 2 layers | 0.71 | 0.67 | mixed streams |
| Transformer, 2 layers | 0.71 | 0.68 | `subspace` only |
| **Transformer, 4 layers** | **0.71** | **0.25** | `subspace` only |
| Best possible once the family is known | 0.06 | 0.06 | |

**Knowledge does carry over.** On `mean` streams, the error before any example falls from about 1.03 to 0.17-0.19 by task 6
for all three 2-layer models trained on mixed streams. The best possible is 0.09.

**The 4-layer Transformer's gain is specific, and it arrives at once.**
- The probe gives the same gain as the raw error (0.45), as it should when no knowledge can be gained.
- On a new family, experience raises its error from 0.74 to 1.49. On unrelated tasks, from 0.73 to 1.34. This is the pattern
  of the "editor only" learner in E1: it memorised the family's direction, and did not become a better learner in general.
- Most of the gain comes after a single earlier task (0.71, then 0.33), followed by a slow drift to 0.25. That may be
  a limit of the task, not the network (see Phase 1b).

**Depth mattered, not only training.** With the same training streams and steps, 2 layers gained nothing.

**Two small gains on new families, with a catch.** By the plan's rule, the probe counts an improved editor on new `mean`
families for SRWM (+17% at one example) and the 2-layer Transformer trained on mixed streams (+7%). Split by target, both
are *worse* on a fresh learner's errors (-0.07 and -0.08) and better only on the errors of their own outdated starting
prediction (+0.26 and +0.15). So they became better at correcting themselves. Their actual error on those families is
still higher than a fresh learner's, by 0.47 and 0.33.

**The two measurements disagree on SRWM.** SRWM can be cut into weights that make the output (target) and weights that choose
the updates (editor). For `mean` streams with one example, swapping the experienced editor onto the original output
weights costs 0.54, while the probe says 0.02. On targets from later in the same run, they agree within 0.03. The likely
reason is that the parts change together, so the transplant makes a hybrid that training never produced.
**Use the probe for networks, and report each target separately.**

## Phase 1b: the matched 4-layer comparison

SRWM, DeltaNet and the Transformer, 4 layers, trained only on `subspace` streams for 15,000 steps, 3 seeds each. The rule was
written in the plan before any new result. The Transformer's seed 0 is the Phase 1 run.

Gain = the probe on the sixth task after one example, same family, as a share of the fresh network's error, with a 95%
interval over 600 test streams. Competence = error on the first task after 6 examples, which must be below 0.15.

| Network, seed | Competence | Error after one example, task 1 | Task 6 | Gain from better adaptation | By the rule |
|---|---|---|---|---|---|
| Transformer, 0 | 0.06 | 0.71 | 0.25 | 67% [57, 76] | learned |
| Transformer, 1 | 0.06 | 0.71 | 0.39 | 42% [35, 48] | learned |
| Transformer, 2 | 0.06 | 0.71 | 0.24 | 65% [55, 74] | learned |
| DeltaNet, 0 | 0.05 | 0.71 | 0.18 | 72% [62, 82] | learned |
| DeltaNet, 1 | 0.08 | 0.71 | 0.27 | 58% [48, 68] | learned |
| DeltaNet, 2 | 0.08 | 0.71 | 0.22 | 70% [60, 80] | learned |
| SRWM, 0 | **0.24** | 0.72 | 0.41 | 61% [52, 70] | undertrained |
| SRWM, 1 | **0.36** | 0.71 | 0.38 | 55% [46, 65] | undertrained |
| SRWM, 2 | **0.25** | 0.71 | 0.49 | 50% [42, 59] | undertrained |

- **The Phase 1 Transformer result was not luck**, though seed 1 gained clearly less.
- **A fixed memory is enough.** DeltaNet does it with 4,096 numbers. The Transformer holds about 7,700 after five tasks, and
  that grows with every example.
- **SRWM: the rule says no verdict, and the data lean towards yes.** The check was meant to stop an undertrained network from
  counting as a failure. SRWM instead shows a gain, positive for every target in every seed, and its actual error falls too. I kept
  the rule as written. Its starting prediction also gets worse with experience (0.93 to 1.06-1.32 before any example).
- **Most of the gain still comes after one earlier task** (average of seeds: DeltaNet 0.71, 0.31, then down to 0.22; Transformer 0.71,
  0.40, then down to 0.29). This does not show a limit of the networks: one task has 6 examples for 4 unknowns, so it nearly gives
  away the family's direction, and an ideal learner should level off early too. Phase 2 tests this properly.

**On a new family, experience hurts all nine networks.** Error on a new family, range over seeds:

| | One example: fresh | One example: experienced | Six examples: fresh | Six examples: experienced |
|---|---|---|---|---|
| Transformer | 0.74 | 1.08 to 1.49 | 0.05 to 0.06 | 0.15 to 0.34 |
| DeltaNet | 0.74 | 1.43 to 1.74 | 0.05 to 0.09 | 0.87 to 1.39 |
| SRWM | 0.74 to 0.75 | 1.19 to 1.28 | 0.25 to 0.39 | 0.61 to 0.77 |

The probe is negative in every case too. One difference was not predicted, so treat it as a lead and not a finding: with six
examples the Transformer recovers much of the way, while DeltaNet stays close to predicting zero or worse. It seems unable to drop
the old family's direction. These networks only ever trained on streams that stay in one family, so nothing taught them to switch.

**Not settled here:** whether depth or training streams made the difference for DeltaNet. Its 2-layer run used mixed streams and the
4-layer runs used `subspace` only. Only the Transformer has the matched 2-layer run.

## Costs

No GPU was used. Phase 1b took 1 h 50 min on the laptop, five jobs at a time (7.3 CPU-hours). Each job ran on one CPU thread of an M5 laptop, with roughly 0.3 to 0.5 GB of memory. Seconds per 1,000
steps, measured with no other job of mine running:

| | Two tasks | Six tasks |
|---|---|---|
| SRWM, 2 layers | 38 | 104 |
| DeltaNet, 2 layers | 29 | 81 |
| Transformer, 2 layers | 20 | 60 |

MAML takes 2.3 and MALTML 4.1, so 70,000 steps take 3 to 5 minutes. E0 took 29 seconds. For comparison, the original
Transformer took 7 hours on an RTX 3090, and the ACL paper's longest run took a day on one GPU. The training times stored
in the result files are longer, because jobs shared the laptop with each other and with other work.

## Limits on these results

- **Not a reproduction of the SRWM and ACL papers' numbers.** Those use images and a CUDA GPU. I tested whether the same
  failure appears with functions, using a CPU port of SRWM that matches the authors' reference loop for
  outputs and gradients.
- **DeltaNet was written from their layer code** and tested for consistency, not against their kernel.
- Missing details I had to choose for E2: the size of MAML's batch (70 tasks, to match MALTML's data per step),
  and the number of points in the final loss (5).
- Step sizes were tuned at test time on separate families. Training settings were not tuned for MAML or MALTML.
- The networks are tiny (about 70,000 weights) and the functions are simple. Nothing here speaks to large models.
- **The 2-layer E3b results are one seed per model.** The intervals in Phase 1b cover test streams, not training luck; the 3 seeds
  are the only guide to that.
- The 4-layer networks were not trained on mixed streams.
- Equal steps is not equal training: SRWM has fewer weights (98,000, against 135,000 and 134,000) and learned more slowly.
- The probe assumes a network reacts to the leftover error the same way wherever its starting prediction is. That is exact
  for E1 and E2. For the networks in E3 it is an assumption.

## Next step

The first question, whether a fixed-memory learner can learn to adapt faster at all, is answered: yes, for DeltaNet. What remains is:

**Can any learner improve on families it has not seen?** So far none has, but none was trained to. The fair test is to train on
streams where the family changes, with many kinds of family, and test on kinds held out of training. The sign to look for is
a positive probe on *every* target together with lower actual error than a fresh learner. If networks trained this way still get
worse on new families, that is a gap worth designing for. If they do not, the training streams were the problem, not the architecture.

Optional: train SRWM for longer, to settle its verdict.

## Files

- Code: [experiments/rsi/](../experiments/rsi/). Tests: `test_rsi.py`. Exact package versions: `requirements.lock`.
- Results: [results/rsi/](../results/rsi/). Print the tables with `python3 experiments/rsi/report.py`.
- Re-run everything: `run_jobs.py` with `jobs_first.txt`, `jobs_second.txt`, `jobs_third.txt`, `jobs_fourth.txt` (Phase 1b). Finished jobs are skipped.
