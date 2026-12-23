# Latent RSI, Phase 4 plan: discovering strategies without the right structure

Written 2026-12-21, for approval. Nothing here has been built or run. Phase 3 results: `research/rsi_phase3_findings.md`.

## What Phase 3 leaves open

The split-memory editor fixed both Phase 2 failures, but the hand-coded Bayesian learner did about as well. Training only set a few
parameters, and the architecture's advantage disappeared on fresh families whose shape is not a Gaussian subspace (`axis-lines`,
`volume`). The architecture was handed the right statistical structure: the families were Gaussian in a space it already had features
for.

**Phase 4 question:** when a family's shared structure is nonlinear, or not Gaussian, can the architecture *discover* a strategy for it
from experience, one that transfers to families it has not seen? Or does it only do well when we supply the structure?

Two steps, in order:
- **Step A (measure, no new design):** put nonlinear families into the same streams, and compare the Phase 3 architecture with a simple
  mixture-of-strategies baseline and the references.
- **Step B (only if Step A shows the gap it targets):** the bounded bank of independently writable strategy modules.

## Task families

From established function-learning benchmarks, with the Phase 2 stream structure (a family is a set of related tasks; a stream is a
sequence of short tasks; families switch, or are linked). Inputs stay 4-dimensional; tasks are scaled so a fresh learner's error
starts near 1, as before.

| Family kind | Source | Shared within a family | Varies per task |
|---|---|---|---|
| `relu` | 2-layer ReLU networks (Garg et al. 2022) | 3 hidden units: their weights W and biases | output weights a ~ N(0, I) |
| `tree` | decision trees (Garg et al. 2022) | depth-2 skeleton: which inputs are split, and at what thresholds | the 4 leaf values ~ N(0, 1) |
| `sine` | sinusoid regression (Finn et al. 2017; Devos and Dandi 2021, the "family = phase" toy) | direction u, frequency and phase of sin(u·x + phase) | amplitude, and a second amplitude on cos, as a 2-D task |
| `line`, `plane` | Phase 2 | (controls, for comparison with Phase 3) | |

**Held-out kinds:**

| Held out | What is new |
|---|---|
| `relu-wide` | 5 hidden units instead of 3 |
| `tree-deep` | depth-3 skeletons |
| `sine-two` | a sum of two sinusoids with different directions |
| `mixture` | each task comes from one of two skeletons of the same kind (the nonlinear version of `two-lines`) |

Task length: 5 examples per short task, and 10 for the probe task (nonlinear tasks need more than the linear 3 and 6).

**What the information allows.** A full Bayesian ideal learner over these kinds is not feasible. Two references take its place:
- **Told the family:** a learner given the family's shared structure (W, the skeleton, or u and the phase), doing exact Bayesian
  regression on the resulting features. This is exact for every kind above, and for `mixture` it is a two-hypothesis Bayesian mixture.
- **Fresh:** the best learner with no family information: our model's fresh state, plus a tuned kernel ridge regression and a small
  MLP fitted by gradient steps.

A family counts as testable only if *told the family* beats *fresh* by at least 5% of fresh early error. A network's shortfall from
*told the family* counts as an adaptation failure only in testable families. (Phase 2's "training-kinds ideal" has no exact analogue;
this is a looser ceiling, and it is said wherever it is used.)

## Step A: what the current architecture can discover

Models, all trained on the same nonlinear-plus-linear `switch` streams, 20,000 steps, 3 seeds, learning rate from the same 3-value grid:

| Code | Model | Is it given the structure? |
|---|---|---|
| P3 | Phase 3 split-memory editor, unchanged | No. A Gaussian prior on fixed backbone features can only partly represent a nonlinear family |
| MoS | **Mixture of strategies** (below) | No. Its strategies are learned in meta-training, then fixed |
| TF | Phase 2 Transformer (4 layers, 64 wide) | No. The generic sequence learner |
| B6 | hand-coded Gaussian empirical Bayes | Given the wrong structure on purpose (Gaussian on raw inputs) |
| Told / Fresh | references | Told: yes. Fresh: nothing |

**MoS, the simple mixture-of-strategies baseline.** K = 4 strategy modules, each a learned low-rank feature adapter on the frozen
backbone, plus its own prior covariance. They are trained in meta-training and frozen at test. Within a lifetime, a task's prediction
is the evidence-weighted mixture of the K + 1 learners (K modules plus fresh), as Phase 3's gate does with 2. A family-level memory
carries the module weights across tasks of a family, and it resets on switch evidence. The modules themselves are never rewritten.
This is "select from a fixed library": a fixed-K version of Jerfel et al.'s mixture of task priors.

**What Step A measures:** entry check, harm after a switch, gain after 12 tasks, and late gain as a share of *told the family*'s, on
training and held-out kinds. Also the matched probe, and the **editor swap on identical fresh targets**: the same frozen set of fresh
target tasks, scored with fresh against experienced strategy memory. P3 and MoS both allow the exact swap; TF gets the matched probe.

**Step A readings, fixed before training:**

| Result | Reading | Next |
|---|---|---|
| P3 within 2 points of B6 on held-out nonlinear kinds | the architecture still relies on structure it is given | Step B is motivated |
| MoS beats P3 on held-out kinds, in all seeds | selecting among learned strategies beats one adapted Gaussian | Step B must beat MoS, not P3 |
| P3 or MoS reaches 50% of *told the family*'s late gain on held-out kinds | strategies do transfer without supplied structure | report; Step B only if a clear gap remains (`mixture`) |
| No testable held-out kind | the benchmark cannot answer the question | stop and redesign the families |

**Step B runs automatically only if** both of these hold on at least two testable held-out kinds, in all 3 seeds: the best of
P3 and MoS reaches less than 50% of *told the family*'s late gain, **and** *told the family* minus that best model is at least 10% of
fresh early error. Otherwise I stop and report.

## Step B: a bounded bank of independently writable strategy modules

Your original idea, made minimal. The knowledge memory stays as in Phase 3. The strategy memory becomes a **bank of M = 4 slots**:

| Per slot j | What it holds | Size |
|---|---|---|
| feature adapter | a rank-2 change to the backbone's hidden layer, so slot j has its own nonlinear features phi_j(x) | about 136 floats |
| prior | prior covariance of the readout in those features (as Phase 3) | 32 × 32 |
| bookkeeping | count n_j, last use | 2 |

**Within a task:** M + 1 learners run side by side (one per slot, plus fresh), as Phase 3 ran two. The prediction is their
evidence-weighted mixture. The responsibilities r_j are the posterior weights at task end.

**Writes, which are what is new:**
1. **Independent:** at task end, slot j is updated only in proportion to r_j: its prior (with a self-set rate, as in Phase 3) and its
   feature adapter (a low-rank write computed by a learned editor network from the task's residuals, scaled by r_j). A slot that did not
   explain the task does not change.
2. **Allocation:** if the fresh learner explains the task best (r_fresh above a learned threshold), the least-used slot is cleared and
   written from this task. The bank stays bounded: M slots, oldest evicted.
3. **Self-modification:** the editor writes the slots, and the slots decide how the next task's knowledge is written, as in Phase 3. A
   slot's feature adapter changes the learner's representation, not only its prior.

**How this targets Phase 3's limits** (arguments, not guarantees):
- **Mixtures:** a mixture prior sum_j pi_j p_j represents `two-lines`, `axis-lines` and `mixture` families exactly. One Gaussian
  cannot. Its best fit to two lines is a plane, which needs two examples where the mixture needs one, because the first example already
  says which line.
- **No leakage:** slot k changes by r_k times its update, so a family it does not explain leaves it alone. Phase 3's slow store averaged
  over every task, which is why it cost `plane` 18 points.
- **Nonlinear structure:** a Gaussian on fixed features can only express a family whose functions lie near a low-dimensional subspace
  of the backbone's features. A writable feature adapter lets a slot represent relu(Wx) or sin(u·x + phase) features that the backbone
  lacks.
- **Transfer:** a slot learned on one family can be reused, by responsibility, on a later family with the same structure, including a
  held-out family that shares part of it (`relu-wide`, `mixture`).

**Editor swap, kept and sharpened:** on identical fresh targets, swap the whole bank (experienced against fresh), then **one slot at a
time**. If the strategy is modular, the gain on a family should sit in the slot responsible for it, and swapping an unrelated slot
should change nothing.

**Step B comparisons** (3 seeds each, same budget):

| Model | Tests |
|---|---|
| Bank, full | |
| Bank, M = 1 | is it the bank, or only the writable features? |
| Bank, features not writable (a mixture of covariances on fixed features) | is it the writable features, or only the mixture? |
| MoS (from Step A) | does writing during a lifetime beat selecting from a fixed library? |
| P3, B6, TF, references (from Step A) | |

**Step B succeeds only if,** in all 3 seeds: the entry check passes; there is no harm after a switch (Phase 2 rule); late gain is
above 50% of *told the family*'s on at least two held-out kinds where Step A's best model was below; on those kinds it beats MoS and B6,
with intervals that do not overlap; **and** the per-slot swap puts at least half of the bank's strategy effect in one slot. The criteria
will be logged before any Step B training, as in Phase 3.

## Novelty

| Ingredient | Prior work |
|---|---|
| A mixture of task-cluster priors, chosen online, in meta-learning | Jerfel, Grant, Griffiths and Heller, NeurIPS 2019 (a Dirichlet process mixture of hierarchical Bayesian models): **the closest** |
| A library of neural modules recombined per task | Alet et al. 2018 (modular meta-learning); Chen et al., NeurIPS 2020 (modular meta-learning with shrinkage) |
| Modular continual learning with a probabilistic module search | PICLE (Valkov et al. 2023) |
| Changepoint-aware meta-learning | MOCA (Harrison et al. 2020) |
| Self-modifying memory | SRWM; Nested Learning / Hope |

What may be new: slots that are *written during a lifetime* by a learned editor, and that change the representation as well as the
prior, under a fixed bound; and the per-slot editor swap as evidence that the strategy is modular. Jerfel et al. is close enough that a
positive Step B result needs a direct comparison with their method, or at least a clear account of the difference, before any write-up.

## Runtime (estimates; Step A's first 200 steps will be timed, as before)

| Stage | Work | Runs | Elapsed, 5 jobs |
|---|---|---|---|
| A0 | Families, references (told and fresh), tests, timing, entry check of every model on the new kinds | none | about 2 h |
| A1 | P3, MoS, TF: 3 seeds × 20,000 steps, plus tuning for MoS; evaluation and swaps | 12 | 5 to 8 h |
| B, only if the rule above holds | bank, M = 1, features not writable: 3 seeds each, plus tuning; evaluation and swaps | 12 | 6 to 9 h |

The 4× longer streams and the M + 1 parallel learners make the cost per step uncertain. **Stop points:** a stage projects over 10 hours;
no held-out kind is testable; the references mislabel a hand-built learner. Laptop only by default, with at most 5 jobs and the same
heat and battery limits. The TITAN RTX could run Step B if timing shows it helps. I would time it first, and I would not use it without
your go-ahead.

## Limits accepted in advance

- 4-dimensional inputs and small networks; Garg et al.'s benchmarks use 20 dimensions and far larger models. These are the same
  function classes at toy scale, not a reproduction.
- *Told the family* is an upper reference, not a Bayesian ideal over kinds: it knows more than any learner could learn.
- A bank of 4 slots cannot hold more than 4 structures at once; streams with more families than that test eviction, not capacity.
