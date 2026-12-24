# Phase 6 proposal: lifetime-level structure so that a learner can improve its own learning algorithm (draft, 2026-12-23)

**Status: proposal only. Nothing in it has been trained or started.** The seed 1–2 replication of Phase 5 (`p5_jobs_rep.txt`) is still
running, and Phase 5 stops after it as agreed. Every training run below needs your approval.

**Goal (set 2026-12-23).** A neural network that improves its own learning algorithm during its lifetime, so that the improved algorithm
learns previously unseen problems better, with no external gradient updates.

## 1. Why Phases 1–5 could not reach it, by construction

**Observed.** In every phase, every model got worse on a new family after unrelated experience:

- Phase 1: one example on a new family left all 4-layer networks with 1.5–2.4 times the fresh error.
- Phase 5: paired P48 − P0 is above 0 for all 18 models tested (`results/rsi/p5/cross_report.txt`).

**Why.** In the training and evaluation streams (`p4_tasks.py`):

- families are drawn independently of one another;
- the noise level is fixed;
- every kind is rescaled so that E[y²] = 4.

So, given the new family's own examples, earlier families carry **no information** about it. Even a Bayes-optimal learner gains nothing
from them. The only "learning-algorithm improvement" these streams can reward happens within a family, and that is what we kept finding
(claim A in `rsi_phase5_review.md`).

Positive cross-family transfer requires that the **lifetime** have latent structure that every family in it shares, redrawn between
lifetimes. Inferring that structure from earlier, unrelated families changes **how** the learner should learn a new family (its
inductive bias, the input metric it uses, how much it shrinks), not **what** that family is. This is the measurable form of "improving
its own learning algorithm" on unseen problems.

## 2. Sizing (computed, no network training): `experiments/rsi/p6_size.py`, `results/rsi/p6/size.txt`

The reference is a Bayes learner on a new family, comparing two cases:

- **fresh:** marginalises over the lifetime prior;
- **tuned:** knows the lifetime's latent, the limit of inferring it from many earlier families.

The gain is fresh − tuned error, divided by signal power. Early error is the mean over n = 1–3 examples.

**Noise and scale worlds** (the lifetime draws σ and the signal scale; told-feature Bayesian linear regression, k features): **small**.

| World | k = 4 | k = 8 |
|---|---|---|
| Noise only | 3.3% | 0.5% |
| Scale only | 0.2% | 0.0% |
| Both | 13.5% (+0.095) | 4.6% |

**Subspace world** (every family in a lifetime depends on x only through Uᵀx; U is D × r, D = 4, redrawn per lifetime; GP reference with
its lengthscale averaged by evidence): **large**, and for function classes the learner never saw. Error at n = 1, 2, 3, 5, 10:

| r | New family | Fresh | Tuned | Early gain |
|---|---|---|---|---|
| 1 | tanh units | 0.83, 0.72, 0.63, 0.46, 0.18 | 0.71, 0.38, 0.22, 0.10, 0.04 | +0.29 (40%) |
| 1 | sine | 1.05, 1.06, 1.05, 1.03, 0.95 | 1.25, 1.03, 0.74, 0.42, 0.17 | +0.04 (large from n = 3) |
| 1 | quadratic | 1.03, 1.02, 1.00, 0.99, 0.87 | 1.07, 0.92, 0.78, 0.61, 0.41 | +0.10 |
| 2 | tanh units | 0.93, 0.84, 0.76, 0.59, 0.27 | 0.89, 0.71, 0.53, 0.30, 0.11 | +0.13 (16%) |

The available gain is 3 to 7 times the largest Phase 5 effect (0.04–0.06). It appears on new function classes because what transfers is
the input metric, not any family's shape. For sine and quadratic families the gain appears from n = 3 to 10 rather than at n = 1, so the
primary metric should include n = 5 and 10 (see section 4).

## 3. Proposed design (no architecture change)

**Data: world streams.** The Phase 5 L streams (480 examples per lifetime, hazard switches) are kept, with one change: each lifetime draws
a subspace U (r ∈ {1, 2}, D = 4), and every family in it is built with its input directions inside U. That means:

- relu and tanh unit weights W ← W UUᵀ;
- sine directions u ← UUᵀu;
- line and plane weights projected the same way;
- trees replaced by oblique trees with split directions in U.

Optional second latent: the noise level σ_w.

**Unseen problems.** These are function classes never used in training, each built inside a **fresh** U of the same prior:

- tanh units;
- quadratic forms;
- sine-two;
- the Phase 4 development kinds, adapted to the subspace prior.

The final kinds stay untouched, as before.

**No external gradient updates.** At test time every model is frozen, exactly as in Phases 1–5. All improvement comes from the model's
own state: slots, adapter writes, allocation.

**Models.** Phase 5 arms, unchanged, all at 480 examples, 5k steps, 28.8 M examples, seed 0 pilot:

- L (learned bank);
- fixL (fixed features);
- omL (conventional mixture);
- optionally the Phase 4 Transformer.

The Phase 5 prediction worth testing is that **writable representations should finally matter**: re-representing the inputs (the adapter
writes) is exactly what a subspace world rewards, and frozen features cannot do it.

**Reference.** The section 2 GP (fresh against tuned), run on the same evaluation streams. It gives the ceiling of the available transfer.

## 4. Measures and pre-registered rules (to be fixed before any run)

- **Primary: paired cross-family transfer on unseen classes.** This is the `p5_cross.py` protocol, unchanged except for the streams: the
  same target family, target tasks and probe, with only the unrelated prior experience (P = 0, 12, 48 tasks from other families of the
  same world) differing. Early error at n = 1–3, reported with n = 5 and 10 alongside.
- **Rule S1 (positive transfer):** P48 − P0 ≤ −0.02, with the upper bound of its interval below 0, on at least 3 of 4 unseen classes.
- **Rule S2 (it is the world inference):** a **mismatched-world control** shows the prior P48 tasks from a different U. It must remove at
  least 50% of the S1 gain. Otherwise the gain is generic warm-up, not self-improvement.
- **Rule S3 (where it lives):** L − fixL on S1's transfer. Writable representations matter only if L − fixL ≤ −0.02 with the interval
  excluding 0.
- **Reported as fraction of the ceiling:** each model's gain divided by the GP's fresh − tuned gain.
- **Replication:** seeds 1–2 only after an S1 success, as in Phase 5.

## 5. Cost

- **Generator and tests:** code only (`p6_tasks.py`, unit tests against the reference: the GP gain must reproduce on generated streams).
- **Pilot:** 3–4 arms × about 2.5 CPU-hours = 8–10 CPU-hours, about 3–4 hours of wall time at 3 jobs.
- **Evaluations:** about 30 minutes.
- **Seeds 1–2, if S1 holds:** about 20 CPU-hours.

No ORCD or GPU.

## 6. Open questions for you

1. Approve writing `p6_tasks.py` and its tests (code only, no training).
2. Approve the seed 0 pilot of L, fixL and omL on subspace worlds (and the Transformer, optionally).
3. r = 1 only, or r ∈ {1, 2} mixed per lifetime. Mixed is harder, but the learner must then also infer r.
