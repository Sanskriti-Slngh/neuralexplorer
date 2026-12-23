# Latent RSI, Phase 3: the split-memory self-editor

2026-12-21. Proposal: `research/rsi_arch_plan.md`. Running log, every deviation and the criteria as fixed before training:
`research/rsi_phase3_log.md`. Raw output: `results/rsi/p3/report_main.txt` (all models), `summary_swap_fresh.txt` (swaps, fresh families),
`verdicts_main.json`. Figures: `results/rsi/p3/curves_stage1.png`, `curves_stage2.png`. Code: `experiments/rsi/p3_*.py`, `fwp.GDelta`.

## Short answer

**Stage 1 met all four pre-registered criteria**, so Stage 2 ran as planned. The architecture fixes both Phase 2 failures on these tasks.
Harm from an earlier family is gone, and in linked streams it keeps improving: 67 to 79% of the ideal's late gain, where every earlier
network got under 31%.

**But most of that is the structure, not learned self-improvement:**

| What it does | Shown by | Responsible part |
|---|---|---|
| No harm after a switch | L3 → L4: announced early harm 34% → 0.8% | **the evidence gate** |
| Keeps improving in linked streams | L4 → full: linked `ellipse` 56% → 78% of the ideal's late gain, `mix` 41% → 67% | **the slow (whole-stream) strategy store** |
| Strong within-family learning on `line` | B2 (no strategy memory) −2% → L2 77% | **a strategy memory used as the prior covariance** (Bayesian structure) |
| The rate falls as experience grows (the "1/n" argument) | learned only when the gate is present; L2 ≈ L3 | the self-set rate matters only **with** the gate |
| Keeping knowledge and strategy apart | the shared-memory variant does about as well | not a performance factor; it is what makes the exact editor swap possible |
| Learning | untrained: `line` 47%, linked `ellipse` 9%, early harm 21%; trained: 82%, 35%, 1%. All of it within the first 2,500 steps | **a handful of parameters, learned fast**: the write rates, the gate's prior, the editor's corrections |

So the split-memory editor works as a well-chosen inductive bias: hierarchical Bayesian regression with an evidence gate. Learning is
needed, but only to set a few parameters: the write-rate schedule, the gate's prior, and small corrections to the writes. It finds them
within 2,500 steps and then stops improving. A hand-coded learner that sets the same quantities by hand does about as well: better on
`plane` and `two-lines`, worse on `line` and in linked streams. The editor-swap tests show a genuine and measurable
change of mechanism with experience, including a small second-order effect: experience improves how the strategy itself is updated.
That effect comes from a learned write rate that falls with the task count, a textbook statistical schedule, not open-ended
self-improvement. On families no model has seen, the architecture never hurts after a switch, but does not learn better than the
Phase 2 Transformer within those families.

No architectural redesign was made.

## What was built (deviations from the proposal in the log, items 1-7)

- **Frozen backbone:** phi(x) = [x, tanh(Wx + b)] (32 features), pretrained only on single unrelated tasks. Fresh error after 6 examples
  is 0.008 to 0.010.
- **Knowledge memory:** the task's rank-1 adapter v and the family mean mu (32 floats each), written by recursive least squares in feature
  space, plus learned corrections from the editor network.
- **Strategy memory:** the current family's prior covariance (fast), the whole stream's (slow), task counts, and a gate logit. Written by
  the editor at task ends, with rates the editor sets from the counts. **It has no path to a task's first prediction** (tested).
- **Evidence gate:** two learners inside each task ("same family", "new family"). It mixes them by their relative evidence, and resets the
  fast strategy, the mean and the count on a switch.
- **Size:** 14,467 trained weights against about 136,000 for each Phase 2 network; about 2,400 floats of lifetime state, against
  DeltaNet's 4,096.

## Stage 1 (20,000 steps, `switch`, 3 seeds): all four criteria met

| Criterion (fixed before training) | Result |
|---|---|
| 1. Entry check | fresh settled error 0.009 in every seed |
| 2. Harm solved, gain kept | every held-out kind "none" in every seed (announced early +0.9 to 1.0%, unannounced settled +0.000); gain kept 0.62 against the 0.44 reference |
| 3. Keeps improving | linked `ellipse` 78-79% of the ideal's late gain, linked `mix` 67% (intervals above 50%); `plane` unresolved (41-43%) |
| 4. Beats B2 and B4 | on both linked tests, every seed; not on harm (B2 also has zero harm) |

All models, after 12 tasks (seeds 0/1/2 where trained):

| Model | Harm, announced early / unannounced settled | `line` gain | `plane` gain | `two-lines` gain | linked `ellipse` gain |
|---|---|---|---|---|---|
| **Full model** | 1% / 0.000 | 82% | 20-21% | 26-27% | 35% |
| B2 fixed learned editor | 3.4% / 0.000 | −2% | −2% | −2% | −2% |
| B4 Gated DeltaNet | 2-6% / 0.005-0.016 | 9-17% | −2 to 1% | 0-5% | −2 to 1% |
| B6 hand-coded, nothing learned | 0% / 0.000 | 71% | 26% | 29% | 31% |
| B1 LoRA, reset each task | 0% / 0.000 | 0% | 0% | 0% | 0% |
| B1 LoRA, carried over | 46-63% / 0.27 | −33 to −50% | −33 to −49% | −31 to −46% | −34 to −50% |
| Phase 2 Transformer, 40k steps | 0.5-1.1% / 0.004-0.014 | 41-61% | 12-20% | 18-29% | 13-18% |
| Phase 2 DeltaNet, 40k steps | 5-6% / 0.063-0.065 | 56-59% | 12-14% | 22-25% | 12-14% |

Also from Stage 1:
- **Gated DeltaNet confirms the proposal's forgetting argument, but at a cost.** Its gate cuts DeltaNet's settled harm from 0.06 to
  0.005-0.016, but it barely learns within a family. A global gate alone is not enough.
- **Carried-over LoRA shows the raw problem.** A memory that keeps writing across families without structure is badly hurt (+0.27).
  The variant that restarts at announced switches fails the entry check in 2 of 3 seeds: its tuned step size is too small to fit a fresh
  task.
- **The hand-coded learner is the uncomfortable comparison.** With nothing learned, it beats the trained model on `plane` (late-gain
  share 77% against 41-43%), `two-lines` (80% vs 37%) and `ellipsoid` (late gain 16% vs 5%). It loses on `line` (71% vs 82%) and the linked
  tests (62% vs 78%, 53% vs 67%).
- **The full model's curves are almost flat from the first checkpoint (2,500 steps)** (`curves_stage1.png`). Its `plane` gain even falls
  slightly with training (21% → 18-20%). The untrained model is far worse (diagnostics below), so the learning happens before 2,500 steps.

## Stage 2: which components are responsible (3 seeds each, same rate and steps)

| Variant | Harm, announced early | Harm, unannounced settled | `line` | `plane` | `two-lines` | linked `ellipse` | `plane` late share | linked `ellipse` late share | linked `mix` late share |
|---|---|---|---|---|---|---|---|---|---|
| L1 = B2: fixed editor, no strategy memory | 3.4% | 0.000 | −2% | −2% | −2% | −2% | −4% | −3% | −2% |
| L2: + strategy memory, constant rate | 33% | 0.004 | 77% | 36% | 40% | 33% | 56% | 56% | 49% |
| L3: + rate set from the counts | 34% | 0.004 | 77% | 36% | 40% | 33% | 55% | 56% | 49% |
| L4: + evidence gate | 0.8% | 0.001 | 84% | 31% | 33% | 30% | 61% | 56% | 41% |
| L5 = full: + slow store | 1.0% | 0.000 | 82% | 21% | 26% | 35% | 42% | 78% | 67% |
| side: one shared memory | 0.6% | 0.001 | 82% | 28-29% | 31% | 34% | 58% | 74% | 64% |

Readings:
1. **The strategy memory is what makes within-family learning possible (L1 → L2).** Without it, nothing improves with experience
   except the family mean.
2. **Without the gate, the strategy memory is itself the source of negative transfer (L2, L3: 33% early harm).** With the gate, the
   harm disappears (L4). This is the proposal's account of negative transfer, borne out: a global, evidence-driven reset was needed.
3. **A rate that depends on the model's own history was learned only once the gate resets the count.** L3's learned rate is flat, and it
   matches L2 everywhere. In L4 and the full model, the rate falls with the count in every seed. Without resets, a count in switching
   streams carries no information, so a flat rate is optimal.
4. **The slow store buys linked-stream improvement at the cost of `plane` and `two-lines`.** In unlinked streams the slow store should be
   ignored, but its mixing weight is not driven fully to zero.
5. **Keeping knowledge and strategy separate does not change performance.** The shared variant is within a few points of the full
   model everywhere and keeps improving on both linked tests. The separation is what makes the exact swap below possible; it is not why
   the model works.

## Editor swaps (spare-time priority 1)

The knowledge memory comes from one lifetime and the strategy memory from another (`summary_swap_fresh.txt`). "Strategy effect" is the
early error removed by swapping a fresh strategy for an experienced one with the same knowledge: the Waiting-for-Gödel comparison on a
fixed target.

| Test | Strategy effect, full model | Knowledge effect | Second-order effect |
|---|---|---|---|
| `line` | 82% | −2% | 0.3% (interval includes 0) |
| `plane` | 22-24% | −2% | **8.6-9.0%** |
| `two-lines` (held out) | 32-34% | −2% | **4.3-4.6%** |
| `ellipsoid` (held out) | 12% | −2% | **4.3-4.7%** |
| `offset-line` (held out) | 32-39% | 32% | **4.9-5.2%** |
| `mean` | 2-47% (depends on K) | 38% | **4.5-4.6%** |
| linked `ellipse` | 37% | 0% | (not defined) |

- **Experience changes the mechanism, and the swap measures it exactly.** The improvement on `line`, `plane` and the held-out kinds sits
  entirely in the strategy memory; on `mean` and `offset-line` part of it is knowledge, as it should be.
- **Second-order effect:** after 8 tasks, resetting only the counts (the writer's state) and then learning 4 more tasks leaves the model
  4 to 9% of fresh early error worse than keeping them. So experience has improved how the strategy memory is updated. For L2 and L3
  (flat rates) the same test gives −0.6 to 0.8%. The effect is real but specific: it is the learned decreasing write rate, a known
  statistical schedule, not an open-ended improvement of the improver.

## Fresh families (spare-time priority 2)

Four kinds that no model or ideal learner has seen: a 3-dimensional subspace (`volume`), a plane off the origin (`offset-plane`), a
mixture of three lines (`three-lines`), and sparse tasks along coordinate axes (`axis-lines`). There is no ideal learner for these, so
models are only compared with each other.

| Model | `volume` | `offset-plane` | `three-lines` | `axis-lines` | Harm after a switch, unannounced settled |
|---|---|---|---|---|---|
| Full model | −6% | 37% | 7% | −11% | 0.000 |
| B2 fixed editor | −1% | 31% | −2% | −2% | 0.000 |
| B4 Gated DeltaNet | −2 to −5% | 17-25% | −4 to 1% | −4 to −8% | 0.005-0.017 |
| B6 hand-coded | −4% | 54% | 5% | −28% | 0.000 |
| Phase 2 Transformer, 40k | −1 to 2% | 27-31% | 9-15% | −6 to −9% | 0.004-0.017 |
| Phase 2 DeltaNet, 40k | −3% | 27% | 9-12% | −9 to −11% | 0.061-0.067 |

(Gain after 12 tasks, as a share of fresh early error.)

- **The harm result generalises.** The architecture is never hurt after a switch to a fresh kind, and DeltaNet and SRWM still are.
- **Within-family learning does not.** On `volume` and `axis-lines` every model gets *worse* with experience. The full model and the
  hand-coded learner are among the worst on `axis-lines`, where a single Gaussian prior is the wrong shape. The Phase 2 Transformer is the
  best on `three-lines`. On families outside the Gaussian-subspace pattern the architecture's advantage disappears.
- **Which part costs the fresh-family learning:** the ablations on the same fresh kinds (gain after 12 tasks, `volume` / `offset-plane` /
  `three-lines` / `axis-lines`) are L2 and L3 (no gate) 3-4 / 42 / 16-18 / −17 to −19%, L4 (gate) −2 / 37 / 13 / −13%, full (slow store)
  −6 / 37 / 7 / −11%, shared −2 / 38 / 11 / −11%. The variants without a gate learn best within a fresh family but carry 30 to 34% early harm
  after a switch. The gate trades a little within-family learning for safety; the slow store costs more on unlinked fresh kinds.
- **The second-order effect comes with the gate, not the slow store:** L4 shows it too (`plane` 8.3-8.4%, `two-lines` 5.0-5.2%), and L2
  and L3 do not. A count that a switch can reset is what makes a count-dependent write rate worth learning.

## Diagnostics: which learned parts matter

The trained full model (seed 0) was evaluated with one learned part replaced, without retraining. These were chosen before any result
(log).

| Model | Early harm | `line` | `plane` | `two-lines` | linked `ellipse` | `plane` late share | linked `ellipse` late share | linked `mix` late share |
|---|---|---|---|---|---|---|---|---|
| Trained full model | 1.0% | 82% | 21% | 26% | 35% | 43% | 78% | 67% |
| Untrained (pretrained backbone, editor at initialisation) | 20.9% | 47% | 9% | 16% | 9% | 23% | 23% | 18% |
| Write rates replaced by 1/(n+2) | 0.6% | 62% | 16% | 23% | 29% | 33% | 54% | 44% |
| Noise correction tau = 1 | 0.9% | 78% | 20% | 27% | 33% | 38% | 75% | 65% |
| Editor network's corrections off | 0.8% | 70% | 14% | 22% | 33% | 21% | 75% | 65% |
| All three replaced | 0.5% | 44% | 11% | 17% | 26% | 21% | 49% | 40% |

- **Training is what makes the structure work** (untrained against trained). It learns the gate's response to an announced switch
  (early harm 21% → 1%) and a much better write schedule.
- **The learned write rates beat the textbook 1/(n+2)** on every gain, most of all in linked streams (78% against 54% of the ideal's late
  gain). The learned rate falls with the count like 1/n, but stays about 1.6 to 2 times 1/(n+2) (0.84, 0.55, 0.28, 0.16 after 0, 1, 4 and
  11 tasks, against 0.50, 0.33, 0.17, 0.08), so it discounts old tasks somewhat faster than exact averaging.
- **The editor network's corrections matter within families** (`line` 82% → 70%, `plane` 21% → 14%), not in linked streams.
- **The noise correction barely matters.**
- With all three set by hand, the model falls well below B6, which uses the same hand settings on raw inputs. The hand settings fit
  exact Bayesian regression on x, not the learned 32-feature backbone, so learning is what adapts the parameters to the backbone.

## What this means

1. **Both Phase 2 failures can be removed by structure.** An evidence-gated reset removes negative transfer; a strategy memory acting
   as a prior covariance, with a slow stream-level store, keeps improving where every earlier network stopped. That is a positive,
   reproducible result on these tasks.
2. **This is not yet evidence of open-ended learned recursive self-improvement.** Training is necessary, but it sets a handful of
   parameters within 2,500 steps and then stops. A hand-coded Bayesian learner with the same structure does about as well. The measurable
   "improvement of the improver" is a learned, decreasing write rate.
3. **The separation of knowledge from strategy is valuable as an instrument, not as a performance factor.** It made the exact editor
   swap possible, which showed where the gains sit; a merged memory performs about the same.
4. **The weak spots are where the Gaussian structure is wrong** (`two-lines`, `axis-lines`, `volume`) and where the slow store leaks into
   unlinked streams (`plane`).

## Limits

- Linear tasks in 4 dimensions, a tiny backbone, 3 seeds that converged to nearly the same solution, one learning rate (at the edge of
  the grid, not extended).
- The architecture is about a tenth the size of the Phase 2 networks in trained weights. Its strong showing is not a capacity effect,
  but the Phase 2 networks may also do better with structure-specific training.
- No doubled-training runs were needed or run: no Stage 1 criterion depended on a failure verdict.
- The fresh-family comparison has no ideal learner, so it cannot separate "insufficient information" from "adaptation failure" there.

## Running record

Started 00:25, 2026-12-21; hard stop 14:25. Stage 0 00:25-00:38; Stage 1 00:38-04:37 (9 training runs, 3 tuning runs, 25 evaluations,
72 curve points); Stage 2 04:44-08:19 (12 training runs, 12 evaluations, 9 swap runs, 22 fresh-family runs, 96 curve points);
diagnostics 08:19-08:32; extra fresh-family and swap runs on the ablations 08:35-08:38. Total about 8 hours 15 minutes. Laptop only, at most 5 jobs, no heat warning, on AC power throughout. Failures: one evaluation (B6) failed at load
because of a stale weight file, fixed and rerun (log). No success criterion was changed after any result was seen.
