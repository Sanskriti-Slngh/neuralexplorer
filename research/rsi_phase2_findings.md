# Latent RSI, Phase 2: mixed-family training, held-out families

2026-12-20. Plan, rules and every change made while running: `research/rsi_phase2_plan.md` (change log items 1 to 22).
Raw output: `results/rsi/p2/report_main.txt` (20,000 steps), `report_double.txt` (40,000 steps), `verdicts_*.json`.
Figure: `results/rsi/p2/curves_double.png`. Code: `experiments/rsi/p2_*.py`.

## Short answer

| Question | Transformer | DeltaNet | SRWM |
|---|---|---|---|
| Entry check (learns a single task) | passes | passes | passes only with doubled training |
| Negative transfer onto held-out families | **solved** by switching-stream training | **remains** | **remains** |
| Gains from experience stop too early | **yes** | **yes** | **yes** |
| Slower recovery than the Transformer after a switch | | **persists** (40,000 steps only) | |

Every failure verdict survived doubled training, as the plan required. No architecture was designed or built.

1. **Negative transfer is a fixed-memory problem, and it sits in the mechanism.** Trained on streams where families switch, the Transformer
   stops being hurt by earlier families. DeltaNet and SRWM are still hurt in every seed and held-out kind, more so after more old tasks. The
   matched probe puts the harm in how examples change the memory, not in what the network predicts.
2. **The bigger gap is that all three networks use too little of their experience,** on training kinds as much as held-out ones. After 12
   tasks of a family they remove 5 to 61% of the early error where an ideal learner removes 56 to 95%. The learning curves flatten over the
   last quarter of training, so this is not just a short training budget.

## Setup in one paragraph

Tasks are linear (y = w·x + noise, 4 inputs). A family is a set of related tasks; a stream is a sequence of short tasks (3 examples each).
Networks were trained either on one family per stream (`stay`) or on streams where the family changes (`switch`), with kinds `mean`, `line`,
`plane`, `none`, and linked streams whose families share a hidden plane (`mix`: lines and discs). Held out: `ellipsoid`, `offset-line`,
`two-lines`, linked `ellipse`. Three networks of about 136,000 weights each (Transformer, DeltaNet, SRWM), 3 seeds, learning rates tuned on
an equal budget. Main runs: 20,000 steps. Doubled-training control: 40,000 steps, `switch`, all three networks. *Early error* = mean error
after 1 to 3 examples of a new task; *gain* = share of a fresh learner's early error removed by experience.

## What the information allows: ideal learners

Requested with the approval: how much an ideal learner can improve on each held-out family, so that a network's shortfall can be called
an adaptation failure only when the information was there. Two ideals: the *ceiling* knows the kind of family; the *training-kinds ideal*
knows only the kinds used in training. 400 streams per test; 95% intervals.

| Family | Ceiling, after 12 tasks | Training-kinds ideal | Networks, 40,000 steps | Label |
|---|---|---|---|---|
| `offset-line` (held out) | 95% [93, 96] | 60% [57, 64] | 29-42% | no failure for Transformer and DeltaNet; SRWM at about half |
| `two-lines` (held out) | 76% [71, 81] | 58% [54, 62] | 11-29% | **adaptation failure** |
| linked `ellipse` (held out) | 55% [51, 59] | 56% [52, 59] | 8-18% | **adaptation failure** |
| `ellipsoid` (held out) | 23% [18, 28] | 1% [0, 2] | 4-14% | not covered by training |
| `line` (trained) | 95% | 95% | 29-61% | |
| `plane` (trained) | 59% | 59% | 5-20% | |

`ellipsoid` cannot show a network failure: nothing in the training kinds lets even a perfect learner improve there. The networks do slightly
better than that ideal, which means they are not perfect Bayesian learners of the training kinds, not that they found the right structure.

## 1. Negative transfer

Harm after 8 tasks of an old family, averaged over old kinds. *Early*: extra early error as a share of fresh. *Settled*: extra error after 6
examples, when the switch is not announced. Thresholds: 5% early or 0.05 settled.

| Network | `stay`, 20,000 | `switch`, 20,000 | `switch`, 40,000 | Verdict |
|---|---|---|---|---|
| Transformer | +30-34% / +0.04-0.05 | +1-3% / ≤0.017 | +0-1% / ≤0.014 | **solved**; keeps 93-107% of the `stay` gain |
| DeltaNet | +105-144% / +0.11-0.19 | +7-10% / +0.06-0.07 | +5-6% / +0.06-0.07 | **remains**, grows with more old tasks |
| SRWM | +90-134% / +0.20-0.25 | entry check failed | +9-12% / +0.04-0.05 | **remains**, grows with more old tasks |

- **Training on switches does most of the work.** It cuts DeltaNet's early harm by a factor of about 20. What is left does not shrink with
  doubled training (early harm went down; settled harm stayed at 0.06).
- **Mechanism, not knowledge.** For DeltaNet and SRWM at 40,000 steps, the matched probe attributes all of the harm to the mechanism, with
  the same sign on every target. Given the same starting error as a fresh network, the experienced one learns the new family worse.
- **Restarting the memory every 4 tasks is not enough.** It cuts DeltaNet's harm to 3.7% / 0.025, but keeps only 17% of its 57% `line` gain.

## 2. Saturation: gains stop too early

Late gain = improvement from task 4 to task 12 (linked: family 1 to 4). Rule: the network's late gain is under half of the training-kinds
ideal's, in every seed, and this survives doubled training.

| Test | Ideal late gain | Network share of it, 40,000 steps | Verdict |
|---|---|---|---|
| `plane` | 28% | Transformer 25-36%, DeltaNet 29-31%, SRWM 18-25% | **saturates too early**, all three |
| linked `ellipse` | 35% | 20-30% | **saturates too early**, all three |
| linked `mix` | 46% | 14-24% | **saturates too early**, all three |
| `two-lines`, `offset-line` | 22%, 17% | intervals straddle 50% | unresolved |
| `ellipsoid` | -1% | | not covered by training |

Gains are almost entirely mechanism (matched probe) except on `mean`, where they are knowledge, and `offset-line`, which is a mix: the
networks learn a faster way to adapt, but only part of what the information allows.

## 3. DeltaNet's slower recovery

Excess settled error after an unannounced switch, DeltaNet minus Transformer: 0.067 / 0.051 / 0.041 at 20,000 steps (unresolved: one seed
under 0.05), 0.059 / 0.057 / 0.051 at 40,000 (**persists**). This verdict rests on the doubled runs alone. The two checks from the plan:

- The Transformer limited to the last 16 examples recovers (+0.005), so the amount of memory is not the cause.
- DeltaNet is also slow when the switch is announced (settled 0.12 against 0.07 fresh), so its trouble is dropping the old family, not
  noticing that it changed.

## Learning curves

![Learning curves, doubled training](../results/rsi/p2/curves_double.png)

Checkpoints every 2,500 steps for all 27 runs (`results/rsi/p2/*/step_*.pt`); each was evaluated on 1,000 streams per test (`curve_*.pt`).

- **Gains rise for the first 25,000 steps and then nearly flatten,** far below the dashed ideal in all four gain panels. DeltaNet is flat
  over the last 10,000 steps (`line` 56-59%); the Transformer still rises slowly (`line` 46 to 52%, mean of seeds). SRWM is slower and lower
  throughout.
- **DeltaNet's harm does not move with training** (about 0.07 from 5,000 steps on; this panel shows the switch from `line` only). SRWM's harm falls to just above the threshold. The
  Transformer's stays near 0.01.
- **A mid-run checkpoint is not a shorter run.** The learning rate follows a cosine schedule over the whole run, so at step 20,000 of a
  doubled run it is still at half its peak. Those checkpoints differ from the 20,000-step main runs (SRWM better, the Transformer slightly
  worse, DeltaNet about the same). Doubling changes the schedule as well as the number of steps.
- Validation loss is still creeping down at 40,000 (by about 0.001 per 2,500 steps), so a much longer run could add a little; the curves
  give no sign that it would close a gap of 30 to 40 points.

## What this does and does not show

- By the plan's table: harm that remains in DeltaNet and SRWM but not in the Transformer points to **how a fixed memory is updated or
  cleared**; gains that stop early in all three point to a **general gap in continued improvement**. Both gaps are present.
- Small networks, linear tasks, one learning rate per network (SRWM and the Transformer chose the edge of the grid), 3 seeds. Held-out
  kinds are new in structure but still linear.
- "Saturates too early" holds at 40,000 steps with this schedule. It does not show that no amount of training would close the gap.
- The ideal learners are estimated by sampling. Tripling the samples moved their early errors by 0.014 or less, except the training-kinds
  ideal on linked `ellipse` at the middle point (0.036), which no rule uses.

## Running record

Main runs 8.1 hours, doubled runs 8.5 hours, all on the laptop (no GPU, no paid services), at most 5 jobs. No job failed. No heat warning.
The laptop ran on battery twice (the runner dropped to 2 jobs) and briefly shared the processor with an `ncm2` benchmark. No rule was
changed after results were seen; the one code fix to the rules (entry check enforced everywhere) was made before any network was evaluated.
