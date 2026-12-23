# Latent RSI, Phase 4: findings

> **Correction (2026-12-22, after review): two implementation bugs weaken the component readings below.** Measured on the trained
> checkpoints by `experiments/rsi/diag/p4_diag_slots.py`, with no retraining:
> 1. **The oldest slot is wiped at every task end**, in OM, the bank and both ablations (`p4_model.py`, lines 140–148). The allocation
>    is a soft sigmoid, but the code then tests `new_slot > 0`, so the hard replacement happens whenever the allocation is above 0, and
>    a sigmoid always is. Measured: in 100% of task ends the oldest slot's prior mean, covariance and adapter are reset to their initial
>    values; the slot keeps about 0% of its old mean (median projection under 0.05). The median allocation itself is only 0.004 to 0.02.
>    The same slot is reset again on the next task 83 to 100% of the time.
>    So the multi-slot models ran with M − 1 persistent slots plus one slot erased every task. **Bank M = 1 had no persistent slot at all.**
>    Its collapse is therefore this bug, not evidence that several slots are needed.
> 2. **The fresh path's adapter gradient is exactly zero** (lines 163–209): its adapter starts at A = B = 0, and for ΔW = A Bᵀ both
>    gradients vanish there. Measured: 0 in every case. A newly allocated slot therefore receives no task-specific feature gradient.
>    Existing slots do receive gradients, but their adapters barely move: about 0.4% of their norm per task in the bank, 0.5% in OM.
>    That is consistent with "fixed features ≈ writable features" without showing that writable features cannot help.
> 3. **The knowledge/strategy split is not clean in Phase 4.** Only the slot means count as "knowledge". Adapters, covariances and mixing
>    weights count as "strategy", yet they can also hold facts about a family, and they act directly on the prediction. Unlike Phase 3,
>    the swap test does not separate the two by construction. The "knowledge effect ≈ 0" result means only that the slot means carry
>    nothing on their own.
>
> Readings that stand: no model closes 50% of the told gap on any held-out or final kind; the bank does not meet its criteria; the
> reference levels (told, GP, achievable). Readings that do **not** stand as stated: "several slots are essential", "writable features add
> nothing", "the limit is the slot representation". All three are confounded by the bugs above. "Learned writes beat OM" still holds
> for the two systems as built, but both share bug 1.

Question: can the architecture discover transferable learning strategies for nonlinear function families (decision trees, nonlinear
regression) without being given their statistical structure? And could the bounded bank of writable strategy modules help?
Plan: `rsi_phase4_plan.md`. Log, with every rule fixed before training: `rsi_phase4_log.md`.
Reports: `results/rsi/p4/report_A.txt` (Step A), `report_B.txt` (Step B; Step A models re-read from the corrected `eval2.pt`), and
`report_final.txt` (untouched final kinds). Code: `experiments/rsi/p4_*.py`. Every checkpoint is kept, at intervals of 2,500 steps.

## Summary

1. **No model learned a strategy that transfers to a new nonlinear family.** On the held-out development kinds, no model closes 50% of
   the gap to the privileged oracle in any seed. The best are the bank (19 to 31%) and the Transformer (14 to 37%). On the five untouched
   final kinds, the best figure for any model is 38% (the bank on `sine-relu`). Only lines and planes, which the backbone represents
   linearly, are learned well (the bank and P3 close 76 to 94%).
2. **The bank does not succeed.** It misses three of the five criteria fixed before Step B:
   - criterion 1, the entry check: its fresh error on `sine` after 10 examples is 0.32 to 0.34, against a limit of 0.319;
   - criterion 2, no harm after a switch: unannounced settled harm reaches 0.048 to 0.059 on `tree-deep`, against a limit of 0.05;
   - criterion 3, closing at least 50% of the told gap on 2 or more development kinds: it closes at most 31%.

   Criteria 4 and 5 were never reached. As agreed, I stopped here: no redesign.
3. **Components** (Step B ablations, gain after 12 tasks, seed means):

   | Component | Result |
   |---|---|
   | Several slots (bank against bank M = 1) | **Essential.** With one slot, the gain on nonlinear kinds falls to 1 to 6 points (line 26 to 30 instead of 89). Removing slots costs 5 to 61 points. |
   | Writable slot features (bank against bank with fixed features) | **No measurable contribution.** The two are within 2 points on 8 of 9 kinds. The exception is `sine` (+3.3), which is why the rule reads "differs". |
   | Learned editor writes (bank against OM, conventional closed-form writes) | **Better by 4 to 14 points on every kind**, and it removes OM's announced harm (OM 3 to 10%, bank under 1%). Caveat: the two were tuned to different learning rates (OM 0.0003, bank 0.003), so this compares two tuned systems. It does not isolate "self-modification". |
   | Knowledge (slot means) against strategy (slot state) | Knowledge effect about 0 in every multi-slot model. All the benefit of experience is in the strategy state. |
   | Where the bank's strategy lives | **Mostly in one slot**: the best single experienced slot carries 59 to 100% of the strategy effect on development kinds. MoS's effect lies entirely in its slot-selection weights (one-slot share 0); no single slot carries it. |

4. **Achievable ceiling and privileged-oracle ceiling are separate.** Where the achievable learner can be computed and beats a fresh
   Gaussian process, it nearly reaches the oracle. The achievable learner knows the kind and estimates the structure from earlier tasks.
   Early errors after 12 tasks, achievable against oracle:

   | Kind | Achievable | Oracle |
   |---|---|---|
   | `tree` | 0.508 | 0.508 |
   | `line` | 0.024 | 0.020 |
   | `plane` | 0.245 | 0.192 |
   | `sine` | 0.229 | 0.163 |

   So on these kinds the remaining gap is not mainly privileged information: it is reachable from the task history. On `tree`, for
   example, the best network is still at 0.75 or more. For `relu`, `relu-wide`, `sine-two`, `relu-tanh` and `sine-relu` the estimator
   overfits (it is worse than the Gaussian process), so the achievable level there is unknown. Only the oracle gap is reported for those
   kinds, and it is an upper bound, not a target.

## Step A (P3, mixture of strategies, online mixture, Transformer; 3 seeds each)

- Every development kind is testable: the oracle gap against a fresh GP is 33 to 55%.
- Entry check: MoS, OM and the Transformer pass. P3 fails on `sine` (0.35 against 0.32).
- Share of the told gap closed on development kinds:

  | Model | Share |
  |---|---|
  | P3 | 6 to 19% |
  | MoS | 15 to 26% |
  | OM | −2 to 22% |
  | Transformer | 14 to 37% |

- MoS gains only up to the 4th task, then nothing; its late gain is about 0. P3 learns lines and planes well (94% and 77% of the gap) but
  fails on trees (−1 to 7%).
- Step B trigger, as approved: met on all four development kinds, and also on MoS alone.

## Step B (bank, bank M = 1, bank with fixed features; 3 seeds each)

Shares of the told gap after 12 tasks (seeds):

| Kind | P3 | MoS | OM | Transformer | Bank | Bank M=1 | Bank fixed features |
|---|---|---|---|---|---|---|---|
| relu-wide | 18/14/19 | 23/26/24 | 22/17/22 | 37/32/34 | 30/31/31 | 4/4/4 | 32/31/33 |
| tree-deep | 6/5/7 | 24/23/23 | −1/−2/1 | 14/18/18 | 24/19/19 | 4/6/6 | 16/22/20 |
| sine-two | 15/10/16 | 18/17/19 | 17/12/17 | 22/18/23 | 31/25/26 | 2/4/2 | 23/25/27 |
| mixture | 15/12/16 | 15/16/16 | 13/10/14 | 16/14/19 | 25/20/21 | 2/3/2 | 18/20/21 |

Harm after 8 tasks of `relu`, `tree` or `sine` followed by a development kind:

| Model | Announced early harm | Unannounced settled harm |
|---|---|---|
| Bank | under 1% | 0.019 to 0.059 |
| OM | 3 to 10% | up to 0.082 |
| P3, MoS, Transformer | about 0 | under 0.03 |

The editor swap and the matched probe agree with the within-task gains for every model: strategy effect ≈ probe mechanism ≈ gain after
12 tasks.

## Final untouched kinds (evaluated once, after everything else; no decision used them)

All five are testable (the oracle gap is 41 to 77%). Shares of the told gap after 12 tasks (seed ranges):

| Kind | P3 | MoS | OM | Transformer | Bank | Bank M=1 | Bank fixed features |
|---|---|---|---|---|---|---|---|
| relu-tanh | 19–22 | −10 to −8 | 24–25 | 2–11 | 26–27 | 4–6 | 28–29 |
| tree-oblique | −2 to −1 | 10–11 | −9 to −6 | 9–13 | 1–5 | 3–4 | 2 |
| sine-relu | 18–21 | 13–14 | 30–32 | 24–29 | 36–38 | 8–11 | 37 |
| axis-lines | −12 to −11 | 27–28 | 6–7 | 8–14 | 0–1 | −8 to −6 | −0 to 7 |
| three-lines | 5–7 | 28 | 21–24 | 23–24 | 31–32 | −4 to −1 | 31–33 |

The final kinds confirm the development picture: nothing reaches 50%, and the bank and OM lead on the nonlinear-regression kinds. Two
cases go the other way:
- On `axis-lines`, MoS's fixed library helps (27%) and the bank gains nothing. The bank's early error after 4 tasks is even 13 to 15%
  *worse* than fresh.
- On `tree-oblique`, no model is above 13%.

The bank's ablations repeat exactly: one slot collapses it, and fixed features change nothing.

## Compute and memory

| Model | Training CPU hours per run | Trained weights | Lifetime state (floats) |
|---|---|---|---|
| P3 | 2.4 | 14,294 | 4,989 |
| MoS | 1.7 | 5,515 | 12,105 |
| OM | 4.6 | 5,515 | 12,105 |
| Bank | 4.9 | 27,854 | 12,105 |
| Bank fixed features | 3.0 to 3.6 | 27,854 | 12,105 |
| Bank M=1 | 2.0 | (one slot) | smaller |
| Transformer | 1.5 | 135,233 | every past example |

- MoS, OM and the bank are matched on paths (5) and on state.
- The bank costs about 7% more CPU per step than OM.
- The report's "weights" column counts every parameter, including the frozen backbone.

## What this says, without redesign

- The limit is the slot representation, not the write rule. The multi-slot models learn tasks by *selecting and adapting a linear
  read-out of fixed backbone features*.
- Where a family's structure is linear in those features (lines, planes), experience closes most of the gap. Where it is not (trees,
  sine directions, ReLU units), every model stalls at 20 to 40%, even though an achievable estimator closes nearly all of it on `tree`
  and `sine`.
- The writable features were meant to let slots change their representation. They contributed nothing measurable.
- What helped is having several slots and a learned allocation of tasks to them.

## Addendum: can one slot represent a family at all? (`experiments/rsi/diag/p4_diag_capacity.py`, seed 0)

The test uses the same 1,000 development streams as the evaluation. For each stream's family, one slot's adapter (rank R), prior mean and
prior covariance are fitted by maximising the slot's own evidence. The trained bank's frozen backbone, base prediction and noise level
are kept, so the other components are unchanged. The slot alone then learns the probe task. Raw output:
`results/rsi/p4/diag_capacity_seed0.txt`.

Share of the told gap closed (early error), fitted to 100 tasks of 10 examples from the family:

| Kind | Rank 0 (fixed features) | Rank 2 (as built) | Rank 4 (any hidden-weight change) | Trained bank after 12 tasks |
|---|---|---|---|---|
| relu | 84% | 92% | 94% | 42% |
| sine | 79% | 98% | 99% | 40% |
| relu-wide | 72% | 84% | 86% | 30% |
| sine-two | 74% | 95% | 97% | 31% |
| mixture (one slot, two components) | 57% | 75% | 77% | 25% |
| tree | 17% | 38% | 45% | 25% |
| tree-deep | −14% | −4% | 3% | 24% |

- **Smooth families:** one rank-2 slot is expressive enough to get close to the oracle. The trained models fall far short of it, so the
  shortfall there lies in learning and writing, not in representation. Rank 2 adds 8 to 21 points over fixed features.
- **Tree families:** the tanh features cannot express sign splits, even with a full-rank change of the hidden weights. Their settled
  errors after 10 examples (0.56 to 2.7) are worse than a fresh GP's. For trees, representation is a real limit.
- **Fitting to the stream's own 12 × 5 history:** the same fit overfits badly (early error 1.5 to 4.4 on every kind). That is not an
  achievable level. It only shows that unregularised evidence maximisation with about 1,000 parameters on 60 points is useless.
