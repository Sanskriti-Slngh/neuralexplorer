# Why the recursive loops do not improve answers: findings and proposed experiment (for review; nothing implemented or launched)

**Baseline, preserved unchanged:** the 5-pass checkpoint `runs_lrsi/v2/v1/base_v2_c.pt` (EMA, step 20,152) and `last.pt`, with results in `reports/LOOPED_RSI_V2_V1C_REPORT.md`.

**Analysis:** `scripts/lrsi_v2_loop_analysis.py` → `runs_lrsi/v2/loop_analysis.json`. Read-only, no training; the same fixed 64 familiar + 64 base_val items as the continuation. The identity augmentation is used for every item, plus 8 augmentations on 32 items per probe for consistency. It ran on battery with the user's approval and was logged: 51 s of Mac time, plus a 3 s first attempt that failed on a float64 conversion on MPS and was fixed.

## Findings, per question

Each list gives values at loops 1 / 2 / 3 / 4 / 8 / 16; familiar first, then base_val.

**1. Do the predictions change across loops?** Only in the first two or three loops. No wrong answer is ever fixed later.
- Share of items whose predicted grid changed from the previous loop: — / 0.25 / 0.08 / 0.05 / 0.02 / 0.02, and — / 0.25 / 0.08 / 0.03 / 0.02 / 0.02.
- Share of cells changed: — / 0.054 / 0.015 / 0.008 / 0.003 / 0.001.
- Exact accuracy: 0.52 / 0.55 / 0.52 / 0.50 / 0.50 / 0.50, and 0.42 / 0.44 / 0.42 / 0.44 / 0.44 / 0.44.
- **Per-item paths over all 128 items:**

  | path | familiar | base_val |
  |---|---|---|
  | right by loop 2 and kept | 32 | 27 |
  | always wrong | 28 | 35 |
  | right, then lost by loop 16 | 4 | 1 |
  | fluctuating | 0 | 1 |
  | **becomes right after loop 2** | **0** | **0** |

  **Corrections after loop 2: 0. Regressions: 5.** Later loops never fix a wrong answer, and occasionally break a right one.

**2. Do the hidden states change?** They converge to a fixed point within about 3–4 loops.
- Cosine of z_H with the previous loop: — / 0.973 / 0.998 / 0.999 / 1.000 / 1.000.
- Relative change ‖Δz_H‖ / ‖z_H‖: — / 0.19 / 0.04 / 0.016 / 0.004 / 0.003. z_L follows the same course (0.20 → 0.005), and base_val is the same.
- Cosine with loop 16: already 0.97 at loop 1 and 0.996 at loop 2.

**3. Is the Q-head learning useful halting decisions?** Yes. It is a strong correctness detector, but its decision falls at loop 1.
- AUROC of q for exactness: **0.94–0.96** (familiar) and **0.88–0.94** (base_val) at every loop.
- P(exact | q > 0) = **0.87** against P(exact | q ≤ 0) = **0.08** (familiar); **0.74** against **0.11** (base_val). The share with q > 0 is about 0.55 from loop 2 onward.
- Halting is **bimodal:** at loop 1 (30 and 25 items) or never, running to loop 16 (29 and 28 items), with only a few in between. The Q-head decides "done" or "not done" at once. For the items it marks as not done (over 90% of them wrong), the extra loops change nothing.
- **This is not a default; it is informative.** It is also a signal a future improvement head could use: the model largely knows when it is wrong.

**4. Does deep supervision at every loop push the model to answer immediately?** The evidence fits, though it does not prove a cause.
- Loop-1 accuracy about equals the final accuracy (0.52 against 0.50), and loop-1 loss about equals the final loss (0.162 against 0.163).
- The states converge by loop 3–4.
- Structurally, the carry is detached between loops, so each loop is trained only to output the answer from the state it receives. No gradient rewards a state for being a better starting point for the next loop. A fixed point that answers at once is the simplest solution to this objective.
- Causation needs the experiment below.

**5. Do later loops improve confidence, consistency or representations?** Only at loop 2, and barely.
- Mean max probability on target cells: 0.922 / 0.928 / 0.928 / … / 0.928. Margin: 0.871 → 0.880. Entropy: 0.224 → 0.209, all settled by loop 2.
- Agreement across the 8 augmentations slightly **decreases:** 0.73 / 0.72 / 0.70 / … / 0.70 (base_val 0.67 → 0.64).
- Vote exact: 0.56 / 0.62 / 0.62 / 0.59 / … / 0.59 (base_val 0.44 / 0.47 / … / 0.47).
- Representation change beyond loop 4 is below 1%.

**Status of the hypotheses:**
- **Fixed point:** supported. The states stop moving by loop 3–4; there are 0 corrections and 5 regressions.
- **Equal-weight supervision:** consistent with the data, but not separable from the fixed-point effect.
- **Halting pressure:** partly supported. Halting is decided at loop 1, and "not done" items get no useful later computation.
- **Refinement happens within loop 1:** consistent. Loop 1 already reaches about 95% of the best accuracy.

## What this means for the RSI design
The model has a usable *self-assessment* signal (Q AUROC about 0.9–0.96) but **no corrective dynamics.** Once it knows an answer is wrong, the recursion has no way to improve it. A future improvement head needs loops that can change a wrong answer, and a trajectory that tells it whether a change helped. Neither exists in the baseline. The experiment below asks whether a different objective creates them, without forcing extra loops.

## Proposed minimal experiment (Mac-only pilot)

All arms fine-tune from the preserved 5-pass checkpoint on ARC-Mini `base`, with the same data, number of steps and fixed probes, and batch 64 (the Mac memory limit measured in V0) in every arm. Only the objective differs.

| arm | objective | targets |
|---|---|---|
| **A0, control** | the current objective, continued | the effect of extra training itself |
| **A1, two-loop credit (primary)** | each optimiser step runs **two consecutive supervision steps without detaching the carry between them**; the loss is the mean of the two steps' losses, and halting is applied after each as now. The second loop's error trains the first loop's computation, so a state is rewarded for being a good starting point. It does not force extra loops: if loop 1 is right, a stable state is optimal | the fixed-point cause: no credit across loops |
| **A2, late-weighted supervision (secondary)** | the per-loop loss weight rises from 0.25 at loop 1 to 1.0 from loop 4 on, normalised to the same mean. The carry stays detached | equal-weight pressure alone |

- **Implementation notes:**
  - A1 has about 2× the compute per optimiser step, and its memory is expected near the Mac's thrashing point at batch 64. If the timing check shows more than 9 GB, it runs as 2 × 32 micro-batches (the same loss and gradient, as tested for the S1 diagnostic).
  - A1 and A2 leave the Q-head target unchanged (exact at the current loop).
- **Not included:** a Q-head "continue if improvable" target, or more loops. Both would be the next step only if A1 creates corrections.

## Evaluation metrics (fixed 64 + 64 items, EMA; the same analysis script)
- **Primary, corrections and regressions:** items wrong at loop 2 and right at the halting step and at loop 16, against items right at loop 2 and wrong later. Baseline: **0 corrections, 5 regressions.**
- **Accuracy:** exact at the halting step, at loops 1, 2, 4 and 16 (the no-retraining loop-count ablation), and the 8-augmentation vote.
- **Dynamics:** state change after loop 2, especially for items the Q-head marks "not done" (q ≤ 0), where change is wanted, against items marked "done", where stability is wanted; the loop at which states converge; cells changed per loop.
- **Self-assessment and trajectory signal for a future head:**
  - Q AUROC and the halting histogram;
  - whether per-loop changes (state change, confidence change after loop 2) predict **which items get corrected** (AUROC, reported only if at least 5 corrections exist).
- **Guards:**
  - halting-step exact not below A0 by more than 3 items (paired);
  - pairing gaps ≥ 0.10;
  - valid ≥ 0.95;
  - Q AUROC ≥ 0.85.

## Stopping and decision criteria (fixed before any run)
- **An arm succeeds if,** over the 128 fixed items, **corrections − regressions ≥ 5, with an exact McNemar p < 0.05** (for example, 6 corrections against 0 regressions gives p = 0.03 and passes; 7 against 1 gives p = 0.07 and does not), at the halting step against loop 2, **and** no guard is violated against A0.
- **An arm is stopped early** on NaN or divergence, or if its halting-step exact falls more than 5 items below A0 at a probe.
- **If no arm succeeds:** "loop benefit not demonstrated under the tested conditions". The next step is a written proposal, for example a Q-conditioned objective or a change of architecture, not more training.
- **Nothing in this pilot is a success on loss or confidence alone.**

## Pilot size and budget (estimates; a 20-step timing per arm comes first)
- Each arm: 1,500 fine-tuning steps at batch 64, with probes and the analysis at steps 500, 1,000 and 1,500 (about 1 minute each, as measured).
- Per-step cost: A0 and A2 about 0.85 s, A1 about 1.7 s.
- **Total: about 1.5 h of Mac time** (A0 and A2 about 23 minutes each, A1 about 45 minutes, plus about 6 minutes of probes). On AC power unless you approve battery again.
- Exposure is about 0.08 passes per arm. This tests whether the objective **changes the loop dynamics**; it is not a final accuracy test.

## Addendum: implementation as approved (2027-01-01, written before any pilot run)

**Approved by the user:** implement A0–A2 and run the Mac pilot (about 1.5 h) on AC power. A1 is primary and A2 secondary; the correction/regression criterion and all guards are kept; per-loop predictions, hidden-state changes, gradient flow and accuracy are recorded; the pilot stops afterwards, with no further training and no architecture change based on its results.

**Implementation details that affect interpretation:**
- **A1 needs a straight-through gradient.** Every TRM step begins with no-gradient cycles, so a carry that is simply *not detached* between two steps would still receive no gradient from step 2: the no-gradient cycles cut the path, as tested. A1 therefore passes step 2's gradient across its no-gradient cycles to the incoming carry as the identity, with forward values unchanged. This is the one-step gradient approximation TRM already relies on within a step. It is the minimal way to give credit across loops without backpropagating through all cycles (about 4× the memory).
- **A1's halting and loss:** a slot that halted after step 1 contributes no step-2 loss. The loss is the mean of the two steps' (normalised) losses.
- **A1's batch:** run as 2 × 32 micro-batches, with the same update as one batch (tested, with exploration off).
- **A2:** per-slot loss weight min(1, 0.25 t) for loop t, normalised by the batch's weight sum. The Q term is weighted the same way.
- **Matched exposure:** every arm runs **1,500 supervision steps**. That is 1,500 optimiser updates for A0 and A2, and 750 for A1 (two steps each), so the arms see about the same number of examples and the same amount of forward compute. A1 gets fewer optimiser updates, which is reported.
- **EMA lag:** because the update counts differ, the preregistered EMA probes lag more in A1 (about 0.53 of its fine-tuning reflected, against about 0.78 in A0 and A2, at EMA 0.999). So **live weights are also analysed at the final probe**, and both are reported. The success criterion is applied to the EMA (as preregistered) and, separately flagged, to live weights.
- **Identical starts:** each arm loads the same checkpoint state (weights, EMA, optimiser, sampler and RNG), then starts fresh batch-64 slot groups, identical in every arm. The data ordering is identical until the arms' halting decisions diverge.
- **Probes:** at 750 and 1,500 supervision steps. Each runs the full read-only loop analysis on the same 128 items. The final probe adds live weights and the pairing controls. Training metrics every 50 optimiser steps: losses, gradient norms of the trunk and the encoder, and A1's cross-loop gradient norm (the gradient reaching step 1's carry from step 2's loss).
- **Guards at each probe against A0 (same items):**
  - early stop if halting-step exact falls more than 5 items below A0, or on non-finite values;
  - for success, the preregistered guards: not more than 3 items below A0; pairing gaps ≥ 0.10; valid ≥ 0.95; Q AUROC ≥ 0.85.
- **Outputs:** `runs_lrsi/v2/loop_pilot/<arm>/`. The baseline (`runs_lrsi/v2/v1/`) is only read; its hashes are recorded (`base_v2_c.pt` cd6a8a0c…, `last.pt` 70b739db…) and are rechecked after the pilot.
- **Budget:** v2 Mac ledger, cumulative cap = ledger total at launch + 5,700 s (1.5 h plus 10 minutes of margin). Each arm runs under `budget.guarded` with AC power required.

**Pilot launch notes (2027-01-01, before any completed arm):**
- **Tests:** 67 passed on battery under the user's approval (43 s).
- **First launch crashed in A0 at its first probe** (750 supervision steps): a path-formatting bug in the result writer (`d / "…%d" % n`). The crash was charged at 711.1 s; no arm completed. The probe data it had written are kept in `runs_lrsi/v2/loop_pilot_crashed_A0/` and are not used. A0 restarts from the identical start. The reporting code was checked on the real analysis structure of the baseline before the relaunch.
- **Reporting note, added before any pilot result:** the preregistered "corrections at the halting step against loop 2" counts an item that halts *at loop 1* with a right answer and is wrong at loop 2 as a "correction". That is not a later-loop improvement; the baseline has one such item (halting step: 1 correction, 1 regression; against loop 16: 0 corrections, 3 regressions). The preregistered counts remain the criterion. A variant counting only items whose halting step is after loop 2 is reported beside them, and labelled.
- **Measured A0 step time on the Mac:** 0.885 s per optimiser step at batch 64.
