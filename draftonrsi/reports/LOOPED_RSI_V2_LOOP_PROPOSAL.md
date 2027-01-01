# Why the recursive loops do not improve answers: investigation plan and proposed experiment (DRAFT, for review; nothing implemented or launched)

**Baseline, preserved unchanged:** the 5-pass checkpoint `runs_lrsi/v2/v1/base_v2_c.pt` (EMA, step 20,152) and `last.pt`, with the results in `reports/LOOPED_RSI_V2_V1C_REPORT.md`. No GPU, no ARC-AGI-1, no S2, no improvement head. The goal is not to force more loops, but to find out whether recurrent computation can produce measurable improvements that a future self-improvement head could learn from.

## 1. What the existing logs already show (no new compute)
- **Exact accuracy settles by loop 3–4 and then never changes.**
  - Familiar: 0.52, 0.55, 0.52, then **0.50 at every loop from 4 to 16**.
  - base_val: 0.42, 0.44, 0.42, then **0.44 from loop 4 to 16**.
  - The same holds under both pairing controls: flat at 0.05/0.08 and 0.00.
- **Probe loss is flat from loop 1:** familiar 0.162 → 0.163, base_val 0.217 → 0.224.
- **Halting:**
  - The mean halting step in training fell from 12.2 (steps 6k–8k) to 9.1 (steps ≥ 16k).
  - Among halted training slots, the Q-head's sign matches correctness 80% of the time, and 38% of halted slots are exact.
  - At the probe, the halting step beats loop 16 on familiar examples (0.531 against 0.50), so halting carries some information.
- **Not logged:** whether predictions and internal states change between loops, the Q-head's calibration per loop, confidence, and consistency across augmentations. These need the read-only analysis in §2.

## 2. Read-only analysis (ready; to run on AC power; no training)
`scripts/lrsi_v2_loop_analysis.py` runs on the preserved checkpoint with the same fixed 64 + 64 probe items, in about 3–5 Mac minutes (estimate). Per loop it measures:
1. **Predictions:** exact, valid, whether the decoded grid changed from the previous loop, the share of cells changed, and the per-item path (always wrong / right by loop 2 / becomes right after loop 2 / right then lost / fluctuating).
2. **Hidden states** (z_H, z_L on grid tokens): cosine with the previous loop, relative change ‖z_t − z_{t−1}‖ / ‖z_{t−1}‖, and cosine with loop 16, to detect a fixed point and when it is reached.
3. **Q-head:** the q logit per loop, the share with q > 0 per loop, AUROC of q_t for exact_t, P(exact | q > 0) against P(exact | q ≤ 0), and the halting-step histogram. This shows whether it learned a real decision or a default.
4. **Deep supervision:** the loop-1 to final ratio of accuracy and loss, and how fast the states converge (combined with §3's structural reasons).
5. **Confidence and consistency:** mean max probability, margin and entropy on target cells per loop. On 32 items per probe, with 8 augmentations: agreement with the modal grid and vote exactness per loop.

## 3. Structural hypotheses (the analysis will support or reject each; none is assumed)
- **H-fixed-point.** The carry is detached between supervision steps, so each step is trained on its own to output the answer from whatever state it receives; nothing rewards a state for being a good *starting point for the next loop*. The cheapest solution is to answer at loop 1 and map states to a fixed point.
  - Predicts: cosine(z_t, z_{t−1}) → about 1 and relative change → about 0 within 2–4 loops; grid changes → 0.
- **H-equal-weight.** Every loop's loss counts equally, so loop 1 must already be right.
  - Predicts: the loop-1 loss is close to the final loss (observed: 0.162 against 0.163).
- **H-halting-pressure.** The Q-head is trained on "exact now", and slots halt when q > 0. An early correct answer frees the slot; a later improvement earns nothing.
  - Predicts: a falling halting step over training (observed: 12.2 → 9.1) and q concentrated in early loops.
- **H-within-step.** Each loop already runs 3 H cycles × 6 L cycles (18 level passes), so the refinement may happen *inside* loop 1, leaving the between-loop recursion nothing to do.
  - Predicts: loop 1 ≈ the final loop (observed: 0.52 against 0.50).

## 4. Proposed objective and minimal experiment (final version after §2; the arms may be pruned by the analysis)

All arms **fine-tune from the preserved 5-pass checkpoint** on the same ARC-Mini `base` data, for the same number of steps, with the same fixed probes. Batch 64 (the Mac memory limit measured in V0) in every arm, including the control. Only the objective differs.

| arm | objective | what it tests |
|---|---|---|
| **A0, control** | the current objective, continued unchanged | the effect of the extra training itself |
| **A1, two-loop credit** | truncated backpropagation through **two consecutive loops**. The loss of loop t+1 also sends gradient into loop t's computation, so a state is rewarded for helping the *next* loop. Nothing forces extra loops: if loop 1 is already right, the best state is simply a stable one | H-fixed-point (credit assignment across loops) |
| **A2, late-weighted supervision** | loop weights rising from 0.25 (loop 1) to 1.0 (loop 4 onward), normalised to the same total. Early answers count for less, but are not forbidden | H-equal-weight |

- **Optional A3** (A1 + A2): only if both A1 and A2 pass on their own.
- **No-retraining ablation:** every checkpoint is also evaluated at 1, 2, 4, 8 and 16 loops (read from the per-loop curves).

**Metrics**, on the fixed 64 + 64 items, EMA weights, at the halting step unless stated:
- **Primary, loop gain:** exact@halt − exact@loop 1, and exact@16 − exact@2, per probe; the number of items that *become right after loop 2*, against those right at loop 2 and later lost.
- **Secondary:** the §2 measurements per loop (state change and convergence loop, cells changed, confidence, margin, entropy, augmentation consistency and vote exact, Q-head AUROC and halting histogram).
- **Learnable trajectory signal** (the point of the exercise, for a future improvement head): the AUROC with which per-loop features (the change in confidence and in state between loops, the q trend) predict (a) final correctness and (b) whether an item improves after loop 2.
- **Guards:** halting-step exact not below A0 by more than 3 items (paired); pairing gaps ≥ 0.10; valid ≥ 0.95.

**Stopping and decision criteria, fixed before any run:**
- **An arm succeeds if** on at least one probe it shows a loop gain of **≥ 3 items becoming right after loop 2, with ≤ 1 lost** (paired, p < 0.05 against its own loop 2), **and** no guard is violated.
- **An arm is stopped early if** it produces NaN or divergence, or its halting-step exact falls more than 5 items below A0 at any probe.
- **If no arm succeeds:** "loop benefit not demonstrated under the tested conditions". The next step is a written proposal, not more training.

**Mac pilot size (estimate, to be confirmed by a 20-step timing at the start):**
- A0 and A2 at 0.85 s per step, A1 at about 1.7 s per step (two loops backpropagated), batch 64.
- 1,500 steps per arm, with probes at 500, 1,000 and 1,500 steps (about 3 minutes each).
- About 25 min each for A0 and A2, about 45 min for A1: **about 1.6 h of Mac time** in total, plus the §2 analysis.
- This is fine-tuning exposure of about 0.08 passes. It tests whether the objective *changes loop behaviour*, not final accuracy.
