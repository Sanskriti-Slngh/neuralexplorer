# Loop pilot: A0 control, A1 two-loop credit, A2 late weighting. Results (2027-01-01)

**Verdict under the preregistration (`reports/LOOPED_RSI_V2_LOOP_PROPOSAL.md` + addendum):** **no arm succeeded.** A loop benefit is **not demonstrated under the tested conditions.** The primary arm A1 produced no net wrong-to-right corrections (4 corrections against 4 regressions, EMA, halting step, 128 items), no more than the control A0 (3 against 2). Per the preregistered rule, the next step is a written proposal, not more training.

**Scope as run:**
- Mac (MPS), on AC power. Tests ran on battery with the user's approval; the first A0 launch crashed on a reporting bug, charged 711 s.
- Each arm: 1,500 supervision steps from the preserved 5-pass checkpoint with identical starting state. A0 and A2 took 1,500 optimiser updates; A1 took 750, at two supervision steps each. About 10,000 examples drawn per arm, about 0.11 passes.
- Batch 64; A1 ran as 2 × 32 micro-batches.
- Probes at 750 and 1,500 supervision steps on the same fixed 64 + 64 items; the final probe adds live weights and the pairing controls.
- **Ledger:** 5,549 of the 6,700 s cap (the user approved 12 extra minutes after the crash).
- The baseline files are unchanged (hashes rechecked). Outputs: `runs_lrsi/v2/loop_pilot/{A0,A1,A2}/` (the per-arm `ckpt/last.pt` files are kept on the Mac, not committed).

## Results at 1,500 supervision steps (EMA weights, as preregistered; halting step unless stated)

| | A0 control | **A1 two-loop credit** | A2 late weighting |
|---|---|---|---|
| familiar exact | 0.500 | 0.453 | 0.406 |
| base_val exact | 0.391 | 0.438 | 0.422 |
| **corrections / regressions against loop 2, halting step (128 items)** | 3 / 2 (p = 1.0) | **4 / 4 (p = 1.0)** | 5 / 5 (p = 1.0) |
| corrections / regressions, loop 16 | 2 / 2 | 2 / 2 | 3 / 3 |
| the same, halting step after loop 2 only (the variant flagged before the run) | 2 / 0 | 2 / 1 | 0 / 1 |
| familiar / base_val split of the halting-step corrections | 2/1 and 1/1 | 1/4 and **3/0** | 2/5 and 3/0 |
| exact at loops 1 / 2 / 4 / 16, familiar | 0.47 / 0.48 / 0.50 / 0.50 | 0.47 / 0.50 / 0.48 / 0.48 | 0.39 / 0.45 / 0.45 / 0.45 |
| exact at loops 1 / 2 / 4 / 16, base_val | 0.36 / 0.39 / 0.39 / 0.38 | **0.45 / 0.39** / 0.42 / 0.41 | **0.45 / 0.38** / 0.36 / 0.38 |
| hidden-state change ‖Δz_H‖/‖z_H‖ at loops 2 / 4 / 16 (familiar) | 0.21 / 0.021 / 0.009 | 0.19 / 0.014 / **0.003** | 0.21 / 0.018 / 0.003 |
| cells changed at loops 2 / 4 / 16 | 0.067 / 0.009 / 0.003 | 0.065 / 0.007 / 0.001 | 0.073 / 0.011 / 0.001 |
| Q AUROC at loop 16, familiar / base_val | 0.950 / 0.899 | 0.950 / 0.877 | 0.947 / 0.894 |
| P(exact given q > 0) vs P(exact given q ≤ 0), familiar | 0.89 vs 0.06 | 0.86 vs 0.01 | 0.82 vs 0.04 |
| halting step: loop 1 / loop 16 / other (familiar) | 30 / 29 / 5 | 34 / 28 / 2 | 32 / 28 / 4 |
| pairing gap, shuffled / other task (familiar; base_val) | 0.45 / 0.50; 0.31 / 0.39 | 0.41 / 0.45; 0.33 / 0.44 | 0.38 / 0.41; 0.33 / 0.42 |
| valid grid at loop 16 | 0.98 | 0.98 | 0.98–1.00 |
| halting-step exact against A0 on the same items (gained / lost) | — | 7 / 7 | 5 / 9 (**guard "≤ 3 below A0" violated**) |
| cross-loop gradient norm (mean) / trunk gradient norm | 0 / 1.44 | **0.008** / 1.63 | 0 / 1.25 |

**Live weights** (reported because A1 got fewer optimiser updates): familiar / base_val at the halting step were A0 0.25 / 0.22, A1 0.27 / 0.25, A2 0.25 / 0.31. Corrections / regressions at the halting step were A0 3 / 3, A1 2 / 1, A2 3 / 3; at loop 16, A0 1 / 0, A1 0 / 2, A2 2 / 2. Live weights are far below EMA in every arm: the batch-64 fine-tuning at lr 1e-4 is noisy, and the EMA smooths it. They do not change the verdict.

## Answers to the three questions
1. **Does A1 produce wrong-to-right corrections?** **No,** not beyond the control.
   - Its corrections are matched by regressions (4 / 4; 2 / 2 at loop 16; 2 / 1 counting only halting steps after loop 2), against A0's 3 / 2.
   - The mechanism was active but weak. The gradient reaching step 1's carry from step 2's loss averaged 0.008, against a trunk gradient norm of 1.63 (about 0.5%).
   - Its states converged *faster* than the control's: the relative change at loop 16 was 0.003 against 0.009, and cells changed 0.001 against 0.003.
2. **Do those corrections generalise to base_val?** There are no net corrections to generalise.
   - A1's base_val shows 3 corrections against 0 regressions relative to loop 2 (p = 0.25, not significant). **They are recoveries from a drop at loop 2** (base_val exact falls from 0.45 at loop 1 to 0.39 at loop 2), not improvements beyond loop 1.
   - On familiar items, A1 is net negative (1 against 4). A2 shows the same pattern.
3. **Does the halting head remain reliable?** **Yes.**
   - Q AUROC stays at 0.95 (familiar) and 0.88–0.90 (base_val) in all arms, above the 0.85 guard.
   - P(exact given q > 0) is 0.82–0.89 against 0.01–0.06 for q ≤ 0.
   - Halting stays bimodal (loop 1 or 16). On live weights the AUROC is 0.81–0.89.

**Guards:** A1 met every guard (7 gained / 7 lost against A0; pairing gaps ≥ 0.33; valid 0.98; Q AUROC ≥ 0.877). A2 violated "not more than 3 items below A0" (5 / 9). No arm triggered an early stop.

## Interpretation (what the pilot can and cannot say)
- Under the tested conditions, **the extra credit signal was far too small to change the loop dynamics.** The straight-through gradient was about 0.5% of the training gradient, there were only 750 updates, and exposure was about 0.1 pass. Three explanations cannot be separated here:
  - the one-step (straight-through) approximation gives too weak, or the wrong, credit;
  - far more exposure would be needed;
  - the fixed point comes from the architecture.
- **One structural fact stands out.** The input to every loop is identical (the same embedded grid plus prefix); only the carry changes. Once the carry reaches a fixed point, nothing new enters later loops. Neither objective changes that. The Q-head already knows which answers are wrong (P(exact given q ≤ 0) ≤ 0.06), but that knowledge never reaches the computation.
- **Not shown:** that recurrent computation in this model can produce learnable improvements. The evidence so far is negative for these objectives at this scale.
