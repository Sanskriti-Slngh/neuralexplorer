# V1 continuation result (2027-01-01)

**Verdict under the preregistration (`reports/LOOPED_RSI_V2_V1C_PREREG.md`):** **partially functional.** At 5.0 cumulative passes, both fixed probes are above 30%, but neither target is met. Familiar examples: **0.531** (34 of 64, target 0.80). Held-out familiar-rule instances (`base_val`): **0.453** (29 of 64, target 0.50). Both at the model's own halting step.

**The original V1 result stands and is reported separately** (`reports/LOOPED_RSI_V2_V1_REPORT.md`): not functional under its own rule, with the kill rule firing at 1.20 passes. This continuation shows that V1's apparent plateau was a matter of exposure: on the same fixed items, both probes more than tripled between 1.2 and 5.0 passes.

## Compute and cost
- **Exposure:** resumed at step 6,000 (110,696 examples drawn) and stopped at the exposure target at **step 20,152 (460,019 drawn, 5.0002 passes)**. The optimiser, EMA, carry slots and sampler state were restored, and hyperparameters were unchanged.
- **GPU time:** the continuation stage took 3,562.5 s (2,729.6 s of it training compute; 7 probes at about 137 s). Adding the failed first resume (9.3 s), the instance tests (7.1 s) and the resume check (8.8 s): **3,587.7 s, 59.8 of the 90 minutes.** The cumulative GPU ledger is 5,252 s.
- **Rental:** 14:16:09 to 15:20:13 PST, **64 minutes, about $0.48** of the $1. The instance was stopped automatically when training ended.

## Fixed-probe trajectory (the same 64 + 64 items throughout; EMA weights; halting step; paired change against the resumed checkpoint)

| step | passes | familiar | gained / lost against step 6,000 | base_val | gained / lost against step 6,000 | familiar pairing gap (shuffled / other) | base_val pairing gap | familiar exact, loops 1 / 2 / 16 | base_val exact, loops 1 / 2 / 16 |
|---|---|---|---|---|---|---|---|---|---|
| 6,000 (resumed; = V1 final) | 1.20 | 0.156 | — | 0.141 | — | 0.13 / 0.14 | 0.09 / 0.14 | 0.16 / 0.16 / 0.16 | 0.09 / 0.14 / 0.14 |
| 8,000 | 1.65 | 0.203 | 3 / 0 (p = 0.25) | 0.188 | 3 / 0 (p = 0.25) | 0.19 / 0.19 | 0.13 / 0.17 | 0.22 / 0.20 / 0.17 | 0.16 / 0.17 / 0.17 |
| 12,000 | 2.62 | 0.344 | 12 / 0 (p = 0.0005) | 0.328 | 12 / 0 (p = 0.0005) | 0.30 / 0.34 | 0.25 / 0.33 | 0.34 / 0.34 / 0.34 | 0.30 / 0.31 / 0.33 |
| 16,000 | 3.70 | 0.406 | 17 / 1 (p = 0.0001) | 0.391 | 16 / 0 (p < 0.0001) | 0.36 / 0.41 | 0.33 / 0.39 | 0.39 / 0.42 / 0.41 | 0.38 / 0.38 / 0.38 |
| 20,000 | 4.95 | 0.500 | 23 / 1 (p < 0.0001) | 0.453 | 20 / 0 (p < 0.0001) | 0.45 / 0.50 | 0.36 / 0.45 | 0.48 / 0.50 / 0.52 | 0.42 / 0.44 / 0.44 |
| **20,152, final** | **5.00** | **0.531** | **24 / 0 (p < 0.0001)** | **0.453** | **20 / 0 (p < 0.0001)** | 0.48 / 0.53 | 0.36 / 0.45 | 0.52 / 0.55 / 0.50 | 0.42 / 0.44 / 0.44 |

- **Valid-grid rate:** 0.98–1.00 throughout.
- **Probe loss at loop 16:** familiar 0.249 → 0.163, base_val 0.278 → 0.224.
- **Training-batch loss** stayed flat at about 0.40–0.43 from step 6,000 to 20,000, while exact accuracy tripled. The training-batch loss was not a usable progress signal; the fixed probes were.

## Against the preregistered reading
- **Targets:** familiar 0.531 against 0.80 is not met. base_val 0.453 against 0.50 is not met (3 items short).
- **Minimum:** both probes ≥ 0.30, so the early-stop rule could not apply. Reading: **partially functional.**
- **Plateau vs noise:** both probes improved significantly against the resumed checkpoint at every probe from 2.6 passes on (p ≤ 0.0005), with almost no items lost (1 of 64 at most). Probe-to-probe gains after 2.6 passes were not individually significant (p = 0.11–0.34), so the rise is steady but slowing. **No plateau is demonstrated at 5 passes.**
- **Pairing dependence:** met strongly. Shuffling the context outputs costs 0.36–0.48, and another task's context drops exactness to 0.
- **Loop benefit (loop 16 ≥ loop 2):** **not met on the familiar probe at the final checkpoint** (0.50 against 0.55). It is met on base_val (0.44 = 0.44). Across checkpoints, loops 1, 2 and 16 differ by at most 0.05 either way. **The recursion still does not refine answers after the first loop or two.** The model's own halting step (0.531) beats loop 16 (0.50) on familiar examples.

## What this shows
- **Shown:**
  - the v2 learner learns ARC-Mini rules from context and applies them to new instances: base_val is about 0.45, against familiar about 0.53;
  - it relies on the correct demonstration pairing;
  - it improves steadily with exposure: familiar gains about 0.10 per pass from 1.2 to 5.0 passes.
- **Not shown, under the tested conditions:**
  - the 80% and 50% targets;
  - a benefit from additional reasoning loops.

  The second matters for the RSI design, whose improvement head is meant to read informative per-loop trajectories.
- **Not tested:** unfamiliar-rule generalisation (base_val is new instances of familiar rules only), ARC-AGI-1, Gate B.
