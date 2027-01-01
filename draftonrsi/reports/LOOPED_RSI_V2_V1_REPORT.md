# V1 result: v2 base learner on ARC-Mini (2027-01-01)

**Verdict under the preregistration:** **not functional.** The kill rule fired at the first probe after the minimum exposure: step 6,000, 1.20 passes, with familiar 0.214 and base_val 0.071 on the 28-item probe, both below 30%. On the final 64-item probe, familiar examples are **0.156** exact and held-out familiar-rule instances (`base_val`) **0.141**, at the model's own halting step. The targets were 0.80 and 0.50.

Protocol: `reports/LOOPED_RSI_V2_V1_PREREG.md`. Raw data: `runs_lrsi/v2/v1/` (`train.log`, `final_probe.json`, `profile.json`, `probe_items.json`, `base_v2.pt`; `last.pt` is 132 MB, kept on the Mac, not committed).

## Compute and cost
- **Throughput, measured before training:** batch 256, 0.195 s per optimiser step, 83 examples/s, 3.24 passes/h, 9.1 GB peak, bf16, RTX 4090.
- **Training:** 6,000 optimiser steps and 110,696 hold-one-pair-out examples drawn. That is **1.20 passes** over ARC-Mini `base`'s 92,000 pairs.
- **Time:** training compute 1,176.5 s, inside 1,556.1 s of wall time for the stage (with 4 periodic probes of about 59 s each, the final 64-item probe, data building and export).
- **GPU ledger:** 101.8 s profile + 6.5 s tests + 1,556.1 s training = **1,664 s, 27.7 of the 45 minutes**.
- **Rental:** 03:08:53 to 03:39:56 PST, **31 minutes, about $0.23** of the $1 limit. The instance was stopped automatically when training ended.

## Trajectory (EMA weights; periodic probes 28 + 28 items, the final 64 + 64; exact at the halting step)

| step | passes | familiar | base_val | familiar pairing gap (shuffled / other task) | base_val pairing gap | familiar exact, loops 1 / 2 / 16 | base_val exact, loops 1 / 2 / 16 | loss at loop 16 (familiar / base_val) |
|---|---|---|---|---|---|---|---|---|
| 1500 | 0.28 | 0.143 | 0.107 | 0.07 / 0.11 | 0.11 / 0.11 | 0.14 / 0.14 / 0.14 | 0.04 / 0.07 / 0.11 | 0.387 / 0.311 |
| 3000 | 0.58 | 0.250 | 0.071 | 0.21 / 0.21 | 0.07 / 0.07 | 0.18 / 0.25 / 0.25 | 0.07 / 0.07 / 0.07 | 0.321 / 0.254 |
| 4500 | 0.88 | 0.214 | 0.036 | 0.21 / 0.18 | 0.04 / 0.04 | 0.18 / 0.21 / 0.21 | 0.04 / 0.04 / 0.04 | 0.273 / 0.243 |
| 6000 | 1.20 | 0.214 | 0.071 | 0.21 / 0.18 | 0.04 / 0.07 | 0.21 / 0.21 / 0.21 | 0.07 / 0.07 / 0.07 | 0.254 / 0.232 |
| **6000, final (64 items)** | 1.20 | **0.156** | **0.141** | 0.13 / 0.14 | 0.09 / 0.14 | 0.16 / 0.16 / 0.16 | 0.09 / 0.14 / 0.14 | 0.249 / 0.278 |

- **Training loss** fell from 0.94 (step 100) to 0.41 (step 6,000) and was still falling.
- **Valid-grid rate** at the final probe was 0.97–0.98.

## Against the preregistered reading
- **Targets:** 0.156 against 0.80 and 0.141 against 0.50, so neither is met. The kill rule fired: **not functional**.
- **Pairing dependence** (supporting criterion, at least 0.10): met on 3 of 4 final checks (familiar 0.125 and 0.141; base_val 0.141 with another task's examples), just under on base_val with shuffled outputs (0.094). The learner uses the context pairs: with another task's context, base_val exactness falls to 0.
- **Loop benefit** (supporting criterion, loop 16 ≥ loop 2): met, but as **no gain** (loop 16 = loop 2 on both probes). From loop 1 to loop 16, base_val gains 0.047 and loss falls slightly on both probes. Unlike S1, where loss rose with every loop, loops no longer hurt, but after loop 2 they add nothing measurable.

## What changed relative to S1 (descriptive)
- **Familiar ARC-Mini examples** at the halting step: S1 0.078 with each task's own learned embedding (X2, 256 sequences); V1 0.156 from the shared encoder alone.
- **New instances of familiar rules:** S1 had no mechanism for them, and its averaged prefix gave 0.027 on familiar tasks. V1 reaches 0.141 on base_val, about the same as on familiar examples. That suggests the learner picks up rules from the context rather than memorising examples. This reading is descriptive; it was not tested as a hypothesis.
- **Loops** no longer make predictions worse, but they don't yet refine them.

## What this does and does not show
- **Shown:** the V2 mechanism works as intended at small scale. It conditions on the demonstrations, transfers to new instances about as well as to familiar ones, and its loops are neutral rather than harmful.
- **Not shown, under the tested conditions:** a learner close to the 80%/50% targets. The periodic familiar probe plateaued at about 0.21–0.25 from step 3,000 while the loss kept falling.
- **Cannot be told apart from 1.2 passes:** whether longer training would break through the plateau, or whether the current architecture and objective are limited on ARC-Mini.
- The changing-embedding explanation for S1's loop drift remains unverified. V1 removed that mechanism, and loop drift did not recur, but nothing was tested directly.
