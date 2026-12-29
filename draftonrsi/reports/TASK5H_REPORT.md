# Task 5H: the conventional learning ceiling

Continued from `26f9154`. The implementation, budget allocation and every decision rule were pushed before training (`2f3c89d`; `configs/task5h_prereg.json`). Outputs are in `runs5h/`.

The 5F model and all previous checkpoints are untouched, and every run started from the same 5F Phase B weights.

## Summary

**Conventional demonstration-conditioned adaptation did not learn the unfamiliar rules at any length tested:**
- **Lengths:** up to 4,096 updates for each arm and replay setting, and 8,192 for full fine-tuning.
- **Experience:** 131,072–262,144 unique adaptation episodes.
- **Result:** unfamiliar exact was **0.000** on the fresh final set, for every rule, at every checkpoint.

**The explicit-token execution control learned all four rules quickly and kept the familiar ones:** 0.987 unfamiliar exact after 512 updates and 1.000 after 2,048, with familiar 0.99–1.00.

**So the bottleneck is inducing the rule from demonstrations, not executing it.** The demonstration encoder never separates the four new rules, from each other or from ROT90. Adaptation therefore pushes one shared conditioning region towards conflicting answers. That fails to learn the new rules and damages ROT90, the familiar rule they collide with.

**The defensible conventional baseline for the learned update generator:**

| conditioning | updates to ≥ 0.50 / 0.70 / 0.90 unfamiliar exact | cost of the longest run | familiar retention |
|---|---|---|---|
| demonstrations (enc / LoRA / full, balanced or 25% replay) | never, within 4,096 (8,192 for full) | about 204 s of M5 GPU adaptation compute for 8,192 updates | 0.65–0.81 at 4,096, against 0.974 initially |
| explicit operation token (control; extra embedding rows) | 256 / 256 / 512 | 11.5 s for 2,048 updates | 0.99–1.00 |

## 1. Setup

- **Start:** the Task 5F Phase B encoder plus the unchanged Task 5D backbone.
- **Arms:**

  | arm | what trains | trainable parameters |
  |---|---|---|
  | enc | encoder only | 76,736 |
  | lora | encoder + rank-4 LoRA, base weights frozen (verified unchanged) | 93,120 |
  | full | encoder + all backbone weights | 486,278 |

- **Loss:** query loss only, with no representation supervision and no new components in the primary arms.
- **Rules and episodes:** as in Task 5G: ROT180, ROT270, TRANSPOSE and ANTITRANSPOSE, with 8-way D4 semantic uniqueness, square and rectangular grids, and 1 or 3–4 demonstrations.
- **Replay** (batch 32, fresh grids every update):
  - **balanced:** 16 unfamiliar + 16 familiar;
  - **r25:** 24 unfamiliar + 8 familiar, the Task 5G setting.
- **Schedule:** AdamW (0.9, 0.95), no weight decay, clip 1.0, 5% warm-up, then cosine to 5% of the peak.
  - All main runs share **one 8,192-update schedule**, so trajectories are comparable at every update count.
  - Evaluations at 0, 64, 128, 256, 512, 1,024, 2,048 and 4,096 updates.
  - Full|balanced was resumed from its exact saved state to 8,192 (resume equivalence is tested).
- **Sets:** all fresh and mutually disjoint, excluding 7,558 earlier grids, including Task 5G's final and validation sets.
  - **unfamiliar final** (316 episodes) and **familiar final** (228): used only for the reported trajectories;
  - **unfamiliar and familiar ADAPT-VAL:** used for every decision.

## 2. Learning-rate sweep (validation only; balanced replay; 256-update warm-up + cosine)

| arm | lr | unfamiliar val exact at 256 | unfamiliar val cell | familiar val exact at 256 |
|---|---|---|---|---|
| enc | **1e-5** / 1e-4 / 1e-3 | 0 / 0 / 0 | 0.444 / 0.450 / 0.461 | 0.96 / 0.86 / 0.24 |
| lora | **1e-5** / 1e-4 / 1e-3 | 0 / 0 / 0 | 0.445 / 0.437 / 0.464 | 0.96 / 0.88 / 0.03 |
| full | **1e-5** / 1e-4 / 1e-3 | 0 / 0 / 0 | 0.439 / 0.453 / 0.497 | 0.83 / 0.60 / 0.01 |

**How the rule chose:** unfamiliar accuracy was 0 at every rate, so the preregistered tie-break on familiar accuracy decided. It chose **1e-5 for every arm**. The replay-comparison arm is LoRA (tied on exact, highest unfamiliar cell accuracy at the selected rate).

**This is a limitation of the preregistered rule.** The higher rates show the only cell-level signal (full at 1e-3 reached 0.497 cell), but at 256 updates they also destroy the familiar rules. Long runs at 1e-4 or 1e-3 were not part of the protocol and were not run.

## 3. Main trajectories (fresh final sets)

**Unfamiliar exact was 0.000 at every checkpoint in every run.** Unfamiliar cell accuracy, familiar exact and diagnostics:

| run (lr 1e-5) | updates | unfamiliar cell | familiar exact | gap between new rules' mean vectors | rule-vector displacement (unfamiliar / familiar) | parameter displacement ‖θ−θ₀‖ |
|---|---|---|---|---|---|---|
| enc, balanced | 0 / 1,024 / 4,096 | 0.470 / 0.471 / 0.471 | 0.974 / 0.956 / **0.811** | 0.99 / 1.05 / 1.25 | – / 2.1 / 5.1 (fam 2.8) | 0.35 at 1,024 / 0.87 at 4,096 |
| lora, balanced | 0 / 1,024 / 4,096 | 0.470 / 0.472 / 0.471 | 0.974 / 0.934 / **0.675** | 0.99 / 1.01 / 1.27 | – / 2.1 / 4.6 (fam 2.6) | 0.53 / 1.89 |
| full, balanced | 0 / 1,024 / 4,096 / 8,192 | 0.470 / 0.487 / 0.520 / 0.531 | 0.974 / 0.632 / **0.658** / 0.675 | 0.99 / 1.00 / 0.84 / 0.73 | – / 1.2 / 2.6 (fam 1.5) | 1.63 / 3.92 / 4.34 |
| lora, r25 | 0 / 1,024 / 4,096 | 0.470 / 0.472 / 0.479 | 0.974 / 0.899 / **0.509** | 0.99 / 1.05 / 1.15 | – / 2.5 / 5.9 (fam 3.2) | 0.59 / 2.09 |

**Training accuracy, update thresholds and replay:**
- **Adaptation training accuracy** (exact on the most recent 96 adaptation episodes) on the unfamiliar episodes is **0.000** in every run. Overall it is 0.10–0.40, coming only from the familiar replay episodes. The models fit neither the new rules nor their own unfamiliar training examples.
- **Updates to 50%, 70% and 90% unfamiliar exact:** never reached, overall or per rule, in any run.
- **Replay comparison** (LoRA, matched schedule and updates): balanced replay kept more familiar accuracy (0.675 vs 0.509 at 4,096), with unfamiliar at 0 in both.

**Per-rule failures at 4,096 updates** (identical for all four rules):

| run | prediction matches no D4 rule | prediction matches ROT90's answer |
|---|---|---|
| enc | 42–54% | 39–54% |
| lora | 74–77% | 17–22% |
| full | 93–98% | – |
| lora r25 | 81–87% | 8–16% |

**Familiar per operation at 4,096 updates** (COPY / FLIPH / FLIPV / ROT90):

| run | COPY | FLIPH | FLIPV | ROT90 |
|---|---|---|---|---|
| enc | 0.95 | 0.93 | 0.77 | **0.57** |
| lora | 0.91 | 0.85 | 0.74 | **0.18** |
| full | 0.97 | 0.92 | 0.72 | **0.00** |
| lora r25 | 0.86 | 0.72 | 0.30 | **0.11** |

**ROT90, the rule the new rules collide with, is damaged most.**

**Latent separation:**
- The familiar rules' mean rule vectors stay about 14 apart (14.4 at the start, 13.9–14.7 at 4,096).
- The four unfamiliar rules stay **0.7–1.3 apart throughout**; full fine-tuning even moves them slightly closer (0.73 at 8,192).
- The encoder moves the unfamiliar rule vectors a long way (displacement 2.6–5.9) but does not pull them apart.

**Gradient and update norms** (sampled every 16 updates):
- Pre-clip gradient norms are 4–860, so the clip at 1.0 is active essentially always.
- Per-update parameter-change norms are about 3e−5 at the start of warm-up and 4e−4 to 1.5e−3 around the peak.

## 4. Explicit-token execution control (triggered: no main run reached 0.70)

**Design:**
- **Model:** the Task 5D backbone plus 4 extra operation-token rows (diagnostic only, not a primary arm).
- **Training:** full fine-tuning with explicit tokens and no demonstrations; batches of 32 (4 per rule across all 8 rules); lr 1e-3 with a 2,048-update warm-up + cosine.
- **Evaluation:** on the same final sets, with the true operation as an explicit token.

| updates | 0 | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|---|
| unfamiliar exact | 0 | 0 | 0.203 | 0.706 | **0.987** | 0.991 | **1.000** |
| familiar exact | 0.996 | 0.605 | 1.000 | 0.969 | 0.991 | 1.000 | 1.000 |

- **Per rule at 256 updates:** ROT180 0.89, ROT270 0.42, TRANSPOSE 1.00, ANTITRANSPOSE 0.50. All four are ≥ 0.96 by 512.
- **Thresholds:** 50% and 70% were first reached at the 256-update checkpoint, and 90% at the 512-update checkpoint.
- **Adaptation compute:** 11.5 s for 2,048 updates.
- **What this shows:** the backbone can learn to *execute* all four new rules quickly, with retention, when the conditioning distinguishes them. The demonstration path fails because the encoder gives the four rules (and ROT90) nearly the same rule vector, so the backbone receives no signal to tell them apart.

## 5. Compute and experience

| run | updates | presentations = unique episodes | adaptation compute (s; loop wall time minus evaluation and saving, including batch generation) | process wall time in the ledger (s) |
|---|---|---|---|---|
| sweep (9 runs) | 256 each | 8,192 each | 5.8–6.8 each | 73.1 total |
| enc balanced | 4,096 | 131,072 | 92.6 | 98.9 |
| lora balanced | 4,096 | 131,072 | 107.7 | 114.4 |
| full balanced, extended | 8,192 | 262,144 | 204.3 (cumulative) | 108.5 + 104.2 |
| lora r25 | 4,096 | 131,072 | 107.4 | 114.3 |
| explicit-token control | 2,048 | 65,536 (samples) | 11.5 | 28.1 |

## 6. Decision

- **Conventional gradient-based adaptation through the demonstration interface is not a ceiling the learned update generator must beat on accuracy.** Within this protocol it learned nothing about the new rules in up to 8,192 updates (262k unique episodes, about 3.4 GPU-minutes), and familiar accuracy fell by 16–47 points.
- **The meaningful conventional reference is the explicit-token control:** ≥ 0.90 within 512 updates (16k samples, about 3 s of compute), with full retention. It shows what fast learning looks like once the rule is distinguishable.
- **A learned update generator must therefore solve the induction problem.** It has to produce rule representations that separate unfamiliar rules, which conventional query-loss adaptation does not do here.
- **Not concluded:** whether long runs at higher learning rates would eventually separate the rules. The validation sweep gave no unfamiliar signal at 256 updates, and the preregistered tie-break chose 1e-5. This is the main open caveat for "general unlearnability".

## 7. Corrections during the task

- **A failed launch:** the first launch of the main runs failed immediately. zsh does not word-split `$a`, so the script received a single argument and raised an `IndexError` (0.0 s charged, as `task5h:main:enc balanced`). It was re-launched with explicit arguments, and I deleted the misnamed empty log file it created.

## 8. Budget

| ledger | cap | used |
|---|---|---|
| profile (`runs5h/gpu_ledger_profile.json`) | 120 s | 2.8 s |
| training (`runs5h/gpu_ledger_train.json`): sweep 73.1 + main runs 98.9 + 114.4 + 108.5 + 114.3 + control 28.1 + extension 104.2, including in-process evaluations | 900 s (15 GPU-min) | **641.5 s** |

- **Preregistered allocation vs actual:** sweep 80 s estimated / 73 s used; three balanced runs 420 / 322; r25 140 / 114; control 60 / 28. The extension condition (remaining 362.7 s ≥ 1.15 × 108.5 s) was met.
- **Not in the ledgers (CPU):** unit tests (108 in the suite, about 53 s, once, plus the 5H file a few times, about 2.5 s each) and timing the set construction (about 1 s).

## 9. Artefacts

- **Results:** `runs5h/sweep.json`; `runs5h/main_{enc,lora,full}_balanced.json` and `main_lora_r25.json`; `runs5h/extend_full_balanced.json`; `runs5h/control.json`; `runs5h/profile.json`. Each holds full curves, per-rule results, latents, norms, compute and unique counts.
- **Checkpoints** (81 MB): `runs5h/ckpt/{arm}_{replay}_step{01024,04096}.pt`, `full_balanced_step08192.pt` and `control_final.pt`, each with encoder, LoRA factors or backbone, and optimizer state. The 1,024 and 4,096 states are resumable.
- **Data use:** synthetic grids only, with no ARC data, no representation supervision in the primary arms, and no new components in them.
