# Task 4A report: weight-adaptation headroom of the frozen backbone

Date: 2026-12-29.
- **Backbone:** the frozen Task 2B checkpoint (SHA-256 `0e75f47e…c211a`, verified at load). Every session starts from these identical weights and leaves them unchanged (`tests/test_adapt.py`).
- **Not implemented:** generator, verifier and self-modification.
- **Not accessed:** ARC-AGI-1, ARC-AGI-2, `base/heldout_instances` and `devval/eval`.
- **Unchanged:** the dataset and the Task 3 halting code.

## Answer

**Gradient-based low-rank adaptation is partly viable.**
- **Unfamiliar families:** rank-4 LoRA with AdamW teaches the frozen backbone substantial *structure* of 12 unfamiliar ARC-Mini families. Cell accuracy on fresh instances rises from 57.6% to 76.3% (+18.7 points, CI [17.8, 19.6]) after 16 steps on 64 examples. Exact rule acquisition is rare: 0% → 4.4% (+4.4 points, CI [2.9, 6.0]), concentrated in a few families (`Q27925pd` 35%, `RCdwdHBG` 12%). That is **just below the preregistered +5-point criterion**.
- **Changed colour rule on familiar families:** no method produces the new rule (0% new-rule exact everywhere). AdamW adaptation **erases the old rule** (83.9% → 13.7% for LoRA-AdamW, 0% for full AdamW) **without acquiring the new one**.
- **LoRA with plain SGD** at learning rates of 1e-2 and below barely changes the model.
- **Full-parameter AdamW**, the diagnostic reference, is no better than LoRA-AdamW, which trains 4% of the parameters.

The evidence supports a gradient-informed update generator **only weakly**; see §7.

## 1. Setup

**Settings:**

| setting | families | adaptation episodes | dev episodes | evaluation episodes |
|---|---|---|---|---|
| 1. Changed colour rule (familiar base families) | 5 with ≥70% original accuracy (`9NqP9sGU`, `QfFKb3t2`, `gVmQ7zac`, `WXFqRz6U`, `cLpAqHMF`) | 64 per family from the base internal *training* subset | 12 per family | 23–28 per family (124 total), from instval: instances the backbone never trained on |
| 2. Unfamiliar transformations (ARC-Mini metatrain) | all 12 metatrain families | 64 per family (`metatrain/train`) | 16 per family | 40 per family (480 total) |
| Retention (familiar) | the 19 other base families | – | – | 38 instval episodes (2 per family) |

- **Changed rule:** one fixed colour derangement π (π(0) = 0; π(c) ≠ c for c = 1–9), `[0, 9, 7, 5, 8, 3, 4, 1, 6, 2]`. It is applied to demo outputs and to the expected answer (Task 3 cf_output), and is identical for adaptation, dev and evaluation.
- **Identifiability:** a privileged setup step (`scripts/task4a_setup.py`) kept only identifiable episodes: every target colour is demonstrated, the change is visible, and at least one demo output changes. 35–40 of 40 instval episodes per family qualified. The setup writes uid lists and π only.
- **Subsets:** adaptation, dev, evaluation and retention are disjoint by construction (asserted).
- **Deviation:** I ran setting 1 on familiar base families rather than on metatrain. A changed rule is only meaningful relative to a rule the model already applies, and on unfamiliar metatrain families both old- and new-rule accuracy start at about 0. Setting 2 uses metatrain as specified.

**Separation:**
- **Adaptation targets:** the learner loads targets only for its adaptation uids (`training_targets(..., uids=...)`). A `TargetGate` refuses each target until the learner has recorded a prediction for it.
- **Dev and evaluation targets:** these are never in the learner's process. Predictions go to the out-of-process evaluator, which returns scores only after close.
- **Changed-rule scoring:** the learner submits π⁻¹(prediction) for "new rule" and the raw prediction for "old rule", so the evaluator compares against original targets without ever computing π(target) in the learner.

**Methods** (matched across methods):
- **Shared conditions:** every method starts from identical frozen weights, uses the same 16 batches of 4 adaptation examples (64 examples, about 37k tokens per session) in the same order, the same depth-weighted loss (loops 1, 2, 4, 8, 16), gradient clipping at 1.0 and gradient checkpointing, and the same evaluation episodes.
- **LoRA (rank 4):** applied to all 8 shared projections (qkv, proj, ff1 and ff2 of both blocks). A is Kaiming-uniform, B = 0, scale 1, and everything else is frozen: **16,384 trainable parameters**. Run with SGD (no momentum) and with AdamW (weight decay 0).
- **Full AdamW:** all **409,030** parameters, weight decay 0.

**Learning-rate sweep (dev only):** 1e-4, 1e-3 and 1e-2 on 2 setting-1 and 3 setting-2 families, scored on dev episodes by a separate evaluator instance.
- **First run:** the preregistered rule (max dev exact, ties to smaller lr) tied at 0 almost everywhere (`runs4/selected_lr_first_sweep_exact_only.json`).
- **Second run:** I added a tie-break on dev cell accuracy, after seeing dev results only, and re-ran the sweep. No evaluation data had been touched.
- **Frozen selection** (`runs4/selected_lr.json`): setting 1 SGD 1e-2, LoRA-AdamW 1e-3, full 1e-3; setting 2 SGD 1e-2, LoRA-AdamW 1e-2, full 1e-3.

Evaluation ran after 0, 1, 2, 4, 8 and 16 steps, at every reasoning loop 1–16, on fresh instances never used for gradients.

## 2. Primary results (fixed-depth inference, loop 16, after 16 steps)

Paired 95% CIs: episode bootstrap stratified by family, 5,000 resamples.

**Setting 2: unfamiliar families** (480 episodes):

| method | exact episode | Δ vs frozen | cell accuracy | Δ cell |
|---|---|---|---|---|
| frozen (with demos) | 0.000 | – | 0.576 | – |
| LoRA-SGD | 0.000 | +0.000 [0, 0] | 0.582 | +0.006 [0.005, 0.007] |
| LoRA-AdamW | 0.044 | **+0.044 [0.029, 0.060]** | 0.763 | **+0.187 [0.178, 0.196]** |
| full AdamW | 0.050 | +0.050 [0.031, 0.069] | 0.748 | +0.171 [0.161, 0.181] |

**Setting 1: changed colour rule** (124 episodes):

| method | new-rule exact | Δ new rule | old-rule exact | Δ old rule | new-rule cell |
|---|---|---|---|---|---|
| frozen | 0.000 | – | 0.839 | – | 0.352 |
| LoRA-SGD | 0.000 | 0 | 0.798 | −0.040 [−0.081, 0.000] | 0.353 |
| LoRA-AdamW | 0.000 | 0 | 0.137 | −0.702 [−0.766, −0.637] | 0.362 |
| full AdamW | 0.000 | 0 | 0.000 | −0.839 [−0.895, −0.782] | 0.403 |

**Accuracy vs adaptation steps** (setting 2, loop 16; figure 1): exact accuracy stays at 0–0.8% through step 8 and appears only at step 16. Cell accuracy climbs steadily from step 1 for both AdamW variants:

| steps | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| LoRA-AdamW cell | 0.601 | 0.649 | 0.694 | 0.699 | 0.763 |
| full AdamW cell | 0.642 | 0.686 | 0.684 | 0.709 | 0.748 |

In setting 1, full AdamW loses the old rule after a single step, while LoRA-AdamW holds it through step 4 and loses it by step 16.

## 3. Reasoning depth (setting 2, after 16 steps)

| loops | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| frozen exact | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 |
| LoRA-AdamW exact | 0.008 | 0.031 | **0.044** | 0.044 | 0.044 |
| full AdamW exact | 0.010 | 0.015 | 0.021 | 0.044 | 0.050 |

- **LoRA-AdamW reaches its full exact accuracy by loop 4.** Full AdamW needs 8–16 loops. The cell gain grows with depth for both (LoRA: +12.3 points at loop 1, +18.7 at loop 16).
- **First correct loop** among episodes solved at some depth: mean 4.5 for LoRA-AdamW (46 episodes) and 6.0 for full AdamW (43). The frozen model solves 1 episode, at loop 1.
- **An oracle depth choice would double accuracy:** 9.6% (LoRA-AdamW) and 9.0% (full) of episodes are exact at *some* loop, against 4.4% and 5.0% at loop 16.

## 4. Per-family results (setting 2, exact @16 / cell @16)

| family | frozen | LoRA-SGD | LoRA-AdamW | full AdamW |
|---|---|---|---|---|
| Q27925pd | 0 / 0.52 | 0 / 0.53 | **0.35 / 0.98** | 0.25 / 0.96 |
| RCdwdHBG | 0 / 0.89 | 0 / 0.89 | 0.12 / 0.93 | 0.10 / 0.94 |
| 5PJUgdax | 0 / 0.75 | 0 / 0.78 | 0.03 / 0.81 | 0.10 / 0.81 |
| MCvs8GJd | 0 / 0.91 | 0 / 0.91 | 0.03 / 0.94 | 0.07 / 0.90 |
| YV6g77BS | 0 / 0.80 | 0 / 0.81 | 0 / 0.88 | 0.05 / 0.86 |
| VUoN2Euv | 0 / 0.77 | 0 / 0.78 | 0 / 0.90 | 0.03 / 0.85 |
| Ept4U7XM | 0 / 0.06 | 0 / 0.06 | 0 / 0.74 | 0 / 0.61 |
| f6gsVEQt | 0 / 0.50 | 0 / 0.50 | 0 / 0.72 | 0 / 0.74 |
| 6gaAGVbc | 0 / 0.70 | 0 / 0.70 | 0 / 0.83 | 0 / 0.82 |
| P497R3Hy | 0 / 0.52 | 0 / 0.52 | 0 / 0.67 | 0 / 0.66 |
| W8tGS5zK | 0 / 0.25 | 0 / 0.24 | 0 / 0.45 | 0 / 0.51 |
| YP3iGGtt | 0 / 0.25 | 0 / 0.25 | 0 / 0.30 | 0 / 0.31 |

- **Exact:** 4 of 12 families gain exact accuracy with LoRA-AdamW, and 7 with full AdamW.
- **Cell:** cell accuracy improves for every family under AdamW, from +0.05 (`YP3iGGtt`) to +0.68 (`Ept4U7XM`, a colour-mapping rule).
- **Changed rule:** in every setting-1 family no method reaches the new rule. Old-rule accuracy goes to 0 under full AdamW in all five families, and under LoRA-AdamW in four (`9NqP9sGU` keeps 0.74).

## 5. Retention (familiar families, adapter or adapted weights active)

| method | exact @16, mean over 17 sessions (min–max) | cell @16 |
|---|---|---|
| frozen | 0.105 | 0.774 |
| LoRA-SGD | 0.102 (0.079–0.105) | 0.774 |
| LoRA-AdamW | 0.026 (0.000–0.105) | 0.653 |
| full AdamW | 0.006 (0.000–0.053) | 0.510 |

Adaptation interferes with familiar families while it is active. A per-task LoRA adapter can be detached afterwards (zero forgetting by construction); full fine-tuning cannot.

## 6. Compute (measured, M5 MPS on AC power)

| | LoRA-SGD | LoRA-AdamW | full AdamW |
|---|---|---|---|
| Trainable parameters | 16,384 | 16,384 | 409,030 |
| Adaptation time per step (main run, including prediction before reveal) | 0.38 s | 0.38 s | 0.33 s |
| Adaptation per session (16 steps, 64 examples, about 37k tokens) | 6.1 s | 6.0 s | 5.3 s |
| Peak MPS driver memory | 2.18 GB | 2.18 GB | 2.18 GB |
| Adaptation loss, step 1 → 16 (mean over sessions) | 3.37 → 3.26 | 3.37 → 1.74 | 3.37 → 1.12 |

The profile stage, run alone, measured 0.09–0.15 s per step at 1.1 GB. The main run's figures include other work in the same process.

- **Adaptation efficiency vs inference efficiency.** Adaptation costs about 6 s, or 16 forward–backward passes over 4 examples, per new rule. Inference is unchanged by LoRA, at about 0.79 s per evaluation pass of 40 queries with read-outs at all 16 loops.
- **Learned halting (Task 3 head, secondary).** On adapted models in setting 2 it keeps the accuracy with about 2.4–2.9 mean loops, for example LoRA-AdamW: 4.2% query exact at 2.8 loops (τ = 0.84).

**Budget** (shared watchdogs; ledgers in `runs4/`):
- **GPU:** **1,104 of 1,800 s** (profile 17, sweep 248 + 259 for the re-run, main 580).
- **CPU:** **237 of 900 s**, including the privileged setup (16 s) and analysis. Unit tests add about 10 s.

## 7. Decision criteria

| criterion | result |
|---|---|
| 1. Low-rank adaptation improves unfamiliar-family or changed-rule exact accuracy by ≥ 5 points with a positive paired CI | **Not met.** LoRA-AdamW: +4.4 [2.9, 6.0] on unfamiliar families (CI positive, but the point estimate is below 5) and 0 on the changed rule. Full AdamW reaches +5.0 [3.1, 6.9], but it is the diagnostic, not low-rank. |
| 2. Improvement observed on fresh evaluation instances | **Yes**, on instances never used for gradients: +4.4 points exact and +18.7 points cell (setting 2). |
| 3. Does adaptation improve accuracy at smaller reasoning depths? | **Yes, for LoRA:** its exact accuracy is fully present by loop 4 (frozen: 0 at every depth), and the cell gain is +12 points already at loop 1. Full AdamW gains need 8–16 loops. |
| 4. Steps and compute to acquire a useful rule | Cell-level structure improves from step 1. Exact solutions appear only at step 16 (64 examples, about 37k tokens, about 6 s on M5), and only in 4 of 12 families. Within this budget no rule is acquired reliably (best family 35%). |

## 8. Is low-rank adaptation viable, and does this support a gradient-informed update generator?

**Viability:**
- **Evidence for:** LoRA-AdamW matches full fine-tuning with 4% of the parameters, improves every unfamiliar family at cell level, and makes correct answers available at shallower depth.
- **Evidence against:** at 16 steps on 64 examples it rarely produces exact rules. It cannot override a known colour rule; it only destroys it. Plain SGD at these learning rates is ineffective.

**Support for a generator: weak.**
- **For:** there is a real, measurable gradient-update signal on fresh instances (cell +18.7 points), with large per-family variation, which a generator could learn to predict or produce in fewer steps.
- **Against, first:** the ceiling demonstrated here is low (4.4% exact, below the 5-point criterion).
- **Against, second:** the changed-rule failure (old rule erased, new rule not learned) suggests the adapted directions do not yet encode a rule change. A generator trained to imitate these updates would inherit that ceiling.

**Recommendation.** Before training a generator, establish a stronger gradient-based ceiling. Candidate changes are more steps or examples, higher rank, or a target loss on the changed-rule probe; each is a new experiment, not run here. Treat the generator's first target as beating 16-step LoRA-AdamW at a lower cost.

## 9. Limitations

- **Statistics:** a single seed per session, one adaptation order per family, and evaluation sets of 23–40 episodes per family, so per-family numbers are noisy.
- **Selection:** the sweep tie-break was changed after the first sweep, using dev data only.
- **Settings:** setting 1 uses familiar base families (deviation explained in §1). The changed rule is a colour permutation only.
- **Retention:** measured with adapters active, not detached.

## 10. Artifacts

| artifact | path |
|---|---|
| Code | `srsi_model/adapt.py`; `scripts/task4a_setup.py`, `task4a_run.py`, `task4a_analyse.py`, `plot4a.py` |
| Tests | `tests/test_adapt.py` |
| Configuration | `configs/task4a.json` |
| Results | `runs4/setup.json`, `profile.json`, `selected_lr*.json`, `sweep_reports.json`, `main_report.json.gz` (evaluator reports), `analysis.json` |
| Figures (`runs4/figures/`) | `1_accuracy_vs_adaptation_steps`, `2_accuracy_vs_depth_after_adaptation`, `3_per_family`, `4_retention`, `5_adaptation_loss` |
