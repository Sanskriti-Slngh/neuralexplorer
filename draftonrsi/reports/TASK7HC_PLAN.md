# Task 7H-C plan: is there support-dependent improvement headroom in the flood-fill environment?

**Status:** plan, plus one inference-only inspection (§1). Nothing has been trained.
- **Unchanged:** H1, every existing result and checkpoint, the S0 backbone, the environment, the rank-4 edit space (τ = 0.1), and the evaluation framework.
- **Not done:** no generator redesign, no new backbone, no sealed data. Diversity and support dependence are **not** rewarded for their own sake. The question is only whether family-specific modifications *improve performance*.

## 1. H1 edit variation across supports (done; inference only)

**What was run:** `scripts/task7hc_inspect.py`, output `runs7hc/h1_inspection.json`; CPU, 15.1 CPU-s on `runs7hc/cpu_ledger_checks.json`. It uses the trained 7H-B H1 (`runs7hb/ckpt_slim/e2e_H1.pt`) and the 64 held-out val_in supports (16 per family).

**A fact about the projection:** the trust-region projection rescales B by **one scalar per matrix**. So the *direction* of every matrix edit is identical before and after projection, and the projection can suppress only *magnitudes*.

| quantity (per matrix; range over the 8 matrices) | value | reading |
|---|---|---|
| raw (pre-projection) edit norm / τ‖W‖ | **2.5–7.9** | H1 always overshoots the bound |
| projection binding share | **1.00** on every matrix | always binding |
| raw-norm CV across supports | 0.001–0.043 | little magnitude variation even before projection |
| projected-norm CV across supports | **0.0000** | **magnitude variation fully suppressed** |
| pairwise cosine of edit directions (identical pre and post) | mean **0.9989–1.0000**, min 0.9976 | **directional collapse** |
| within-family vs across-family cosine | 0.9994–1.0000 vs 0.9988–1.0000 | no family structure worth the name |
| projected edit: mean relative deviation from the mean edit | 0.0004–0.0315 per matrix; 0.013 for the whole edit | edits differ by about 1% |
| family-centroid offset / within-family spread (whole edit) | DN 2.22, SH 1.11, R 0.40, RM 0.27 | a **detectable but tiny** family signal (centroid cosines ≥ 0.9998) |
| latent (pre-head) relative deviation across supports | 6.27 (`blocks.0.qkv`), 0.39 (`blocks.1.ff1`), 0.007–0.036 elsewhere | latents do vary for two matrices, but the variation does not reach the edit directions |
| cosine of H1's mean edit vs C1's dense edit | **0.49** | H1 found a different global edit from C1 |

**Diagnosis (measured):** **both** effects are present and separable.
1. **Directional collapse inside H1:** the directions are nearly identical before any projection.
2. **Total magnitude suppression by the binding trust region:** raw edits of 2.5–7.9 τ are all clipped to τ.

**Where H1 loses the variation (hypothesis):** variation present in two matrices' latents is lost before the edit. Candidates are the L2 normalisation of latents before the heads (the D2L design) and the heads' insensitivity to it. This is a hypothesis, not established.

**What the inspection cannot tell us:** whether a *different* edit per family would actually help. That is §2.

## 2. Diagnostic: do families benefit from different rank-4 edits beyond C1?

### 2.1 Arms

**Common setup:** every arm uses
- the S0 base and the rank-4 edit space with τ = 0.1 (the generator's exact space);
- **C1's objective**: the generator's outer objective (reasoning + compute surrogate + retention hinge + magnitude) plus the support multi-depth loss (`scripts/task7poc.c1_loss`);
- episodes from the existing 7-PoC training cache (`runs7poc/cache`, about 800 episodes per family). No new data is generated.

**Starting point:** all edits **start from C1's factors**, so every arm measures improvement *beyond* the strong global edit, under an equal compute budget.

| arm | training episodes | steps (× 4 episodes) | question |
|---|---|---|---|
| **E_f**, f ∈ {R, SH, RM, DN} | family f only | 250 | can a family-specific edit beat C1 on family f? |
| **C1+mix** (equal-compute control) | the 5-family mixture (as C1) | 250 | does the same amount of extra training, *not* family-specific, help equally? |
| *(diagnostic, budget permitting)* **E_f^τ2, C1+mix^τ2** | as above, **τ = 0.2** | 250 | does the trust-region bound cap specialisation headroom? This leaves the preregistered edit space and is labelled as such. |

**Optimiser:** AdamW, lr 3e-4, 10-step warm-up, cosine to 10%, clip 1.0, τ-projection at every step. The lr is fixed in advance and not tuned; it is the same for every arm.

### 2.2 Evaluation (validation only; inference; no adaptation)

- **The cross-family matrix:** for every edit e ∈ {E_R, E_SH, E_RM, E_DN, C1+mix, C1} and every family g, compute W(e; g) over the 32 val_in episodes of family g, with episode-level paired CIs. Also acc(8) and acc(1..16) for each (e, g).
- **Retention:** val_ret acc(8) and W under each edit, including the three-sided subset.
- **Generalisation** (reported): val_out (DG) and val_hard (long SH) under each edit.
- **Deployment depth:** T_dep for α₀, per (e, g), chosen on episodes 0–15 and reported on 16–31 (the 7H-B halves).
- **Residual directions:** R_e = ΔW(e) − ΔW(C1). Report the pairwise cosines between the E_f residuals, and the residual norms, to see whether families want different directions.

### 2.3 Prospective criteria

**P1, family-specific headroom beyond C1** (per family f):
- **improvement:** W(C1+mix; f) − W(E_f; f) ≥ 0.25 loops, with paired 95% CI lower bound > 0;
- **correctness:** acc(8)(E_f; f) ≥ acc(8)(C1+mix; f) − 0.01;
- **retention:** val_ret acc(8)(E_f) ≥ that of C1+mix − 0.02.

**Headroom exists** if P1 holds for **at least 2 of 4** families.

**P2, matched beats mismatched** (per family g passing P1): W(E_g; g) is lower than W(E_f; g) for every f ≠ g, with paired CI lower bound > 0 against the best mismatched specialist.

**Specificity holds** if P2 holds for at least 2 families.

**Interpretation (fixed now):**

| P1 | P2 | reading |
|---|---|---|
| ✓ | ✓ | **genuine family-specific headroom**: support-dependent edits would improve reasoning efficiency here. H1's collapse then leaves performance on the table, and a support-dependent generator objective or architecture is justified. That is a next-task decision, not automatic. |
| ✓ | ✗ | extra training helps *generically*: C1 is under-trained, not family-limited. No evidence for support dependence. |
| ✗ | – | within this edit space, C1 is near-optimal for every family: **no support-dependent headroom**. H1's support-independence is then *rational*, and support dependence would need a different environment or edit space. |
| τ = 0.2 shows headroom that τ = 0.1 does not | | the trust region itself suppresses specialisation (a diagnostic of the edit-space choice) |

**Also reported:** the size of any headroom against the H1 − C1 gap (−0.36 W), and the residual-direction diversity.

### 2.4 Stopping, budget and evaluation order (lessons from 7H-B)

- **Budget reserved first:** the evaluation estimate is reserved *before* any training starts. The four E_f and C1+mix run only if training plus evaluation fits.
- **Priority order and stopping:** training first, then the cross-family matrix and retention. Then val_out and val_hard, then the optional τ = 0.2 arms with their evaluation. **A component that cannot fit stops the stage. It is never skipped in favour of later components** (the 7H-B bug).
- **Halt conditions:** non-finite loss, AC power (or the battery rule you set), or exceeding the cap.

### 2.5 Compute estimates (MPS; C1 trained at 0.54 s per 4-episode step in 7-PoC)

| stage | estimate |
|---|---|
| E_f × 4 + C1+mix: 5 × 250 steps × 0.54 s | about 11.5 GPU-min |
| evaluation: 6 edits × 128 val_in episodes (inference) + val_ret + val_out + val_hard | about 2 GPU-min |
| **primary total** | **about 14 GPU-min** |
| optional τ = 0.2 arms (5 more) + their evaluation | about 13 GPU-min |
| CPU (smoke at toy size, tests) | about 2 CPU-min |

**Requested caps:** 15 GPU-min (primary only), or 28 GPU-min with the τ = 0.2 diagnostic; 5 CPU-min.

## 3. Limitations

- **Single seed:** one seed per edit; CIs are over episodes. 250 steps from C1 is a short continuation, so headroom found here is a **lower bound** under this budget, not an exhaustive search.
- **Training data overlap:** the specialists reuse the episodes C1 trained on (the family-f subset of the cache). They see each family-f episode about 1.25 times, against C1's 1 time.
- **Validation reuse:** validation sets were used in 7H-B. No sealed data is used; any positive result needs confirmation on a fresh sealed split later.
- **Scope of families:** the families vary input structure, not the rule (as before). "Family-specific" means distribution-specific computation.

## 4. Amendment before execution (reviewer approval of `dda3bc2`)

- **Scope:** **primary diagnostic only**, with a hard cap of **15 GPU-min**, 5 CPU-min. The optional τ = 0.2 arms are **not run**.
- **Unchanged:** arms, equal-compute control, prospective criteria (P1, P2, thresholds) and evaluation priorities. No automatic extension of training, no H1 redesign, no sealed data.
- **Corrected interpretation of negative results** (this replaces the "✗ –" row of §2.3):
  - **If P1 fails,** the report says only: **"meaningful family-specific headroom beyond C1 was not demonstrated under the tested conditions"** (250 steps from C1, τ = 0.1, fixed lr 3e-4, one seed).
  - **It does not say** that C1 is near-optimal, or that specialisation is impossible.
  - **The same wording applies** to the "✓ ✗" row: generic improvement is reported as observed under these conditions.
- **Training trajectories:** recorded so that plateauing can be told apart from insufficient optimisation.
  - the training objective every 5 steps;
  - every 50 steps, the validation W of each specialist on its own family, measured on the selection half (episodes 0–7) only.
- **Budget reservation:** the core evaluation (the cross-family matrix and retention) is **reserved before training**.
  - An arm starts only if its estimate fits within (cap − reserve − used).
  - If an arm cannot fit, training stops; the core evaluation still runs on the completed arms; this is reported.
