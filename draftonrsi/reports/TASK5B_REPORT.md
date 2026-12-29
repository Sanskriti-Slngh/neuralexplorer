# Task 5B report: backbone rule-induction training pilot (dev only)

> **Post-review note (see `reports/TASK5B_REVIEW.md`).** (1) `exact_on()` mis-ordered per-sample results; P1's group metrics were 0 before and after the fix, and no number in this report changes. (2) §5's leading hypothesis (the positional encoding prevents D4) is **not supported**: the unchanged backbone learns isolated FLIPH and ROT90, including variable sizes, without demonstrations. (3) The reported cell accuracy for D4 and SHIFT is mostly background (within 6 points of an all-background prediction).

Date: 2026-12-29.
- **Model:** the unchanged 409,030-parameter looped Transformer, trained from scratch (seed 0; no earlier checkpoint).
- **Data:** fresh online episodes from the Task 5A generator.
- **Scoring:** dev only, through the out-of-process evaluator. **The sealed evaluation pool was never touched.**
- **Not done:** no ARC-AGI access; no generator, verifier, halting or extra curriculum levels.

## Answers

| question | answer |
|---|---|
| 1. Can the backbone execute the fundamental operations? | **Partly.** RECOL 34%, CROP 21% and SHIFT 14% exact (all episodes, loop 16). **ROT90, FLIPH and FLIPV: 0%** at every depth and at every evaluation, despite about 20k training episodes each. |
| 2. Can it infer the correct operation from demonstrations? | **Barely.** Contrastive complete-group accuracy is 4.1% (95% CI 1.0–8.2), against 0 for any query-only predictor. Removing the demos drops all-episode exact from 9.7% to 0.9%, so the demos matter. |
| 3. Does it genuinely use input–output pairings? | **No evidence.** Pairing-group accuracy is 0%. Because every pairing group uses ROT90, FLIPH or FLIPV, which the model cannot execute at all, this pilot **cannot separate pairing use from operation execution**. The test is confounded, not passed or failed on pairing alone. |
| 4. Does it generalise to unseen recolouring parameters? | **Partly.** Held-out pairs score 29.1% exact against 38.6% for seen pairs (ratio 0.75; n = 55 and 57; wide CIs). |
| 5. Does additional reasoning depth help? | **Modestly, saturating by loop 8.** All-episode exact is 3.8% / 5.5% / 8.5% / 10.2% / 9.7% at loops 1 / 2 / 4 / 8 / 16; RECOL rises from 3.5% to 42% by loop 8. |
| 6. Is the revised environment suitable for further RSI research? | **The environment did its job; the backbone is not yet a usable substrate.** The diagnostics worked as designed: query-only controls are 0 by construction, the counterfactual swaps were measurable, and the pilot isolated a specific capability gap (whole-grid geometric remapping). Generator or RSI work should not start until the backbone can execute the D4 operations, because the pairing-dependence test depends on them. |

**All but one of the preregistered criteria fail** (§4). Performance was still improving at the budget limit for single, contrastive and recolouring episodes, but **not** for the D4 operations, which stayed flat at about 0 for all 40 minutes.

## 1. Protocol (recorded before training, `configs/task5b.json`, commit `51693a1`)

- **Data:** fresh episodes from `srsi_env/stream.py`, produced in a background process.
  - **Mixture by episode count:** 30% single / 30% contrastive / 40% pairing.
  - **Balance:** rotating operation types, contrastive kinds (geometric, recolour, mixed) and pairing pairs, each retried until accepted.
  - **Exclusions:** seed namespace disjoint from the dataset build; all 14 held-out recolour pairs excluded; any episode or query input present in the dev or eval public files rejected (public hashes only).
  - **Model input:** demonstrations and query only, with no group identifiers or programs.
- **Batches:** randomised length buckets over **units**, so complete groups stay in one batch (tested). Each fresh 1,024-episode shard was used for **2 passes** with re-bucketing, to stay within the CPU budget. That gave 90,150 unique episodes and 177,401 presentations.
- **Loss and depth:** cell cross-entropy averaged **per example**, plus 0.5 × (CE(height) + CE(width)), averaged over examples (1 query per episode, so equal episode weighting). One depth d ~ U{1..16} per batch, **supervised at d only**, with no adaptive scaling. Realised counts were 561–639 batches per depth.
- **Optimiser:** AdamW (β 0.9, 0.95), weight decay 0.05, gradient clip 1.0, 8,192-token batches, per-loop gradient checkpointing. Warm-up over 5% of the planned steps, then cosine decay from 1e-3 to 1e-4. The 9,048 planned steps came from a profile of 0.265 s per step.
- **Checkpoint selection** (fixed before results): the periodic checkpoint with the highest dev exact-episode accuracy at loop 16. That was the final one, step 9,460.

**Actual training mixture:**
- **Episodes by kind:** single 28,581 / contrastive 28,582 / pairing 38,110.
- **Operations:** ROT90 20,479 / FLIPH 20,403 / FLIPV 20,580 / RECOL 19,126 / SHIFT 7,490 / CROP 7,195. The geometric ops are over-represented because pairing groups use only D4 ops.
- **Recolour parameters:** 58 pairs seen, 226–518 times each, none held out.

## 2. P1: overfit sanity check (256 fixed training episodes, 151 of 180 GPU-s)

**Result:** 687 steps at lr 3e-3 reached **0.4% exact** at loop 16, with 0% complete groups. **The target of ≥ 90% was missed.**

**Diagnosis: insufficient optimisation, not a broken pipeline.**
- **Loss fell:** from 6.8 to about 1.1–2.2, and gradient norms were healthy.
- **Pipeline verified on CPU with oracle logits** built from the true answers: loss 0.000, 100% exact, and decoded grids equal to every answer.
- **The model underfits:** 64% dims, 76% cell, 1.6% exact with true dimensions.
- **History is consistent:** this architecture previously needed about 500 steps with 5-depth supervision to overfit only 16 samples. Here it had 16× more episodes, and each depth was supervised only 1/16 of the time.

P2 therefore went ahead from a **fresh** initialisation. The P1 checkpoint is kept (`runs5b/p1_overfit.pt`) but was not used.

## 3. P2: main pilot (40 training minutes)

**Run:**
- **Exposure:** 9,460 steps, 177,401 examples, 64.6M tokens; median step 0.243 s; about 2.1 GB of MPS memory.
- **Data supply:** the producer stalled training for only 3.2 s in total.
- **Schedule:** ended at lr 1e-4.

**Dev learning curve** (loop 16):

| training minutes | 10 | 20 | 30 | 40 |
|---|---|---|---|---|
| all episodes, exact | 0.029 | 0.030 | 0.076 | **0.097** |
| single, exact | 0.051 | 0.051 | 0.091 | **0.113** |
| contrastive, complete-group | 0.000 | 0.010 | 0.031 | **0.041** |
| pairing, complete-group | 0 | 0 | 0 | **0** |
| removed demos, exact | 0.000 | 0.006 | 0.008 | 0.009 |
| dims / cell | 0.68 / 0.71 | 0.80 / 0.73 | 0.85 / 0.75 | 0.86 / 0.77 |

**Per-operation trend** (best depth at each evaluation): **ROT90 0.000 → 0.000, FLIPH 0.008 → 0.000, FLIPV 0.000 → 0.007**, against RECOL 0.000 → 0.366, CROP 0.044 → 0.206, and SHIFT 0.195 → 0.138, which declined slightly.

**Selected checkpoint** (step 9,460; single scored dev evaluation, raw report in `runs5b/selected_dev_report.json.gz`):

| loops | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| all episodes, exact | 0.038 | 0.055 | 0.085 | **0.102** | 0.097 |
| single, exact | 0.055 | 0.069 | 0.091 | 0.109 | 0.113 |
| contrastive, exact episode | 0.046 | 0.078 | 0.143 | 0.171 | 0.152 |
| contrastive, complete-group | 0.010 | 0.010 | 0.052 | 0.052 | 0.041 |
| pairing, exact episode and complete-group | 0 | 0 | 0 | 0 | 0 |
| RECOL seen / held-out | 0.035 / 0.055 | 0.140 / 0.109 | 0.368 / 0.255 | 0.421 / 0.309 | 0.386 / 0.291 |
| dims (secondary) | 0.82 | 0.85 | 0.86 | 0.87 | 0.86 |
| cell (secondary) | 0.72 | 0.74 | 0.76 | 0.77 | 0.77 |

**Per operation, all dev episodes, loop 16:** ROT90 0.000, FLIPH 0.000, FLIPV 0.000, SHIFT 0.138, CROP 0.206, RECOL 0.339.

**Demonstration-use diagnostics** (loop 16):

| condition | contrastive | pairing | all episodes |
|---|---|---|---|
| original demos (exact episode) | 0.152 | 0.000 | 0.097 |
| removed demos | – | – | 0.009 |
| query-only control (complete-group, any deterministic predictor) | 0 by construction | 0 by construction | – |
| unordered-demo control (complete-group) | – | 0 by construction (members share unordered demos) | – |
| randomly shuffled pairings (exact episode) | 0.115 | 0.000 | 0.070 |
| **valid counterfactual swap**, unconditional | 0.147 | 0.000 | – |
| **valid counterfactual swap \| original correct** | **0.381** (n = 42 ordered pairs; CI 0.06–0.61) | undefined (no correct originals) | – |
| prediction changes when demos are swapped | 0.734 | 0.107 | – |

**Reading the diagnostics:**
- **Contrastive groups:** the model's answers depend on the demos (73% of predictions change when demos are swapped). When it gets one member right, it gets the swapped member right 38% of the time. That is rule-following in a minority of cases, below the 50% criterion.
- **Shuffled demos:** on contrastive episodes they still score 0.115 against 0.152 original. Shuffled demos are *inconsistent* for these episodes (Task 5A audit), so this reflects partial reliance on unpaired content, such as which colours appear in the outputs. It is not evidence of rule induction either way.
- **Pairing groups:** predictions barely change between members (11%), consistent with the model producing a pairing-independent (and wrong) transformation.

## 4. Preregistered pilot criteria (loop 16, selected checkpoint; group-level bootstrap CIs)

| criterion | value | result |
|---|---|---|
| single-operation exact ≥ 0.50 | 0.113 (CI 0.077–0.153) | **fail** |
| every operation type ≥ 0.25 | ROT90 0, FLIPH 0, FLIPV 0, SHIFT 0.14, CROP 0.21, RECOL 0.34 | **fail** |
| contrastive complete-group ≥ 0.25 | 0.041 (CI 0.010–0.082) | **fail** |
| pairing complete-group ≥ 0.25 | 0.000 (CI 0–0) | **fail** |
| counterfactual \| original correct ≥ 0.50 | contrastive 0.381 (CI 0.06–0.61, n = 42); pairing undefined (n = 0) | **fail** |
| held-out recolour ≥ 0.5 × seen (seen reported) | held-out 0.291 vs seen 0.386 (ratio 0.75) | **pass** |
| pairing better than unordered-demo control (0 by construction) | 0.000 (CI 0–0) | **fail** |

**Was it still improving at the limit?** Yes overall. Between 30 and 40 minutes, single exact went 0.091 → 0.113, contrastive groups 0.031 → 0.041, and RECOL 0.25 → 0.37, so a longer run would likely raise these numbers. The D4 operations, however, show **no improvement at any point**, which more training time alone is unlikely to fix.

## 5. Diagnosis: why D4 fails (hypotheses, not tested here)

Whole-grid rotations and reflections require each output cell (r, c) to attend to a *transformed* input coordinate, such as (r, W−1−c) or (H−1−c, r). This depends on the query's dimensions and, for ROT90, on swapping rows and columns.

The current fixed sinusoidal encoding puts rows and columns in separate halves of the embedding, and measures position from the top-left corner. That makes shifts (relative offsets) and per-cell recolouring easy to express by attention. It gives no direct handle on **mirrored or transposed coordinates relative to the grid size**.

The v2 ARC-Mini backbone also scored 0% on its one rotation family (`bNToUif2`). Candidate causes:
1. **Positional encoding:** the encoding cannot easily express mirrored or transposed coordinates relative to the grid size.
2. **Supervision:** uniform single-depth supervision gives each depth only about 1/16 of the batches.
3. **Training budget:** 40 minutes on the M5 is short.

Separating these would need new experiments, which are **not run here, as instructed**.

## 6. Budget (measured; shared watchdogs)

| budget | cap | used |
|---|---|---|
| P1 GPU (`runs5b/gpu_ledger_p1.json`) | 180 s | 151.3 s |
| P2 GPU (`runs5b/gpu_ledger_p2.json`), including profile, 4 periodic and 1 final dev evaluation, and 2 analysis evaluations | 3,000 s | 2,494.6 s |
| CPU (`runs5b/cpu_ledger.json`), including the background generator, trainer host, evaluator processes, the 5A rebuild check (11.9 s) and analysis | 900 s | about 655 s, plus about 10 s of unit tests and checks |

- **Dev use:** dev was scored 7 times (4 periodic, 1 final in training, 2 analysis runs, because the first analysis crashed on an empty bootstrap after scoring). This was dev only, with no selection beyond the preregistered rule.
- **Eval pool:** the sealed eval pool was never scored.

## 7. Artifacts

| artifact | path |
|---|---|
| Code | `srsi_env/stream.py`; `scripts/task5b_train.py`; `scripts/task5b_analyse.py` |
| Tests | `tests/test_task5b.py` (4 tests: per-example loss, schedule, stream mixture, exclusions, group-atomic packing) |
| Configuration | `configs/task5b.json` |
| Checkpoints | `runs5b/ckpt_step{2378,4802,7162,9460}.pt` (with optimiser state); `runs5b/final.pt`; `runs5b/p1_overfit.pt` (P1 only) |
| Metrics | `runs5b/p1.json`, `p2.json` (training log, evaluations, stream statistics), `p2_profile.json`, `analysis.json`, `selected_dev_report.json.gz` |
| Figures (`runs5b/figures/`) | `1_learning_curves.png`, `2_accuracy_vs_loops.png`, `3_per_operation.png` |
