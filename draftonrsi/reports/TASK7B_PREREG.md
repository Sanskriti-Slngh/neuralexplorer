# Task 7B preregistration: computational self-improvement pilot

Continues from `e209d41` (TASK7A_DESIGN.md), with the approved settings and amendments A–D.

**Status:**
- **Done:** implementation, tests, data build (validation and sealed sets), episode cache, profiling, smoke tests.
- **Not done:** no substantive training. No S1, specialist, rank-4 or generator run has happened; only the end-to-end smoke test, at toy size on CPU, into `runs7b/smoke/`.
- **Next:** stop for the independent source-code review.
- **Preserved:** every earlier result, checkpoint and verdict.

## 1. Approved settings (fixed)

| setting | value |
|---|---|
| primary reasoning depth | T_max = 8 loops; loops 9–16 diagnostic only |
| multi-depth weight | λ_c = 1 for every method |
| adaptation | K = 4 (primary); K = 8 diagnostic only |
| bases | **S1 primary**, S0 (`runs5dr/ckpt/flood_original_step5000.pt`, sha256 `37e09898…`) secondary |
| meta-gradient | first order |
| generator | the 6C-T stabilised `UpdateGenerator(stabilized=True)`, G1, freshly initialised (seed 0). 40,098 parameters; rule_dim 144. |
| edits | rank 4 on the 8 block matrices `blocks.{0,1}.{qkv, proj, ff1, ff2}` (16,384 coordinates). Trust region τ = 0.1 (relative Frobenius norm per matrix). |
| budgets | GPU ≤ 40 min (`runs7b/gpu_ledger.json`, cap 2,400 s, every 7B GPU stage including profiling); CPU ≤ 10 min (`runs7b/cpu_ledger.json`, cap 600 s) |
| power | AC power is required for GPU stages (checked, and logged to `runs7b/power_log.jsonl`) |
| not authorised | Task 7C main training; speculative verification; recursive self-modification; a new backbone |

## 2. Data (`srsi_env/flood_families.py`, `srsi_env/flood_store.py`; built, `runs7b/data/`)

### 2.1 Function and families

**The function is fixed (amendment D):** every episode uses 4-connected flood fill from the colour-2 seed, with colour-5 walls. `flood`, the grid hash and `has_unreachable` are bit-identical to Task 5D-R (tested). Episodes vary only the **input distribution**, through a family f and episode parameters θ. Support and query instances are i.i.d. from P(x | f, θ).

| family | θ (episode level) | sides | role |
|---|---|---|---|
| R: sparse random | ρ ~ U(0.15, 0.45); size small 4–5 / large 5–6 | 4–6 | train |
| SH: horizontal serpentine | gaps alternating / random; closed-corridor p ∈ {0.1, 0.3}; block p ∈ {0, 0.1} | 5–6 | train |
| RM: rooms | partition v / vh; door p ∈ {0.5, 0.8}; clutter ∈ {0.05, 0.12} | 5–6 | train |
| DN: dense random | ρ ~ U(0.45, 0.6) | 4–6 | train |
| DG: diagonal walls | period 3/4, offset, main/anti orientation, gap rate ∈ {0.15, 0.3} | 4–6 | validation-only held-out |
| SV: vertical serpentine | as SH, transposed | 5–6 | sealed test held-out (orientation) |
| SP: ring / spiral | door p ∈ {0.6, 0.9}; solid core; radial wall | 5–6 | sealed test held-out (topology) |

**Constraints:**
- every instance has d ≥ 2;
- even-indexed support and query instances must contain unreachable empty cells (≥ 50% per set);
- instances are distinct within an episode;
- **hard** episodes are SH with d ≥ 14 for every instance.

**Research-only metadata** (family, θ, d, unreachable flags) is stored in `Episode.meta` and `<split>.meta.json`. No model-visible function accepts it (tested).

### 2.2 Splits (built; `runs7b/data/manifest.json`, `runs7b/data_report.json`)

Every episode has 16 support and 64 query instances.

| split | episodes | queries | sealed | mean d / max d per family | unreachable share |
|---|---|---|---|---|---|
| val_in | 128 (32 × R, SH, RM, DN) | 8,192 | no | R 6.1/15, SH 6.9/20, RM 5.6/18, DN 3.9/13 | 0.74 / 0.80 / 0.85 / 0.96 |
| val_out | 32 DG | 2,048 | no | 6.2/18 | 0.82 |
| val_hard | 32 SH, d ≥ 14 | 2,048 | no | 14.7/20 | 0.61 |
| val_ret | 512 instances of the 5D-R base distribution | 512 | no | 5.6/16 | – |
| test_in | 100 (25 per training family) | 6,400 | **yes** | R 5.6, SH 6.6, RM 5.3, DN 4.1 | 0.78–0.94 |
| test_out | 50 SV + 50 SP | 6,400 | **yes** | SV 6.6/19, SP 10.7/22 | 0.85 / 0.62 |
| test_hard | 50 SH, d ≥ 14 | 3,200 | **yes** | 14.7/19 | 0.62 |
| test_ret | 512 base-distribution instances | 512 | **yes** | 5.6/15 | – |

**Model-free heuristics on validation queries** (exact): fill every empty cell scores 0.26 (R), 0.20 (SH), 0.15 (RM), 0.04 (DN), 0.18 (DG) and 0.39 (val_hard); copy scores 0. Correct spreading stopped after 8 steps scores 0.70–0.97, and 0.00 on val_hard, so val_hard needs more than 8 spreading steps. Sealed-set heuristics will be scored only at the final evaluation.

### 2.3 Exclusion (`runs7b/data_report.json → exclusion`)

**Prior grids** (146,696 unique; hashes regenerated):
- the 5D-R training stream (steps 1–5,000: 145,303 unique of 160,000 grids);
- the 5D-R profile batches (384);
- the 5D-R 320-grid development set;
- the 7A probes (760).

**Exclusion order:**
- validation splits exclude the prior grids;
- sealed splits exclude prior + validation;
- **every training stream excludes prior + validation + sealed** (177,246 hashes, `train_exclusion_hashes.json`; only hashes of input grids, no targets).

**Result:** no written split overlaps its exclusion set. The builder rejected 195–8,302 candidates per split as excluded or duplicate.

**Note:** the hard SH space is small, so hard grids repeat *across* episodes within a split (val_hard: 1,629 unique of 2,560 instances). They never repeat across splits.

### 2.4 Sealing

- **Sealed storage:** sealed query targets are in `<split>.targets.SEALED.pkl.gz` and readable only via `FloodData.targets(name, unseal=True)`. Every attempt, granted or refused, is logged to `sealed_access_log.jsonl`.
- **No pilot stage unseals.** The smoke run asserts zero sealed accesses. Every file is checked against its manifest sha256 on load.
- **Who unseals:** only a Task 7C final-evaluation stage, which does not exist yet.

### 2.5 Training streams (deterministic; `runs7b/cache/`, sha256 in `cache_manifest.json`)

- **External training** (S1, specialists, rank-4 controls): step s uses episode (fam = families[(s − 1) mod n], idx = (s − 1) div n): 16 support + 16 query instances, stream index range 0+. **The mixture at 4N steps sees exactly the union of the four specialists' first N episodes.**
- **Generator meta-training:** stream index range 100,000+, with each episode's 16 support, 32 query and 16 retention instances (5D-R base distribution). It is disjoint from the episodes S1 was trained on.
- **Overfit episodes:** index 200,000 (one per training family; 64 queries: 32 for the outer objective, 32 fresh).
- **Pre-generation:** 1,200 external episodes per family and the 150-step pilot stream are pre-generated on CPU (41.9 CPU-s), and tested identical to on-the-fly generation. This keeps CPU generation out of the GPU-timed runs: a serpentine episode costs about 34 ms to generate.

## 3. Models, objectives and stages

### 3.1 Objectives (`srsi_meta/flood_adapt.py`)

- **Per-loop loss:** ℓ_t(x) = mean cell CE + 0.5 (CE_H + CE_W) at loop t (identical to the Task 5B per-example loss; tested).
- **Multi-depth loss (support inner loss and external training):** L = mean_x ℓ_8(x) + (1/8) Σ_{t=1..8} mean_x ℓ_t(x).
- **Generator outer objective:** L_meta = ℓ̄_8(Q) + 1 · (1/8) Σ_t ℓ̄_t(Q) + 1 · max(0, ℓ̄_8(R; edited) − ℓ̄_8(R; unedited) − 0.01) + 0.1 · mag + 0.01 · smooth, where Q is the held query set and R the retention set.
- **External training of full parameters** (S1, specialists): the multi-depth loss only.
- **External training of a rank-4 edit** (rank-4 controls): multi-depth loss + 0.1 · mag, through the same τ-projection the generator's edits get.
- **Optimisation for external training:** AdamW (0.9, 0.95), no weight decay, 50-step warm-up, cosine to 10%, clip 1.0, batch 32. Learning rates are fixed in advance and not tuned: 3e-4 for full parameters, 1e-3 for rank-4 edits.
- **Optimisation for meta-training:** AdamW (0.9, 0.95), 5% warm-up, cosine to 5%, clip 1.0, meta-batch 4.

### 3.2 Stage order (`scripts/task7b.py`; each GPU stage checks AC power and refuses to start if its profiled estimate exceeds the remaining budget)

| # | stage | content | estimate (GPU-s) |
|---|---|---|---|
| 1 | profile | done (20.7 s; §6) | – |
| 2 | build + cache | done (CPU) | – |
| 3 | `s1` | **S1 = S0 fine-tuned on the training-family mixture, 4,800 steps.** It is also the equal-total-compute mixture of the specialist gate (4 × 1,200). | 260 |
| 4 | `specialists` | one full-parameter specialist per training family from S0, 1,200 steps each | 260 |
| 5 | `gate_full` | common target, generic headroom (S0 vs S1), full-parameter specialisation headroom (**Gate F**) | 60 |
| 6 | `rank4` (only if Gate F passes) | from S1: one rank-4 edit per family (1,000 steps each) and one shared rank-4 edit on the mixture (4,000 steps; equal total compute) | 520 |
| 7 | `gate_rank` | rank-constrained headroom (**Gate R**) | 60 |
| 8 | `tune` (only if Gate R passes) | conventional task-local baselines on S1 | 160 |
| 9 | `overfit` | G1 fixed-episode overfit check (**Gate O**) | 300 |
| 10 | `pilot` (only if Gate O passes) | G1 meta-learning-rate pilot | 720 |
| – | **total estimate** | about 2,340 of 2,400 GPU-s. If earlier stages overrun, later stages are refused, never truncated. | |

## 4. Metrics (amendments B and C)

### 4.1 Definitions

E[x, t] = 1 if the decoded prediction after loop t matches the target exactly (size and every cell), for t = 1..16.

| quantity | definition | what it is |
|---|---|---|
| acc(t) | mean_x E[x, t] | accuracy at fixed depth t |
| **W** (primary frontier summary) | Σ_{t=1..8} (1 − acc(t)) = mean_x of the number of loops ≤ 8 with a wrong answer | **a frontier summary only.** It is *not* executed loops, not latency and not realised acceleration. |
| executed loops | the loops a deployed policy actually runs (fixed depth: T; stability halting: mean stop loop) | compute actually spent |
| oracle first-correct depth t\* | min{t : E[x, t]} | **oracle diagnostic, not deployable** |
| sustained depth t_s | min{t : E[x, u] for all u ∈ [t, 8]} (and to 16) | oracle diagnostic |
| **common accuracy target α** | pooled val_in acc_S1(8) − 0.01, computed **once from S1 on validation** (`runs7b/common_target.json`) and applied unchanged to every method | – |
| deployment depth T_dep(m) | min{T ≤ 8 : val acc_m(T) ≥ α}; if none, **"fails to reach the target"** (α is never lowered) | deployable fixed-depth policy, chosen on validation only |
| inference FLOPs | T · F_loop(L) + F_read with merged edits (F_loop analytic, equal to the FLOP counter) | – |
| measured latency | fixed-depth inference with merged edits: CPU 1 thread batch 1, and MPS batch 256 | the realised-cost measure |
| stability halting (secondary) | stop at the first t ≥ 2 whose prediction equals the previous k ∈ {1, 2} loops'; forced stop at 8 | deployable; simulated from cached predictions (identical outcome) |

**Interpretation rule (amendment C):** realised acceleration is claimed only from a deployable policy that reaches α on held-out data, together with its measured latency. A lower W alone is never presented as acceleration.

**Pilot reporting:**
- accuracy at every loop 1–16; W; common-target depth; sustained correctness;
- full-parameter and rank-constrained headroom;
- retention on val_ret;
- generator health;
- adaptation and inference latency and FLOPs, with an amortisation estimate;
- training and validation curves; compute ledgers.

Everything is reported per family and pooled, on validation splits only.

### 4.2 Gates (enforced in code; a refused stage is not run, and no gate is relaxed)

- **Gate F, full-parameter specialisation headroom:**
  - H_f = W(S1) − W(spec_f) on family f's 32 val_in episodes, paired over episodes (bootstrap 95% CI).
  - **Pass:** H_f ≥ 0.5 loops with CI lower bound > 0 for at least 2 of 4 families.
  - **Comparison is at equal total compute:** S1 has 4,800 steps on the union of the specialists' data.
- **Gate R, rank-constrained headroom (amendment A):**
  - H^r_f = W(S1 + shared rank-4 edit) − W(S1 + family-f rank-4 edit), measured the same way.
  - **Pass (non-negligible):** H^r_f ≥ 0.25 loops with CI lower bound > 0 for at least 2 of 4 families.
  - **Also reported:** whether H^r_f ≥ 0.5 (the 7C P2 threshold) for any family, and the full-parameter and rank-constrained headroom side by side.
  - **If Gate R fails, stop for review** before any generator meta-training.
- **Gate O, fixed-episode overfit check** (TASK7A §13 criteria, preserved):
  - **Run:** G1 on S1, meta-trained for 200 steps at meta-lr 1e-2 on the 4 fixed episodes (meta-batch 4).
  - **Pass:**
    - W on those episodes' outer query sets falls by **≥ 1.0 loop** relative to S1;
    - acc(8) does not drop by more than 0.01;
    - healthy under TASK6CT_PREREG §3, unchanged: R1 finite; R2 no persistent internal-gradient collapse; saturation reported as warnings.
  - The fresh-query result is reported but is not part of the criterion.
- **Pilot:**
  - **Runs:** G1 at meta-lr ∈ {1e-3, 3e-3, 1e-2}, the **first 150 steps of the same 1,000-step schedule**, on the identical cached stream.
  - **Score:** val_in W (16 episodes per family) at K = 4.
  - **Selection:** `select_meta_lr`, the lowest W among healthy candidates. If none is healthy, that is reported prominently, and any fallback is diagnostic only.
  - The pilot selects nothing for 7C by itself; it is reported for review.

### 4.3 Conventional baselines (`tune`)

- **Methods:** SGD_dense, Adam_dense (dense ΔW on the 8 matrices, not rank-matched), LoRA_SGD, LoRA_Adam (the generator's exact rank-4 space with the same A₀). All use the same support multi-depth loss, K = 4 and τ = 0.1.
- **Grids:**
  - SGD: {0.01, 0.03, 0.1, 0.3, 1, 3};
  - Adam: {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2};
  - with at most two half-decade extensions at a selected boundary.
- **Selection:** mean val_in W over 4 episodes per family; ties go to the smaller rate. K = 8 is evaluated at the selected rate as a diagnostic.
- **lr₀ of the generator** = LoRA_Adam's selected rate.

## 5. Implementation and verification

**Files:**

| file | content |
|---|---|
| `srsi_env/flood_families.py` | families, θ, episodes, exclusion |
| `srsi_env/flood_store.py` | split files, manifest, sealed access |
| `srsi_meta/flood_adapt.py` | inputs, multi-depth losses, support representation, `adapt_flood`, outer objective, merged edits, frontier metrics, FLOPs |
| `srsi_meta/meta_train.py` | generic first-order meta-training, external training, monitor |
| `scripts/task7b.py` | stages, gates, ledgers, power, cache, smoke |
| `srsi_meta/generator.py` | **block-index descriptor fix**: the integer after a `blocks` segment. Before the fix, flood blocks 0 and 1 both read 0; grid and linear descriptors are unchanged. |

**Tests** (`tests/test_task7b.py`, 15 tests; full suite **164 passed**):

| required property | test |
|---|---|
| previous fingerprints unchanged | `test_block_descriptor_fix_and_previous_fingerprints_unchanged` (the Task 6B grid fingerprint, bit-identical; descriptors before and after); the whole suite, including the 6B/6C/6C-R/6C-T equivalence and fingerprint tests, passes |
| exact conventional equivalence at initialisation | `test_generator_at_init_equals_lora_adam_bitwise_on_flood` (G1 and metasgd vs LoRA-Adam, 3 steps, bit-for-bit, real S0 on CPU) |
| correct gradients through low-rank edits | `test_gradients_through_low_rank_edits_match_finite_differences` (float64, central differences, relative error ≤ 1e-6) |
| accumulation across repeated shared-block calls | `test_capture_accumulates_…`: one capture record per loop (8). The captured dense gradient Σ_t δ_t u_tᵀ equals autograd dL/dD to 1e-9 relative, and the B-sketch equals dL/dB · diag(1/‖A rows‖). |
| nonzero internal meta-gradients after initialisation | `test_nonzero_internal_meta_gradients_after_initialisation`: output layer and step sizes at step 1; every parameter group by step 3 |
| multi-depth loss and frontier metrics | `test_multi_depth_loss_and_frontier_metrics`: per-loop loss equals the 5B loss; hand-computed W, t\*, t_s, transitions, target depth, stability halting, FLOPs |
| no family / distance / θ in model-visible inputs | `test_model_visible_inputs_exclude_family_distance_and_theta`: Episode, dict, Held and metadata-carrying inputs are refused; tokens and outputs are independent of targets; edits are invariant to metadata changes |
| no query-target leakage | `test_no_query_target_leakage_into_adaptation`: Held is locked during adaptation; edits are identical when query targets are permuted, and only the outer objective changes |
| sealed exclusion and manifest integrity | `test_sealed_exclusion_and_manifest_integrity`: prior and validation exclusion; sealed refusal and logging; sha256 corruption detected; the training stream rejects excluded grids |
| merged vs unmerged equivalence | `test_merged_and_unmerged_edits_are_equivalent`: float64 ≤ 1e-10, float32 ≤ 1e-4 (observed ≤ 5e-5 on logits of magnitude ~29, i.e. about 1.7e-6 relative, accumulated over 16 loops of float32 re-association); identical exact matrices; weights restored bit-exactly |
| exact checkpoint resume | `test_meta_training_resume_is_exact`, `test_external_training_resume_is_exact` (full and edit) |
| cache equals on-the-fly generation | `test_cached_streams_equal_on_the_fly_generation` |
| end-to-end smoke | `scripts/task7b.py smoke`: every stage at toy size on CPU, gates bypassed, **0 sealed accesses** (`runs7b/smoke_stdout.log`) |

**What is not verified:**
1. **Bit-exactness on MPS:** equivalence and resume are tested on CPU. MPS kernels are not guaranteed deterministic, so GPU runs are reproducible to floating-point tolerance only.
2. **Real early-exit latency:** stability halting is simulated from cached predictions, which gives an identical outcome. Its *latency* under real early exit is not implemented in 7B; it is secondary and planned for 7C.
3. **Second-order mode on the flood model:** it is not exercised; it is out of scope.

## 6. Profiling (`runs7b/profile.json`; MPS, AC power, 96% battery)

| quantity | value |
|---|---|
| inference, MPS batch 256, ms per example at T = 1 / 2 / 4 / 6 / 8 / 16 | 0.044 / 0.082 / 0.149 / 0.204 / 0.273 / 0.526 |
| inference, CPU 1 thread batch 1, ms at T = 1 / 2 / 4 / 6 / 8 / 16 | 0.36 / 0.67 / 1.27 / 1.92 / 2.53 / 5.00 |
| external full-parameter step (batch 32, 8 loops read) | 44.7 ms |
| external rank-4 edit step | 58.2 ms |
| adaptation K = 4, MPS: LoRA-Adam / Adam_dense / G1 | 0.132 / 0.182 / 0.268 s |
| adaptation K = 4, CPU 1 thread: LoRA-Adam / G1 | 0.562 / 0.692 s |
| G1 meta-step (meta-batch 4, K = 4; pre-generated episodes) | 1.35 s |
| MPS driver memory | 1.39 GB |
| FLOPs per loop (6×6) | 62.9 MFLOPs |
| FLOPs, adaptation K = 4 on 16 support instances (mean grids) | 88.3 GFLOPs |
| FLOPs, inference at T = 8 (mean query) | 0.46 GFLOPs |

**Amortisation (reported, not a criterion):**
- **Break-even:** N\* = (adaptation FLOPs) / (ΔT · F_loop), about 1,400 / ΔT queries per episode against no adaptation.
- **In wall-clock:** G1 adaptation is 2.0× LoRA-Adam on MPS and 1.2× on CPU. N\* in wall-clock time will also be reported against conventional adaptation.

## 7. Deviations from TASK7A_DESIGN.md (all made before any substantive run)

1. **S1 is the equal-total-compute mixture** of the specialist gate (4,800 steps), not a separate 1,500-step model. One generic model is trained, and it is the stronger, harder-to-beat base.
2. **Step counts set from profiling to fit 40 GPU-min:**
   - specialists 1,200 steps (design: 1,500);
   - rank-4 runs 1,000 per family and 4,000 shared;
   - overfit check at one meta-lr (1e-2, the rate G1 selected at both 6C-T sizes) rather than two;
   - pilot 150 steps (design: 200) of the 1,000-step schedule;
   - tuning on 4 validation episodes per family.
3. **Rank-4 controls (amendment A)** are new in the design. Their objective adds the update-magnitude penalty of the generator; the retention hinge and smoothness are not used (no per-step retention batch).
4. **val_in** has 32 episodes per family (the design said 64 episodes in total), for gate precision.
5. **Data pre-generation** (`cache`) was added after profiling showed CPU generation would dominate GPU wall-clock time.
6. **CPU ledger:**
   - charged: build 209.4 s, cache 41.5 s and the recorded smoke 71.5 s, totalling **322.3 of 600 CPU-s**;
   - not charged (as with every earlier task's tests): unit tests (about 70 s per full suite, run 3 times) and 2 development smoke runs before the recorded one (about 70 CPU-s each).

## 8. Compute so far

| ledger | cap | used |
|---|---|---|
| GPU `runs7b/gpu_ledger.json` | 2,400 s | 20.7 s (profile) |
| CPU `runs7b/cpu_ledger.json` | 600 s | 322.3 s (build, cache, smoke) |
| CPU checks `runs7a/cpu_ledger_checks.json` (Task 7A) | 120 s | 12.97 s |

**Remaining for the pilot:** 2,379 GPU-s and 278 CPU-s. Stages 3–10 need only the GPU ledger, apart from small host work inside the GPU-timed runs.

## Addendum P1 (reviewer approval of `7b3bcf0`; written before any substantive training)

1. **GPU integration check (`mps_check`; its own ledger `runs7b/gpu_ledger_checks.json`, cap 120 s; must pass before S1).**
   - **Comparisons:** on MPS, and against CPU from identical initialisation and data.
   - **Tolerances** (float32, `MPS_TOL` in `scripts/task7b.py`):
     - G1 and metasgd at initialisation vs LoRA-Adam on MPS (4 steps): relative difference ≤ 1e-5. Bitwise equality is expected, since the operations are identical; its presence or absence is recorded.
     - LoRA-Adam edits, MPS vs CPU: dense-edit relative error ≤ 1e-3 and cosine ≥ 0.9999.
     - One complete meta-step (meta-batch 4, cached stream step 1), MPS vs CPU:
       - finite objective, gradients and parameters on both devices, no non-finite stop;
       - post-clip meta-gradient relative error ≤ 1e-2 with cosine ≥ 0.999;
       - parameter change after the AdamW step, relative error ≤ 1e-3.
     - Merged vs unmerged edit on MPS: logits ≤ 1e-3 absolute, weights restored bitwise.
     - External-training loss, MPS vs CPU: relative ≤ 1e-4.
   - **Why these tolerances:**
     - one float32 forward pass carries about 1e-6 relative error from reduction reordering (CPU merged/unmerged: 1.7e-6 over 16 loops);
     - Adam normalises gradients, which amplifies relative differences on low-gradient coordinates over K = 4 steps (hence 1e-3 on edits);
     - the meta-gradient composes four adaptations with outer passes (hence 1e-2), and the first AdamW step is sign-like (hence 1e-3 on the step).
   - **If any check fails, stop for review.**
2. **Correctness next to headroom.**
   - Every full-parameter and rank-4 headroom result reports:
     - in-family loop-8 accuracy of the reference and the specialist, with a paired CI;
     - retention (val_ret) loop-8 accuracy and W for both.
   - **Stop rule:** if a family that **passes** the headroom threshold loses more than 0.02 in-family loop-8 accuracy (the 7C P1 margin), the gate sets `correctness_stop` and later stages refuse to run (`proceed = gate_passes and not correctness_stop`).
     - For rank-4 edits, which live in the generator's edit space, a retention loss of more than 0.02 also triggers the stop.
     - For full-parameter specialists, retention is reported only: they are diagnostic models trained on one family, so forgetting the base distribution is expected and does not bear on the generator.
   - **Thresholds unchanged:** the existing gate thresholds are not changed.
3. **After S1 (`generic`):**
   - generic efficiency of S0 vs S1 on every validation split (W, accuracy at every loop, loop-8 accuracy, retention);
   - the common target;
   - **S1's remaining W on the four fixed overfit episodes, and whether the ≥ 1.0-loop overfit criterion is attainable at all** (it needs W(S1) ≥ 1.0). The criterion is not changed after the fact.
   - Per-example accuracy-by-loop arrays of every evaluated model are saved (`runs7b/eval_arrays/`).
4. **Compute accounting:**
   - additional checks go to their own ledger;
   - previously uncharged development compute is recorded in `runs7b/uncharged_dev_compute.json` (432.9 CPU-s in total, 279.4 of them measured; no GPU).
