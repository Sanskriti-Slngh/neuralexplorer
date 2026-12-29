# Task 6B: learned update generator (implementation, verification, and status for code review)

Base commit: `21cd411` (TASK6A_DESIGN.md), with the Task 6B corrections. The design document is amended in place; its header lists the amendments.

The 5D and 5F checkpoints are unchanged (SHA-256 prefixes `852a0e42…` and `7c2c7881…`, checked).

No full meta-training was run. No speculative verifier and no recursive self-modification were implemented.

## Summary

**Implemented (`srsi_meta/`, 1,691 lines including tests):**
- the procedural environment with semantic splits;
- the task-local edit space;
- the conventional update rules;
- the generator with its attribution controls;
- the differentiable adaptation loop and meta-objective;
- the controlled teacher task;
- hierarchical statistics.

**Verified by tests:** 125 tests in the suite pass, 17 of them new for 6B. In particular:
- **exact conventional initialisation:** bit-identical updates over several steps, against `torch.optim.AdamW`;
- **gradient flow:** finite differences agree with the exact second-order meta-gradient to ≤ 1.7e-6;
- **target isolation**;
- **semantic split integrity.**

**Not verified: positive learning.**
- **Controlled teacher task:** the trained gradient-informed generator scored +3.4 points over LoRA-Adam on fresh tasks, with a 95% CI of −1.3 to +8.6 (not significant; 40 tasks, 1 seed).
- **Why the task can't yet test this:** a learnability diagnostic shows it is **underdetermined from 8 support episodes**. Conventional optimisation memorises the support set (1.00) but generalises to at most 0.55 (frozen 0.33), and never aligns with the true edit.
- **Single-family SHIFT overfit check:** the generator finished 4.9 points *below* LoRA-Adam (CI −11.2 to +0.8), and every edit at the selected step size destroyed familiar-rule retention (0.00, against 0.95 unedited).

**Meta-training should not be scaled up until these are understood** (§8).

**GPU use for these verification runs:** 1,285.8 s (21.4 min). That includes 315.6 s on a mis-configured controlled task (v1) and 315.2 s on a run that crashed at its final diagnostic (v2). Both were my errors and are documented in §9.

## 1. Corrections 1–7: where each is implemented and how it is checked

| # | requirement | implementation | evidence |
|---|---|---|---|
| 1 | exact conventional initialisation (coefficients, eps, initialisation, lrs, clipping, trust region) | `srsi_meta/rules.py` reproduces `clip_grad_norm_` and `AdamW(foreach=False, weight_decay=0)` operation by operation: β = (0.9, 0.95), eps 1e-8, bias correction, `addcdiv` with value −lr/bc1. The generator's conventional term uses the same `addcdiv`, with its scale multiplied by exp(log α)·(1 + tanh o₁) = 1.0 exactly at initialisation; the residual is lr0·α·σ·tanh o₂ = 0 exactly. All methods share A₀ (seeded), B = 0, clip 1.0, and τ = 0.1 projection. | `test_task6b_equivalence`: the rule equals `torch.optim.AdamW` bit-for-bit over 8 steps. G1, `metasgd` and `conv_blind` at initialisation equal LoRA-Adam **bit-for-bit at every one of 4 steps** on the real 5F model; G0 at initialisation makes no edit. |
| 2 | attribution controls | `srsi_meta/generator.py` VARIANTS: **G1** (gradient features + learned step sizes + modulation + residual); **metasgd** (learned per-slot step sizes only); **conv_blind** (conventional step at the fixed lr0 + a residual from a network that sees no gradient features); **G0** (no conventional term; gradient-free residual). | One class, one parameter count (37,954) for all variants (tested). |
| 3 | objective terminology; time and counts | The penalties are named **update-magnitude** and **update-smoothness** (`meta_objective`). `adapt()` records forward and backward counts and support vs presentation counts. Wall time is split into forward+backward and update-rule parts. | The profile (§4). No inference acceleration at fixed loop depth is claimed anywhere. |
| 4 | controlled positive-learning task; single-family overfit | `srsi_meta/controlled.py`: teacher = the 5F model with a hidden rank-4 edit Δ*(z) of fixed relative norm 0.08 < τ on `encoder.blocks.0.qkv`. Its known solution reproduces the teacher exactly. `scripts/task6b.py overfit`: the SHIFT family. | §5, §6 (**not passed**). |
| 5 | gradient-flow verification | `tests/test_task6b_gradients.py`, using a tiny float64 inducer on CPU. | §3 (all pass). |
| 6 | semantic function-level splits | `srsi_meta/env.py`, §2 | `test_task6b_env`; §2 |
| 7 | floor for wall-clock step matching; unique vs presentations; task + seed uncertainty; profiling before budget | `rules.floor_steps`; `adapt()` logs `support_episodes` vs `presentations`; `stats.hier_bootstrap` resamples seeds, then tasks; `scripts/task6b.py profile` | `test_baseline_steps_use_a_floor`, `test_hierarchical_bootstrap`; §4 |

## 2. Environment and data separation (`srsi_meta/env.py`)

**Primitives:**
- D4 (8 elements);
- SHIFT in 4 directions × k ∈ {1, 2} (zero fill);
- GRAVITY in 4 directions;
- CROP, OUTLINE, SYMMETRISE-H and SYMMETRISE-V;
- FLOOD (its own wall/seed sampler);
- RECOL (72 directed pairs), SWAP (36 pairs) and CYCLE (8).

**Function classes** (programs applied left to right), counted per split:

| split | classes | exact-key classes | probe-only classes |
|---|---|---|---|
| meta-train | 560 | 220 | 340 |
| meta-validation | 66 | 27 | 39 |
| test T1 (new parameters) | 31 | 27 | 4 |
| test T2 (new combinations) | 94 | 0 | 94 |
| test T3 (group closure: ROT180, ROT270, TRANSPOSE, ANTITRANSPOSE) | 4 | 4 | 0 |
| test T4 (new primitives: CYCLE, SYM_V, FLOOD) | 10 | 8 | 2 |

The composition templates are explicit (`split_spec`). **No D4∘D4 composition appears in meta-training**, and the T2 combinations are excluded from it.

**Equivalence:**
- **Exact** (286 classes): programs made only of D4 elements and colour maps have the normal form (D4 element, colour lookup table), because such colour maps commute with D4. The D4 element is identified exactly by its action on one grid with a trivial stabiliser.
  - The exact check confirms FLIPH∘FLIPV = ROT180 and that colour maps commute with D4 (tested).
  - So the D4-closure leak is blocked by exact algebra, not by probes.
- **Probe-based** (479 classes): two **independent** probe banks of 137 grids each (A: deduplication; B: verification).
  - Results: 0 within-split merges, 0 bank disagreements, 0 cross-split collisions.
  - **Residual uncertainty:** agreement on finite probes is evidence, not proof. Two probe-only classes could differ only on grids outside both banks.
  - All 94 T2 classes and 340 meta-train classes rest on probe evidence.

**Well-posed episodes (a correction to the design):**
- **Why it changed:** requiring the demonstrations to identify a *class* uniquely is impossible for many rules. FLIPH and FLIPH∘RECOL_ab are both consistent whenever colour a is absent.
- **The implemented condition is answer-determinacy:** every class of the split's hypothesis space that is consistent with the demonstrations gives the same query answer.
  - **Hypothesis spaces:** meta-train episodes are checked against the meta-train classes plus every depth-1 class of every split; validation and test episodes against all 765 classes.
- **How often stronger uniqueness holds:** about 70% of episodes are also class-unique. Every class yields well-posed episodes (all 765 tested).

**Groups and separation:**
- **Preserved:** counterfactual groups (same inputs, different classes, pairwise-different answers) and verified pairing-dependent episodes (D4 orbits of a⁻¹∘b; the unordered demonstrations fit both rules).
- **Grid separation:** support and evaluation grids are disjoint within a task (tested).
- **Not yet implemented:** the global exclusion of earlier evaluation grids for the eventual meta-validation and meta-test sets. It must be applied when those sets are generated (6C).

## 3. Gradient-flow verification (`tests/test_task6b_gradients.py`; numbers from `runs6b/gradcheck.json`)

| check | result |
|---|---|
| meta-gradients reach the generator | At initialisation: the output layer and log α. After 3 meta-steps: every parameter group (coordinate MLP, FiLM, context, encoder summary, slot embedding, log σ). |
| LoRA factors applied correctly and differentiably | Outputs equal an explicit W + BA to 1e-10. dL/dB = G Aᵀ and dL/dA = Bᵀ G against the dense gradient G, to 1e-10. |
| finite differences, one step (K = 1) | First-order and exact second-order both match finite differences (relative error ≤ 2.2e-7); first order is exact at K = 1. |
| first-order vs exact second-order (K = 2, 3) | Second-order matches finite differences (relative error **≤ 1.7e-6**). First-order is off by 0.6–47% (log α 0.6–11%; output-layer parameters 14–47%). |
| no unintended detachment | Every trace state of the edit has a nonzero derivative with respect to the generator. |
| accumulation and reset | The edit equals the sum of the step updates; edits are cleared after `adapt()`; a new task starts from (A₀, 0); the trust region binds (‖ΔW‖/‖W‖ ≤ τ). |
| target isolation | `adapt()` refuses held data; held data can't be read during adaptation; corrupting every evaluation target leaves the edit bit-identical. |

**Two implementation findings:**
1. **Double backward on attention:** it is not implemented for the fused attention kernels. Exact second order runs the support forward pass on the MATH attention backend, which works on CPU and MPS.
2. **Exactness required removing every hidden detachment in second-order mode:** the shared loss function's components, the output activations and the task statistics. The first version of the second-order gradient was off by up to 3e-3.

## 4. Profiling (Apple M5, MPS; `runs6b/profile.json`; after warm-up)

Adaptation with 8 support episodes, K = 4, median of 3 tasks:

| method | wall (s) | of which forward+backward | of which update rule | forward / backward passes |
|---|---|---|---|---|
| SGD, dense | 0.047 | 0.044 | 0.002 | 4 / 4 |
| AdamW, dense | 0.048 | 0.043 | 0.003 | 4 / 4 |
| LoRA-SGD | 0.047 | 0.041 | 0.006 | 4 / 4 |
| LoRA-Adam | 0.051 | 0.043 | 0.008 | 4 / 4 |
| metasgd | 0.064 | 0.045 | 0.019 | 4 / 4 |
| conv_blind | 0.101 | 0.044 | 0.056 | 4 / 4 |
| G0 | 0.101 | 0.043 | 0.056 | 4 / 4 |
| **G1** | **0.102** | 0.043 | 0.057 | 4 / 4 |

**Comparing methods fairly:**
- **Same counts:** every method uses 8 unique support episodes and 32 presentations.
- **Time overhead** against LoRA-Adam: G1 2.0×; G0 and conv_blind 2.0×; metasgd 1.27×.
- **Equal wall-clock comparisons:** baselines get ⌊4 · 0.102 / 0.051⌋ = 8 steps.

**Meta-steps** (4 tasks, including the outer evaluation, anytime and retention passes):

| mode | K | seconds per meta-step | MPS driver memory | adapt fwd/bwd | outer fwd/bwd (3 meta-steps) |
|---|---|---|---|---|---|
| first-order | 4 | **0.84** | 1.54 GB | 16 / 16 per meta-step | 36 / 12 |
| exact second-order | 2 | **1.04** | 2.85 GB | 8 / 8 per meta-step | 36 / 12 |

- **Other costs:** a task (8 support + 16 evaluation episodes, with uniqueness checks) takes 73 ms to generate on CPU. Adaptation alone uses about 0.2–0.4 GB.
- **Optimisation done:** batching all 22,528 coordinates into one generator call per step cut the first-order meta-step from 3.8 s to 0.84 s. The design's 0.5 s estimate is still exceeded.
- **Projection for the 6A plan:** 1,500 pilot meta-steps ≈ 21 min, and 6,000 × 3 seeds ≈ 4.2 h of GPU time. Both exceed the design's estimates (≤ 15 min and 60–90 min) and need re-planning before a budget is approved.

## 5. Controlled positive-learning task (`runs6b/controlled_v3.json`, `runs6b/controlled_learnability.json`)

**Setup:**
- **Teacher:** the 5F model with Δ*(z) = c(z)·Σⱼ zⱼ bⱼ aⱼᵀ on `encoder.blocks.0.qkv`, z ~ N(0, I₄) per task, ‖Δ*‖ = 0.08‖W‖. This is inside the trust region and untouched by the projection (tested).
  - **Why this matrix:** a sensitivity probe (`runs6b/sensitivity_probe.json`) found it the only matrix where trust-region-sized random edits change many outputs (44% at 0.1‖W‖; the next most sensitive is about 14% at 0.2‖W‖).
- **Tasks:** reproduce the teacher's outputs on fresh familiar-rule episodes; 8 support and 16 evaluation episodes, K = 2.
- **Attainability:** the known solution scores **1.000**.

**Results on 40 fresh test tasks** (teacher-agreement exact, 1 seed):

| | frozen | LoRA-Adam (lr 1e-3, chosen on 12 validation tasks) | metasgd (282 meta-steps) | G1 (223 meta-steps, 150 s) |
|---|---|---|---|---|
| eval exact | 0.416 | 0.419 | 0.419 | **0.453** |
| G1 − method (95% CI) | – | **+0.034 (−0.013 to +0.086)** | +0.034 (−0.013 to +0.086) | – |
| cos(ΔW, Δ*) on the target matrix | – | 0.003 | – | 0.004 |

**What the training curves show:**
- The eval loss is very noisy across tasks: about 10 at the start, and 3–15 thereafter.
- The update-magnitude term stayed at about 0 (Σ(‖ΔW‖/‖W‖)² ≈ 0.001), so **the generator kept its edits tiny**.

**Learnability diagnostic** (conventional methods, many steps, 6 test tasks):

| method | K | support exact | eval exact | cos(ΔW, Δ*) |
|---|---|---|---|---|
| LoRA-Adam 1e-3 | 2 / 16 / 64 / 256 | 0.40 / 0.56 / 0.79 / **1.00** | 0.32 / 0.50 / 0.48 / 0.45 | ≈ 0 |
| LoRA-Adam 1e-2 | 2 / 16 / 64 / 256 | 0.58 / 0.54 / 0.98 / 1.00 | 0.55 / 0.33 / 0.39 / 0.47 | ≤ 0.005 |
| AdamW dense 1e-3 | 2 / 16 / 64 / 256 | 0.52 / 0.33 / 1.00 / 1.00 | 0.53 / 0.17 / 0.12 / 0.15 | ≈ 0 |

On these 6 tasks, frozen scores 0.33 and the known solution 1.00.

**Reading:**
- **Underdetermined:** 8 support episodes do not identify Δ*. Conventional optimisation memorises them, but neither generalises nor recovers the edit.
- **What a learned rule could exploit:** the 4-dimensional family prior, which conventional optimisation cannot.
- **Not demonstrated at this scale:** 150 s of meta-training is not enough to show it does. **Positive learning is not verified.**
- **First version (v1):** it used a fixed teacher scale. Its solution was about 2·‖W‖, outside the 0.1·‖W‖ trust region, so no method could reach it. All methods tied with frozen (0.70), and it is kept only as a record (`controlled_v1_outside_trust_region.json`).

## 6. Single-family grid overfit check (`runs6b/overfit.json`)

**Setup:**
- **Family:** SHIFT (R1, R2, D1, D2; meta-train classes).
- **Data:** 8 support and 16 evaluation episodes per task; fresh tasks of the same classes.
- **Inner loop:** K = 4.
- **Retention:** 8 familiar episodes per task.
- **Training:** 134 meta-steps (181 s).

| | frozen | LoRA-Adam (lr 0.03, chosen on validation) | G1 (initialised = LoRA-Adam at 0.03) |
|---|---|---|---|
| eval exact (24 tasks) | 0.000 | 0.156 | 0.107 |
| G1 − LoRA-Adam (95% CI) | – | **−0.049 (−0.112 to +0.008)** | – |
| familiar retention after the edit (unedited 0.953) | – | **0.000** | **0.000** |

**What this shows:**
- **Only one learning rate helped at all.** The validation sweep gave 0.008 or 0 at every rate up to 1e-2, and 0.164 only at 3e-2.
- **That rate destroys familiar execution:** edits at 3e-2 still fit within the τ = 0.1 trust region but break every familiar rule.
- **Meta-training made G1 worse than its starting point.** The large retention hinge (about 9–14) probably competed with the evaluation loss.
- **The overfit check is not passed.**

## 7. Deviations from TASK6A_DESIGN.md (all deliberate; for review)

1. **Answer-determinacy instead of class uniqueness** (§2), with the class-unique rate reported.
2. **Exact second order runs attention on the MATH backend** (§3).
3. **Batched generator network:** all coordinates go through one call per step. This is numerically the same network; the tests, including bit-exactness, pass after the change.
4. **Pairing-dependent episodes cover D4 rules only.**
5. **The global exclusion of earlier evaluation grids is not yet applied** to the new environment's sets (§2).
6. **Controlled-task target matrix and norm chosen by a measured probe** rather than fixed in advance.

## 8. Open questions and recommendations for the reviewer (nothing run)

1. **The controlled task needs a more identifiable variant before it can certify positive learning.** Options:
   - more support episodes;
   - soft-target distillation (KL to teacher logits) instead of the argmax grid, which gives a much denser signal;
   - a lower-dimensional family (z ∈ ℝ¹ or ℝ²);
   - a probe of whether the support gradient even correlates with Δ*.
2. **Capacity:** the coordinate-wise generator has no per-row or per-column identity. It may be unable to place structured rank-4 directions, which may require features that let it express which coordinates belong to a direction.
3. **Retention:** at step sizes that learn anything on grid rules, every edit destroyed familiar execution, even inside τ = 0.1. A tighter or per-matrix τ, or retention gradients inside the inner loop, should be considered before broad meta-training.
4. **Budget:** at 0.84 s per first-order meta-step, the 6A plan costs about 21 min (pilot) and about 4.2 h (main). It must be re-planned or the pipeline made faster (data producer process; fewer outer passes).

## 9. Budget (all runs; MPS GPU unless noted)

| run (ledger in `runs6b/`) | GPU-s | note |
|---|---|---|
| gradient check | CPU only | float64, tiny model |
| profile (3 runs) | 44.6 | one crashed at once on a device bug (generator on CPU), and one before warm-up was added |
| controlled v1 | 315.6 | **invalid configuration**: solution outside the trust region |
| controlled v2 | 315.2 | **crashed at the final cosine diagnostic** (hard-coded old matrix name); no results were saved |
| sensitivity probe | 7.0 | matrix choice for v3 |
| smoke tests (controlled, overfit) | 14.7 | added after v2 so that late-stage bugs can't waste full runs |
| controlled v3 | 314.4 | the reported result |
| learnability diagnostic | 78.5 | |
| single-family overfit | 195.7 | |
| **total** | **1,285.8** (21.4 min) | no budget was preset for 6B; 630.8 s was lost to my two errors |

**Not in the ledgers (CPU):** unit tests (the full suite of 125 tests takes about 58 s; it was run once at the end, and the 6B tests several times during development, about 4–5 s each) and the CPU gradient check (about 30 s).

## 10. Files

**Package `srsi_meta/`:**
- `env.py`: the environment and splits;
- `edits.py`: the edit space, trust region and reset;
- `rules.py`: the conventional rules and the floor;
- `generator.py`: the four variants;
- `adapt.py`: the adaptation loop, hooks, statistics, isolation and meta-objective;
- `meta.py`: meta-training and evaluation;
- `controlled.py`: the teacher task;
- `stats.py`: the hierarchical bootstrap.

**Scripts:**
- `scripts/task6b.py`: the gradcheck, profile, controlled (v1–v3), overfit and smoke stages;
- `scripts/task6b_sensitivity_probe.py` and `scripts/task6b_learnability_diag.py`: the two diagnostics.

**Tests:** `tests/test_task6b_{env,equivalence,gradients,isolation,controlled}.py`, with `tests/tiny6b.py` as shared fixtures.

**Results:** `runs6b/` holds the JSON results, logs, ledgers and the small trained generator states (1.9 MB).
