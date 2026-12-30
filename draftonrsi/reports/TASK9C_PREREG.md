# Task 9C preregistration: generator-level successive improvement headroom

Branch `impl/task9c`, created from `design/task9` at `e344daa`. Written and committed **before any substantive run**.

**What has run so far:**
- the correctness tests;
- the starting-point verification;
- the environment checks;
- profiling.

All of these are reported in §1. No generator has been trained or meta-trained yet.

**Scope:**
- CPU only, with a hard cap of 1,200 CPU-s (`runs9c/cpu_ledger.json`, enforced by a kernel watchdog). Whole-process CPU time, including interpreter start-up, is also logged in `runs9c/process_time.log`, and both totals must stay under the cap.
- **Not done:** no GPU, no ARC data, no new backbone, no recursion, no change to the Task 8 protected core or to earlier results.

**Object of improvement.** The **generator** (the 6C-T rank-4 G1) is the object being improved.
- The solver weights W0 are frozen.
- Task-local edits restart from the edit space's zero state for every task (`adapt_core`).
- Only generator parameters persist across stages.

## 1. Facts established before this preregistration

**Starting point (`runs9c/verify.json`):**
- **Checkpoint integrity:** `runs6ct/rank4/ckpt/main_G1.pt` has sha256 `341f827a…abce9e`. The stored 6C-T validation residual (0.0604571) is reproduced **exactly** (|Δ| < 1e-9).
- **Fresh equivalent tasks** (namespace `repro`, n = 100 per set, K = 8):

  | set | 9C (mean ± s.e.m.) | published |
  |---|---|---|
  | familiar structured | 0.060 ± 0.004 | 0.057 |
  | unfamiliar structured | 0.050 ± 0.003 | 0.050 |
  | unstructured rank 4 | 0.172 ± 0.007 | 0.165 |

  All three agree with the published values within about 1 s.e.m. **Reproduced.**

**Environment (`runs9c/envcheck.json`):**
- **Checks:** every check passes, in every cell and namespace:
  - support full rank (16), so the task is identifiable from the support;
  - exact edit rank r;
  - relative norm < τ = 0.5, so the target is inside the trust region;
  - least-squares recovery error < 1e-6, so it is analytically recoverable;
  - rank-4 least-squares residual < 1e-10, so the target is representable in the rank-4 edit space;
  - no support matrix is shared across namespaces.
- **Split separation of family subspaces** (largest principal cosine):
  - construction vs held-out: 0.94 (U) / 0.90 (V);
  - construction vs validation: 0.92 / 0.96.

  Held-out subspaces are new random subspaces, **only partly separated**: random 4-dimensional subspaces of R¹⁶ overlap. Transfer results are interpreted with this in mind.

**Profile (`runs9c/profile.json`; CPU, 1 thread):**
- **Per-update cost:** G1 0.64 ms; SGD_dense 0.061, Adam_dense 0.065, LoRA_SGD 0.071, LoRA_Adam 0.078 ms. G1 is about 8–10× more expensive per update.
- **Meta-step** (batch 8, K = 8): small subset 49 ms, full generator 63 ms.
- **Evaluation:** 19.7 ms per task for the K curve, 5.1 ms per task at K = 8.

## 2. Environment, tasks and splits (fixed)

**Environment.** The 6C-T rank-4 linear environment:
- d = 16, n_S = 32, n_eval = 64, τ = 0.5, ρ ~ U(0.2, 0.4);
- the same W0 and the same original families (`srsi_meta/env9c.py`, which reuses `srsi_meta/linear.py`).

**Families.** Structure and rank vary independently:
- **structured** edits of intrinsic rank r ∈ {1, 2, 3, 4} from new latent families of dimension 4;
- **unstructured** Gaussian edits of rank r ∈ {1, 2, 3, 4}.

Every target lies in the rank-4 edit space.

| role | content | namespace |
|---|---|---|
| construction (stage groups, mixed stream) | families C0–C5; unstructured | `construct_g{1,2,3}`, `cstream` (seeded by the task-stream seed) |
| original-distribution stream (arm B) | original F_train (m = 3, rank parameter 4) | `bstream` |
| validation (tuning, meta-lr selection only) | families V0, V1; unstructured; 8 tasks per cell | `val` |
| **untouched final evaluation** | **S_in r1–4** (construction families, new tasks); **S_held r1–4** (held-out families H0–H3: held-out subspaces); **U r1–4** (unstructured); **orig_in** (original F_train: retention); **orig_out** (original F_test); 40 tasks per set, the same across stream seeds | `final` |

**Fresh namespaces.** All task keys begin with `srsi-9c`. No 6C/6C-T task, including its final test tasks, is used for training or selection. The 6C-T validation tasks are used only in the exact-reproduction integrity check.

**Stage groups for arm D** (increasing structural difficulty; 256 tasks each, a fixed finite experience):
- **g1:** structured r1–4;
- **g2:** unstructured r1–2;
- **g3:** unstructured r3–4.

## 3. Arms

Every arm starts from G1. Meta-training is first-order, with the 6C-T objective, AdamW (β 0.9 / 0.95), warm-up plus cosine, gradient clipping at 1.0, meta-batch 8 and inner K = 8. Total optimisation budget: **240 meta-steps** per arm.

| arm | data | bound | subsets |
|---|---|---|---|
| **A** | frozen G1 | — | — |
| **B** | continued meta-training on the original distribution (fresh tasks) | none | full |
| **C** | meta-training on the new mixed distribution (fresh tasks, all 8 cells) | none | small, full |
| **D** | **successive bounded modifications**: 3 stages × 80 steps on g1, then g2, then g3. Each stage is projected onto an L2 ball of radius 0.10 × ‖editable(G1)‖ around the stage-start parameters. | per stage 0.10 | small, full |
| **E** | **single global modification** on the union g1 ∪ g2 ∪ g3 (the same 768 tasks), 240 steps, radius 0.30 × ‖editable(G1)‖ (the same total allowance as D) | global 0.30 | small, full |

- **Small editable subset:** `log_alpha`, `log_sigma`, `coord_out` (70 parameters). The other parameters are frozen, which is verified after every run.
- **Full:** every generator parameter. This is a diagnostic ceiling for this optimiser and budget, **not** a mathematical upper bound.
- **Meta-learning rate:** per subset, from {1e-3, 3e-3}, chosen by a 100-step pilot on a separate mixed stream (namespace `pilot`), scored on validation only. Ties go to the smaller rate.
- **Seeds.** Task-stream seeds 0, 1, 2 change every construction task and stream; the final sets stay fixed. Generator-training seeds 1 and 2 (minibatch order over the same finite groups) are run for D_small and E_small on stream seed 0. This separates **task-stream variation** (across stream seeds) from **training-seed variation** (across training seeds at a fixed stream).
- **Priority order** if the budget binds: D_small, E_small, C_full, C_small, D_full, E_full, B_full. Then seeds 1–2, then training-seed replicates.
- **Budget reserve.** Before each arm trains, its training **and** final-evaluation cost is estimated from the profile, plus a reserve of 40 CPU-s for analysis. An arm that does not fit is **skipped and reported**, never truncated.

**Conventional references** (`stage tune`, `stage baselines`): SGD_dense, Adam_dense, LoRA_SGD and LoRA_Adam.
- The learning rate is tuned per method and per K on validation only (the 6C grid).
- **Equal updates:** K ∈ {1, 2, 4, 8, 16}.
- **Equal compute:** K_eq = ⌊K × (G1 per-update cost / method per-update cost)⌋ for K = 8 and 16.
- The rank-4 least-squares oracle is reported as an analytical reference.

## 4. Metrics (at every generator version)

1. **Normalised residual** at K = 1, 2, 4, 8, 16 per final set. Intermediate D stages are evaluated at K = 8 only.
2. **Area under the learning-error curve:** trapezoid over log₂K ∈ [0, 4], divided by 4.
3. **Updates to matched error:** the smallest K (log-interpolated) at which the version's mean residual on a set reaches **A's K = 8 mean** on that set. Wall-clock = K × the profiled per-update cost. Conventional methods are reported the same way, out to their equal-compute K.
4. **Retention:** orig_in at K = 8.
5. **Held-out families:** S_held r1–4 and orig_out.
6. **Parameter drift:** ‖φ − φ_G1‖, absolute and relative, for the small subset and the full vector.
7. **Incremental gains** of each D stage over the previous version, per cell.
8. **Functional novelty** (primary) and parameter-space alignment (diagnostic only):
   - **Functional novelty:** the per-cell gain profile of each increment, the share of each increment's gain that lands on its own stage cells, and correlation between per-task gain vectors of successive increments.
   - **Parameter-space alignment:** cosine between successive parameter increments.
9. **Equal-update and equal-compute comparisons** against tuned conventional optimisers.

## 5. Hypotheses, thresholds and statistics (fixed now)

**Primary set:** the 8 mixed in-family cells, S_in r1–4 and U r1–4 (320 tasks).
**Primary metric:** mean normalised residual at K = 8.
**Statistics:** paired per-task differences, with a hierarchical bootstrap: stream seeds are the clusters, tasks within them; 10,000 resamples; 95% CI. With 3 seeds, seed-level uncertainty is coarse, and this is disclosed.

**Meaningful improvement (MI) of X over Y:** a relative reduction of the primary residual ≥ 10% **and** a CI lower bound of the absolute reduction > 0.

| id | question | pass criterion |
|---|---|---|
| H1 | Does G1 have measurable room to improve? | C_full MI over A |
| H2 | Can the small subset express useful improvements? | C_small MI over A, **and** gain(C_small) ≥ 0.5 × gain(C_full) |
| H3 | Are ≥ 2 successive improvements achievable beyond the first? | For D_small (primary) and D_full (secondary), stages 2 and 3 **each**: (a) reduce the residual on their own stage cells by ≥ 10% relative to the previous version, with CI > 0 (**functional** increment); (b) do not raise the residual of any earlier stage's cells by more than 0.01 (CI upper bound < 0.01). Stage 1 must itself be MI on its cells. |
| H4 | Do improvements transfer to unseen tasks? | For D_final and C (same subset): reduction on the held-out sets (S_held r1–4 plus orig_out) ≥ 50% of the in-family reduction in relative terms, with CI > 0 |
| H5 | Do the gains survive comparison with a single global fix? | D_final better than E on the primary set (CI of E − D residual has lower bound > 0), **or** κ_G = gain(E)/gain(D) ≤ 0.8. If the D − E CI includes 0 and κ_G > 0.8, the outcome is **"captured by a single global fix"**. |
| H6 | Are retention and compute acceptable? | orig_in residual at K = 8 not worse than A by more than 0.01 (CI upper bound < 0.01). Per-update cost unchanged (same architecture). Updates to matched error not increased on the primary set. |

**The environment is judged suitable** for generator-level RSI experiments only if **H1–H6 all pass** for the small subset (the editable target). Full-generator results are diagnostic.

**Failure taxonomy** (each reported separately):

| label | definition |
|---|---|
| insufficient headroom | H1 fails |
| limited editable parameters | H1 passes and H2 fails |
| optimisation failure | an arm's training objective falls by < 5% from its first to its last logged value while the corresponding validation or final result does not improve |
| forgetting | H6 fails, or H3(b) fails |
| captured by a single global fix | H5 fails |
| insufficient evidence | the point estimate meets the threshold but the CI does not exclude 0 |

**PSV evidence estimate** (exploratory; **no certification is claimed**):
- **Unit:** one independent lifetime, i.e. one stream seed's complete D run, scored by its mean paired gain on the fixed primary set (bounded in [−1, 1]).
- **Method:** from the observed mean and spread across lifetimes, estimate the number of lifetimes a betting e-process (`srsi_persist/psv.py`) needs to reject H₀ (gain ≤ 0, and gain ≤ 0.005) at α ∈ {0.0304, 0.0076}. Monte Carlo over a normal model of lifetime outcomes, with the deterministic hard bound alongside.

## 6. Order of execution

1. pilot
2. tune
3. run 0, run 1, run 2
4. rep 1, rep 2
5. baselines
6. analyze

Results, including failures and skipped arms, are committed. Then the task stops for independent review.
