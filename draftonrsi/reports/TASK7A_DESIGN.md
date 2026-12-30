# Task 7A design: computational self-improvement through learned weight modification

Continues from `2718460`. **Design and source inspection only. No training of any kind ran in this task.**
- **What did run:** one inference-only inspection of the existing Task 5D-R checkpoint on CPU: `scripts/task7a_inspect.py`, output `runs7a/inspect.json`, 12.97 of 120 CPU-s in `runs7a/cpu_ledger_checks.json`, commit `edc67de`. It made no gradient step and no edit, and used no sealed data.
- **Preserved:** every earlier result, checkpoint and verdict, including the 6C-R H3 failure and the 6C-T single-seed C1–C5 pass.

## 0. Summary and recommendation

**Question:** can a learned generator produce *task-conditioned* weight edits that reduce the inference computation (reasoning loops) needed to solve future reasoning problems at matched accuracy?

**Environment.** The Task 5D-R flood-fill checkpoint (`runs5dr/ckpt/flood_original_step5000.pt`, variant A) is intact and reproduces its reported depth behaviour exactly (§1). It is a valid testbed for **depth reduction** (target B), for three reasons:
- It computes iteratively: 0% exact at loops 1–2, 44% at loop 4, 98% at loop 8.
- Accuracy depends steeply on depth, and loops 3–7 were never supervised, so there is large headroom below loop 8.
- Depth requirements differ by **structural family**. For example, vertical serpentine corridors need 1–3 more loops than horizontal ones at equal propagation distance.

**Validity for task-*conditioned* improvement is not yet established, and this is the central risk.** Much of the available depth reduction is generic. The base model was never asked to answer before loop 8, so even trivial grids (propagation distance d = 1) are first solved only at loop 4.4 on average. Ordinary global training with a multi-depth objective will capture that without any task conditioning. The design therefore:

1. **Separates generic from task-conditioned gains.** The primary base for the generator is **S1**: the 5D-R model after ordinary external training with the *same* multi-depth efficiency objective on the meta-training mixture. The generator must reduce depth *beyond* S1.
2. **Adds a preregistered validity gate (§13, G3).** Before any generator training, family specialists are compared with a mixture-trained model at equal total compute. If specialisation buys no depth, task-conditioned adaptation has nothing to exploit in this environment, and the programme stops for review rather than running an uninformative meta-training.
3. **Includes the essential control:** ordinary external training with the same objective, both as a full fine-tune (S1) and as a single learned constant rank-4 edit in the generator's own edit space (B5b).

**Generator:** the stabilised 6C-T generator, freshly initialised, first-order, rank-4 edits of the 8 block matrices (16,384 coordinates, 40,098 generator parameters). One small integration fix is required (§6.3).

**Authorisation needed for Task 7B (pilot):** about 30 GPU-minutes (Apple M5, MPS) plus about 5 CPU-minutes for building the data sets. The full main experiment (7C) is about 2–2.5 GPU-hours; it is estimated in §12 and gated on the pilot.

## 1. Source inspection and reproduction

### 1.1 Checkpoint and code

| item | finding |
|---|---|
| checkpoint | `runs5dr/ckpt/flood_original_step5000.pt`, sha256 `37e09898…805291e6`. Git blob identical to `5a46147` (unmodified). Strict load OK. |
| model | `srsi_model/model.py` `LoopedReasoner`, recurrence A, `h_t = B2(B1(h_{t-1} + x))`; d = 128, 4 heads, FFN 512, 2 weight-shared blocks, `max_loops` 16, **409,030 parameters** |
| training | `scripts/task5dr.py:stage_flood`: 5,000 steps × 32 grids, AdamW lr 1e-3, **loss read at loop 8 only**, MPS. Other checkpoints at steps 1,250, 2,500 and 3,750; B and C variants also kept. |
| readout | one shared head (`read`) after any loop: `ln_f` → cell head (10 colours on a 6×6 canvas) and height/width heads (30-way). Decoding crops the canvas to the predicted size. |
| editable layers | `AdaptableLinear.set_delta(A, B, scale)` on `blocks.{0,1}.{qkv, proj, ff1, ff2}`, 8 matrices (128→384, 128→128, 128→512, 512→128). Because the blocks are weight-shared, an edit acts identically at every loop. Embeddings, `ln_f` and the heads are not editable. |
| input | query grid cells + 36 canvas tokens + 1 size token; L = 46–73 tokens. **No demonstrations and no conditioning token.** |

### 1.2 Data distributions (`scripts/task5dr.py`)

- **Task (fixed function):** grids with sides 3–6. Walls are colour 5, with per-grid density ρ ~ U(0.15, 0.5); there is one seed (colour 2). The output fills every empty cell 4-connected to the seed with colour 2.
- **Difficulty:** d = the largest BFS distance from the seed (`flood()`). Bins are 1–2, 3–4, 5–6, 7–8 and ≥ 9.
- **Training:** batches stratified equally over bins, from the infinite seeded stream `("t5dr", "flood", "train", step)`, steps 1–5,000 (160,000 grids).
- **Held-out:** 320 grids, 64 per bin, seed `("t5dr", "flood", "eval")`, hash-excluded from training.
- **Status of that held-out set:** it was scored at every training evaluation, in the 5D-R analysis and in this inspection. **It is a development set, not a sealed test set.**

### 1.3 Depth behaviour, reproduced at every loop (5D-R measured only loops 1, 2, 4, 8, 16)

Exact accuracy on the 320 development grids (`runs7a/inspect.json`). Reported 5D-R values at loops 1, 2, 4, 8 and 16 (0, 0, 0.444, 0.978, 0.966) are reproduced exactly.

| loop | 1 | 2 | 3 | 4 | 5 | 6 | 7 | **8** | 10 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 0.000 | 0.000 | 0.144 | 0.444 | 0.766 | 0.887 | 0.947 | **0.978** | 0.981 | 0.978 | 0.966 |
| hard (d ≥ 5) | 0 | 0 | 0.094 | 0.323 | 0.651 | 0.823 | 0.917 | 0.969 | 0.979 | 0.974 | 0.964 |
| has unreachable cells | 0 | 0 | 0.028 | 0.324 | 0.722 | 0.847 | 0.920 | 0.960 | 0.966 | 0.960 | 0.938 |

| exact by bin at loop | d 1–2 | 3–4 | 5–6 | 7–8 | ≥ 9 |
|---|---|---|---|---|---|
| 4 | 0.61 | 0.64 | 0.45 | 0.38 | 0.14 |
| 5 | 0.94 | 0.94 | 0.89 | 0.70 | 0.36 |
| 6 | 0.98 | 0.98 | 0.92 | 0.91 | 0.64 |
| 8 | 1.00 | 0.98 | 0.97 | 0.97 | 0.97 |

**First-correct depth t\***:
- **Distribution:** histogram 3: 46, 4: 97, 5: 104, 6: 42, 7: 20, 8: 6, never: 5. Mean 4.72; sustained-correct depth (t_s, defined in §3.2) mean 4.81.
- **Growth with propagation distance:** t\* grows **sublinearly** with d. Mean t\* is 4.4 at d = 1, 4.0 at d = 4, 5.0 at d = 8, 5.9 at d = 10 and 8.0 at d = 15. The Spearman correlation with d is 0.36.
- **Floor at 3–4 loops:** no grid is ever solved at loops 1–2, even at d = 1. This floor is the generic headroom; the model was trained only at loop 8.
- **Loops are not spreading steps:** the network does not propagate one cell per loop, so loop counts cannot be read as algorithmic step counts (§5).

### 1.4 Probes of candidate structural families (fresh probe seeds `"t7a-probe"`; these grids are burned and will never be sealed)

96 grids per family, frozen model, canvas 6.

| family (sides) | mean d / max d | unreachable share | exact at loop 4 / 5 / 6 / 7 / **8** / 12 / 16 | mean t\* | wrong after correct at loop 8 (8 → 16) |
|---|---|---|---|---|---|
| random, 5D-R generator (4–6) | 5.3 / 10 | 0.59 | 0.35 / 0.79 / 0.93 / 0.93 / **0.95** / 0.97 / 0.96 | 4.8 | 0.01 |
| horizontal serpentine (5–6) | 9.6 / 18 | 0.39 | 0.06 / 0.25 / 0.40 / 0.60 / **0.81** / 0.90 / 0.88 | 6.6 | 0.02 |
| vertical serpentine (5–6) | 9.7 / 18 | 0.38 | 0.12 / 0.18 / 0.21 / 0.41 / **0.55** / 0.93 / 0.82 | 7.7 | 0.16 |
| rooms with doors (5–6) | 6.2 / 14 | 0.72 | 0.35 / 0.56 / 0.73 / 0.84 / **0.85** / 0.77 / 0.75 | 5.0 | 0.10 |
| diagonal walls (4–6) | 6.1 / 17 | 0.68 | 0.34 / 0.65 / 0.85 / 0.89 / **0.92** / 0.91 / 0.85 | 5.1 | 0.08 |
| dense random ρ 0.45–0.6 (4–6) | 3.6 / 14 | 0.94 | 0.29 / 0.72 / 0.90 / 0.93 / **0.96** / 0.92 / 0.89 | 5.0 | 0.07 |
| random, sides 3–6, **canvas 8** | 4.8 / 11 | 0.58 | 0.43 / 0.73 / 0.86 / 0.92 / **0.93** / 0.93 / 0.90 | 4.7 | 0.04 |
| random, **sides 7–8**, canvas 8 | 8.8 / 17 | 0.72 | **0.00 at every loop** | – | – |

**What the probes show:**
- **Family-dependent depth profiles.** Serpentines need several more loops than random grids. At equal d, vertical corridors need 1–3 more loops than horizontal ones; at d = 16 the first-correct depth is about 10.0 vs 8.0.
- **An orientation asymmetry.** Vertical serpentines reach 0.55 at loop 8 against 0.81 for horizontal. This suggests the learned computation is direction-biased (possibly through the factorised row/column position code). A family-specific edit could plausibly target this.
- **Hard families also need loops beyond 8:** vertical serpentines go from 0.55 at loop 8 to 0.93 at loop 12.
- **Some families lose accuracy with extra loops** (rooms 0.85 → 0.75), so "sustained correctness" is a real constraint.
- **Grids larger than 6×6 are outside the model's competence** (0.00), although a larger canvas with small grids is tolerated. **Harder instances must therefore come from longer propagation within 6×6** (serpentine d up to about 18–20, beyond the development maximum of 15), not from larger grids. Larger grids would need re-training the reasoning curriculum, which this task should avoid.

### 1.5 Cost of one example (`runs7a/inspect.json`)

**FLOPs per loop:**
- **Formula:** F_loop(L) = n_blocks · L · [2(4d² + 2·d·d_ffn) + 4·L·d].
- **Value:** 57.29 MFLOPs for the 67-token probe example; 38–63 MFLOPs across 3×3–6×6 grids.
- **Check:** the formula matches `torch.utils.flop_counter` exactly (458,408,960 FLOPs for 8 loops + 1 read).
- **Read:** one read costs 0.11 MFLOPs, negligible.
- **Edits:** a merged edit (W + BA) costs nothing at inference. An unmerged rank-4 edit costs 2.2 MFLOPs per loop (3.8%), so every inference measurement uses **merged** edits.

**Measured latency:**

| setting | 1 loop | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| CPU, 1 thread, batch 1 (ms) | 0.36 | 0.71 | 1.29 | 2.52 | 5.03 |
| CPU, 1 thread, batch 64 (ms) | 15.2 | 29.6 | 57.9 | 108.1 | 203.5 |
| MPS, batch 320 (5D-R; ms per example) | 0.042 | – | – | 0.276 | 0.525 |

Latency is linear in loops, at about 0.31 ms per loop at batch 1 on CPU.

## 2. Is this a valid test of computational self-improvement?

| requirement | status |
|---|---|
| multi-step computation whose accuracy depends on depth | **yes** (§1.3) |
| headroom below the deployed depth | **yes**: loops 3–7 reach 0.14–0.95 and were never trained |
| structured variation that support examples can reveal | **plausible** (§1.4); it must be shown to matter (gate G3) |
| harder and held-out instances within competence | **yes**, within 6×6: long serpentines (d ≥ 14), held-out orientation and new families. Not larger grids. |
| no ceiling at the primary metric | the frontier (accuracy at loops ≤ 7) is far from ceiling; accuracy at loop 8 is near ceiling on random grids (0.98) but not on serpentines or rooms |
| independent sealed evaluation | the 5D-R held-out set is development only; **new sealed sets are required** (§4.5) |
| task-conditioned headroom beyond global training | **unknown** → preregistered gate G3 |

The main confound is a fixed **generic** depth floor that ordinary training removes. Hence S1 is the primary base, and G3 is a stop rule.

## 3. Definitions

### 3.1 Three kinds of improvement

- **A, accuracy at fixed depth:** acc_m(T) > acc_ref(T) at the same T.
- **B, depth (compute) at matched accuracy:** the depth, FLOPs or latency needed to reach a fixed accuracy target falls, without losing accuracy at the deployed depth. **Task 7 targets B.** A gains are reported separately and never counted as B.
- **C, improving the learning mechanism itself:** the generator is a meta-learned update rule, but Task 7 does not test whether that mechanism improves *itself*, so **C is not claimed**.

### 3.2 Accuracy–compute frontier (per method m, per split; N fresh query instances)

- **Prediction:** ŷ_t(x) is the decoded prediction after loop t (shared head). The maximum deployed depth is **T_max = 8**, the base model's supervised depth and the frozen plateau. Loops 9–16 are diagnostics.
- **Accuracy at depth t:** acc_m(t) = (1/N) Σ_x 1[ŷ_t(x) = y(x)] (exact match), for t = 1..16.
- **Wrong-loop area (primary scalar):** W_m = Σ_{t=1}^{T_max} (1 − acc_m(t)), the mean number of loops ≤ 8 at which the answer is wrong. It is 8 minus the area under the accuracy-vs-loop curve, and lower is better. A model cannot lower it by being wrong early. It falls only when correct answers arrive earlier *and stay*: a correct → wrong transition raises it.
- **Target accuracy and depth-to-target:** α = acc_ref(T_max) − 0.01, where ref is the comparison's base network on the same split. T_α(m) = min{T ≤ T_max : acc_m(T) ≥ α}, and F_α(m) = T_α(m) · F_loop + F_read is the compute needed to reach the threshold.
- **Matched-budget accuracy:** acc_m(T) at T ∈ {3, 4, 5, 6}.
- **Deployable fixed-depth policy:** T_dep(m) = T_α(m) computed on **validation** episodes. Its **test** accuracy acc_m(T_dep(m)) and measured latency are reported. This is the realised-acceleration claim; the oracle quantities below are not.
- **Oracle diagnostics, never deployable:**
  - first-correct depth t\*(x) = min{t ≤ 16 : ŷ_t = y};
  - sustained-correct depth t_s(x) = min{t : ŷ_u = y for all u ∈ [t, 16]};
  - the correct → wrong transition share.
- **Deployable adaptive policy (secondary):** a parameter-free stability halt that stops at the first t ≥ 2 with ŷ_t = ŷ_{t−1} (k = 1) or two consecutive repeats (k = 2), capped at T_max.
  - **Measurement:** real early exit (`srsi_model/halting.py:run_early_exit`), with accuracy and mean loops reported jointly and wrong early stops counted as errors.
  - **Why secondary:** Task 3 showed that per-loop decision overhead can erase halting savings, and that a fixed smaller depth then dominates on measured latency.
- **Costs:**
  - inference FLOPs per query, F(T) = T · F_loop(L) + F_read, with merged edits;
  - measured latency on two fixed configurations (CPU 1 thread batch 1; MPS batch 256), including the power state;
  - adaptation cost reported **separately** (§10).

**No acceleration is claimed from earlier decodability alone.** A B claim requires the fixed-depth deployed policy, with depth chosen on validation, to keep test accuracy within 0.01 of α *and* to run measurably faster.

## 4. Reasoning task design

### 4.1 What varies: genuine task variation vs input variation

- **Input variation only:** every episode uses the **same function**: 4-connected flood fill from the colour-2 seed through colour-0 cells, with colour-5 walls. Episodes differ only in the **distribution of instances**, through the structural family and its episode parameters.
- **What an edit can change:** with the function fixed, an edit cannot change what is correct. It can change only how quickly and robustly the network computes the answer *on that distribution*.
- **What "task-conditioned" means here:** using support examples to specialise the computation to the episode's structural distribution, for example a dominant propagation orientation, corridor geometry or component structure.
- **Why genuine function variation is excluded from the primary experiment:** variants such as 8-connectivity or a different passable colour would mainly test A (accuracy on a new rule), since the frozen network has no rule input. They are noted as a later extension (§15).

### 4.2 Structural families (samplers to be implemented in `srsi_env/flood_families.py`; probe versions are in `scripts/task7a_inspect.py`)

Each episode draws a family f and **episode-level parameters θ**. Support and query grids are i.i.d. from P(x | f, θ), so the support carries information about the queries. Every family uses sides within 4–6 (serpentines and rooms 5–6) and rejection-samples so that **≥ 35% of grids have unreachable empty cells**, and d ≥ 2.

| family | episode parameters θ | role |
|---|---|---|
| **R**: sparse random | wall density ρ ~ U(0.15, 0.45); size range (fixed per episode: small 4–5 or large 5–6) | train |
| **SH**: horizontal serpentine | gap pattern (alternating ends / random positions); closed-corridor probability ∈ {0.1, 0.3}; extra blocking-wall rate ∈ {0, 0.1} | train |
| **RM**: rooms with doors | partition (vertical / vertical + horizontal); door probability ∈ {0.5, 0.8}; interior clutter ∈ {0.05, 0.12} | train |
| **DN**: dense random | ρ ~ U(0.45, 0.6) | train |
| **DG**: diagonal walls | period 3–4, orientation (main / anti-diagonal), gap rate | **validation-only held-out family** |
| **SV**: vertical serpentine | as SH, transposed | **test held-out (orientation)** |
| **SP**: spiral / concentric rings | ring count, door positions | **test held-out (new topology)** |

### 4.3 Splits

- **Meta-training episodes:** from F_train = {R, SH, RM, DN}, an infinite seeded stream namespaced `"t7-train"`. Each episode has **n_S = 16 support** and **n_Q = 32 query** instances, plus **16 retention** instances from the 5D-R base distribution.
- **Validation (finite, frozen before training):**
  - val_in: 64 episodes from F_train;
  - val_out: 32 DG episodes;
  - val_hard: 32 long-path episodes (SH / RM with d ≥ 14).
- **Sealed test (§4.5):**
  - test_in: 100 F_train episodes;
  - test_out: 50 SV and 50 SP episodes;
  - test_hard: 50 long-path F_train episodes (d ≥ 14, max d up to about 20), all × 64 queries;
  - test_ret: 512 grids from the 5D-R base distribution.
- **Fresh data:** support and query sets are always disjoint fresh draws. A method never sees query targets before its edit is final (the `Held` lock, `srsi_meta/adapt.py`).

### 4.4 Shortcut and heuristic controls

- **Model-free baselines per family and split** (reusing `scripts/task5dr.py:baseline_preds`): copy, fill-every-empty-cell, Manhattan-ball fill, and truncated geodesic spreading (correct computation stopped at k steps, a reference only).
- **The unreachable-cell subset:** results are always also given on it, because fill-all scores 0 there.
- **Family-wise accuracy:** a method that gains depth by indiscriminate filling would show it as lost exactness on that subset.

### 4.5 Sealed sets

- **Construction:** a separate builder (`task7b.py seal`) generates the test sets from seeds namespaced `"t7-sealed"`. It writes a manifest with per-set sha256 and grid-hash lists, with no targets in any model-visible file.
- **Exclusion:** the builder hash-excludes every grid in the 5D-R training stream (steps 1–5,000 plus the profile steps), the 5D-R development set, the 7A probes, and the finite validation sets.
- **Duplicates:** small easy grids recur often across streams, so duplicate rates are reported.
- **Who scores them:** test sets are scored once, by the final evaluation stage only, never during selection.

## 5. Analytical and architectural limitations

- **Classical algorithms:** flood fill has classical algorithms (BFS/DFS in O(cells); with global attention, pointer-doubling or connectivity-by-squaring needs about log(path length) rounds). **None is given to the network or the generator.**
  - The inputs are unchanged token grids.
  - d, family identity and episode parameters are used **only** for sampling, stratification and analysis. They never enter the model's or the generator's input, and the generator must infer structure from the support.
  - No shortcut operation is added to the generator.
- **Loops vs operations:** loops ≠ algorithmic operations. Each loop runs two global-attention blocks, and the base network's first-correct depth is sublinear in d (§1.3). **No claim** is made that a loop count equals a number of spreading steps, nor that lower depth is a new flood-fill algorithm.
- **Weight sharing:** an edit changes every loop's dynamics alike. Loop-specific edits would be a new architecture and are excluded.
- **Fixed readout:** the head, `ln_f` and the embeddings are frozen. Earlier answers must come from changed recurrent computation or changed state geometry, read through the fixed head. §11.4 diagnoses which one.
- **Single domain:** grids ≤ 6×6 and one reasoning task. Results would not show generality across tasks.

## 6. Generator integration

### 6.1 Reused unchanged (6C-T stabilised design)

| component | source |
|---|---|
| `UpdateGenerator(space, lr0, variant, rule_dim, stabilized=True)`: coordinate-wise gradient features, conventional LoRA-Adam step + bounded learned residual, symlog/LayerNorm context, bounded FiLM, multipliers in [0.1, 10], monitoring | `srsi_meta/generator.py` |
| `EditSpace(model, rank=4)`: fixed seeded A₀ and B = 0; trust region ‖ΔW‖ ≤ τ‖W‖ | `srsi_meta/edits.py` |
| `adapt_core` (support-only, `Held` lock, first-/second-order modes, `Capture` hooks with gradient hooks reversed to call order, which already covers modules called once per loop) | `srsi_meta/adapt.py` |
| first-order meta-training loop pattern, non-finite stop, resumable checkpoints | `srsi_meta/linear.py:meta_train_linear` (to be generalised) |

**Edit space on the flood model:** 8 matrices with rank-4 factors, **16,384 coordinates**. The weight norms are 9.5–20.2.

**Variants:**
- **G1**, the full generator: **40,098 parameters** at rule_dim 144.
- **metasgd**, learned per-slot step sizes only; it is the same module, with only log α used.
- **At initialisation:** G1 and metasgd are exactly LoRA-Adam at lr₀. This must be re-tested on the flood model; the test is part of the plan.

### 6.2 New flood-specific pieces (`srsi_meta/flood_adapt.py`)

- **forward():** `model(batch, T_s, read_at=1..T_s)` on the support, with T_s = T_max = 8. It returns the multi-depth support loss (§7.2) and the context representation.
- **Context representation** (`rep`, one row per support instance, rule_dim = 144):
  - the per-loop support losses ℓ_t, symlog-scaled, for t = 1..8;
  - the per-loop exact indicators, t = 1..8;
  - the mean-pooled `ln_f(h_8)` over canvas tokens (128).

  The generator summarises these by mean and standard deviation across the support. That gives it task-conditioned support feedback about *where in depth* the network fails and about the instances' structure. First order detaches them.
- **task_stats:** the existing 8 support statistics (`srsi_meta/adapt.py:task_stats`), read at loop 8.
- **lr₀:** the LoRA-Adam inner rate selected on val_in for the same inner loss and K (as in 6C-T).
- **τ:** 0.1, as in the grid design of 6A/6B. The pilot records trust-region saturation.
- **K:** 4 inner steps (primary). K = 8 is a pilot diagnostic.

### 6.3 Required fix (behaviour-preserving)

`UpdateGenerator`'s static slot descriptor reads the block index as `name.split(".")[2]`. That is correct for the grid inducer (`backbone.blocks.i.*`), but gives **block 0 for both flood blocks** (`blocks.i.*`; verified). The fix is to take the integer following the `blocks` segment.
- **Unchanged for existing models:** the grid names give the same values and the linear model's names have no block.
- **Tests:** the Task 6B fingerprint test and the 6C/6C-R/6C-T tests must stay bit-identical.

### 6.4 Initialisation: fresh, not transferred

The 6C-T linear generator is not shape-compatible: it has a different slot count and rule_dim. Only the coordinate MLP and FiLM output shapes match. Transferring them would also break the exact-LoRA-Adam-at-initialisation property, the key control. **Primary: fresh initialisation** (seed 0). A linear-initialised variant (coordinate MLP + FiLM copied from `runs6ct/ckpt/main_G1.pt`) is an optional controlled comparison, only if the main budget allows. It is not part of the pilot.

### 6.5 Meta-gradient

**First order is primary.** In 6C-T, exact second order did not help at either size, and here it would need double backward through 8 loops on the MATH attention backend. Second order is out of scope for 7B and 7C.

## 7. Learning objective

### 7.1 Per-instance quantities

- **Per-loop loss:** ℓ_t(x) is the existing per-example loss at loop t (`scripts/task5b_train.py:loss_per_example`: mean cell cross-entropy + 0.5 · size cross-entropy).
- **Exact-match likelihood:** p_t(x) = exp(−(Σ_cells CE + CE_H + CE_W)), the model's probability of the exact target at loop t.

### 7.2 Inner (support) loss, the same for every task-local method

L_S = ℓ̄_{T_max}(S) + (1/T_max) Σ_{t=1}^{T_max} ℓ̄_t(S)

### 7.3 Outer meta-objective (on held query and retention instances)

L_meta = L_reason + λ_c · C_surr + λ_r · L_ret + λ_m · mag + λ_s · smooth

- **L_reason** = ℓ̄_{T_max}(Q): correctness at the deployed maximum depth, the primary constraint, always weighted 1.
- **C_surr** = (1/T_max) Σ_{t=1}^{T_max} ℓ̄_t(Q): the **differentiable compute surrogate** (deep supervision at every loop). It is minimised when correct answers appear at early loops and persist. λ_c = 1 is fixed in advance and identical for every method, including external training.
- **L_ret** = max(0, ℓ̄_{T_max}(R; edited) − ℓ̄_{T_max}(R; unedited) − 0.01), on 5D-R base-distribution retention instances; λ_r = 1.
- **mag, smooth:** the 6C-T update-magnitude and update-smoothness penalties (λ_m = 0.1, λ_s = 0.01). They do not measure compute.
- **Dropped:** the 6C-T "anytime" K = 1 term, because adaptation speed is secondary.

**Surrogate vs metric:**
- **Training uses** cross-entropies at every loop.
- **Evaluation uses** exact match: W, T_α, T_dep, accuracy at budget and latency (§3.2).
- **Rejected candidate:** Σ_t (1 − p_t), the probability of being wrong, summed over loops. It is the closer analogue of W, but its gradient vanishes when p_t ≈ 0, which is the case at loops 1–3 here. It is logged as a diagnostic only.

**Not rewarding early stopping on wrong answers:**
- **No halting decision is trained.** Every loop's loss is a correctness loss, and the final-depth term anchors loop-8 correctness.
- **Evaluation never credits a depth below T_α:** the accuracy constraint is part of T_α and T_dep, and W counts wrong loops.

## 8. Baselines (identical episodes, support and query sets, K, inner loss, edit scope and evaluation)

| id | method | edit scope | per-episode adaptation | trained on |
|---|---|---|---|---|
| B0 | frozen base (S0 = 5D-R A; S1 = §8.1) | – | none | – |
| B1 | conventional selected-matrix dense Adam and SGD (lr per K tuned on val_in, with bounded grid extension, as 6C) | dense ΔW on the 8 block matrices (**not** rank-matched) | K steps on support | – |
| B2 | conventional LoRA-Adam and LoRA-SGD (same A₀) | the generator's rank-4 space | K steps on support | – |
| B3 | metasgd (learned step sizes only) | rank-4 | K steps | meta-trained like G1 |
| B4 | **G1**, full learned generator | rank-4 | K steps | meta-trained |
| B5a | **ordinary external training with the same objective**: full-parameter fine-tune of S0 on the meta-training data, i.e. S1 | all 409k parameters | none (global) | the same episodes' support + query instances |
| B5b | **learned constant edit**: one rank-4 edit trained with the same objective on the same data, on top of the base | rank-4 (generator's scope) | none (the same edit for every episode) | same data |
| B5c | S1 + conventional LoRA-Adam (= B2 on base S1) | rank-4 | K steps | – |
| D1 | *diagnostic*: family-oracle specialists (from gate G3). They use family labels, so they are an upper reference, not a baseline. | all parameters | none | one family's data |
| D2 | *diagnostic*: G1 with shuffled-family support (support from a different training family) | rank-4 | K steps | – |

### 8.1 Two bases

- **Secondary base, S0** (the 5D-R checkpoint): it answers "does a generator on S0 match or beat ordinary external training (S1 and B5b on S0)?". **Interpretation rule:** a generator advantage over S0 that S1 or B5b also achieves is attributed to generic multi-depth training, not to task conditioning.
- **Primary base, S1** (S0 fine-tuned with the §7 reasoning and compute terms on the meta-training mixture; it does not use the edit term):
  - **Comparisons:** G1, metasgd, B1, B2 and B5b all act on S1.
  - **What it isolates:** depth reduction **beyond** what global training already achieved.
- **Matching:**
  - **Data access:** S1, B5b and the generator see the same set of meta-training episodes and labels. Example presentations are reported.
  - **Adaptation opportunities:** every task-local method gets K = 4 support steps; external methods get none.
  - **Initialisation:** identical seeds.

## 9. Generalisation and retention

Every method is reported on each of these, separately:

1. **Support (adaptation) instances:** accuracy and W *on the support itself*, which shows fitting.
2. **Fresh instances from the episode's distribution** (queries, test_in): the primary.
3. **Unfamiliar structural configurations:**
   - test_out SV: held-out orientation. This is partially familiar, since random grids contain vertical paths.
   - test_out SP: held-out topology.
4. **Harder instances:** test_hard, with longer propagation than any training episode's typical d. Accuracy at T_max and loops beyond 8 are reported.
5. **Retention:** the edited network on the 5D-R base distribution (test_ret) at loops 8 and 16. S1 against S0 is also reported on test_ret.

**Could a globally fine-tuned model explain the gains?** That alternative is tested directly three ways: S1 as the base (any G1 gain is beyond global training), B5b (the best single edit), and D2 (shuffled support). Task conditioning is claimed only if G1 beats B5b *and* its gain depends on matched support (§11).

## 10. Amortised computation

All figures below are for 6×6 grids, with F_loop = 62.9 MFLOPs and fwd+bwd ≈ 3× fwd.

- **Adaptation per episode (K = 4, n_S = 16, support read through 8 loops):**
  - backbone: C_adapt ≈ 4 · 16 · 3 · 8 · 62.9 M ≈ **96.6 GFLOPs**, the same for LoRA-Adam, metasgd and G1;
  - generator extra: about 0.7 GFLOPs per inner step (gradient sketches over 9,344 token-loop rows, plus the coordinate MLP on 16,384 coordinates), so about 3% in FLOPs.
  - **Wall-clock overhead is larger** (6.4× in the linear task). It will be measured in the pilot profile and reported separately.
- **Saving per future query:** ΔT · F_loop, with merged edits.
- **Break-even query counts:**
  - against no adaptation (S1 or B5b): N\* = C_adapt / (ΔT · F_loop) ≈ **1,536 / ΔT queries per episode**, e.g. 768 queries for a 2-loop saving;
  - against conventional task-local adaptation (B2) in FLOPs: N\* ≈ (generator extra) / (ΔT_rel · F_loop) ≈ 45 / ΔT_rel queries. The same break-even is also reported in measured wall-clock time.
  - against meta-training (one-off): about 170 GFLOPs per training episode (adaptation + query and retention passes) × 4,000 episodes ≈ 0.68 PFLOPs per seed, i.e. **about 1.1·10⁷ / ΔT queries** over the generator's lifetime.
  - against external training (S1, one-off): 1,500 steps × 32 × 3 × 8 × 62.9 M ≈ 72 TFLOPs, with no per-episode cost.
- **Reporting:** totals of learning + inference compute for a fixed workload of E episodes × Q queries (E ∈ {10, 100}, Q ∈ {100, 1,000, 10,000}) are tabulated for every method. Equal adaptation wall-clock is **not** a success criterion.

## 11. Preregistered success criteria (for 7C; frozen at the 7B review)

**Setting:** primary test_in, base S1, K = 4, T_max = 8. Episode-level paired bootstrap 95% CIs; **2 meta-training seeds** for G1, S1 and B5b, with each seed required to pass.

| id | criterion |
|---|---|
| P1 non-inferior accuracy at the deployed maximum | acc_G1(8) − acc_S1(8): CI lower bound ≥ −0.02 |
| P2 depth reduction beyond global training | W_S1 − W_G1 ≥ 0.5 loops with CI lower bound > 0, **and** T_dep(G1) ≤ T_dep(S1) − 1 with test acc_G1(T_dep) ≥ α − 0.01 |
| P3 beyond conventional task-local adaptation | the paired CI of W_conv − W_G1 has lower bound > 0, for the validation-selected best of B1/B2 |
| P4 beyond learned step sizes | the paired CI of W_metasgd − W_G1 has lower bound > 0 |
| P5 beyond a constant edit (task conditioning vs global edit) | the paired CI of W_B5b − W_G1 has lower bound > 0 |
| P6 support dependence | shuffled-family support (D2) removes ≥ 50% of G1's W gain over S1; in the cross-family matrix (support family × query family), matched beats mismatched for ≥ 3 of 4 training families |
| P7 retention | acc on test_ret at loop 8 under G1's edits ≥ S1's − 0.02 (CI lower bound) |
| P8 realised acceleration | measured latency at T_dep(G1), with merged edits, is lower than at T_dep(S1) on both latency configurations |

**Claims and what they require:**
- **"Computational self-improvement (B) by task-conditioned learned weight modification":** P1, P2, P3, P5, P6, P7 and P8.
- **"The learned generator adds beyond learned step sizes":** additionally P4.
- **Reported, not criteria:** test_out and test_hard, the S0 comparisons, the halting policies, and A gains.

**The ceiling rule** applies wherever a reference residual is below 1e-6, as in 6C.

## 12. Compute estimates (to be replaced by the 7B profile)

**Measured anchors:**
- a 5D-R training step at depth 8, batch 32, MPS: 31.9 ms;
- a 6B first-order meta-step (grid model, 22,528 coordinates, 4 tasks, K = 4): 0.84 s;
- CPU inference: 0.31 ms per loop.

**Estimates:**
- **G1 meta-step** (meta-batch 4 episodes, K = 4, support 16 through 8 loops, query 32, retention 16): about **1.2 s** on MPS, ±50%. That is about 60 ms per inner step including generator overhead, plus about 50 ms of outer passes per episode.

| stage | estimate |
|---|---|
| **7B pilot** (authorisation requested) | |
| P0 profile (all methods, MPS + CPU) | 2 GPU-min |
| build and seal data sets, hash exclusion of the 160k 5D-R training grids | about 5 CPU-min |
| G1 and G2 (S1 + family specialists + equal-compute mixture, 1,500 steps each × 6 runs) | about 8 GPU-min |
| conventional baseline tuning (B1, B2; val_in) | 3 GPU-min |
| G4 fixed-episode overfit check (G1 on S1, 4 fixed episodes, 300 meta-steps) | 3 GPU-min |
| G5 meta-lr pilot (G1 at {1e-3, 3e-3, 1e-2}, first 200 steps of the main 1,000-step schedule) | about 12 GPU-min |
| **pilot total** | **about 30 GPU-min + 5 CPU-min** (cap requested: 40 GPU-min) |
| **7C main** (after review) | |
| G1 × 2 seeds × 1,000 meta-steps | about 40 GPU-min |
| metasgd × 2 seeds | about 20 GPU-min |
| S1 second seed, B5b × 2, S0-based runs (G1 on S0 × 1 seed) | about 35 GPU-min |
| evaluation (all methods × 7 splits, latency), diagnostics | about 20 GPU-min |
| **main total** | **about 2–2.5 GPU-hours** (cap to be set at the 7B review) |

## 13. Initial pilot (Task 7B) and its stop rules

1. **P0, profile.** Per-step costs of every method and the meta-step cost, recorded in a profile ledger.
2. **Data.** Implement the family samplers and episode builder; build validation and sealed sets with manifests; run the exclusion and duplicate report; run the heuristic baselines per family.
3. **G1, generic headroom (informational).** Train S1 (1,500 steps, the §7 objective without the edit terms) and compare it with S0 on val_in: W, T_α, accuracy at budget, and retention on the base distribution.
4. **G2–G3, task-conditioned headroom (STOP RULE).**
   - **Runs:** one specialist per training family (the same objective, 1,500 steps on that family only, initialised from S0), and a mixture model with **equal total compute** (6,000 steps).
   - **Measure:** on each family's validation episodes, H_f = W_mixture,f − W_specialist,f.
   - **Proceed only if** H_f ≥ 0.5 loops with episode-bootstrap CI lower bound > 0 for at least 2 of the 4 training families. Otherwise the environment does not offer exploitable task-conditioned depth headroom: stop and report, and run no generator meta-training.
5. **Conventional tuning.** B1 and B2 on val_in (base S1), giving lr₀ for G1. Tuning uses validation only.
6. **G4, fixed-episode overfit check (STOP RULE, 6C lesson).**
   - **Run:** G1 on base S1, meta-trained on 4 fixed episodes, scored on those episodes' held query sets.
   - **Proceed only if** W falls by ≥ 1 loop relative to S1 with acc(8) no worse than −0.01, and the health criteria of TASK6CT_PREREG §3 hold (R1 finite; R2 no persistent internal-gradient collapse; saturation reported as a warning).
   - **Otherwise** stop and diagnose before any transferable meta-training.
7. **G5, meta-learning-rate pilot.**
   - **Runs:** G1 at {1e-3, 3e-3, 1e-2}, each the **first 200 steps of the same 1,000-step schedule** used in the main run. This avoids the 6C-T pilot/main schedule mismatch that degraded metasgd and conv_blind.
   - **Selection:** val_in W among healthy candidates. If every candidate is unhealthy, report it prominently; any fallback is diagnostic only.
8. **Stop for review** with the pilot report and the frozen 7C preregistration.

**Power and environment:** AC power checked before every GPU stage, with the power state logged (`scripts/task6ct_power.py` pattern). GPU and CPU ledgers with caps; resumable checkpoints every 50 steps; non-finite stop.

## 14. Implementation plan (7B code, pushed and smoke-tested before any pilot run)

| file | content |
|---|---|
| `srsi_env/flood_families.py` | the 7 family samplers, episode-parameter sampling, rejection constraints, grid hashing, heuristics (reusing `task5dr.flood`, `baseline_preds`) |
| `scripts/task7b.py` | stages: `profile`, `build`, `seal`, `gate_generic`, `gate_specialists`, `tune`, `overfit`, `pilot`, `smoke`; ledgers; power checks |
| `srsi_meta/flood_adapt.py` | multi-depth forward and support loss; context representation; `adapt_flood` (on `adapt_core`); outer objective; merged-edit evaluation; frontier metrics (acc(t), W, T_α, T_dep, t\*, t_s, transitions); real-early-exit stability halting |
| `srsi_meta/meta_train.py` | the first-order meta-training loop generalised from `linear.meta_train_linear` (resume, monitoring, health, non-finite stop) |
| `srsi_meta/generator.py` | block-index descriptor fix (§6.3) only |
| `tests/test_task7.py` | listed below |

**Tests in `tests/test_task7.py`:**
- **Isolation:** support-only adaptation (`Held` lock); sealed-set exclusion and manifest integrity.
- **Initialisation equivalence:** G1 and metasgd at initialisation equal LoRA-Adam bit-for-bit on the flood model.
- **Edits:** a merged edit gives outputs identical to the unmerged edit; edits act at every loop.
- **Losses and metrics:** the multi-depth loss matches a hand computation; frontier metrics are correct on synthetic accuracy-by-loop cases (including correct → wrong cases); the FLOP formula matches the FLOP counter.
- **Samplers:** every family meets its d and unreachable-share guarantees.
- **No forbidden input:** family identity, d and episode parameters never enter any model or generator input.
- **Regression:** the descriptor fix leaves the 6B, 6C, 6C-R and 6C-T fingerprints bit-identical.
- **Smoke:** every stage end to end at tiny size, into `runs7b/smoke/`.

## 15. Known limitations and open decisions for the reviewer

**Limitations:**
- **Fixed function:** "task" variation is input-distribution variation (§4.1). Success would show distribution-specific computational adaptation, not rule learning.
- **Gate G3 may fail.** That would be informative: in this environment, global multi-depth training would then capture all exploitable depth, and a task-conditioned generator could not show B beyond it.
- **Grid size:** the base model fails completely on grids larger than 6×6. "Harder" means longer propagation and new topology, not size.
- **Base model behaviour:** it is single-seed (5D-R), and it degrades on some families with extra loops. Primary claims use T_max = 8.
- **Shared blocks:** edits change all loops alike, and the readout is frozen.
- **Wall-clock cost:** generator overhead may dominate measured adaptation time, even where FLOPs are similar.
- **Statistics:** 2 seeds is still thin. The CIs are over episodes.

**Open decisions:**
1. T_max = 8 (proposed) vs 16.
2. λ_c = 1, fixed (proposed), vs a small validation grid applied identically to every method.
3. K = 4 (proposed) vs 8.
4. S1 as the primary base (proposed), with S0 secondary.
5. The gate thresholds: H_f ≥ 0.5 loops on ≥ 2 of 4 families.
6. The pilot budget: 40 GPU-min cap and 10 CPU-min.
7. Later extension, not proposed now: genuine rule variation (connectivity or passable colour), which mixes A and B.

**Not done, as instructed:** no training, no speculative verifier, no persistent or recursive self-modification, no new reasoning architecture.
