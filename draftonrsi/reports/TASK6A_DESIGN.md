# Task 6A: gradient-informed learned update generator (design)

> **Amended by Task 6B** (`reports/TASK6B_REPORT.md`): (1) exact LoRA-Adam initialisation (bit-identical); (2) attribution controls `metasgd` and `conv_blind` added beside G0; (3) the penalty terms are update-magnitude and update-smoothness penalties, not compute penalties, and no inference acceleration at fixed loop depth is claimed; (4) a controlled positive-learning task and a single-family overfit check precede broad meta-training; (5) gradient-flow verification; (6) episodes are required to be ANSWER-determinate (not class-unique); (7) a floor (not a ceiling) for baseline steps under a wall-clock budget, unique support vs presentations, task- and seed-level uncertainty. Measured costs (section 7) replace the estimates.

Status: **design only**. Nothing here has been implemented, trained or generated at scale. This document is for independent review before Task 6B.

Base commit: `5db0bf9`. All earlier checkpoints are preserved and only read.

## 0. Evidence this design responds to

| finding | source | design consequence |
|---|---|---|
| The backbone learns new *execution* fast when the rule is distinguishable: an explicit token gave ≥ 0.90 in 512 updates. | 5H control | Edits must make rules distinguishable, not only re-fit execution. |
| Demonstration-conditioned query-loss adaptation learned **nothing** new in 8,192 updates. The encoder kept the unfamiliar rules 0.7–1.3 apart (familiar rules about 14 apart) and damaged ROT90. | 5H | The **encoder must be in the editing scope**. Retention must be an explicit objective term. |
| Direct supervision of the relationship works; indirect query loss alone did not (5E vs 5F). | 5E, 5F | Meta-learning must make the *edit rule* learn what conventional gradients fail to do. |
| AdamW's first constant-rate step destroyed familiar accuracy. | 5G | Edits are bounded per step and cumulatively, and the conventional base step size is meta-learned per layer. |
| Accuracy is exact only at loop 2. | 5D–5F | Every inner and outer loss is read at loop 2; recurrence is out of scope. |

## 1. Architecture

### 1.1 Base model (frozen; not modified by meta-training)

The Task 5F Phase B model:
- **Encoder:** `DemoEncoder`, 2 pre-norm blocks, d = 64, 4 heads, FFN 128; 76,736 parameters (`runs5f/ckpt/phaseB_final.pt`).
- **Backbone:** the Task 5D `LoopedReasoner` (d = 128, 4 heads, FFN 512, 2 shared blocks, original recurrence, loop 2), with the conditioning-token slot filled by the encoder's rule vector; 409,542 parameters (`runs5d/ckpt/step040000.pt`).
- **Base parameters θ:** never updated by meta-training. A task-specific **edit Δ** is applied on top and discarded after the task (episodic edits; §8 covers persistence).

### 1.2 Editing scope: 16 matrices, rank-4 edits

Every `AdaptableLinear` of both networks is editable, through the existing `set_delta(A, B, scale)` hook, so no architectural change is needed.

| matrix ℓ | shape W (out × in) | ‖W‖_F | rank-4 coordinates (4·in + out·4) |
|---|---|---|---|
| backbone.blocks.{0,1}.qkv | 384 × 128 | 25.6, 26.9 | 2,048 each |
| backbone.blocks.{0,1}.proj | 128 × 128 | 16.8, 15.0 | 1,024 each |
| backbone.blocks.{0,1}.ff1 | 512 × 128 | 33.8, 36.2 | 2,560 each |
| backbone.blocks.{0,1}.ff2 | 128 × 512 | 28.3, 33.1 | 2,560 each |
| encoder.blocks.{0,1}.qkv | 192 × 64 | measured at build | 1,024 each |
| encoder.blocks.{0,1}.proj | 64 × 64 | measured at build | 512 each |
| encoder.blocks.{0,1}.ff1 | 128 × 64 | measured at build | 768 each |
| encoder.blocks.{0,1}.ff2 | 64 × 128 | measured at build | 768 each |
| **total** | 557,056 dense entries | | **22,528** (backbone 16,384 + encoder 6,144) |

The encoder norms printed during design came from an untrained encoder; the 5F values will be recorded in 6B.

**Edit parameterisation:**
- **Form:** ΔW_ℓ = B_ℓ A_ℓ, with A_ℓ ∈ ℝ^{4×in} and B_ℓ ∈ ℝ^{out×4}, and scale s = 1 (the existing hook).
- **Initialisation:** A_ℓ starts at a **fixed** random matrix per ℓ (seeded, identical for every method and task), and B_ℓ = 0. So Δ = 0 at the start of every task.

### 1.3 Inner loop: one adaptation episode for one task

A *task* τ is one rule. Its data:
- a **support set** S (n_S episodes; each episode has 3–4 demonstrations, a query and the query's target);
- an **evaluation set** Q (n_Q episodes, disjoint grids);
- a **retention set** R (familiar-rule episodes).

For steps k = 1 … K:

1. **Support pass:** run the edited model θ ⊕ Δ_{k−1} on S at loop 2. This gives the support loss L_S (the Task 5B per-example loss).
2. **Backward on L_S only.** Collect, for each matrix ℓ:
   - **LoRA-factor gradients:** g_A = ∂L_S/∂A_ℓ (4×in) and g_B = ∂L_S/∂B_ℓ (out×4).
   - **Dense-gradient sketches:** G_ℓ = Σ_t δ_t u_tᵀ is assembled from forward-hook inputs u_t and backward-hook output gradients δ_t on support tokens. Two sketches are kept:
     - Ĝ_A = Ψ_ℓᵀ G_ℓ (4×in), with Ψ_ℓ a fixed random orthonormal out×4 matrix. This is informative even when B = 0, which makes g_A = 0.
     - Ĝ_B = G_ℓ Ã_ℓᵀ (out×4), with Ã_ℓ the row-normalised current A.
   - **Forward activation statistics:** mean |u_i| per input coordinate and mean |y_o| per output coordinate, over support tokens.
3. **Generator:** U_φ maps these features, the context (§1.5) and the per-coordinate state (§1.4) to an update (ΔA_ℓ, ΔB_ℓ).
4. **Apply and bound** (§3.4), giving Δ_k.

Two invariants:
- **Evaluation and retention targets are never available inside this loop** (§3.5).
- **A frozen copy of θ is the only base weight.**

### 1.4 Generator U_φ: a shared, coordinate-wise learned update with a task context

U_φ is shared across all 16 matrices and both factor types. Sizes differ between matrices, so the generator operates **per coordinate**: each scalar p of A_ℓ or B_ℓ is processed independently by the same small network, as in learned optimisers. A per-(matrix, factor) **context vector** c_ℓ (§1.5) conditions it through FiLM.

**Per-coordinate features** f ∈ ℝ^{12}, each normalised by the RMS of the same quantity over the coordinate's (matrix, factor) slot. The scale is passed separately in the context, which makes the network scale-invariant.

| # | feature | uses gradients? |
|---|---|---|
| 1 | g (true LoRA-factor gradient) | yes |
| 2 | ĝ (dense-gradient sketch entry, Ĝ_A or Ĝ_B) | yes |
| 3–5 | EMA of ĝ at β ∈ {0.5, 0.9, 0.99} | yes |
| 6 | ĝ / (√EMA(ĝ², 0.99) + ε) (Adam-normalised) | yes |
| 7 | sign(ĝ) · sign(previous update) | yes |
| 8 | current value p | no |
| 9 | initial value p₀ (A only; 0 for B) | no |
| 10 | previous update Δp_{k−1} | no |
| 11 | forward activation statistic of the coordinate's input (A) or output (B) dimension | no |
| 12 | factor type (A = 0, B = 1) | no |

**Coordinate network** (applied to all 22,528 coordinates in parallel):

```
h1 = GELU(FiLM_1(W1 f + b1; c))        W1: 32 x 12
h2 = GELU(FiLM_2(W2 h1 + b2; c))       W2: 32 x 32
(o1, o2) = W3 h2 + b3                  W3: 2 x 32     (W3 = 0, b3 = 0 at initialisation)
FiLM_j(z; c) = (1 + gamma_j(c)) * z + beta_j(c),  [gamma_1, beta_1, gamma_2, beta_2] = Wf c + bf,  Wf: 128 x 64   (Wf = 0 at initialisation)
```

**Gradient-informed residual update** (for each coordinate p of slot (ℓ, A/B)):

```
Δp = − α_{ℓ,·} · (1 + tanh o1) · m̂            # conventional term: Adam-like step on the TRUE LoRA gradient
     + α_{ℓ,·} · σ_{ℓ,·} · tanh o2            # learned residual
m̂  = EMA_0.9(g) / (sqrt(EMA_0.99(g²)) + ε)    (bias-corrected; the inner-loop state carried across steps)
α_{ℓ,·} = softplus(a_{ℓ,·}),  σ_{ℓ,·} = softplus(s_{ℓ,·})    (learned per slot; 32 slots = 16 matrices × {A, B})
```

**At initialisation the generator is exactly LoRA-Adam:** o1 = o2 = 0, and α is set to the LoRA-AdamW step size selected on meta-validation. So the generator begins at the strongest conventional baseline and **learns only improvements over it** (residual and step-modulation terms).

Each step's per-coordinate change is bounded by α(2 + σ).

**Matched generator without gradient inputs (G0):**
- **Same network, parameter count and compute.**
- **Gradient features removed:** features 1–7 are set to 0, the conventional term is removed (m̂ ≡ 0), and the gradient-derived context entries are zeroed (§1.5).
- **What it still sees:** parameter values, forward activations, encoder representations, task error statistics, layer identity and its own previous updates.
- **What it tests:** whether gradients carry information beyond representations.

### 1.5 Context c_ℓ ∈ ℝ^{64} (per matrix and factor; recomputed each step)

| input | dimensions | uses gradients? |
|---|---|---|
| **Encoder representations:** element-wise mean and std of the support episodes' rule vectors (128 + 128), then Linear 256 → 64 | 64 | no |
| **Task error and confidence:** support cell CE, size CE, exact rate, mean max cell probability, mean cell entropy, predicted-foreground fraction, dims-correct rate, loss change since the previous step | 8 | no (the loss change is forward-only) |
| **Layer identity:** learned embedding of the 32 (matrix, factor) slots | 16 | no |
| **Shape and type:** log in, log out, network (encoder or backbone), block index, module type (qkv / proj / ff1 / ff2 as a 2-bit code) | 6 | no |
| **Step:** k/K and one-hot k (K ≤ 8) | 9 | no |
| **Previous update statistics:** ‖ΔW_ℓ‖_F / ‖W_ℓ‖_F (cumulative), ‖last update‖, cos(last update, current m̂), log RMS(g) | 4 | the last two, yes (zeroed in G0) |
| **concatenated** | **107** | Linear 107 → 64 → GELU → Linear 64 → 64 |

### 1.6 Parameter count (checked with a sketch module)

| part | parameters |
|---|---|
| encoder-summary projection (256 → 64) | 16,448 |
| context MLP (107 → 64 → 64) | 11,072 |
| slot embedding (32 × 16) | 512 |
| coordinate MLP (12 → 32 → 32 → 2) | 1,538 |
| FiLM generator (64 → 128) | 8,320 |
| per-slot α, σ (2 × 32) | 64 |
| **total U_φ** | **37,954** (about 9% of the backbone; 49% of the encoder) |

## 2. Computational complexity (per inner step)

| component | cost |
|---|---|
| support forward + backward of encoder + backbone (n_S episodes) | about 1 conventional training step (dominant) |
| dense-gradient sketches Ĝ_A, Ĝ_B | O(Σ_ℓ T_ℓ · 4 · (in + out)) via the hooks, without forming G; T_ℓ = support tokens through ℓ (≤ about 300 encoder tokens and ≤ 75 backbone tokens per episode) |
| coordinate network + FiLM | 22,528 × (12·32 + 32·32 + 32·2 + 4·32) ≈ **3.6 × 10⁷ MAC** |
| context network | 32 slots × (107·64 + 64·64) ≈ 3.5 × 10⁵ MAC |
| bounding (§3.4) | O(Σ_ℓ 16·(in + out)), using ‖BA‖²_F = tr((BᵀB)(AAᵀ)) |

**Generator overhead:** small next to a forward-backward pass of the 486k-parameter model on one support batch (about 25 ms per 32 episodes measured on M5 MPS in 5H). It will be measured, not assumed, in 6B.

## 3. Meta-learning

### 3.1 Adaptation episode (one task)

| part | size | use |
|---|---|---|
| support S | n_S ∈ {1, 4, 8} episodes (default 8) | the only data the inner loop sees, targets included |
| evaluation Q | n_Q = 16 episodes, disjoint grids, same rule | outer loss only, after Δ_K is final |
| retention R | 8 familiar-rule episodes (COPY / FLIPH / FLIPV / ROT90; 2 each), fresh grids | outer loss only |
| inner steps | K ∈ {1, 2, 4, 8} (default 4) | the compute budget per task |

### 3.2 Meta-objective (outer loss, one task)

```
L_meta(φ; τ) = L_Q(θ ⊕ Δ_K)
             + 0.25 · L_Q(θ ⊕ Δ_1)                                   # anytime term: useful after 1 step
             + λ_ret · max(0, L_R(θ ⊕ Δ_K) − L_R(θ) − m)            # retention hinge (m = 0.01), λ_ret = 1
             + λ_Δ · Σ_ℓ (‖ΔW_ℓ‖_F / ‖W_ℓ‖_F)²                       # update-MAGNITUDE penalty, λ_Δ = 0.1
             + λ_s · Σ_k Σ_ℓ ‖ΔW_ℓ,k − ΔW_ℓ,k−1‖²_F / ‖W_ℓ‖²_F / K   # update-SMOOTHNESS penalty, λ_s = 0.01 (neither term measures or reduces compute)
```

- **Losses:** L_Q and L_R are the 5B per-example loss at loop 2. L_R(θ) is computed once per task, without gradient.
- **Meta-optimiser:** AdamW on φ at lr 3e-4, 5% warm-up then cosine, clip 1.0, meta-batch 4 tasks.
- **Data streams:** a fresh task stream; meta-validation is used for early stopping and hyperparameters only.

### 3.3 Gradient flow

- **Default, first-order:** all inner-loop *features* (g, ĝ, EMAs, activations, context inputs) are computed under `stop_gradient` on θ ⊕ Δ_{k−1}.
- **What φ still receives:** gradient through every place it acts:

  ```
  Δ_k = Π_τ(Δ_{k−1} + U_φ(sg[f_k], sg[c_k]))
  ∂L_meta/∂φ = Σ_k (∂L_meta/∂Δ_K)(∂Δ_K/∂Δ_k)(∂U_φ/∂φ)|_k
  ```

  Here ∂Δ_K/∂Δ_k comes from the additive accumulation and the (differentiable) bound Π_τ. One forward and backward of the outer loss through the edited network gives ∂L_meta/∂Δ_K; backprop through the K stored generator applications is cheap.
- **Optional second-order (diagnostic, K ≤ 2):** features are not stopped, so the inner backward is built with `create_graph=True` (Hessian-vector products through the support loss). It is used only to estimate first-order bias on meta-validation. Double backward through `scaled_dot_product_attention` on MPS must be verified in 6B; the fallback is CPU for this diagnostic.
- **The base parameters θ never receive gradient.** The A_ℓ, B_ℓ edits are task-local tensors, recreated per task.

### 3.4 Bounding cumulative updates

1. **Per step:** each coordinate change is ≤ α(2 + σ) (tanh-bounded terms).
2. **Cumulative trust region per matrix:** after each step, ρ_ℓ = ‖B_ℓA_ℓ‖_F / (τ_ℓ‖W_ℓ‖_F). If ρ_ℓ > 1, then B_ℓ ← B_ℓ / ρ_ℓ.
   - This is differentiable and keeps ‖ΔW_ℓ‖_F ≤ τ_ℓ‖W_ℓ‖_F.
   - τ_ℓ = 0.1 is the default, with τ ∈ {0.05, 0.1, 0.2} chosen on meta-validation.
3. **Rank:** ΔW_ℓ = B_ℓA_ℓ is rank ≤ 4 at every step, so it cannot accumulate rank.
4. **Episodic reset:** Δ is discarded after the task, so edits never accumulate across tasks in 6A–6D.

### 3.5 No access to evaluation targets during adaptation

- **Code structure:** `adapt(model, φ, S, K) → Δ_K` receives the support set only. Q and R are constructed by a separate generator and passed only to `outer_loss(Δ_K, Q, R)` after `adapt` returns.
- **Gating:** evaluation targets are held in a gated container, like `srsi_data/privileged.py`. `adapt` runs with access disabled, and any read raises.
- **Required tests:**
  - changing every Q / R target leaves Δ_K bit-identical;
  - `adapt` raises if handed an object carrying Q or R targets;
  - all inner-loop hooks see only support tokens.
- **Meta-test:** held-out evaluation goes through the out-of-process evaluator (`srsi_data/evaluator.py`; submit-only learner port). The learner never holds held-out targets.

## 4. Training distribution: a procedural rule-learning environment

### 4.1 Grids and episodes

- **Geometry:** sides 2–6 and canvas 6, so the pretrained backbone's input regime is preserved.
- **Episode format:** 3–4 demonstrations plus a query, as in 5F.
- **Generation:** on the fly. Each episode is unique by hash; no large stored dataset.

### 4.2 Primitive library (exact semantics; the environment only, not the model)

**Already implemented:**
- D4: 8 elements (5G);
- SHIFT(direction ∈ {R, L, U, D}, k ∈ {1, 2}), zero fill (extending `srsi_env.ops.shift_right`);
- CROP to the bounding box (5A);
- RECOL(a → b) (5A);
- FLOOD fill from a seed (5D-R).

**New environment primitives** (data generators only; output size ≤ input size):
- SWAP(a, b);
- CYCLE(c): colours 1–9 cyclically shifted by c;
- GRAVITY(direction): foreground falls to an edge per row or column;
- OUTLINE: keep foreground cells with a 4-neighbour in the background;
- SYMMETRISE-H / SYMMETRISE-V: O = G ∨ mirror(G), where foreground wins.

**Compositions:** depth 2, where X∘Y applies Y first.

### 4.3 Semantic splits (by function, not by program text)

Rules are identified by their **function**. Two programs belong to the same class if they agree on a fixed probe bank of 256 random grids, plus exact algebra for D4 (5A's commutation lemma). **A split excludes every program equivalent to a function in another split.** This blocks the leak where FLIPH∘FLIPV = ROT180 and FLIPH∘ROT90 = TRANSPOSE would bring Task 5G's rules into meta-training.

| split | families | kind of novelty |
|---|---|---|
| **meta-train** | familiar D4 {COPY, FLIPH, FLIPV, ROT90} (replay only); SHIFT {R, D} × k {1, 2}; RECOL / SWAP on half of the colour pairs; GRAVITY {down, right}; OUTLINE; CROP; depth-2 compositions of these, **excluding** every D4∘D4 composition (D4 closure would generate the held-out D4 rules) and every class equivalent to a validation or test function | – |
| **meta-validation** | SHIFT {L} × k; RECOL / SWAP on a quarter of the colour pairs; SYMMETRISE-H; SHIFT∘RECOL compositions with validation parameters | parametric and compositional |
| **meta-test (held out; scored once)** | T1 *parametric*: SHIFT {U} × k, GRAVITY {up, left}, RECOL / SWAP on the remaining quarter of pairs. T2 *compositional*: GRAVITY∘RECOL, CROP∘SHIFT, OUTLINE∘SWAP (primitives seen, combinations not). T3 *group closure*: ROT180, ROT270, TRANSPOSE, ANTITRANSPOSE (Task 5G's rules, as **one family among several**). T4 *new primitive*: CYCLE, SYMMETRISE-V, FLOOD | T1–T4 |

**Task 5G's four rules are never used as evidence on their own.** They form test family T3 and are reported next to the other families. Meta-training includes no function equivalent to any of them.

### 4.4 Uniqueness and separation

- **Semantic uniqueness:** for every episode, the demonstrations must be consistent with **exactly one** function class across the union of all splits, checked by evaluating every candidate class on the demonstration inputs. Ambiguous episodes are rejected. Every query has distinct answers under the alternatives, for counterfactual groups.
- **Counterfactual and pairing-dependent groups** (same inputs, different rules; re-paired outputs) are kept from 5E–5G, built within each split.
- **Grid separation:**
  - support, evaluation and retention grids are disjoint within a task;
  - meta-validation and meta-test grid hashes are excluded from meta-training;
  - every earlier evaluation set is excluded (the running exclusion set is 7,558 hashes as of 5H).
- **Task separation:** meta-test families are generated only by the evaluator-side process and scored once.

## 5. Baselines

All methods start from the same θ and use the same support set S, the same K and loop 2. Edits are scored on the same Q and R. Each baseline's hyperparameters are tuned on **meta-validation only**, with a fixed grid per method, separately for each K.

| id | method | editing scope | per-step compute |
|---|---|---|---|
| B0 | frozen model (demonstrations only) | none | 0 |
| B1 | SGD | dense, the same 16 matrices | 1 forward-backward |
| B2 | AdamW | dense, the same 16 matrices | 1 forward-backward |
| B3 | LoRA-SGD, rank 4, same A₀ | the same 22,528 coordinates | 1 forward-backward |
| B4 | LoRA-AdamW, rank 4, same A₀ (= G1 at initialisation) | the same 22,528 coordinates | 1 forward-backward |
| G0 | generator without gradient inputs | the same 22,528 coordinates | 1 forward-backward + U_φ |
| **G1** | **gradient-informed generator** | the same 22,528 coordinates | 1 forward-backward + U_φ |

- **Learning-rate grids:** SGD {1e-3, 1e-2, 1e-1, 1}; AdamW / LoRA-AdamW {1e-5, 1e-4, 1e-3, 1e-2}; with τ-bounding available to every method.
- **Matched compute:** report at equal K, **and** at equal measured wall-clock. Baselines get K' = ⌊K · t(G1) / t(B)⌋ (floor; amended in 6B) steps.
- **Matched exposure:** every method sees exactly S (n_S episodes) K times.
- **Long-run reference:** B4 at K = 64, and the 5H trajectories. This places the generator relative to conventional learning's eventual ceiling.
- **Controls:**
  - G1 with **support targets shuffled** across tasks (it must lose its advantage);
  - G1 with **demonstrations removed** from support episodes;
  - G1 at K = 0 (= B0).

## 6. Preregistered success criteria (for the main 6D study; fixed now)

Units are **tasks** (one rule instance each), with 95% CIs by task-level bootstrap (10,000 resamples). There are 3 meta-training seeds, and the criteria apply to the seed mean. The primary metric is exact accuracy on the held-out evaluation episodes Q at loop 2, with n_S = 8, K = 4, on **meta-test families T1 ∪ T2** (≥ 200 tasks).

| id | criterion |
|---|---|
| S1 | G1 − best of {B1–B4} ≥ **0.15**, CI lower bound > 0, at equal K **and** at equal wall-clock |
| S2 | G1 − G0 ≥ **0.10**, CI lower bound > 0 (gradients carry the useful information) |
| S3 | G1 − B0 ≥ **0.25** |
| S4 | familiar retention: exact on R after the edit ≥ unedited − **0.05** (mean over tasks) |
| S5 | support-shuffle control: G1-shuffled ≤ B0 + 0.05 (the gain comes from support information) |

**Reported without a success threshold:** T3 (group closure, including Task 5G's rules) and T4 (new primitives), per family. The K ∈ {1, 2, 4, 8} and n_S ∈ {1, 4, 8} curves. Per-family results, the meta-train vs meta-test gap, edit norms against τ, and generator overhead.

**No claim of generalisation is made from meta-training families.**

**Stop rules:**
- If P1 (§7) cannot overfit a single family, stop and investigate before any meta-training.
- If S5 fails, the generator is not using support information, and S1–S3 are not claimed.

## 7. Estimated Mac M5 compute (MPS)

Estimates are extrapolated from 5H, where a 32-episode forward-backward pass took about 25–27 ms. They will be re-measured in 6B before any budget is set.

| item | estimate |
|---|---|
| one inner step (n_S = 8 support episodes, forward + backward + hooks + U_φ) | about 15–20 ms (dominated by MPS overhead at this batch size) |
| one task, first-order (K = 4 inner + outer on Q ∪ R (24 episodes) + anytime forward + generator backward) | about 110–130 ms |
| meta-step (4 tasks) | about 0.5 s |
| data generation with uniqueness checks | about 10–30 ms per task on CPU, in a background producer process (as in 5B) |
| P1: single-family overfit (≤ 300 meta-steps) | ≤ 3 GPU-min |
| P2: pilot meta-training (about 1,500 meta-steps, 1 seed) + baseline tuning on meta-validation | ≤ 15 GPU-min |
| P3: main study (about 6,000 meta-steps × 3 seeds) + meta-test of every method at K ∈ {1, 2, 4, 8} | about 60–90 GPU-min, to be requested only after P2 |
| second-order diagnostic (K = 2, 200 tasks) | about 3× first-order per task; ≤ 5 GPU-min |
| memory | < 1 GB (the model and generator are under 1 M parameters; activations for ≤ 32 short episodes) |

**Staging** (each stage is pushed before it runs, and each needs review):
- **6B:** implement the environment, splits, hooks, generator, baselines and the isolation tests, on CPU.
- **6C:** P1, then P2 with its own preregistration.
- **6D:** P3.

## 8. Path to speculative verification and self-modification (later; not in 6A–6D)

1. **Speculative edit proposals with verification:**
   - **Draft:** the generator drafts M candidate edits cheaply, by varying the residual sample (adding noise to o2), K or τ.
   - **Verify:** a verifier scores each on a **held-back split of the support set** (cross-validation within S, so no evaluation targets are used).
   - **Accept:** the best candidate is accepted only if it beats "no edit" by a margin; otherwise the system falls back to the conventional step.
   - This mirrors speculative decoding: cheap drafts, an expensive check, and acceptance guarantees relative to the base.
   - The same interface later lets a *learned* verifier, trained on draft–outcome pairs, replace the support-split check.
2. **Persistent edits:**
   - Accepted edits are merged into a consolidated low-rank store per matrix. It is re-compressed by truncated SVD to rank ≤ R_max, under a global trust region and a retention gate on R.
   - This turns episodic edits into cumulative learning without unbounded drift.
3. **Self-modification of the generator:**
   - U_φ's own linear layers (context MLP, FiLM, coordinate MLP) can be implemented as `AdaptableLinear`s. The generator can then propose rank-r edits **to itself**, scored by meta-validation performance on held-out families (a meta-meta objective), with the same features.
   - **Safeguards:**
     - proposals are applied only to a sandboxed copy;
     - they are accepted only through the verification gate, with CI-based improvement on meta-validation families never used for the proposal;
     - every accepted version is checkpointed and can be rolled back;
     - a fixed external evaluator and the held-out meta-test remain outside the loop.
   - This is the first point at which the system is *recursively* self-improving, and it is deliberately deferred until the non-recursive generator meets S1–S5.

## 9. Risks and open questions for review

- **First-order bias:** stop-gradient features ignore how earlier edits change later gradients. The §3.3 diagnostic measures this. If the bias is large, the plan moves to second-order at small K, or adds an unrolled-truncation scheme.
- **Collapse to the base update:** the residual may stay near 0, leaving G1 ≈ B4. S1 and S2 detect this. Learned α already gives Meta-SGD-like gains, and a separate Meta-SGD-only ablation (o ≡ 0, α learned) would attribute those gains.
- **Difficulty of new execution in K = 4 steps:**
  - 5H's explicit-token control needed about 256–512 updates for ≥ 0.70.
  - T3 and T4 may therefore stay low for every method, which is why they are reported, not required.
  - T1 and T2 recombine already-learnable structure.
- **Family leakage through semantics:** handled by function-level splits. The probe bank must be large enough; the plan is to check by also comparing on a second, independent probe bank.
- **Canvas 6 limits the primitive set:** no tiling or scaling up. Larger canvases would change the backbone's regime and are deferred.
- **Double backward on MPS:** unverified; affects only the second-order diagnostic.
