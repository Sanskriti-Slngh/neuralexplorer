# Task 8: persistent autonomous improvement and recursive self-modification on the speculative generator–verifier

**Status:** design only, on branch `design/task8-persistent` (created from `design/speculative-gv` at `d4947ea`).
- **No compute was used:** no GPU, no training, no new datasets, no flood-fill experiment.
- **No ARC-AGI-1 or ARC-AGI-2 data was opened.** Only code and configuration were read (`srsi_data/selection_v2.py`, `loader.py`, `evaluator.py`).
- **Name:** this is "Task 8". It is unrelated to the archived Task 8A environment (`reports/TASK8A_DESIGN.md`).

**Preserved results** (unchanged and cited as is):
- **7S full run** (`reports/TASK7SF_REPORT.md`) is accepted as an architectural proof of concept:
  - the learned verifier selects better than exhaustive, random, Taylor and one-instance selection;
  - the learned hypotheses are support-dependent and not collapsed.
- **Its negative practical-value verdict stands:** the fixed edit **C1 beats every policy and the oracle best-of-8** (verifier-2 − C1 = −0.136 W [−0.177, −0.096]), with the same deployment depth (T_dep = 5). There is no break-even against H1 or C1.
- **Everything earlier** (7-PoC, 7H-B/C, 7S-B) is unchanged.

**Curriculum (unchanged):**

| stage | role |
|---|---|
| flood fill | architectural proof of concept for persistence, versioning and monitoring |
| ARC-AGI-1 | autonomous and recursive improvement |
| ARC-AGI-2 | independent transfer (sealed, evaluated once) |

**How C1 is used:**
- as a **fixed-edit control** (S0 + C1, zero adaptation compute);
- as a **possible initialisation** of the persistent version chain (θ₁ = S0 + C1).

C1 is never re-optimised and is not an optimisation target.

---

## 1. Review of the existing implementation

### 1.1 What exists, and how it can be reused

| component (file) | what it does today | reuse under persistence |
|---|---|---|
| `AdaptableLinear` (`srsi_model/model.py:74`) | y = xWᵀ + b + s·(xAᵀ)Bᵀ, with **one** optional delta | **Reuse.** The persistent version lives in `base.weight`, and the task-local edit stays the single delta. No change needed. |
| `EditSpace` (`srsi_meta/edits.py`) | rank-4 or dense edit states on the 8 backbone matrices; `project` = trust region ‖ΔW_l‖ ≤ τ‖W_l‖ | **Reuse with change.** `wnorm` is frozen at construction (§1.2 B1). Add a **versioned** wrapper. `fro2`, `dense`, `apply`, `clear` and `project` are reusable as they are. |
| `merged()` (`srsi_meta/flood_adapt.py:156`) | temporary W ← W + ΔW, restored bit-exactly | **Reuse** for scoring a candidate on the current version. A new `commit()` is needed for permanent changes, with a ledger. |
| `support_features` (`srsi_meta/hyperlora.py:36`) | one support forward and backward "at the unedited network": tokens U, D, exact G, context | **Reuse as is.** "Unedited" means the current `base.weight`, so G, U and D are automatically relative to the **current** version θ_v. This is what "generate relative to the current model" needs; the input distribution shifts (§4). |
| `HyperLoRA` H1 (`hyperlora.py`), `HypDecoders` (`speculative.py`) | 7H-B generator; 7S trainable hypotheses (FiLM on context and G-sketch; gradient path η·G Aᵀ) | **Reuse** as the initial generator φ₀ (weights from `runs7sf/ckpt/hyp_final.pt`, H1 slim). They need version features and training on replayed versions (§4). |
| `Verifier`, `cand_features`, `policies`, `accept`, `choose` (`speculative.py`) | outcome-supervised ranking with uncertainty; acceptance (a)–(c); policy accounting | **Reuse** for task-local edits. Persistent commits need a stricter, multi-experience acceptance (§3.4). `cand_features` uses stale `wnorm` (B1). |
| `flood_objective` (`flood_adapt.py:142`) | query loss + retention hinge **relative to the current base loss** + magnitude penalty | **Reuse with change.** The retention term ratchets under persistence (B4). |
| `Held`, `adaptation_lock` (`srsi_meta/adapt.py`) | evaluation data unreadable during adaptation | **Reuse as is.** This is the same discipline the experience loop needs. |
| Out-of-process evaluator (`srsi_data/evaluator.py`) | submit-only learner port; feedback per partition (`targets` / `score` / `none`); scores only after close | **Reuse as is** for the ARC stages. The v2 lifetime protocol (`selection_v2.py:102–131`) already defines prefix → adapt (targets) → update_val (score only, "for accepting/rejecting self-modifications") → eval (no feedback). §3.4 maps onto it directly. |
| `GPUBudget` / `CPUBudget` (`srsi_model/budget.py`), the 7SF plan-and-reserve pattern (`scripts/task7sf.py: stage_profile`) | wall-clock and CPU watchdogs; evaluation reserved first | **Reuse.** Extend into a lifetime compute ledger (§7). |
| FLOP / latency profiler (`task7sf.stage_profile`) | `torch.utils.flop_counter` per component | **Reuse** to cost each experience. |
| `halting.py` (`srsi_model/halting.py`) | causal per-loop features and a halting head with real early exit | **Reuse later** for per-query inference efficiency instead of a fixed T_dep (§7.1). |
| Statistics (`srsi_meta/stats.py`) | hierarchical / paired bootstrap | **Reuse.** Lifetimes become the resampling unit (seeds × lifetimes × experiences). |
| Data streams (`flood_families.train_episode`, `PC.stream`, sealed `FloodData`) | deterministic, offset-indexed episode streams | **Reuse** with new disjoint offsets (§9). Flood-fill sealed sets are spent; v2 ARC lifetimes exist but must not be opened before their stage. |

### 1.2 Assumptions that break when weights persist

| id | assumption in the code | where | consequence if θ persists | fix (design) |
|---|---|---|---|---|
| B1 | trust-region and feature norms ‖W_l‖ are computed **once**, from the weights at construction | `edits.py:23` (`self.wnorm`); `speculative.py:106,110,216,255` | after commits, the per-step trust region and features refer to S0's norms, not θ_v's | `VersionedEditSpace` keeps **both** `wnorm_v` (the current version: per-step trust region and features) and `wnorm_0` (S0: drift budget) |
| B2 | an edit is task-local and removed after the task | `edits.py` docstring; `merged()`; `set_delta(None)` | nothing accumulates; there is no record of permanent change | an explicit `commit()` that adds ΔW to `base.weight` **and** appends to an edit ledger; reconstruct W_v from S0 + ledger (§3.2) |
| B3 | c0 = "no-update" = S0 | `speculative.py:79,262–265`; `task7sf.measure` | improvements are measured against the current version, which keeps moving | keep c0 = **keep θ_v** (relative), and **also** record performance against the anchors S0 and S0 + C1 on a fixed suite (§3.3) |
| B4 | the retention baseline is the **current** model's loss | `task7b.py:559` (`ret_base`); `flood_adapt.py:147` (hinge margin 0.01) | each commit may lose up to the margin relative to its predecessor, so losses compound (ratchet drift) | anchored retention: a fixed suite measured against S0 and against the best version so far, with **absolute** tolerances; per-step tolerances kept in addition (§3.3) |
| B5 | α₀ = S0 val_in acc8 − 0.01 | `task7poc.py:88` | none for measurement; it is a fixed target, which is what we want | keep α₀ fixed for the whole lifetime, so T_dep stays comparable across versions |
| B6 | C1 is an edit relative to S0 | `runs7poc/ckpt/C1.pt` | "applying C1" on top of θ_v is a different function | the control is always **S0 + C1**. As an initialisation, θ₁ = S0 + C1 is committed once, as the first ledger entry |
| B7 | H1 and the decoders were trained on S0's feature distribution (G, U, D, context); the verifier's slot identity means "the 7SF hypothesis k" | `hyperlora.py`, `speculative.py:HypDecoders`, `task7sf.py:389` | covariate shift in the generator and verifier as θ moves; the slot semantics drift when φ is updated | version features, version-augmented training, online recalibration from paid checks, drift monitors and fallback (§4) |
| B8 | the verifier's labels are outcomes relative to S0-era candidates | `task7sf.stage_outcomes` | stale labels | labels are always relative to the c0 of **that** version; the replay buffer stores (version id, features, outcome) (§4.3) |
| B9 | only the 8 backbone matrices are editable; embeddings, LayerNorms and output heads are frozen | `EditSpace.__init__` | persistent knowledge cannot reach the heads. That protects retention, but some failures (7B S1: the size head never emits side 3) are outside the edit space | keep the heads frozen at first. Extending the editable set is a **gated L1 learning parameter** (§5), not a default |
| B10 | one model instance; `merged()` mutates `base.weight` in place | `flood_adapt.py:156–168` | while a candidate is scored, the live weights are temporarily different, which is unsafe under concurrent use | serialise every scoring through `VersionStore.session(v)`, which asserts that the weight hash equals v's hash before and after (§3.2) |
| B11 | `EditSpace.A0` is a fixed random A at seed 0 | `edits.py:28` | harmless; generators produce their own A | each ledger entry stores its own (A, B) |
| B12 | one seed, one validation pool per task | all 7x reports | lifetime claims need resampling over lifetimes and seeds | the lifetime is the statistical unit (§8) |

## 2. State model: what persists and what may change

Three levels of state are versioned independently. Only the first two are ever written by the learner.

| level | symbol | contents | written by | example parameters |
|---|---|---|---|---|
| reasoning weights | θ_v | S0 + Σ committed low-rank edits on the 8 backbone matrices | accepted **commits** | W_v,l = W_0,l + Σ_{i≤v} B_i,l A_i,l |
| learning mechanism | φ_u | generator trunk and decoders, verifier, consolidation and gating policies | accepted **mechanism modifications** (§5) | 7SF decoders (11.75 M), verifier (67,910 parameters with slot identity) |
| learning parameters | ψ_u (part of φ_u) | low-dimensional settings of the mechanism | accepted mechanism modifications (§5, level L1) | τ_step, δ, m, β (LCB), retention tolerance, commit window K, consolidation rank r_c, ε_WTA, decoder lr, η initialisation, verifier replay ratio, editable-matrix mask |
| protected core | Π | evaluator, data access, budgets and ledgers, anchor suites, safety floors, version store, logging | **never** written by the learner | δ ≥ δ_min, retention floor, drift cap D_max, compute caps |

**Two kinds of edits to θ:**
- **Task-local edit** (as in 7S): generated for experience e_t, used only for e_t's queries, then removed (`set_delta(None)`). It costs no persistence risk.
- **Persistent commit:** a modification of θ_v that all future experiences see. It is the only way θ changes, and has its own acceptance (§3.4).

## 3. Persistent reasoning weights

### 3.1 The experience loop (one lifetime)

```
v ← initial version (S0, or S0 + C1)        u ← initial mechanism φ_0 (7SF)
for each experience e_t (support S_t, check set K_t, held queries Q_t; on ARC: adapt / update_val / eval partitions):
    1. features   F_t = support_features(θ_v; S_t[:n_adapt])                  # relative to the CURRENT version (B3)
    2. propose    candidates C = {c0 = keep θ_v, c1 = reference generator, c2..c7 = hypotheses φ_u} ∪ {persistent proposals}
    3. rank       verifier V_u(F_t, features(C; θ_v, version features))
    4. check      top-m + c0 on K_t (+ retention probe);   accept task-local edit k_t (rule (a)-(c), §2 of TASK7SB_REPORT)
    5. answer     Q_t at θ_v + ΔW_{k_t} (merged), with the deployment-depth policy           # the actual task performance
    6. record     paid check outcomes -> replay buffer (version id, features, measured outcome)  # free online labels (§4.3)
    7. persist?   every K experiences (ψ): build a commit proposal from the accepted task-local edits and the generator's
                  persistent head (§3.2); run commit acceptance (§3.4); commit or reject; probation bookkeeping
    8. mechanism? every M experiences (ψ, M ≫ K): mechanism-modification round (§5), accepted only on held-out lifetimes
    9. ledger     compute per category (§7); monitors (§4.4); automatic rollback triggers (§3.5)
```

### 3.2 Accumulating low-rank modifications

**Representation (exact and reconstructible):**
- **S0 is never modified on disk.** A version is S0 plus an ordered **edit ledger** [(A_i, B_i, meta_i)], with W_v = W_0 + Σ_i B_i A_i, summed in float64 and cast once.
- **Version identity:** `sha256(parent_id ‖ A_i ‖ B_i ‖ meta_i)`, giving a hash chain. `VersionStore.session(v)` verifies `hash(base weights) == v.weight_hash` before and after every scoring session (B10).
- **Precision:** the live float32 weights are rebuilt from the ledger after every commit, so rounding error never accumulates. A test requires the rebuild to be bit-identical to the live weights.

**Building a commit proposal.** Two sources, both scored like any other candidate:
1. **Consolidation of accepted task-local edits** (knowledge accrual). Over the last K experiences, take the accepted dense ΔW_t,l. Form a merge, using either the mean or a sign-agreement merge in the spirit of TIES-merging (Yadav et al., 2023) or task arithmetic (Ilharco et al., 2023). Truncate it to rank r_c by SVD. This is a candidate, not an automatic step.
2. **A persistent proposal head** on the generator: the same decoders, with a "persistent" flag and a larger context window (summaries of the last K experiences' features). This is new. It starts **disabled**, so that source 1 is tested first.
3. **The C1 direction**, offered only as a persistent proposal when θ₁ = S0. It is projected to τ_commit relative to θ_v. It is a candidate, not an optimisation target.

**Budgets** (protected floors in Π; the learner may only tighten them):

| budget | definition | default | role |
|---|---|---|---|
| per-commit trust region τ_commit | ‖ΔW_l‖ ≤ τ_commit ‖W_v,l‖ (current norms, B1) | 0.05 (half the task-local τ = 0.1) | limits single-step change |
| cumulative drift D_v | mean_l ‖W_v,l − W_0,l‖ / ‖W_0,l‖ | cap D_max = 0.30 | bounds total distance from S0. A commit is rejected if it would exceed D_max |
| rank budget | the ledger's total rank per matrix | 64; on overflow, **re-base** | re-base: SVD of W_v − W_0 to rank r_base, re-validated (§3.4) and written as a new consolidated version whose parent is the full ledger, so an exact rollback is still possible |
| commit rate | at most one commit per K experiences | K = 16 | probation needs time; limits drift speed |

Drift is reported per matrix, with the cosine between successive commits and the effective rank of W_v − W_0. These are monitors, not targets.

### 3.3 Retention under persistence

- **Anchored retention suites:** fixed and versioned in Π, never used for training or acceptance tuning.
  - **R_base:** the base distribution (the 5D-R family B generator; includes 3-sided grids). In ARC: the `lifetime_prefix` familiar episodes.
  - **R_past:** fresh instances of every family seen earlier in the lifetime, added as the lifetime proceeds. This measures backward transfer (Lopez-Paz & Ranzato, 2017, GEM metrics).
- **Absolute tolerances:** accuracy at loop 8 on R_base must stay ≥ S0's − 0.02 and ≥ (best version so far) − 0.02. A per-commit "no worse than the predecessor" check is kept as well. Together these stop the ratchet (B4).
- **Training-time retention** (generator objective): the hinge uses the anchor S0's base loss, not the current one. It adds a hinge on the best version so far.
- **Stability-gap monitor:** right after a commit, evaluate R_base on a small probe; full evaluation follows at the end of probation. This follows De Lange et al. (2023, "continual evaluation", stability gap).
- **Regularisers for later stages:** EWC-style penalties (Kirkpatrick et al., 2017) are candidate L1 options. They are not defaults, because a Fisher estimate at θ_v costs an extra support-like pass.

### 3.4 Acceptance of a persistent commit (stricter than task-local)

A commit proposal Δ is accepted only if **all** of the following hold, each measured, never predicted:

1. **Forward value:** on an update-validation window, Δ improves the measured performance of θ_v *with the normal task-local adaptation running on top*.
   - The window is fresh instances of the last K experiences' families (flood: a new stream offset; ARC: `update_val`, score-only feedback).
   - Required: paired improvement ≥ δ_commit with lower confidence bound > 0. The unit is the pair of episodes.
2. **Anchored retention:** §3.3 tolerances on R_base and R_past.
3. **Budget:** D_v+1 ≤ D_max, plus the rank budget.
4. **No-harm to learning:** on an **unfamiliar-family probe** (families not seen in this lifetime), learning from θ_v+1 must not be worse than learning from θ_v. The tolerance is 0.05 W.
5. **Probation:** the commit is provisional for P experiences (default P = K). It is rolled back automatically if the delayed R_base/R_past evaluation, or the mean realised gain over the probation window, falls below the criteria.

Speculative ranking also applies here: the verifier ranks commit proposals and only the top m_c (default 2) plus "no commit" are measured. That keeps commit cost bounded.

### 3.5 Versioning and rollback

- **Version store:** a directed graph. Each node holds parent, ledger entry, weight hash, acceptance record (all measurements, CIs, compute) and status (provisional / committed / rolled back / re-based).
- **Archive:** following DGM (Zhang et al., 2025), rejected and rolled-back nodes are **kept**. Rollback = rebuild from an ancestor's ledger prefix, with bit-exact verification.
- **Triggers** (in Π):
  - anchored-retention breach;
  - probation failure;
  - drift-budget breach after re-basing;
  - verifier calibration alarm with a simultaneous drop in realised gain (§4.4);
  - a non-finite value or a weight-hash mismatch.
- **Rollback policy:** go back to the most recent ancestor that satisfies all anchors. The mechanism version φ_u that produced the failing commit is flagged; repeated failures trigger the mechanism rollback (§5.4).

## 4. Distribution shift in the generator and verifier as θ changes

### 4.1 Sources

- **Generator inputs.** G, U, D and the context move with θ_v. H1's S0-trained heads already ignore the support (7H-B), and the 7SF decoders depend on it only weakly (+0.03–0.08 W).
- **Meaning of "no-update".** c0 is θ_v, so target values (I = W_c0 − W_c) shrink as θ improves.
- **Slot semantics.** After any φ modification, slot k is a different hypothesis.
- **Verifier features.** Norms (B1), Taylor terms and the cosine to the reference edit all change.

### 4.2 Prevention (during training of φ)

- **Version features:** drift D_v, number of commits, ‖W_v − W_0‖ per matrix, and the anchor gaps (current R_base accuracy minus S0's). They are appended to the shared verifier input and to the generator's conditioning vector. Norm-relative features use `wnorm_v`.
- **Version augmentation:** meta-train on a pool of versions: S0, S0 + C1, S0 + 7SF-accepted edits, and earlier ledger prefixes. This is the persistent analogue of EAGLE-3's "training-time test", which the 7S design already adopted.
- **Relative targets:** the verifier predicts I relative to c0 together with the anchored quantity (W against S0). The ranking loss is scale-free.

### 4.3 Online correction (during a lifetime)

- **Free labels:** every experience already pays for c0 and m checked candidates on K_t. Those measured check outcomes, tagged with version id, train the verifier online.
  - They are acceptance-role data (support check instances), **not** evaluation data, so this keeps the data roles separate.
  - The full verifier refits happen from a **replay buffer** stratified over versions (the 7S design's replay, extended).
- **Calibration monitor:** the running coverage of V's uncertainty interval on checked candidates. Nominal is about 68% for ±1σ; the alarm fires below 50% over 32 experiences.
- **Graceful degradation:** on alarm, the policy moves from verifier-2 to verifier-4 to exhaustive. More checks cost compute, which the ledger records, but acceptance safety is unchanged because acceptance always uses measured checks.

### 4.4 Monitors

All monitors are reported; none is optimised. They are computed per window of 16 experiences:
- input-feature drift: standardised mean shift and MMD of V's shared input against the training distribution;
- verifier ranking agreement on checked candidates (Spearman between predicted and measured check-set I);
- realised fresh-query gain;
- acceptance rate;
- per-hypothesis win rate (collapse);
- drift D_v.

## 5. The generator modifying its own learning parameters (recursive self-modification)

### 5.1 Levels, introduced in order and each gated

| level | what may change | proposal mechanism | first stage |
|---|---|---|---|
| L0 | θ (task-local edits and commits) | existing generator and verifier | flood fill (8B) |
| L1 | ψ: low-dimensional learning parameters (§2), including the editable-matrix mask | (a) antithetic ES / PES over lifetimes (§6.2); (b) later, a learned meta-head that proposes Δψ from lifetime statistics | flood fill (mechanics only; §9), then ARC-AGI-1 |
| L2 | φ weights: low-rank edits to the generator decoders and the verifier | a **meta-EditSpace**: `EditSpace` generalised from AdaptableLinear to any list of `nn.Linear`. Proposals come from (a) gradients of downstream outcomes (§6) and (b) the generator applied to itself, via its own context and gradient features at φ (a self-referential step in the spirit of Irie et al., 2022) | ARC-AGI-1 only |
| L3 | code or architecture (DGM-style) | not designed here; requires a separate approval | none planned |

### 5.2 Acceptance of a mechanism modification (the speculative system applied one level up)

- **Candidates:** {keep φ_u, Δ₁ … Δ_k}, ranked by a **mechanism verifier** trained on past mechanism-modification outcomes. Until enough data exists, the ranking is random or ES-ordered.
- **Measurement:** each candidate is evaluated on **held-out short lifetimes** that never trained φ.
  - Flood: new stream offsets.
  - ARC-AGI-1: the v2 `rsi` lifetimes' `update_val` partitions, with score-only feedback, as the protocol already prescribes.
- **Downstream learning outcome:** the area under the post-adaptation learning curve on fresh queries, together with retention and compute (§6.1).
- **Acceptance:**
  - paired over the same lifetimes and seeds, with improvement ≥ δ_mech and lower confidence bound > 0;
  - **no anchored-retention loss;**
  - **no compute increase** beyond a ψ-protected allowance.
- **Archive and rollback** as in §3.5, at the mechanism level.

### 5.3 What cannot be self-modified

The protected core Π cannot be self-modified:
- the evaluator and data access;
- budgets and ledgers;
- the anchor suites and their tolerances;
- the floors δ_min, D_max and the retention floor;
- the version store and logging;
- the acceptance code itself.

A self-modification may make acceptance **stricter**, never looser than the floors. This is enforced by `ProtectedCore.validate(ψ)`, which every proposal passes before it is scored.

### 5.4 Mechanism rollback

A mechanism version is rolled back if either:
- its descendants' commits fail probation at more than twice the archive's rate; or
- its held-out lifetime outcome falls below its parent's on delayed re-measurement.

Both are measured.

## 6. Gradients for the learning mechanism from actual downstream learning outcomes

### 6.1 The outcome being optimised

For a mechanism φ on a lifetime L = (e_1 … e_T), starting from version θ_start, the outcome is:

J(φ; L) = −(1/T) Σ_t W_fresh(θ_t ⊕ edit_t; Q_t′) − λ_R · max(0, retention loss) − λ_C · C_lifetime / C_ref

where:
- **W_fresh** is measured on **fresh** queries Q_t′ of e_t's family, drawn after the edit is final. These are the update-validation role, never the evaluation partition.
- **θ_t** is the persistent version current at experience t.
- **The retention term** is anchored (§3.3).
- **C_lifetime** is the compute the learner paid (§7).

### 6.2 Gradient estimators, matched to what is differentiable

| outcome component | estimator | status |
|---|---|---|
| a single task-local edit → its fresh-query loss | path-wise, through edit → merged forward → loss (first-order, as in 7S WTA training) | **exists** (`flood_objective`, `wta_batch_loss`) |
| a commit → several later experiences | truncated path-wise: unroll K_u = 2–4 consecutive experiences on a *persistent* θ, back-propagating through the commit's ΔW into φ's persistent head. Memory about K_u × the 7S step (2.3 s and 9 GB per step at mb 4 on M5; so mb 1 or gradient checkpointing) | new; feasible at K_u ≤ 2 locally |
| long-horizon, non-differentiable outcomes: exact correctness, T_dep, accept/reject decisions, rollbacks | **PES** (persistent evolution strategies, Vicol et al., 2021): unbiased for unrolled computations; antithetic perturbations of ψ (low-dimensional) or of a low-rank subspace of φ, sharing the deterministic data streams | new; the main estimator for L1 |
| discrete selection (which candidate) | the verifier is **supervised** by measured outcomes, so no policy gradient is needed. A REINFORCE-with-baseline variant is kept as an option | exists (verifier) |
| online step-size-like parameters (η, τ_step) | IDBD-style online meta-gradient (Sutton, 1992) on the measured check-set outcome | option for L1 |

**Rules:**
- Gradients and ES fitness come only from outcomes measured on **fresh** update-validation data. Never from evaluation partitions, and never from verifier predictions alone.
- Every estimator's compute is charged to the lifetime ledger.

## 7. Distinguishing improved task knowledge from an improved learning algorithm

### 7.1 Definitions (operational)

- **Knowledge gain** (a property of θ): better performance on **familiar** families **without** adaptation, i.e. θ_v alone against θ_start on the prefix or R_past.
- **Learning-algorithm gain** (a property of φ): better learning of **unfamiliar** families from a **fixed reference starting point**. It is measured by transplanting φ onto θ_ref ∈ {S0, S0 + C1}, then comparing learning-curve area, experiences to reach α₀ and the final fresh-query W.

### 7.2 Protocol: a 2×2 transplant design, plus controls

The core is a 2×2 crossover:

|  | φ_old | φ_new |
|---|---|---|
| **θ_ref** (reset: S0 or S0 + C1) | baseline | **algorithm effect** |
| **θ_new** (persistent result) | **knowledge effect** | combined |

Each cell is evaluated on **held-out unfamiliar lifetimes**, paired.
- **Algorithm improvement** is claimed only if the (θ_ref, φ_new) − (θ_ref, φ_old) contrast is positive (lower bound > 0) on families never seen by φ's training.
- **Knowledge** is claimed from the (θ_new, φ_old) − (θ_ref, φ_old) contrast on familiar families.
- The interaction is reported.

**Controls** (at matched lifetime compute where applicable):
- **S0 + C1, fixed:** pure knowledge, zero adaptation compute. 7S showed this is the bar to beat.
- **Persistent θ with frozen φ₀:** separates persistence from mechanism change.
- **Conventional persistent fine-tuning:** LoRA-Adam and dense Adam on the same experiences, with the same acceptance gates.
- **Reset-each-experience (7S setting):** separates persistence from per-task adaptation.
- **Shuffled-support transplant:** φ_new with another family's support (as in 7SF §6) shows whether the algorithm gain uses task information.

## 8. Inference efficiency and total lifetime compute

### 8.1 Inference

Per query:
- loops used: T_dep at the fixed α₀, and later per-query early exit via `halting.py`;
- FLOPs, with F_loop = 0.063 GFLOP per query per loop on flood (7SF);
- latency.

These are reported per version, so the efficiency trajectory over a lifetime is visible.

### 8.2 Lifetime compute ledger

Every learner-paid FLOP is assigned to one category, both FlopCounter-estimated per component and wall-clock measured:

| category | flood reference cost (7SF) |
|---|---|
| support pass | 46.7 GFLOPs |
| trunk | 12.6 GFLOPs |
| candidate decode | 0.14 GFLOPs |
| verifier | < 0.001 GFLOPs |
| checks: check set + retention probe | 10.1 GFLOPs each |
| query inference | T_dep × F_loop per query |
| commit proposals and acceptance | new: update-validation window × candidates |
| probation re-evaluation, rollback rebuilds | new |
| verifier online updates | small |
| mechanism modification (ES / PES lifetimes, unrolled gradients) | new; the largest category |
| one-time pre-training | 7SF: 1.10 × 10⁶ GFLOPs; H1 and C1 earlier |

Experimenter-side evaluation is reported separately and is never counted as learner compute.

### 8.3 Metrics

- **Compute-to-target:** cumulative learner FLOPs until fresh-query performance on the unfamiliar probe reaches a target.
- **Performance-per-compute curves**, compared with the §7.2 controls at equal compute.
- **Break-even:** the number of queries or experiences after which cumulative compute (adaptation + commits + mechanism + amortised pre-training) falls below that of a reference policy. References are S0, S0 + C1 and H1-alone, using the 7SF definitions. If there is no depth saving, there is no break-even, which is reported as such (7SF result).

## 9. Interfaces (to be implemented in a later, approved task)

```python
class VersionedEditSpace(EditSpace):           # B1: per-version norms; reuses project/dense/fro2/apply/clear
    def __init__(self, model, version: "ModelVersion"): ...   # wnorm_v from current base.weight, wnorm_0 from S0
    def drift(self) -> list[float]: ...                       # ||W_v,l - W_0,l|| / ||W_0,l||

@dataclass(frozen=True)
class LedgerEntry:  A: list[Tensor]; B: list[Tensor]; source: str; created_at_experience: int; acceptance: dict
@dataclass(frozen=True)
class ModelVersion: vid: str; parent: str | None; ledger: tuple[LedgerEntry, ...]; weight_hash: str; status: str

class VersionStore:                              # B2, B10, §3.5
    def materialise(self, vid) -> None: ...      # S0 + sum(B A) in float64 -> base.weight; verifies weight_hash
    def session(self, vid): ...                  # context manager: asserts hash before/after scoring
    def commit(self, parent, entry) -> ModelVersion: ...       # provisional
    def finalise(self, vid) / rollback(self, to_vid) / rebase(self, vid, rank) -> ModelVersion: ...

@dataclass
class LearningParams:                            # psi (§2); validated by ProtectedCore before use
    tau_step: float = 0.1; tau_commit: float = 0.05; delta: float = 0.25; m: int = 2; beta: float = 1.0
    K_commit: int = 16; r_commit: int = 4; probation: int = 16; eps_wta: float = 0.05; replay_ratio: float = 0.25
    editable_mask: tuple[bool, ...] = (True,) * 8

class ProtectedCore:                             # Pi: floors, caps, anchor suites, evaluator handle, ledgers
    def validate(self, psi: LearningParams) -> None: ...      # raises if any floor is loosened
    def anchored_retention(self, store, vid) -> dict: ...     # R_base / R_past vs S0 and best-so-far

@dataclass
class Experience:  support: list; check: list; queries: "Held"; family_hidden: str   # family never model-visible

class Mechanism:                                 # phi_u = generator + verifier + psi, versioned like ModelVersion
    def propose(self, feats, version, kind="task" | "commit") -> list[EditState]: ...   # HypDecoders + persistent head
    def rank(self, feats, cands, version) -> tuple[mu, sd]: ...                         # Verifier + version features

class LifetimeRunner:                            # §3.1 loop; returns per-experience records + compute ledger
    def run(self, lifetime: list[Experience], store, mech, core, ledger) -> dict: ...

class ComputeLedger:                             # §8; FlopCounter-calibrated per component + wall clock
    def charge(self, category: str, flops: float, seconds: float) -> None: ...
```

Existing functions used unchanged: `support_features`, `h1_trunk`, `h1_decode`, `HypDecoders`, `candidate_set_dec`, `cand_features`, `Verifier`, `policies`, `accept`, `choose`, `predict_matrix`, `merged`, `wrong_loops`, `target_depth`, `Held`, `adaptation_lock`, `GPUBudget`, `CPUBudget`, `paired_difference`, `hier_bootstrap`, and the evaluator ports.

Tests to write first:
- ledger rebuild is bit-identical to the live weights;
- the session hash guard;
- rollback is exact;
- `ProtectedCore` rejects a loosened floor;
- version features are zero at S0;
- the drift computation;
- anchored retention uses S0, not the current version;
- an L2 meta-EditSpace at zero edit leaves φ bit-identical.

## 10. Staging and criteria

### 8B: flood fill, architectural proof of concept for persistence (design to be approved separately)

**Scope:**
- No new candidate optimisation and no new training of the generator or verifier objective.
- It uses the frozen 7SF mechanism φ₀, H1 and C1.
- It runs lifetimes of flood-fill experiences from existing generators at new disjoint stream offsets (no new dataset).

**What 8B tests:**
- version store, commit, probation, rollback and re-base correctness;
- drift accounting;
- anchored-retention enforcement;
- online verifier recalibration under the shift that persistent θ itself causes;
- the §7.2 transplant protocol run end to end, with the frozen φ₀ standing in for both φ_old and φ_new (a null test, which must show no algorithm effect);
- the compute ledger.

**Starting versions:** both S0 and S0 + C1, with S0 + C1 fixed as the control.

**Prospective criteria:**

| id | criterion |
|---|---|
| P1 | rebuild and rollback bit-exact in 100% of commits |
| P2 | no accepted commit violates an anchor (by construction), and the probation rollback rate is reported |
| P3 | the transplant null test shows no algorithm effect (CI includes 0) |
| P4 | online recalibration restores calibration coverage after a commit (reported against no recalibration) |
| P5 | lifetime compute ledger reconciled with the GPU and CPU ledgers within 10% |

Persistent-θ gain over S0 + C1 is **reported, not required**: 7S makes a positive result unlikely on flood fill, and the instruction is not to optimise further there.

Rough budget, if approved: about 15–25 GPU-min (lifetimes of 64 experiences × 2 starts × 3 seeds, inference-only), plus CPU for tests.

### Prerequisite before ARC-AGI-1 (blocking; for your decision)

The current backbone is a flood-fill model. The earlier rule-induction work (reports TASK5E–5H) learned induction of *familiar* D4 rules with representation supervision (5F, 0.949). It did **not** learn unfamiliar rules from demonstrations, zero-shot or with adaptation (5G, 5H: 0.000). A persistent self-improvement stage on ARC-AGI-1 needs a base reasoner that reaches non-trivial accuracy on the v2 `base`/`metatrain` splits. This is a separate task and is not designed here.

### 8C: ARC-AGI-1, autonomous and recursive improvement

**Data:** the frozen v2 `rsi` lifetimes (generators derived from ARC-AGI-1 tasks; `selection_v2.py`) and `inter_transfer` for intermediate transfer, all through the out-of-process evaluator. Feedback roles:

| v2 partition | feedback | role here |
|---|---|---|
| `lifetime_prefix` | targets | familiar retention anchor |
| `adapt` | targets after each prediction | supports, check sets, task-local edits |
| `update_val` | score only | commit and mechanism acceptance; ES fitness |
| `eval` | none | reporting only, after close |

**Levels:** L0 + L1 first. L2 only after L1 passes its criteria. Criteria will be preregistered in that stage's plan.

### 8D: ARC-AGI-2, independent transfer

**Data:** the sealed v2 `final_transfer` split. It is unsealed once, by the final evaluation, with the frozen θ, φ and ψ, and **no learner feedback beyond the protocol**. No development use.

## 11. Risks and open decisions

1. **C1 dominance may persist.** If S0 + C1 already captures most of the flood-fill headroom, persistence on flood fill can only show mechanics, not value. Starting from S0 + C1 makes any later gain incremental over the strong control.
2. **Covariate shift may exceed what online recalibration repairs.** The fallback to exhaustive checking keeps acceptance safe but raises compute. The ledger will show it.
3. **Memory.** The 7SF step used 9 GB of MPS memory. Unrolled commit gradients need mb 1 or checkpointing on the local M5. Remote GPUs need interactive login (memory note).
4. **Statistical power.** Lifetimes are long and few. Claims need several seeds × lifetimes; one-seed results are reported as such.
5. **The ARC base-model prerequisite** (§10) is the critical path for the curriculum. It is a decision for you.
6. **Decisions needed:**
   - the default starting version for 8B (S0 vs S0 + C1; I propose both);
   - D_max and τ_commit defaults;
   - whether L1 ES may run on flood fill as a *mechanics* test (I propose mechanics with ≤ 2 ψ dimensions and no reported performance claim) or only on ARC-AGI-1;
   - whether the persistent proposal head (§3.2 source 2) may be trained at all on flood fill (I propose no: consolidation only).

## References

These are cited from memory for design orientation. Unlike the 7S design, they were **not** re-verified in this task, and must be checked before any external use.

- Hu et al., 2021/2022. LoRA.
- Ilharco et al., 2023. Editing models with task arithmetic (ICLR).
- Yadav et al., 2023. TIES-Merging (NeurIPS).
- Kirkpatrick et al., 2017. Overcoming catastrophic forgetting (EWC), PNAS.
- Lopez-Paz & Ranzato, 2017. Gradient Episodic Memory (GEM), NeurIPS.
- De Lange et al., 2023. Continual evaluation for lifelong learning: identifying the stability gap (ICLR).
- Vicol, Metz & Sohl-Dickstein, 2021. Persistent Evolution Strategies (ICML).
- Sutton, 1992. IDBD: adapting bias by gradient descent.
- Irie et al., 2022. A modern self-referential weight matrix that learns to modify itself (ICML).
- Schmidhuber, 2003. Gödel machines.
- Zhang et al., 2025. Darwin Gödel Machine (arXiv:2505.22954).
- Chollet, 2019. On the Measure of Intelligence (ARC).
