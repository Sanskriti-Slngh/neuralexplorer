# Task 9D: recursive generator self-modification — implementation, mathematics, tests, profiling and proposed protocol

**Branch and status.** Branch `impl/task9d`, from `impl/task9c` at `879dee7`. This is implementation only: correctness tests, profiling, tiny smoke runs and a disclosed pre-experiment calibration.
- **Not done:** no substantive recursive training, no GPU, no ARC, no change to the protected core.

**Budget:** 19.0 of 300 CPU-s (`runs9d/cpu_ledger.json`). Whole-process time logged by `/usr/bin/time` for the staged commands is in `runs9d/process_time.log`. The in-process diagnostics add interpreter start-up, about 2 s each. Every number below is a mechanism check, **not a finding**.

**Stopped for independent source-code review** before the substantive experiment.

## 0. Summary

1. **The mechanism** (`srsi_meta/selfmod.py`): a parameter adapter, `SelfSpace`, lets G1's **unchanged** learned update computation, `UpdateGenerator.step`, act on G1's own 70-parameter editable subset.
   - **No new learned component:** there is no new learned parameter, no learned higher-level optimiser, and no AdamW inside the self-proposal.
   - **Recursion:** the updater in arm D is the latest **accepted** generator. Arm C keeps G1 as the updater.
2. **Speculative candidates:** the no-change candidate, plus predetermined scales × independent construction batches, each projected onto a trust ball. Candidates are selected on fresh selection tasks, then verified on separate fresh acceptance and retention tasks by a **frozen independent verifier**.
   - **Two kinds of acceptance:** **provisional experimental acceptance** (point estimates) is kept distinct from **formal certification** (a PSV window; valid only under the assumptions in §6).
3. **Arms:**
   - **A:** frozen G1;
   - **B:** external AdamW proposals, explicitly labelled;
   - **C:** frozen-G1 updater;
   - **D:** recursive updater.

   C and D share data, candidate budget, feedback, verifier and editable subset. They are **bitwise identical at generation 0** (tested) and diverge **only** through the updater (tested). A stage-3-only control for Task 9C is implemented.
4. **Tests:** 7 pass (§7), including gradients checked against finite differences.
5. **Important pre-experiment finding** (`runs9d/proposal_diag.json`; disclosed calibration on namespaces the experiment never uses):
   - **The problem:** applied to its own parameters with G1's inner learning rate lr₀ = 0.1, the learned rule's 4-step proposals **overshoot**, and the construction objective rises at every tested scale.
   - **The cause:** the conventional, Adam-like term dominates. Its sign-normalised steps move every coordinate by about lr₀ × e^{log α} ≈ 0.07 per step, including the very sensitive log step-size multipliers.
   - **What helped:** two-step proposals scaled by 0.03 improved both diagnostic sets (small samples).
   - **Proposed defaults:** K_self = 2 with scales {0.01, 0.03, 0.1}. These are the proposed protocol values and are a decision for the reviewer (§10).

## 1. Architecture

```mermaid
flowchart TB
  subgraph DATA["Data roles per generation g (arm-independent, disjoint, namespaced by seed and g)"]
    CON["construction batches C_b (16 tasks each)"]
    SEL["selection tasks (32)"]
    ACC["acceptance tasks (64)"]
    RET["retention tasks (32, original distribution)"]
    FIN["final reporting: the 9C final sets (untouched until the end)"]
  end
  HEAD["accepted head theta_t (GenVersionStore, sha256-guarded)"]
  OBJ["object generator O[theta_t + Delta]"]
  UPD["updater U<br/>arm C: G1 (fixed)<br/>arm D: G at theta_t (latest accepted)"]
  GRAD["performance gradient g_k = dJ/dtheta<br/>(first order, over C_b)"]
  ADP["SelfSpace adapter<br/>sketch = g_k; activations = neutral;<br/>rule_vecs = eval residuals of C_b; task stats"]
  STEP["U.step: UNCHANGED learned rule<br/>(Adam moments + learned o1 / o2, slot 1)"]
  CANDS["candidates: no-change, Proj(c x Delta_b)"]
  VER["frozen independent verifier<br/>AULC(K=1..16), K8, K16, retention"]
  STORE["commit (provisional) / reject; certification reported separately"]
  CON --> GRAD
  HEAD --> OBJ --> GRAD --> ADP --> STEP
  UPD --> STEP
  STEP -->|"Delta_k (K_self steps)"| CANDS
  SEL -->|"select best AULC (ties: no-change)"| CANDS
  CANDS --> VER
  ACC --> VER
  RET --> VER
  VER --> STORE --> HEAD
  STORE -. "arm D only: the next generation's updater" .-> UPD
```

## 2. Mathematical update definition

**Notation:**
- **E:** the editable subset (log α ∈ R², log σ ∈ R², W_out ∈ R^{2×32}, b_out ∈ R²; 70 numbers).
- **θ_t:** its accepted value at generation t.
- **G[θ]:** G1 with E set to θ.
- **J(G, τ):** the Task 6C-T meta-objective on task τ, unchanged: the normalised eval MSE after K = 8 inner updates by G, plus 0.25 × the K = 1 term, plus magnitude (0.1) and smoothness (0.01) penalties.

**Performance gradient** (`performance_gradient`). For construction batch C:

g(θ) = ∇_θ (1/|C|) Σ_{τ∈C} J(G[θ], τ)

It is **first order**: inside each inner adaptation the generator's input features are detached (adapt_core, mode = "first"), exactly as G1 was meta-trained. Gradient still flows through G's outputs into the accumulated task edit.

**Self-proposal** (`propose_learned`), with updater U:

    Δ₀ = 0;  s₀ = U.init(Δ)
    for k = 1, …, K_self:
        g_k = g(θ_t + Δ_{k−1})
        Δ_k, s_k = U.step(Δ_{k−1}, g_k, s_{k−1}, feats_k, k, K_self)    under torch.no_grad()

U.step is G1's rule, unchanged. For each self tensor i (all in slot 1):

    m, v      = Adam moments of the clipped g_k                              (fixed mathematics)
    Δ_i      ← Δ_i − (lr₀ / bc₁) · m · e^{log α[1]} · (1 + softsign o₁) / (√v̂ + ε)   (conventional term, learned modulation)
             + lr₀ · e^{log α[1]} · σ₀ · e^{log σ[1]} · softsign o₂                   (learned residual)
    (o₁, o₂) = coord_out( FiLM-MLP(features_i ; context_i) )                (learned network of U)

with lr₀ = 0.1 and σ₀ = 1 (G1's constants).

**Candidates.** For each construction batch b, proposal Δ_b = Δ_{K_self}:

    {Δ = 0} ∪ { Π_ρ(c · Δ_b) : c ∈ scales },   Π_ρ = projection onto ‖Δ‖₂ ≤ ρ = 0.10 · ‖θ_E(G1)‖ (= 0.287)

**Recursion.**
- **Arm D:** U_t = G[θ_t], where θ_t is the latest **accepted** head.
- **Arm C:** U_t = G[θ_G1] for every t.

**Arm B** uses Adam**W**'s update on the same g_k (explicit, labelled baseline). It has 3 predetermined learning rates and no scale multiplier.

## 3. The adapter (`SelfSpace`): how each input of `UpdateGenerator.step` is constructed

| input of `step` | solver use (6C-T) | self-modification (9D) | learned / fixed | detached |
|---|---|---|---|---|
| tensors `ts` | edit factors A, B | the self-edit Δ, as 4 tensors: log α (2×1), log σ (2×1), W_out (2×32), b_out (2×1) | — | yes |
| `layout` (slot, l, factor, shape) | slot 0 = A, slot 1 = B | **all 4 tensors use slot 1, factor "B"**: a self-edit starts at 0, exactly as a B factor does, so p₀ = 0 | fixed choice | — |
| gradients `grads` | support-loss gradient of A, B | g_k, the performance gradient (§2), reshaped | fixed mathematics | yes |
| sketch `sk` | low-dimensional projection of the dense gradient | **identity: sketch = g_k**. For a B factor the solver's sketch is the gradient up to the normalisation of A. | fixed | yes |
| activation statistics `act` | mean \|input\| / \|output\| of the edited layer | **neutral constant (ones)**: activation statistics are not defined for generator parameters. After the rule's normalisation this is a constant feature. | fixed | yes |
| `rule_vecs` (task representation) | support residuals [n, d] | **post-adaptation eval residuals** of the construction batch, [16 × 64, 16]: the data from which the self-edit is computed | fixed | yes |
| `task_stats` (8) | regression statistics of the support | the same 8 regression statistics on those residuals; "change since previous step" uses the previous self-step | fixed | yes |
| `rel` (context) | ‖ΔW_l‖ / ‖W_l‖ | ‖Δ_l‖ / ‖θ_l(G1)‖ | fixed | yes |
| step features k / K, one-hot | inner step | self-step k of K_self | fixed | — |
| slot embedding, slot descriptor | learned / static | slot 1's (unchanged) | learned (U's) / static | — |
| Adam moments, EMAs, previous update | per tensor | per self tensor, initialised by `U.init` for every proposal | fixed mathematics | yes |

**Shapes.** Every self tensor is presented as a 2-D "B-type" factor (out × r), so the rule's per-coordinate features, the per-tensor FiLM context and the output reshaping need no change.

**Learned versus fixed:**
- **Learned** (all belong to the updater U, are frozen while it proposes, and are never trained by proposing):
  - the context network, FiLM, the coordinate MLP, coord_out (o₁, o₂);
  - slot 1's log α, log σ and embedding.
- **Fixed mathematics:**
  - Adam moments and bias correction, gradient clipping, the bounds (softsign, the multiplier tanh);
  - the adapter mapping, the projection Π_ρ, the predetermined scales;
  - the verifier.

## 4. Why recursive application is well defined

1. **The updater is fixed while it builds a proposal.** U = G[θ_t] reads its own parameters but does not change them during the K_self steps, and `step` runs under `torch.no_grad()`. A proposal is therefore an ordinary function Δ = F(θ_t; U_t, data); there is no fixed-point or simultaneous self-reference.
2. **The object and the updater are separate module instances.** The object O[θ_t + Δ_{k−1}] is the one whose performance is differentiated; U only consumes g_k.
3. **The updater changes only on commit.** After a commit, D's next updater is G[θ_{t+1}]. A rejected or no-change generation leaves θ_t, and hence U_t, unchanged (tested).
4. **One step behind:** every modification of the updater acts on the next proposal, never on the current one.

## 5. Speculative candidates and data separation

| role | namespace (per seed s, generation g) | used for |
|---|---|---|
| construction | `9d_construct:s:g:b` | performance gradients and features (proposals only) |
| selection | `9d_select:s:g` | choosing one candidate (lowest mean clipped AULC; ties keep no-change) |
| acceptance | `9d_accept:s:g` | the frozen verifier's paired decision on the selected candidate |
| retention | `9d_retain:s:g` (original F_train distribution) | the verifier's retention component |
| final reporting | the 9C `final` sets | only after the last generation |

**Separation guarantees:**
- Roles are disjoint and tagged by generation; later generations draw new tasks (tested).
- The `EvidenceRegistry` refuses construction units, units created before the candidate froze, and reused units.
- `Held` data cannot be read during adaptation (tested).
- The tasks are identical across arms B, C and D.

## 6. Verification: provisional versus certified

**Frozen verifier** (`FrozenVerifier`; `VerifierConfig` is a frozen dataclass whose hash is recorded on every commit):
- **Metrics:** normalised residual at K = 1, 2, 4, 8, 16, clipped to [0, 1.5]; AULC (trapezoid over log₂K, divided by 4); K = 8; K = 16; retention at K = 8.
- **Compute:** recorded per generation (CPU time of proposals and of the whole generation). A modified generator has the same per-update cost, because the architecture is unchanged.

**Provisional experimental acceptance** drives progression in the experiment and carries **no statistical guarantee**. All of these must hold, on the acceptance and retention units:
- mean paired AULC gain > 0;
- K = 8 gain ≥ 0;
- K = 16 gain ≥ −0.005;
- retention gain ≥ −0.01.

**Formal certification** (reported separately; `PSVWindow` from `srsi_persist/psv.py`):
- **Test:** an intersection–union of AULC superiority, K = 16 non-inferiority (0.005) and retention non-inferiority (0.01), with α_g from `LifetimeAlpha(0.05)`.
- **Assumptions under which it is valid:**
  - (i) paired differences are bounded: guaranteed by clipping, range [−1.5, 1.5];
  - (ii) acceptance and retention units are i.i.d. draws from fixed task distributions, generated after the candidate was frozen, and never used for construction or selection: enforced by namespaces and the registry;
  - (iii) the incumbent and candidate are fixed during the window.
- **Scope of the guarantee:** it concerns the **per-task mean of the clipped differences for this generation's acceptance distribution**. It does **not** cover lifetimes, or the final-report distribution beyond that.
- **Expectation:** with 64 acceptance units, certification is expected to be rare (Task 9C §6). The protocol reports how often it occurs.

## 7. Correctness tests (`tests/test_task9d.py`: 7 pass; `runs9d/tests.txt`)

| requirement | test |
|---|---|
| self-modification gradients finite and independently checked | `test_self_gradient_finite_and_independent_first_order`: the first-order performance gradient equals an independent code path (a fresh generator, `torch.autograd.grad` per task, explicit mean), rtol 1e-10. `test_exact_gradient_matches_finite_differences`: the autograd chain through the inner adaptation (exact second order) matches central differences on one coordinate of each of the 4 editable tensors (tolerance 1e-5). |
| only authorised generator parameters change; the updater is not trained by proposing | `test_only_authorized_parameters_change_and_solver_resets` |
| solver weights reset between tasks | same test: W0 unchanged; two adaptations from the zero edit are identical |
| candidate evaluation cannot access future or construction data | `test_candidate_evaluation_cannot_access_future_or_construction_data`: disjoint roles, generation tags, registry refusals, `Held` lock |
| rejected changes leave the generator unchanged; exact rollback and checkpoint restoration | `test_rejected_changes_leave_generator_unchanged_and_exact_rollback`: hash-equal head after rejection; commit rule; atomic save/load round-trip bitwise; rollback restores the hash; generator restored exactly |
| accepted changes affect subsequent proposals; frozen and recursive updaters diverge only through the intended mechanism | `test_C_and_D_identical_at_gen0_diverge_only_through_updater`: identical generation-0 selection scores, choice and proposals. After a commit, D's proposal differs from C's; resetting D's updater to G1 reproduces C's proposal bitwise. |
| a generation restores the object to the head and blocks unit reuse | `test_generation_rejection_keeps_head_and_registry_blocks_reuse`. This test found and fixed a real bug: the object generator was not restored after a no-change selection. |

## 8. Profiling (`runs9d/profile.json`; CPU, 1 thread)

| item | CPU-s |
|---|---|
| performance gradient, 16 tasks | 0.098 |
| learned proposal, K_self = 4 (16 tasks) | 0.39 (K_self = 2: about 0.2) |
| AdamW proposal, K_self = 4 | 0.72 (same gradient count; includes first-call overhead) |
| verifier K-curve per task | 0.020 |
| verifier retention per task | 0.005 |
| **one generation**, proposed configuration (2 batches; 7 candidates × 32 selection tasks; 2 × 64 acceptance; 2 × 32 retention) | **about 8** |
| final report per version (14 sets × 40 tasks, K-curve) | about 11 |
| stage-3-only control per seed | about 15 |

**Smoke** (`runs9d/smoke.json`, tiny data, not findings): arms A–D and the stage-3 control run end to end. With the proposed configuration, C and D are identical at generation 0, and every selected candidate was rejected on the tiny acceptance sets.

## 9. Pre-experiment calibration (`runs9d/proposal_diag.json`; disclosed; namespaces `9d_diag` and `9d_diag_heldout` are never used by the experiment)

Measured from G1, as updater and object, on 16 diagnostic construction tasks and 32 diagnostic held-out tasks. J₀ is about 0.068 (construction) and 0.070 (held-out).

| proposal | norm | cos(Δ, −g) | scale → J (construction / held-out) |
|---|---|---|---|
| learned, K_self = 4 | 0.445 (> ρ = 0.287) | −0.12 | 0.003: 0.0680 / 0.0703 · 0.03: 0.0684 / 0.0727 · 0.25: 0.086 / — · 1.0: 0.240 / — |
| learned, K_self = 2 | 0.356 | 0.48 | **0.03: 0.0675 / 0.0686** · 0.1: 0.0716 / 0.0701 · 0.3: 0.123 / 0.117 |
| learned, K_self = 1 | 0.343 | 0.89 | 0.03: 0.0689 / 0.0682 · 0.1: 0.090 / 0.085 · 0.3: 0.49 / 0.46 |
| AdamW (lr 3e-3), K_self = 4 | 0.076 | 0.13 | 1.0: 0.0697 / — |

**What the breakdown shows** (per-step components, same file):
- **Conventional term dominates early:** in steps 1–3 it is about 1.5–3× the learned residual, and the two are mostly aligned. In step 4 the learned residual is the larger of the two.
- **Later steps reverse:** steps 3–4 point back against earlier ones (cos ≈ −0.5 to −1), so the proposal overshoots.
- **Reading:**
  - the meta-objective is **sharply curved** in this subset, which contains the exponential step-size multipliers;
  - G1's sign-normalised conventional steps (lr₀ = 0.1, tuned for solver factors) are much too large for its own parameters;
  - a 0.03-norm step along a descent direction already raises J (K_self = 1, scale 0.1).

**Status.** The proposed defaults (K_self = 2, scales {0.01, 0.03, 0.1}) follow from this calibration. Two caveats:
- the samples are small, and noisy;
- even the best setting improved the diagnostic sets by only about 1–2%.

**Risk:** if no C/D candidate is accepted at generation 0, the two arms stay identical and **recursion never starts**. The protocol reports that outcome as such (§10).

## 10. Proposed substantive protocol (for review; nothing has run)

**Configuration.** GenConfig as committed:
- K_self = 2;
- 2 construction batches × 16 tasks;
- scales {0.01, 0.03, 0.1} (B: AdamW at lr {1e-3, 3e-3, 1e-2});
- radius 0.10 × ‖θ_E(G1)‖;
- selection 32, acceptance 64, retention 32 tasks.

**Arms and seeds:**
- arms A, B, C, D;
- 3 task-stream seeds;
- **6 generations** per arm and seed;
- after the last generation, the head is evaluated once on the 9C final sets.
- **Stage-3 control:** stage 3 directly from G1, under identical stage-3 experience and settings (9C D_small stage 3: group g3, minibatch order tseed 0, 80 steps, lr 3e-3, ball 0.10), for seeds 0–2. It is compared with 9C's stored stage-2 and stage-3 evaluations on the same final sets. The contrast of interest is the incremental benefit of stage 3 after stages 1 → 2 against directly from G1.

**Estimated cost:**

| item | CPU-s |
|---|---|
| 3 proposing arms × 3 seeds × 6 generations × about 8 s | about 430 |
| final reports, 10 versions × 11 s | about 110 |
| stage-3 control | about 45 |
| analysis | about 20 |
| **total** | **about 610** |

**Proposed cap:** 800 CPU-s, with the 9C reserve rule: an arm is skipped and reported, never truncated, if its estimated cost does not fit.

**Primary reported quantities.** All exploratory, with no certification claim unless the §6 window passes.
- **Per generation:**
  - selected candidate;
  - provisional decision;
  - certification status;
  - selection and acceptance AULC, K8, K16 and retention changes;
  - proposal norms;
  - CPU time.
- **Per arm, at the end:**
  - final-set residual at K = 1–16, AULC, K8, K16;
  - retention;
  - editable drift;
  - number of accepted modifications.
- **Recursion effect:** D − C on the final sets (paired, seeds as clusters), and the number of generations in which D's proposals differ from C's.
- **Comparisons:** B against D (learned self-modification against an external optimiser, at equal gradient count and candidate budget); A as the reference.
- **Fixed outcome labels:**
  - "recursion not initiated": no C or D acceptance in any seed;
  - "recursion initiated, no divergent benefit": D ≈ C;
  - "recursive benefit": D better than C on final AULC, CI > 0, exploratory.

## 11. Decisions for the reviewer

1. **Self-proposal scale and length.** Accept the calibrated K_self = 2 and scales {0.01, 0.03, 0.1}. Alternatives: keep G1's native K_self = 4 and scales, and report the expected overshoot; or add a per-tensor normalisation. The latter is fixed mathematics, but changes the rule's effective behaviour, so it needs approval.
2. **Adapter mapping.** All self tensors map to slot 1 / factor "B" (Δ from 0), with neutral activation statistics. The alternative is to map log α and log σ to slot 0, which gives two learned step-size channels.
3. **Gradient order.** First-order performance gradients, as G1 was trained (6C-T: second order not materially better). The exact second order is available (tested), at about 1.6× cost.
4. **Acceptance for progression:** provisional, with certification only reported, as proposed. The alternative is to require certification, which would rarely pass at 64 units.
5. **Generations and budget:** 6 generations, cap 800 CPU-s.

## 12. Files

- `srsi_meta/selfmod.py`: adapter, performance gradient, proposals, candidates, frozen verifier, generator version store, generation loop.
- `scripts/task9d.py`: arms, stage-3 control, the tests / profile / smoke stages.
- `tests/test_task9d.py`: 7 tests.
- `runs9d/`: `tests.txt`, `profile.json`, `smoke.json`, `proposal_diag.json`, `cpu_ledger.json`, `process_time.log`, `log_*.txt`.
