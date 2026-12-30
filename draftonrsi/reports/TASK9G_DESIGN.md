# Task 9G design: self-modification dynamics and updater sensitivity (mechanism investigation)

**Status:** design and preregistration only, for review (**revision 2**: the reviewer's Tests A–C added, §4A). Branch `design/task9g`, from `e7a2cb3`.
- **Not done:** no new architecture, objective or training.
- **Budget:** a CPU budget is requested in §6. Nothing beyond the read in §1 has run.

**The central question:**

> Why can external training discover changes that substantially alter the generator's future proposals, while the generator's own learning mechanism cannot discover those same changes?

**Framing (the reviewer's).** We are studying the transition from (2) a model that learns how to learn, to (3) a model that learns how to improve how it learns. 9F showed that more editable access alone does not produce that transition. This task asks what makes a change to the learning mechanism causally change future learning behaviour, ΔU → Δ(proposal), before any new design.

## 1. Data read before this design (saved 9F checkpoints; negligible CPU; read-only)

How far each route moved the I1 LoRA on `coord2`:

| route | ‖B‖ | ‖BA‖ / ‖W₂‖ | ‖ΔA‖ | ‖ΔI0 part‖ |
|---|---|---|---|---|
| **external AdamW meta-training** (240 steps; 3 seeds) | 0.28–0.38 | **1.7–2.5%** | 0.29–0.45 | 0.26–0.29 |
| **self-modification C/D** (accepted versions; 1–2 per seed) | 0.016–0.069 | **0.09–0.40%** | 0.011–0.067 | 0.011–0.056 |
| AdamW inside the generation loop (B) | 0.10–0.23 | 0.5–1.4% | 0.02–0.18 | 0.10–0.25 |
| calibrated GD (G) | ≤ 0.001 | ≤ 0.006% | **0** (gradient for A is 0 while B = 0) | 0.003–0.014 |

These are **descriptive observations, not conclusions:**
- **Scale:** the accepted self-modifications reach about **5–25× smaller** functional coord2 edits than external training. Section 9F §3 found the LoRA channel strongly influential only around the external scale (21% proposal change).
- **A and B move together:** self-modification moves A **about as much as B**, although A's gradient is exactly 0 at the start. That points to sign-normalised (Adam-like) or learned-residual steps rather than gradient-proportional ones.
- **Plain GD** barely moves B, and never moves A.

**Candidate explanations** to be distinguished; more than one may hold:

| id | explanation | what would show it |
|---|---|---|
| E-mag | **magnitude:** per-generation steps (scales ≤ 0.1 of a raw proposal, ≤ 2 acceptances) are too small to reach the influential region | the influential region lies along directions the updater does propose, but at larger cumulative magnitude |
| E-dir | **direction:** self-proposals do not point toward the externally discovered configuration | low cosine between self-proposals and the external trajectory's increments |
| E-sel | **selection:** candidates that move toward that region are rejected, because immediate AULC, K16 or retention gains are absent at small steps | external increments, scaled to self-modification size, fail the verifier's immediate criteria |
| E-inv | **invariance:** proposals are insensitive to the updater parameters that changed, so accepted changes cannot alter later proposals even when they are large | small ‖∂P/∂U‖ along accepted-change directions, relative to the largest sensitivity available |
| E-obj | **objective:** the selection signal rewards immediate improvement of the object, which is not the same as improvement of future proposal ability (§4) | the immediate-gain gradient and the future-capability gradient are nearly parallel, or the latter is second order |

## 2. Experiment 1: updater sensitivity, ΔU → Δ(proposal)

**The proposal map.** For updater U, object O, fixed construction tasks and a cached starting gradient, P(U) is the self-proposal: 2 learned steps, I1 interface. It is studied by:
- **directional derivatives** J_v = dP(U + εv)/dε, using central finite differences at ε ∈ {1e−3, 1e−2, 1e−1} × ‖v‖. The three scales check linearity, which matters because the bounded maps are nonlinear.
- an **exact JVP** (`torch.func.jvp` through `U.step`), where feasible, as a cross-check.

**M1.1 Per-parameter-group influence.** Groups:
- log α[0] and log α[1], log σ[0] and log σ[1];
- coord_out W and b;
- coord1, **coord2 base**, coord2 LoRA A and B;
- FiLM; context layers (enc_summary, ctx1, ctx2, the LayerNorms); slot embedding.

Directions v are unit-normalised **relative to each group's norm**, with 8 random directions per group. Per group, report:
- **direction effect:** ‖ΔP⊥‖ / ‖P‖, the component orthogonal to P;
- **magnitude effect:** ΔP∥ / ‖P‖, the component parallel to P;
- **effectively ignored:** both below 1e−3 per unit relative change;
- linearity across ε.

**M1.2 Conventional against learned-residual contributions.** Decompose every proposal step into:
- the conventional term, with its learned modulation o₁;
- the learned residual o₂.

This uses `UpdateGenerator.log_components` and per-tensor vectors. Report:
- both norms and their cosine;
- the sensitivity of each component separately to each group (M1.1);
- the share of ‖ΔP‖ carried by each component.

This answers "does the learned residual dominate the gradient-based component?" for proposals **and** for proposal changes.

**M1.3 A against B.** The same measurements restricted to the A and B self-tensors of the proposal, plus:
- the response to perturbing the *object's* A against B, at the same relative norm;
- the gradient-feature pathway: ∂J/∂A = Bᵀ∂J/∂W₂ vanishes at B = 0.

**M1.4 Input dependence.** How much of P is explained by **sign(g)** (the Adam normalisation)?
- cosine(P, −sign(g₁)) and cosine(P, −g₁);
- sensitivity of P to a 5% perturbation of the gradient g, and of the context (rule vectors, task statistics).

**M1.5 Behaviour, not just weights.** For each perturbation in M1.1, also measure the change in the updater's **solver-adaptation behaviour**: its K = 8 residual on 8 fixed probe tasks. This separates "ΔU changes how it learns the solver" from "ΔU changes how it proposes self-modifications".

**Updaters:** G1; external I1 versions s0–2; accepted C/D versions (I1 s1, s2); B versions (I1 s0–2). **Object:** G1, I1 interface; 16 fresh construction tasks (`9g_sens`).

## 3. Experiment 2: why self-modification cannot reach the influential region (saved 9F versions)

**M2.1 Exact reconstruction.**
1. Re-derive the accepted C/D proposals of 9F I1 s1 and s2 from their deterministic namespaces, using the stored head and the same updater.
2. **Verify bitwise equality** of the reconstructed candidate vector with the stored version (hash).
3. Only verified reconstructions are analysed.

**M2.2 Trajectories:**
- A and B norms, ‖BA‖/‖W₂‖, and the direction of each accepted change across generations;
- for every **candidate** (not only the accepted one): raw and scaled magnitude, selection score, verifier decision;
- the conventional-against-residual decomposition of each accepted proposal (M1.2).

**M2.3 Activated sensitivity.** For each accepted change ΔU_t, the ratio

    activation_t = ‖J_{ΔU_t}‖ / (σ̂_max · ‖ΔU_t‖)

σ̂_max is the largest directional sensitivity at the same point, estimated by power iteration on JVP/VJP products of P restricted to the interface (5 iterations). This is "how much of the available proposal sensitivity each change actually activates". Also reported: the projection of ΔU_t onto the top sensitive direction.

**M2.4 External trajectory.**
1. Re-run the external I1 meta-training (deterministic, as 9F S2), saving checkpoints every 20 steps.
2. **Verify** that the final parameters equal the saved 9F external versions bitwise.
3. Then report:
   - the same trajectory quantities (A, B, ‖BA‖, step directions);
   - the activation ratio along the external path;
   - cosine between external increments and the self-proposals made at matched points.

**M2.5 Counterfactual probes** (evaluation only, no training; 32 fresh tasks each):
- **(a) E-sel:** the external increments, scaled to the norms of the accepted self-modifications, evaluated by the frozen verifier. Would they have been selected and accepted?
- **(b) E-mag:** the self-proposals unscaled (c = 1) and at 3× and 10× cumulative steps along their own direction. Do they reach the external ‖BA‖ and proposal sensitivity, and at what immediate-performance cost?
- **(c) E-dir:** the cosine between self-proposal directions and the direction from G1 to the external version.

**Classification rule (preregistered).** Each of E-mag, E-dir, E-sel and E-inv is marked **supported**, **not supported** or **inconclusive** from M2.3–M2.5, using the "what would show it" column of §1. Thresholds:
- cosine < 0.3 = low alignment;
- activation < 0.2 = low activation;
- a candidate is "would be accepted" if it passes the 9D provisional criteria.

Every classification is reported, with no single-cause claim.

## 4. Experiment 3: immediate improvement against improvement of future improvement capability (theory first; one diagnostic)

**Definitions.** θ = editable state; U_θ = the generator at θ, which acts as its own updater; P(θ) = its self-proposal; J = the expected immediate objective (performance after adaptation; lower is better).
- **Immediate improvement:** I(θ) = J(θ) − J(θ + P(θ)).
- **Future improvement capability:** F(θ) = I(θ′) evaluated at θ′ = θ + P(θ), the improvement the *modified* generator can produce next; more generally, a k-step lookahead.

**The result to state and test.** The change of the immediate objective along a modification δθ is

    ∂I/∂θ · δθ = [∇J(θ) − (I + ∂P/∂θ)ᵀ ∇J(θ + P)] · δθ

The future-capability term differs from it through **∂P/∂θ**: the dependence of the proposal on the generator's own state.
- **If ∂P/∂θ ≈ 0** (the invariance observed in 9E and 9F), then F(θ + δθ) − F(θ) ≈ [∇J(θ′) − ∇J(θ′ + P)] · δθ. That is a **curvature (second-order) term**, so any objective or selection signal based on immediate improvement has almost no handle on future capability.
- **Prediction:** with invariant proposals, immediate and future improvement are confounded. Rewarding future capability would be **unidentifiable** from immediate-gain signals until ∂P/∂θ is non-negligible.

This links E-obj to E-inv.

**Diagnostic (no new objective is implemented).** At G1 and at the external I1 version, along 6 directions δθ (the top-2 sensitivity directions from M2.3, 2 accepted-change directions, 2 random), estimate by central differences on fresh tasks:
- ∇I · δθ;
- ∇F · δθ, with F as a 1-step lookahead using U_{θ+δθ} as its own updater.

Reported:
- their correlation across directions;
- the measured ‖∂P/∂θ · δθ‖ compared with the curvature prediction.

This answers whether **a learning signal can distinguish immediate improvement from improvement in future improvement capability**, under the current mechanism.

**Candidate formulations, for discussion only (not implemented):**
- lookahead-differentiated objectives (unrolled F);
- evolution-strategy estimates of ∇F;
- hindsight credit assignment over generations;
- bilevel or implicit differentiation.

Each would be useful only if the diagnostic shows ∂P/∂θ is non-negligible somewhere reachable.

## 4A. Additional required tests (reviewer, revision 2)

The investigation now has **two linked questions:**
- Is there more to discover? (Test A)
- Can the recursive mechanism reach it, and does it learn to improve its own proposals? (Tests B and C)

**Environment.** Everything stays in the existing linear environment (d = 16, solver rank-4 edit space, frozen W₀) for controlled causal comparisons. G1 is **never weakened**: headroom comes only from the task distribution.

### Test A: is there actually more to discover?

**Candidate richer distributions.** Each is preregistered, uses fresh `9g_*` namespaces, and keeps every target representable in the rank-4 solver edit space:

| id | distribution | rationale |
|---|---|---|
| R1 | weighted toward G1's weakest cells: unstructured rank 3–4, plus new structured families of rank 4 | 9C/9E: most of the measured headroom lies there |
| R2 | R1 with wider edit magnitudes, ρ ∈ [0.2, 0.48] (still < τ = 0.5) | larger corrections per task |
| R3 | R1 with an under-determined support: n_S = 12 < d = 16 | the learner must use structural priors; adaptation quality matters more |

**Measurement:**
- For each distribution: external AdamW meta-training of I0, I1 **and the full generator** (240 × 8 fresh tasks; 2 seeds), evaluated on fresh final sets of that distribution.
- **Headroom criterion:** "substantial" means the full-generator external gain is ≥ 3× the 9F mixed-distribution value (0.024 AULC), **and** the I1 interface gain is ≥ 2× its 9F value (0.017).
- The distribution with the largest honest headroom becomes the Test B / C distribution. If none qualifies, this is **reported as a finding** (the environment cannot provide it), and Tests B and C run on R1 anyway.

### Test B: can the recursive updater reach that improvement?

Four routes from G1, on the Test A distribution:

| route | description |
|---|---|
| B1 | **conservative self-modification:** the 9D/9F rule (scales ≤ 0.1, per-generation verified acceptance) |
| B2 | **larger cumulative self-modification:** the recursive updater applies its own proposals at full scale (c = 1, trust-radius projection kept), **accumulating** many self-steps **without** per-step statistical acceptance. The updater is the latest state, so this is recursive. |
| B2-C | the same accumulation with the **frozen** G1 updater (capacity and step-size control) |
| B3 | externally trained modifications (Test A's I1 run), evaluated at the same checkpoints |

**Rules for the unverified routes (B2, B2-C):**
- **Preregistered checkpoints:** after 2, 5, 10, 20 and 40 accumulated self-steps.
- **Rollback:** always available to the last checkpoint that did not harm the protected criteria (retention, K16).
- **Evaluation:** only at the checkpoints, on fresh reporting tasks, with the frozen verifier. Selection never reads them.
- **Certification:** where requested, it is applied **once** to the final accumulated change against G1, not per step.

Disclosed: this deliberately removes per-step verification, so the verifier can no longer prevent exploration.

**Primary measures** at each checkpoint:
- improvement over G1 (AULC, K8, K16, retention);
- fraction of the B3 external improvement recovered;
- ‖BA‖ / ‖W₂‖ and distance from G1;
- **D − C at matched cumulative step count** (B2 against B2-C): the recursive contribution once updater change is no longer throttled.

### Test C: does the updater learn to improve its own proposals?

**Generators at progressively larger distances from G1:**
- along the external I1 trajectory (re-run with checkpoints, E2 M2.4);
- along the B2 and B2-C accumulated trajectories.

**For each generator U:**
1. **Proposal change:** ‖P(U) − P(G1)‖ / ‖P(G1)‖ and cos(P(U), P(G1)), on identical inputs.
2. **Diversity:** pairwise cosine of proposals across 4 objects and 2 construction batches. Diversity is reported, **never rewarded**.
3. **Alignment with useful changes:**
   - cosine with the external increment at that point;
   - cosine with the **best available direction at matched norm**: the external direction, the negative gradient, and the best of 8 random directions, compared on fresh tasks.

   This also tests whether high inter-updater similarity is **benign**, meaning all updaters propose the near-best direction.
4. **Subsequent self-improvement:** the 9E C measure, i.e. whether U's own next modification makes it a better proposer, on independent tasks.

**Analysis:** each measure as a function of distance from G1, with trajectory-clustered uncertainty.
- **Recursive feedback is present** if proposal change and alignment grow with distance **and** C > 0 along the recursive (B2) trajectory more than along the frozen-updater (B2-C) one.

**Priority under the cap:** Test A → Test B → Test C → E2 → E1 → E3. Tests A–C answer the reviewer's headroom and exploration questions directly. E1–E3 then explain the mechanism.

## 5. What this task will not do

The reviewer's decisions are kept:
- no LoRA rank increase;
- no additional editable layers;
- no more recursive generations;
- no larger training budget;
- no new objective;
- no ARC;
- no new verifier.

## 6. Budget request

| experiment | content | CPU-s |
|---|---|---|
| E1 | about 12 groups × 8 directions × 3 ε × about 10 updaters, about 0.11 s per proposal re-step with the cached first gradient; reduced by sharing step 1; plus M1.2–M1.5 | about 160 |
| E2 | reconstructions (about 12 proposals), power iterations (about 6 points × 5 × 2), external trajectory re-runs (3 × 13 s), counterfactual evaluations (about 20 × 0.7 s) | about 140 |
| E3 | 2 points × 6 directions × 2 signs × (proposal + 2 evaluations) | about 70 |
| **E1–E3 subtotal** | | **about 370 CPU-s** |
| Test A | 3 distributions × 3 interfaces (I0, I1, full) × 2 seeds × about 15 s, plus evaluations | about 330 |
| Test B | 3 seeds × (B1 6 generations about 50 s + B2 and B2-C 40 steps × 0.12 s + 5 checkpoint evaluations each) | about 300 |
| Test C | about 12 generators × (4 proposal-change and diversity measurements + alignment comparisons + C measure) | about 170 |
| **total, revision 2** | | **about 1,170 CPU-s; requested cap 1,250 CPU-s** |

CPU only, with the usual ledger, process-time log and stop rules.

**Order and prioritisation if the cap binds:** E2 (M2.1–M2.5), then E1 (M1.1, M1.2, M1.3, M1.4, M1.5), then E3.
