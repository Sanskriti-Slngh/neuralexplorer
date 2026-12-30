# Task 7-PoC-D: audit of the generator's failure to produce efficient reasoning edits, and diagnostic plan

**Status:**
- **Unchanged:** Task 7-PoC (`8521079`) and its failed preregistered verdict. No meta-training was rerun.
- **What ran:** only inference and linear-algebra checks on existing checkpoints, on CPU, using validation data and the training stream. Sealed data was not used.
  - `runs7pocd/cpu_ledger_checks.json`: reachability analysis;
  - `runs7pocd/cpu_ledger_inference_audit.json`: 111.9 CPU-s, dose-response on 32 val_in episodes.
- **Next:** the diagnostic in §3 is a plan. It needs review before it runs.

Code references are to `srsi_meta/generator.py` (`UpdateGenerator.step`, `_context`, `_mult`, `_bound`), `srsi_meta/adapt.py` (`adapt_core`), `srsi_meta/edits.py` (`EditSpace.project`) and `scripts/task7poc.py` (`c1_loss`).

## 1. Implementation audit

### 1.1 Update parameterisation, and how the conventional rate is coupled to the residual

For a coordinate p of slot s (matrix l, factor A or B) at inner step k of K = 4, after global-norm clipping and the Adam moments m, v (exactly LoRA-Adam's):

    q = p − (lr₀ / bc₁) · m · α_s · (1 + softsign(o₁)) / denom   +   lr₀ · α_s · σ₀ · σ_s · softsign(o₂)

with α_s, σ_s = exp(ln10 · tanh(raw / ln10)) ∈ [0.1, 10], σ₀ = 1, and lr₀ = 0.01 (LoRA-Adam's rate tuned on S0). Then `EditSpace.project` rescales B by 1 / max(1, ‖BA‖ / (τ‖W‖)), with τ = 0.1.

**Measured and derived properties:**

1. **One scale drives both terms.** lr₀ multiplies the conventional term *and* the learned residual, and α_s also multiplies the residual. The residual's largest step per coordinate is lr₀ · α_s · σ_s: **0.01 at initialisation**, 1.0 only at both bounds. It was tuned for a different purpose, LoRA-Adam's 4-step adaptation.
2. **Only the residual can point anywhere.** The conventional term's sign is fixed by m (gradient history): o₁ only scales it by (0, 2). Only the residual can move a coordinate against its gradient sign. Over K steps the free-direction budget per coordinate is 4 · lr₀ · α · σ: **0.04 at initialisation**, ≤ 0.10 at the trained multipliers.
3. **The multipliers grew slowly, and shrank where it mattered.** The meta-optimiser (AdamW, normalised) moves raw log α and log σ by at most about meta-lr (0.01) per step. After 1,000 steps α · σ ∈ [0.22, 2.56]. It **shrank below 0.5** for the A factors of `blocks.0.ff2` (0.28), `blocks.1.proj` (0.22) and `blocks.1.ff2` (0.49), and for the B factor of `blocks.0.ff2` (0.26). These are exactly the matrices where C1 needs the largest edits (§1.4). The cause (the magnitude penalty, the retention hinge, or the first-order meta-gradient) is not established.
4. **The bounds make large outputs hard to reach.** softsign needs |o| ≈ 9 to reach 0.9. At the end, 47% of o₂ outputs are past the saturation threshold, the median |o₂| is 4.8, and 81–86% of the FiLM raw gains and biases are at their tanh bounds.

### 1.2 The first-order meta-gradient pathway (verified in code, tests and the training log)

- **Detached (correct for first order):** every feature (gradients, sketches, their EMAs, normalised parameter, A₀, previous update, activation statistics, context statistics, relative norms, the support representation `rep`). Support gradients are taken with respect to detached copies of the factors (`adapt_core`: `ts_in = t.detach().requires_grad_()`).
- **Differentiable in φ:** o₁ and o₂ (through the coordinate network, FiLM and context), α and σ, and the **accumulated edit**: `q` adds to `p = ts[i]`, which carries the graph of the earlier steps' outputs. The trust-region projection is differentiable, but where it binds (50% of matrix-steps at the end) the gradient in the scale-increasing direction is zero.
- **Missing by construction (first order):** how one step's update changes later support gradients or features.
- **Factor initialisation:** A = A₀ (fixed, seeded) and B = 0. **At step 1, A's gradient is exactly zero** (dL/dA = Bᵀ G = 0), so the conventional term does not move A and only the residual can. From step 2 on, A's gradient is proportional to the current B.
- **Verified previously:**
  - bitwise equivalence with LoRA-Adam at initialisation (CPU and MPS);
  - finite-difference agreement of edit gradients;
  - correct gradient accumulation across the 8 shared-block calls;
  - GPU vs CPU meta-gradient within 1.4e-6.
- **Gradient flow in the actual run** (`runs7poc/train_G1.json`, group norms):
  - **step 1:** only `coord_out` and `log_alpha` are nonzero, as expected;
  - **by step 100:** all 13 groups are nonzero;
  - **steps 100–500:** the context pathway (`enc_summary`, `ctx1`, `ctx2`, `slot_emb`, LayerNorms) gets **10⁻⁷–10⁻³**, against **10⁻²–10⁻¹** for the coordinate network.

  The context pathway, which carries the task conditioning, was barely trained, and the FiLM gains it drives were saturated at their bounds.

### 1.3 C1 and G1 do not solve the same optimisation problem

| | C1 (`scripts/task7poc.py: c1_loss`, `stage_train_constant`) | G1 (`run_fn` + `meta_train`) |
|---|---|---|
| decision variable | the rank-4 factors (A, B) of **one edit**: 16,384 values, shared by all episodes | φ (40,098 parameters) of a rule that must **build a new edit from B = 0 in 4 steps** for every episode |
| objective per episode | outer objective on the query and retention sets **plus** the multi-depth loss on the support, evaluated at the edit itself | outer objective on the query and retention sets, evaluated at the edit **after 4 support-driven updates** |
| gradient | the exact gradient of its objective with respect to the edit | a truncated first-order meta-gradient through bounded output maps and the accumulated edit |
| accumulation | the edit accumulates over 1,000 AdamW steps (persistent optimiser state); its factors moved 87–175% of ‖A₀‖ | every episode starts from scratch; the edit is limited by the 4-step update budget |
| data | the same 4,000 episodes (support, query, retention) in the same order | identical |

C1 is a **reference point that shows a depth-reducing edit exists** in the generator's edit space. It is not a solution to G1's problem.

### 1.4 Is C1's dense edit reachable in four generator updates from (A₀, 0)? (`runs7pocd/reachability.json`)

**Notation:** ΔW\*_l = B_C1 A_C1, rank 4. It sits at the trust-region bound (relative norm 0.10 on 7 of 8 matrices; 0.092 on `blocks.0.ff2`).

- **Fixed A does not suffice.** Only **7–53%** of ‖ΔW\*‖² lies in the row space of A₀ (`ff2` and `blocks.1.proj`: 7–10%). Principal-angle cosines between the row spaces go as low as 0.18–0.33. Reaching C1 requires rotating A.
- **Non-uniqueness.** Any factorisation (BG)(G⁻¹A) gives the same ΔW\*.
  - **Least-movement representative:** A = A₀ P_R (A₀'s rows projected onto C1's row space) and B = ΔW\* A⁺. This reconstructs ΔW\* exactly, with ‖A − A₀‖ / ‖A₀‖ = 0.47–0.82.
  - **Rescaling** A by c and B by 1/c trades the size of B entries against A's movement.
- **Per-coordinate requirement vs the 4-step maximum** (which assumes every step at its bound, in the right direction):

  | budget | 4-step maximum | B coordinates over budget |
  |---|---|---|
  | initialisation, all terms (4 · lr₀ · (2α + ασ) at α = σ = 1) | 0.12 | 20–87% at c = 1; at c = 2, 2–10% for qkv, `blocks.0.proj` and `blocks.0.ff1`, but **54–68% for `blocks.0.ff2`, `blocks.1.proj` and `blocks.1.ff2`** |
  | trained multipliers | 0.05–0.20 | similar to initialisation |
  | both multipliers at their bounds | 4.8 | none |

  A's required movement (90th percentile 0.03–0.06 per coordinate) fits the budget. Its fraction over budget rises to 14–42% only at c ≥ 3.

**Dose-response: does approximating ΔW\* reproduce the depth gain?** (`runs7pocd/dose_response_validation.json`; inference only; 32 val_in episodes; α₀ = 0.8953)

| edit | dense relative error / cos vs ΔW\* | W | acc(8) | T_dep |
|---|---|---|---|---|
| none (S0) | – | 4.50 | 0.905 | 8 |
| ΔW\* (C1) | 0 / 1 | 1.97 | 0.998 | 4 |
| 0.75 ΔW\* | 0.25 / 1 | 2.48 | 0.992 | 5 |
| 0.5 ΔW\* | 0.50 / 1 | 2.98 | 0.983 | 6 |
| 0.25 ΔW\* | 0.75 / 1 | 3.74 | 0.960 | 7 |
| ΔW\* restricted to row space(A₀) (A fixed) | 0.86 / 0.51 | 4.01 | 0.951 | 7 |
| least-movement factors, c = 2, clipped to the **all-terms** budget at initialisation | 0.45 / 0.90 | 2.44 | 0.996 | 5 |
| …clipped to the **free-direction (residual) budget**, 4 lr₀ = 0.04, c = 1 / c = 2 | 0.85 / 0.68; 0.78 / 0.71 | 3.93; 3.67 | 0.954; 0.968 | 7; 6 |
| …free-direction budget at the trained α·σ, c = 2 | 0.77 / 0.68 | 3.53 | 0.963 | 6 |
| …free-direction budget × 2, c = 2 | 0.57 / 0.85 | 2.74 | 0.993 | 5 |
| …free-direction budget × 4, c = 2 | 0.37 / 0.93 | 2.31 | 0.994 | 5 |
| *(for reference) G1's actual per-episode edits (test_in)* | *cos 0.12* | *3.84* | *0.943* | *7* |

**Readings:**
1. The depth gain falls off **smoothly** with the edit's scale and accuracy. Half of C1 still gives T_dep 6 and W 2.98, which would pass PC1.
2. Under the actual free-direction budget, the best clipped C1 approximations reach only W ≈ 3.5–3.9 and T_dep 6–7. That is about G1's level, at the PC1 boundary at best. A 2× larger residual scale admits approximations with T_dep 5.
3. G1's edits are comparable in norm to the quarter-scale C1 (relative norm 0.03–0.06 against 0.025) but nearly orthogonal to it. **Direction, not just magnitude, separates G1 from C1.**

### 1.5 Separating the candidate causes: evidence so far

| category | evidence for | evidence against / missing | status |
|---|---|---|---|
| **update-magnitude limitation** (lr₀ coupling, bounded multipliers, softsign) | §1.4: C1's exact edit is out of reach in 4 steps for 3 of 8 matrices at the actual scale. Within the actual free-direction budget, the best C1 approximations perform at about G1's level. The multipliers shrank on exactly those matrices. | the budget is a construction (elementwise clipping of one factorisation), not an optimum; the conventional term also contributes, in gradient-sign directions | **supported, not established**; test D-T (§3) |
| **representational limitation** (coordinate-wise network) | Per-coordinate features carry no rank-component identity for B coordinates except through gradient-derived values. Reproducing a fixed pattern (C1) requires mapping support-dependent features to support-independent targets. | untested | **open**; tests D-N vs D-T, probe P2 |
| **optimisation limitation** (bilevel, first order, conditioning pathway) | Slow outer progress (0.384 → 0.305). Context gradients 10⁻⁷–10⁻³, FiLM saturated 81–86%, trust region binding 50%. C1's direct problem reaches much lower loss on the same data. | the problems differ (§1.3), so C1's success does not show that G1's problem is easy | **supported, not established**; test: supervised success with bilevel failure |
| **inadequate task-conditioning signal** | support dependence of G1's gains is small and conventional-like (7-PoC §4); the context pathway barely trained | a **constant** edit (C1) already gives most of the gain, so lack of conditioning cannot by itself explain failing to find a C1-like edit | **not the primary explanation for PC1**; probe P1 measures the signal itself |

## 2. Coordinate-wise expressiveness

**What the network sees:**
- **Per coordinate, 12 features:** gradient and sketch (normalised), three sketch EMAs, sketch/RMS, sign agreement with the previous update, normalised parameter, normalised A₀ value (A only; zero for B), previous update, activation statistic (input column for A, output row for B), factor flag.
- **Per slot:** the FiLM conditioning from the context.

**What C1 needs:** for B[r, j] (row r, rank component j), C1 needs a specific value at every step. Nothing in the features identifies j except gradient-derived values, (G Ãᵀ)[r, j]: these depend on the support and on A's current rows. So a fixed target pattern is expressible only insofar as it is a function of per-coordinate gradient/activation features plus slot context.

**This is a testable restriction, not a proven one.**
- **Probe P2 (CPU)** fits the best linear and small-MLP maps from the actual per-coordinate features (along a LoRA-Adam trajectory on training-stream supports) to the least-movement target (c = 2). It reports held-out R² per factor and matrix: an upper bound for this feature set (linear) and a practical estimate (MLP).
- **Arm D-N vs D-T (§3)** tests the same question end to end under supervision.

Coordinated low-rank structure, i.e. rank-component pooling, would be an architectural change. It is **not** proposed unless D-T succeeds and D-N fails.

## 3. Diagnostic plan (supervised; validation only; ≤ 10 GPU-min)

**What it is not:** reproducing C1 under supervision is **not autonomous learning and not RSI**. It only asks whether the generator's machinery *can* produce a known efficient edit, and which restriction prevents it.

**Supervised objective** (factorisation-invariant, dense):

L_sup(φ) = mean over support episodes of Σ_l ‖B_K A_K − ΔW\*_l‖²_F / ‖ΔW\*_l‖²_F, after K = 4 generator updates on the episode's support from (A₀, 0) with the τ = 0.1 projection.

No query or retention data and no reasoning loss enter it.

**Data:**
- **Training supports:** from the existing 7-PoC training stream (`runs7poc/cache`).
- **Evaluation:** val_in, 32 episodes (8 per family), the same as the dose-response, plus val_ret for retention.
- **No sealed data.**

**Arms (2 × 2):** representation (network vs a free table) × update scale (as implemented vs ×4). Each arm runs 150 supervised steps, meta-batch 2, AdamW 1e-2, 5% warm-up and cosine (the same optimiser as G1), fresh initialisation.

| arm | residual source | scale | isolates |
|---|---|---|---|
| **D-N1** | the G1 network (unchanged architecture) | as implemented (σ₀ = 1) | can the network produce ΔW\* under the actual scale? |
| **D-N4** | the G1 network | residual ×4 via the existing `sigma0 = 4` argument (no code change) | the network with the scale restriction relaxed |
| **D-T1** | **free per-coordinate table**: o₂ = a learned [K × 16,384] table, o₁ = 0, same α/σ multipliers, bounds, conventional term and projection | as implemented | the scale restriction with unlimited per-coordinate capacity |
| **D-T4** | the free table | ×4 | the upper reference: what 4 steps can reach with free direction and relaxed scale |

**Metrics per arm** (validation):
- dense relative error and cosine to ΔW\* (pooled and per matrix);
- W, acc(1..16), T_dep for α₀, retention acc(8) on val_ret;
- whether (dense error, W) falls on the §1.4 dose-response curve;
- the health record (6C-T R1/R2 and warnings).

**Prospective interpretation** ("reaches" = dense relative error ≤ 0.45 **and** val W ≤ 3.0 **and** T_dep ≤ 6; "partial" = dense relative error ≤ 0.75 or T_dep ≤ 7; otherwise "fails"):

| D-T1 | D-T4 | D-N1 | D-N4 | interpretation |
|---|---|---|---|---|
| fails | reaches | – | – | **update scale is binding**; in particular, the lr₀ coupling caps what any residual can reach in 4 steps |
| reaches | reaches | fails | fails | **representation / coordinate-wise network** cannot express the pattern, even supervised (scale is not the limit) |
| – | reaches | fails | reaches | **both:** the network can express it once scale is relaxed; the actual scale was binding for the network |
| – | – | reaches | – | the 7-PoC failure is mainly a **bilevel / first-order optimisation** limitation (the machinery can produce the edit when told the target) |
| fails | fails | fails | fails | 4 steps from (A₀, 0) are insufficient even with free direction at ×4; the dose-response then shows how much partial approximations still help |

**Additional check:** if an arm reaches a low dense error but its W departs from the dose-response curve (dense error is not predictive), the depth gain depends on structure the Frobenius error does not capture. This is reported as such.

**Two CPU probes (inference and closed-form fits, no GPU):**
- **P1, task-conditioning signal:** cross-validated logistic regression of the training family (5 classes) from the generator's input context summary (mean and std of `rep`, plus the 8 task statistics) over 500 training-stream episodes. Also from the trained G1's FiLM outputs. This shows whether the support feedback carries family information at all.
- **P2, coordinate expressiveness:** described in §2.

**Implementation, small and diagnostic only; no change to G1:**
- `scripts/task7pocd.py`: supervised `run_fn`; the free-table rule `TableResidual(UpdateGenerator)` (it overrides only the source of o₁/o₂ through a step counter; same bounds and terms); the arms; the evaluation (reusing `task7poc`/`task7b` helpers); probes P1/P2.
- **Tests:**
  - at initialisation, the table rule equals LoRA-Adam bitwise;
  - L_sup is invariant to (BG, G⁻¹A);
  - gradients reach the table and every network group;
  - the arms use only training-stream supports and validation data;
  - a smoke run on CPU.

**Compute (MPS; from the 7B/7-PoC profiles):**
- **Training:** a supervised step is K = 4 adaptations on a 16-instance support (0.27 s per episode for G1, a similar cost for the table) plus a dense loss (negligible); no outer reasoning pass. About 0.6 s per step at meta-batch 2, so 4 arms × 150 steps ≈ **6 GPU-min**.
- **Evaluation:** 4 arms × 32 episodes × about 0.35 s ≈ **1 GPU-min**.
- **Total:** about **7 GPU-min**, cap **10 GPU-min** (new ledger `runs7pocd/gpu_ledger.json`). CPU about 2 min for the probes and smoke (cap 5 min).

**Stopping criteria:**
- **Halt:** any non-finite loss or gradient, no AC power, or a stage estimate above the remaining budget.
- **Fixed runs:** each arm runs its fixed 150 steps without early stopping.
- **No changes after the fact:** no thresholds or arms are added after results are seen. The diagnostic ends with a report and a stop for review; no G1 redesign or meta-training follows automatically.

## 4. Limitations

- **One target:** ΔW\* is one specific efficient edit (C1). Other, possibly more reachable, efficient edits may exist; supervised reproduction tests reachability of *this* one.
- **Construction, not optimum:** the 4-step budgets and clipped approximations in §1.4 are constructions with elementwise clipping of one factorisation family. They bound what is reachable in that construction, not the optimum.
- **Fixed scale factor:** "×4" is the only relaxed scale, using an existing argument (σ₀). No other parameter changes.
- **Seeds and data:** one seed per arm; validation data only.

## 5. Amendment before execution (reviewer approval of `a5185dc`)

**Unchanged:** the arms, training budgets (150 steps, meta-batch 2, AdamW 1e-2) and thresholds. Caps: GPU 10 min, CPU 5 min. No sealed data.

**Corrected interpretation rules (these replace the strong readings in §1.4, §2 and §3):**

1. **Not reproducing C1 within 150 supervised steps is not proof** of representational impossibility or mathematical unreachability. It is evidence *under this optimiser and budget*. The verdict wording is "did not reproduce within the diagnostic budget".
2. **The free-coordinate table (D-T) is a higher-capacity optimisation control,** not a guaranteed upper bound on what 4 steps can reach. Its optimisation can fail too. An N arm outperforming its T arm is reported as such, not ruled out.
3. **The factor-rescaling and clipping analysis (§1.4)** is a **constructive approximation** (it shows that certain approximations exist and what they achieve). It is not an exhaustive reachability proof: other factorisations or step sequences may do better, and the 4-step budgets are bounds under idealised step directions.
4. **The linear feature probe (P2) is not an upper bound** on nonlinear feature expressiveness. The small-MLP fit is a practical estimate, not a bound either.

**The interpretation table in §3 becomes indicative:** a pattern there *suggests* the named limitation and does not establish it.

**Reported alongside the categorical verdicts:**
- continuous dense edit error and cosine (pooled and per matrix);
- reasoning accuracy at every loop 1–16, W and T_dep;
- retention;
- gradient norms per parameter group;
- the full training trajectories (loss, dense error and cosine per step).
