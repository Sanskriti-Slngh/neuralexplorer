# Task 10, preregistration Amendment 6: parallel hypothesis generation, independent verification, actual-compute accounting

**Status:** design, implementation and tests complete; **nothing substantive has run**.
- All six experiments need authorisation. E5 (recursion) needs its own.
- Amendments 1–5 and every result so far are preserved.

**Budget available:** 3,813 CPU-s remain under the approved 8,600 (4,787 used). Implementation ledger: 85.2 / 100.

## 1. Architecture (reviewer Stages 1–6)

Each generation works from the **same head** (`srsi_gsm/parallel.py`):

| Stage | Implementation |
|---|---|
| 1 Generate | Every editor (weights, learning, execution, tools, workspace) proposes one modification from the same head |
| 2 Predict | Each editor's predictor gives (mean, sd) of its proposal's selection gain: a per-editor Bayesian ridge on the diagnosis vector. **Recorded, never used to choose** |
| 3 Verify | Every candidate is measured on the generation's **selection** tasks: comparable data, generator side, using the verifier's metric code. The leader is chosen by **measurement**. It is then tested once on **independent, sealed acceptance + retention** data with the provisional rule |
| 4 Commit | At most one modification; none if no candidate improves on selection, or the leader fails acceptance |
| 5 Learn | Every editor learns from **its own** candidates' selection gains, and the predictors update. Acceptance data never reaches any editor; only the leader's accept bit is logged |
| 6 Recursion | `meta.editor` modifications of the editors' proposal mechanisms (E5; §4) |

**Why selection data, not a sealed ranking set.** Using the established selection role keeps the four data roles intact: construction, selection, acceptance, retention. It also lets Stage 5 give every editor feedback without exposing verifier data. Independent verification is the acceptance test of the measured leader.

**Process compute is comparable to selector-first E.**

| | Selection-set evaluations | Acceptance decisions |
|---|---|---|
| PG | 5 candidates + head = 6 × 8 tasks | 1 |
| E | 6 candidates + head = 7 × 8 tasks | 1 |

## 2. Compute accounting: actual vs reserved (reviewer Issue C)

| View | Definition |
|---|---|
| **Q** | Equal generator steps (unchanged) |
| **C, reserved** | Unchanged: K_B = max{K : K · c_max ≤ B}, with every possible retry reserved |
| **Ca, actual (new)** | Horizon K = clamp(⌊B / κ̂⌋, K_reserved, 32), where κ̂ is the mean FE actually spent per planned step on **support data only** (4 calibration supports, no labels). A **hard budget inside the loop** permits a retry only if it fits, and halts before any step whose minimum cost would not fit |

**Guarantees** (`tests/test_gsm_pg.py`):
- spend ≤ B always;
- the in-loop spend equals the independently derived charge;
- for fixed-cost systems (G1, line search), **Ca = C exactly**;
- backtracking with 3 retries (reserved 7 FE per step) gets more steps under Ca.

**Scope:** this removes the reservation penalty only. **Line search has no reservation**: its 3 extra passes per step are spent every step, so its compute disadvantage is real in both views. The space does contain cheaper variants, for example line search on a support subset (`tools.ls_subset`) and minibatching. E6 asks whether the system finds them.

## 3. Experiments E1–E4 and E6 (requested together)

**Common setup:**
- Regime O from G1, 12 generations, the Amendment-3 data sizes.
- Editors start uninformed, with diagnosis v2 for their context.
- **Fresh sealed final set** `t10_final2`. The comparator heads from the earlier runs (G1, G1 + LS, E, E-cm, B, D-best, E-rand) are re-evaluated on it, so earlier final-set results are not reused for new comparisons.
- Every head is reported in **views Q, C and Ca**.

| Exp | Question | Arms (seeds) | Primary comparison |
|---|---|---|---|
| **E1** | Does parallel generation beat selector-first? | PG (5) vs E (existing 5 heads) | PG − E in-family AULC, with K16 and retention non-inferior |
| **E2** | Does the measured choice beat random selection and the best fixed editor? | PG vs PG-rand (random among positive candidates, 3) and PG-fixed (always the tools candidate, 3) | PG − PG-rand and PG − PG-fixed. **Also reported:** per-generation counterfactuals from PG's logs (descriptive; selection data) |
| **E3** | One-at-a-time vs multiple simultaneous changes? | PG vs PG-multi (all positive candidates composed, 3) | PG − PG-multi (two-sided; either direction is informative) |
| **E4** | Does feedback improve the individual editors? | PG vs PG-fe (frozen uninformed editors, 3) | PG − PG-fe. **Also:** per-editor selection-gain trend over generations, and predictor calibration (correlation; ±1 sd coverage) |
| **E6** | Equal compute? | PG-cm (acceptance and selection in view Ca, 5) | PG-cm vs G1 **in view Ca** > 0. **Also:** every arm in Ca and C |

**Statistics:**
- Hierarchical bootstrap (seeds, then tasks), one-sided 95% lower bounds.
- **Holm** over the five primary comparisons {E1, E2-rand, E2-fixed, E4, E6}. E3 is two-sided and reported.

**Claims, kept separate:**
- **Discovery:** heads vs G1 and vs G1 + LS.
- **Parallel vs selector-first:** E1.
- **Verification as the chooser:** E2.
- **Editor learning:** E4. This is **learning, not recursion**.
- **Compute efficiency:** E6.

**Budget** (measured unit costs: generation about 3.5 CPU-s, about 7 in view Ca):

| Block | CPU-s |
|---|---|
| PG lifetimes: PG 5 seeds; PG-rand, PG-fixed, PG-multi, PG-fe 3 seeds each; PG-cm 5 seeds | 1,134 |
| Fresh final set, 47 heads × views Q, C, Ca | 450 |
| Analysis | 30 |
| **Sub-cap** | **1,700** |

The remainder after E1–E4 + E6 would be about 2,113.

## 4. E5: recursion (needs separate authorisation)

**Question:** does modifying the editors' proposal mechanisms make *subsequent* discovery better?

**Design** (Amendment 1/2 rules carried over):
- **Mechanism modified:** each editor's learning rate, step size σ and move mix (`meta.editor`). The verifier, data roles and thresholds remain out of scope (tested).
- **Arms:** PG-F0 (frozen editor mechanism) vs PG-F1 (meta-modifiable), 3 seeds, 12 generations each, with a meta-decision every 3 generations.
- **Quality of the discovery mechanism, "imp-PG":** from a fixed start, one PG generation with the frozen mechanism; the leader is scored once on sealed data.
- **Pools:** four disjoint pools, using the open-regime starting systems G1, G1 + LS and intermediate heads:
  - meta-selection: 6 starts, paired;
  - meta-acceptance: 12 starts, paired, common random numbers, provisional rule (δ_min, ≥ 10/16-equivalent positive, K16 / retention);
  - replication: 8;
  - C1/C2 measurement: 12 per seed, at generations 0 / 6 / 12.
- **Criteria:** the C1/C2 definitions of Amendment 1.
- **Certification:** not included; it remains separately approvable.

**Budget:** about **2,000 CPU-s**, which fits the 2,113 that would remain. It also needs about **50 CPU-s more on the implementation ledger**, for the imp-PG measure and the meta loop around PG, which are not yet implemented. With 3 seeds, power is limited, and a null result would be reported as underpowered.

## 5. Decisions needed

1. **E1–E4 + E6:** authorise a 1,700 CPU-s sub-cap (ledger `runs10/pg_ledger.json`)?
2. **E5:** authorise about 2,000 CPU-s, plus about 50 CPU-s of implementation, now? Or after seeing E1–E4 + E6?
