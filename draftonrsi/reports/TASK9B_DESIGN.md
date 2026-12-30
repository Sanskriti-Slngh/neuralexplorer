# Task 9B design: backbone and curriculum for layered compositional abstraction (toward ARC-AGI-1)

**Status:** design only, for review. Branch `design/task9`, 2026-12-30.
- **Not done:** no training, no data generation, no implementation, no ARC access.
- **No earlier version:** none existed; this is the first version, written to the revised brief.
- **Companion:** `TASK9A_DESIGN.md`, the headroom diagnostic. Its admissibility gates A1–A7 decide whether this environment is used for RSI at all.

**The requirement.** An environment where **learning one abstraction creates opportunities to discover another**, rather than a single fixed modification solving most of the available problem. Flood fill appears to be the second kind (Task 8; 9A §1, §7). The environment should support:
- compositional reasoning;
- reusable computational abstractions;
- progressively discovered shortcuts;
- unfamiliar combinations.

It must also lead to an ARC-AGI-1 backbone and curriculum.

## 0. Summary

1. **The environment: Layered Grid Programs (LGP).**
   - ARC-format grids, generated from a typed grid DSL whose primitives and abstractions are the ARC concepts already tagged in dataset v2 (geom, recolour, move, ray, fill_region, count, sort, tile, periodic, symmetry, crop, boolean, scale).
   - Tasks are organised by an explicit **abstraction DAG**:
     - L0 primitives;
     - L1 reusable computations (group normal forms, objectness, rays, counting, periods);
     - L2 families whose *efficient* algorithm consumes L1 outputs;
     - L3 combinations of L2 families.
2. **Enablement is designed in, then tested.**
   - **Designed in:** each L2/L3 family has a naive execution path (deep) and a shortcut path built from specific L1 abstractions, with analytic depths for both.
   - **Tested:** the DAG predicts which pairs should unlock, measured as E(B|A) > 0, and which should be additive or interfere. 9A D4 tests this prediction; it is not assumed.
3. **Progressive shortcuts.** For several families, depth falls in stages as abstractions are acquired. Example: gravity goes from O(fall distance) by simulation, to O(1) per object with rays, to parallel across objects with objectness. Successive improvements are therefore **different, class-specific drops in the depth-scaling law**, not one global speed-up.
4. **Two tiers, staged.**
   - **Tier E (execution):** the program is given explicitly. This isolates computation and abstraction from the rule-induction bottleneck seen in 5E–5H.
   - **Tier I (induction):** demonstrations only, with the 5A identifiability machinery, toward ARC. It is introduced only after Tier E passes its gates.
5. **Honest base** (9A §3).
   - The backbone is pretrained to a plateau on a fixed pretraining distribution, with the generic efficiency objective included, plus a continued-pretraining control.
   - Lifetime headroom comes only from a **preregistered distribution shift**: held-out L2/L3 combinations, longer programs, larger grids, new operands. It never comes from weakening the base.
6. **The four quantities are measured as in 9A §2.** The DSL also gives **analytic depth floors**, so headroom can be separated from "no optimiser found more".
7. **Minimal plan (§8):**
   - implementation and tests: about 10 CPU-min;
   - backbone profiling;
   - Tier E base to plateau: cap 90 GPU-min;
   - A1–A7 admissibility: about 60 GPU-min.

   Then stop for review. No generator or verifier work happens on LGP until A1–A7 pass.

## 1. Why the existing environments do not suffice

| environment | strength | why it is not enough for successive RSI |
|---|---|---|
| flood fill (Tasks 5D-R–8) | iterative computation; depth headroom measurable | one algorithm (BFS). Generic multi-depth training (S1) removes most depth headroom. One fixed edit (C1) beats per-task adaptation. Successive commits are parallel. |
| `srsi_env` P0 (5A) | exact semantics; identifiability machinery; shortcut audit | 6-op pilot; levels 1–2; no composition training; no abstraction layering |
| ARC-Mini / ARC-AGI-1 v2 generators | the actual target; ARC concepts | rules must be induced from demonstrations, and unfamiliar-rule induction scored 0.000 (5G/5H). There is no base reasoner. Generators are independent, so no designed enablement exists. |
| GPX (8A, archived) | algebraic shortcuts with known analytic depths; depth-scaling exponent β; strong theory (Liu et al., 2023) | sequence-register world, not ARC grids. Its structure classes are **independent**: learning C-POW does not create C-BLK opportunities by design. |

LGP keeps GPX's algebraic shortcuts and its β measurement, and moves them into grid operations. It adds objectness, propagation, counting and periodicity, and arranges them in a DAG with designed dependencies.

## 2. The DSL

**Grids:** H × W ≤ 15 × 15 in stages 1–2, ≤ 30 × 30 later; colours 0–9; 0 is background. Every operation has exact semantics, specified in code with tests. In the style of `srsi_env/ops.py`, unit tests check every algebraic law the analytic depths rely on.

### 2.1 L0 primitives

| primitive | semantics | algebra |
|---|---|---|
| ROT, FLIPH, FLIPV, TRANS | D4 generators on the whole grid or a region | D4 (order 8) |
| RECOL(π) | colour permutation π of {1..9} (the p0 RECOL generalised) | S₉ subgroup ⟨given generators⟩ |
| SHIFT(d) | cyclic translation by one cell in direction d on the torus | Z_H × Z_W |
| CROP | crop to the bounding box of non-background cells | idempotent |
| SCALE(k) | k × k cell upscaling | monoid (k₁k₂) |
| OVERLAY(op) | combine two half-grids cell-wise: AND, OR, XOR | Boolean |
| PAINT(c, mask) | colour a mask's cells c | — |

### 2.2 L1 reusable computations (never supplied; the model must compute them internally)

| id | computation | naive depth (op-by-op execution) | shortcut depth (analytic, composition steps) | ARC tags |
|---|---|---|---|---|
| A1 | D4 normal form of a geom word of length m | O(m) | O(log m) by associative composition; O(1) given A6 counting for powers | geom |
| A2 | colour-permutation normal form of a RECOL word | O(m) | O(log m); exponent mod order for powers | recolour_map |
| A3 | translation accumulation | O(m) | O(1) given counting of each direction (A6) | move |
| A4 | objectness: connected-component labels (4- or 8-connectivity) | O(object diameter) propagation (= flood fill) | no O(1) shortcut expected (connectivity); log-depth pointer jumping in principle | fill_region, frame, copy_object, stamp |
| A5 | ray to obstacle: per cell, the distance to the first non-background cell in direction d | O(distance) | O(log distance) (doubling); O(1) is not expected in general | ray, diag |
| A6 | counting: cells or objects of a colour, or occurrences of an op in a word | O(n) incremental | O(log n) aggregation | count |
| A7 | period of a row or column pattern | O(length) comparisons | O(log length) with doubling comparisons | periodic, tile |

### 2.3 L2 families: the efficient algorithm consumes L1 outputs (enablement by construction)

| id | task family | naive algorithm (deep) | shortcut algorithm | requires | ARC tags |
|---|---|---|---|---|---|
| B1 | per-object D4 word: apply a geom word to each object in place | label, then execute the word op by op per object | label once (A4), then apply the word's normal form (A1) | A4, A1 | geom, copy_object |
| B2 | gravity: drop objects in direction d until contact | simulate one cell per step: O(fall distance) | per-object ray distance to obstacle (A5 over A4 objects), then move once | A4, A5 | move, ray |
| B3 | sort objects by size into a row | pairwise compare and swap | count sizes (A6 over A4), then place by rank | A4, A6 | sort |
| B4 | recolour objects by size rank or count | per-object count, then map | A6 over A4, then A2-style map | A4, A6, A2 | recolour_prop |
| B5 | extend a periodic pattern or tile to a target size | copy cell by cell | detect the period (A7), then a modular index (A3) | A7, A3 | tile, periodic |
| B6 | repeated macro Q^k (Q a word of L0 ops, k given as a count grid) | O(k·\|Q\|) | Q's normal form (A1/A2/A3), then exponentiate: O(\|Q\| + log k), needs k from A6 | A1–A3, A6 | compose |
| B7 | Boolean of cropped halves | per-cell | CROP + OVERLAY (L0 only; a **control family with no enablement**) | — | boolean, crop |
| B8 | ray paint: from each seed cell, paint in direction d until an obstacle | extend one cell per step | ray distance (A5), then a single paint | A5 | ray, diag |

### 2.4 L3 combinations (unfamiliar combinations at test)

| id | composition | abstractions exercised |
|---|---|---|
| C1 | symmetric completion: complete a grid to its D4-symmetric closure | A1, A7, A4 |
| C2 | count-then-act: the number of objects sets k in B6 | A6 → B6 |
| C3 | gravity, then per-object geom (B2 ∘ B1) | A4, A5, A1 |
| C4 | sort, then tile (B3 ∘ B5) | A4, A6, A7, A3 |
| C5 | per-object recolour by period of the object's row pattern | A4, A7, A2 |

### 2.5 Predicted enablement structure (tested by 9A D4, never assumed)

The DAG predicts four kinds of relation:
- **Unlocking:** E(B2|A5) > 0, E(B1|A1) > 0, E(B3|A6) > 0, E(B6|A1) > 0, E(C2|B6) > 0, E(C3|B2) > 0. Absorbing the parent should make the child's efficient strategy reachable within a bounded edit.
- **Additive:** pairs with no shared abstraction, for example E(B7|A5) ≈ 0.
- **Interference candidates:** families that reuse a representation differently, for example A4 with 4- versus 8-connectivity. These are reported.
- **No designed enablement:** B7, the control.

A2–A5 of 9A require that some predicted unlocking pairs are confirmed at the honest base. If none are, the DAG's dependencies are not real *for this backbone*, and LGP fails admissibility.

## 3. Curriculum, splits and the honest base

**Partition, preregistered before any training.** The partition is a property of the environment, like ARC's train and evaluation split. It is fixed by rule, never by measured headroom.

| partition | content | used for |
|---|---|---|
| **P_base** (pretraining) | all L0; all L1 computations in isolation; all L2 families **except two held out** (B2 and B6, chosen by the rule below); grids ≤ 10 × 10; program lengths m ≤ 12; operand ranges R_base | backbone pretraining to plateau; the coverage matrix (every op × size band × length band ≥ 2% of batches) |
| **lifetime** (fresh streams, procedural, new seeds) | held-out L2 families (B2, B6); all L3 combinations; longer programs (13–32); larger grids (11–15); new operands (new colour permutations, k values) | experiences, PSV decision units, retention and anchor (from P_base-distribution streams) |
| **test** (sealed, hash-excluded, single unsealing) | test_comp (L3 combinations and held-out L0-adjacency pairs), test_len, test_size, test_operand, test_rep (equivalent rewritings), test_class (C5 fully held out) | final reporting only |

**Rule for choosing held-out families.**
- A family may be held out only if **every L1 abstraction it requires is trained in P_base**, and at least one other P_base family uses each such abstraction.
- B2 (A4, A5) satisfies this: A4 is used by B1, B3 and B4, and A5 by B8.
- B6 (A1–A3, A6) satisfies this: A1 by B1, A2 by B4, A3 by B5, and A6 by B3 and B4.
- So do the L3 combinations.
- Held-out structure is therefore **reachable by composition** of competences the base has. That is the honest definition of "unfamiliar combination", and it does not deprive the base of any abstraction.

**Honest base** (9A §3). The base is trained to plateau on P_base, with:
- final-state cross-entropy at a length-proportional loop budget T(m) (8A §3.1; Fan et al., 2025);
- **plus** the multi-depth efficiency term (S1-style generic objective);
- plus coverage.

The continued-pretraining control (R-cont) and the generic reference (R-gen) are run before any headroom is attributed to RSI. Capacity, schedule and coverage are chosen as a standard pipeline would choose them for this compute, and then held fixed.

**Lifetime orders** (identical experiences, different order):
- **DAG order:** families whose prerequisites are most exercised come first;
- **reverse-DAG order:** the control;
- **interleaved.**

If enablement is real *and* the learner absorbs it, DAG order should accumulate certified commits faster than reverse order. That makes the order effect a **lifetime-level** signature of enablement, complementing the reference-level E(B|A) of 9A D4.

## 4. Backbone

**Starting point.** The looped Transformer (`srsi_model/model.py`), whose 2D sinusoidal positions are defined up to 30 × 30. What it keeps:
- weight-shared blocks;
- input re-injection every loop (recall; Bansal et al., 2022);
- the shared readout at any loop;
- recurrence A, the 5D-R retained choice.

**Changes (configuration, plus one addition needing approval):**

| item | current | proposed | why |
|---|---|---|---|
| capacity | d 128, 2 blocks (409k) | profile {d 128 / 2 blocks, d 192 / 3, d 256 / 4} on LGP at P_base sizes. Choose the **smallest** that meets the V1 execution gate at plateau, then fix it. | Multi-abstraction execution may exceed 409k. The smallest adequate model avoids over-provisioning but **is not undersized** to manufacture headroom: the rule picks capacity by V1, not by headroom. |
| max_loops | 16 | 32 | length-proportional T(m) for m ≤ 32 |
| program input (Tier E) | op-token mechanism (`n_ops`, one token) | **a program-token sequence**: one token per op, with an argument sub-token, a learned embedding and positions in a separate 1D index | the explicit program must be readable. **This is a small architectural addition and needs approval.** |
| memory | 16 GB shared on the M5 | per-loop gradient checkpointing; token budget ≤ about 8k per batch; check swap first | lessons from Task 2 / 2B |

**Tier I.** The program tokens are removed, and demonstration pairs are used in the existing DEMO roles. Representation supervision toward the Tier E program embeddings is used **on P_base only** (the 5F result: supervision works for familiar rules). It is never used on lifetime or test splits.

## 5. Measuring the four quantities on LGP

| quantity | LGP measurement |
|---|---|
| initial reasoning competence | Honest-base accuracy at T(m), and acc(t) curves, on P_base validation and on every lifetime and test split, per family and per abstraction. β (depth-scaling exponent) per family, against the analytic naive and shortcut depths. |
| remaining improvement headroom | 9A H^edit, H^dense, H^full per split and per family, after R-gen and R-cont, **plus H^floor from the analytic shortcut depth**. Composition steps map to loops empirically: the loops-per-composition-step constant is calibrated on the L1 isolates. |
| successive reasoning-model improvements | the 9A ladder (h_k, ν_k), with LGP-specific evidence that increments are distinct: **each increment lowers β on a different family set, in an order consistent with the DAG**. Linear probes on early-loop states decode the relevant L1 quantity (D4 element, object label, ray distance, count, period) better after the increment than before. Probes are evidence, not proof. |
| learning-mechanism improvement | the Task 8 §7.2 transplant on held-out lifetimes (θ fixed, φ swapped): gain per experience and per adaptation FLOP, against the 9A D7 reference curves. It is reported separately and never inferred from θ-gains. |

## 6. Bridge to ARC-AGI-1

**Coverage of the v2 `rsi` generators** (tags from `srsi_data/selection_v2.py`):

| `rsi` generator (ARC-AGI-1/Train) | tags | LGP support |
|---|---|---|
| task0520fde7, taskce4f8723 | boolean, crop | B7 (L0) |
| task08ed6ac7 | recolour_prop, sort | B3, B4 (A4, A6) |
| task7fe24cdd | geom, tile | A1, B5 |
| taskd13f3404 | ray, diag | A5, B8 |
| task4093f84a | move | B2, A3 |
| taskf25fbde4 | crop, scale | CROP, SCALE |
| taskf9012d9b | periodic, crop | A7, B5 |

Every `rsi` generator's tags map onto LGP elements. Several of them need L1 abstractions that LGP trains, then recombines. `inter_transfer` adds count, symmetry and compose, which map to A6, C1 and L3.

**Staging to ARC** (each step gated; later steps need separate approval):
1. **Tier E on LGP** (§8): base, then A1–A7.
2. **Tier I on LGP:** induction of P_base programs from demonstrations, then of held-out *combinations*.
   - Gate: complete-group accuracy on contrastive and pairing groups, using the 5A machinery.
   - Known risk: 5G/5H. The "unfamiliar" here means new combinations of familiar abstractions, not new primitives. That is a different and possibly easier problem, but not a demonstrated one.
3. **Base ARC reasoner.** The LGP Tier I backbone is further pretrained on v2 `base` / `metatrain` (`TRAINABLE`), to plateau. This meets the blocking prerequisite of `TASK8_DESIGN.md` §10 if v2 `base` / `metatrain` accuracy is non-trivial.
4. **ARC-AGI-1 lifetimes** (v2 `rsi`), following the Task 8 report §9 allocation. Certification is DEFERRED unless one of the unit-supply options is approved (Task 8 report §9.2).
5. **ARC-AGI-2 `final_transfer`:** sealed, a single final evaluation.

## 7. Validity gates (before any RSI experiment on LGP)

| gate | criterion | if it fails |
|---|---|---|
| V1 execution | honest base: every L0 op ≥ 0.99 exact per size band; every L1 isolate ≥ 0.95 at T(m); P_base L2 families ≥ 0.9 at T(m) | stop: not learnable as configured (or capacity is insufficient by the §4 rule) |
| V2 no trivial solution | every scripted heuristic ≤ 0.2 exact on every lifetime and test split: copy input; last op only; order-insensitive application; per-cell-local only; size-only; most-frequent-op × count | redesign the family generators |
| V3 coverage | the coverage matrix is satisfied by every training stream; retention covers it | fix the streams before training |
| A1–A7 | `TASK9A_DESIGN.md` §8 at the honest base | LGP is not admitted for RSI. Report which property failed; **no weakening of the base**. |

**Two outcomes count as findings, not failures:**
- **Base-level shortcut discovery:** the honest base already shows β near the shortcut depth on held-out families. This is a result about standard training, as Liu et al. (2023) predict is possible. LGP then fails A2–A4 *for RSI*.
- **Additive-only structure:** E ≈ 0 everywhere. LGP then fails A5 *for this backbone*.

## 8. Minimal plan and budget (for review; nothing runs until approved)

| stage | content | estimate |
|---|---|---|
| 9B-1 implementation (CPU) | DSL with exact semantics and law tests; family generators with analytic naive and shortcut depths; heuristics (V2); coverage matrix; partition and sealing; Tier E encoding; tests | about 10 CPU-min |
| 9B-2 profiling (GPU) | three capacities × token budgets at P_base sizes; memory and swap check; s/step | about 5 GPU-min |
| 9B-3 honest base, Tier E (GPU) | plateau-criterion training on P_base with the generic objective. **Hard cap 90 GPU-min**; V1 at stop; R-cont included. | ≤ 90 GPU-min |
| 9B-4 admissibility (GPU) | the 9A protocol on LGP: R-gen, D1–D4 for 2 predicted-unlocking pairs (B2 \| A5, B6 \| A1) and 1 additive control (B7), A1–A7 | about 60 GPU-min |
| **total, then stop for review** | | **about 155 GPU-min, about 15 CPU-min** |

**Not in this plan:** Tier I, ARC data, generator or verifier training on LGP, PSV lifetimes on LGP, and recursion.

## 9. Risks and limitations

- **The abstractions are designer-known.** "Discovery" means measured β drops, ladder novelty and probe evidence on held-out splits. It is not a claim of new algorithms.
- **Hard computations.** A4 (connectivity) and A5 have no expected O(1) shortcuts. Their gains are bounded, which caps some of the progressive-shortcut ladders. This is intended: not every abstraction collapses to constant depth.
- **Capacity versus honesty.** The §4 rule selects capacity by the execution gate. A larger model might absorb more abstractions at base level and reduce headroom. That is acceptable and reported, not avoided.
- **Tier I may fail as 5G/5H did.** The staging keeps Tier E results interpretable regardless.
- **M5 memory and the 90-minute cap may not reach a plateau** at d 256. V1 then stops the stage rather than extending the budget.
- **ARC transfer is not implied.** LGP covers the `rsi` tags, but real ARC tasks mix concepts in unscripted ways. ARC certification also remains unit-limited (Task 8 report §9.2).

## References

All of the following are already verified in `TASK8A_DESIGN.md` §9, 2026-12-29. No new citations are introduced.
- Liu, Ash, Goel, Krishnamurthy, Zhang, *Transformers Learn Shortcuts to Automata*, ICLR 2023, arXiv:2210.10749.
- Fan, Du, Ramchandran, Lee, *Looped Transformers for Length Generalization*, ICLR 2025, arXiv:2409.15647.
- Bansal et al., *End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking*, arXiv:2202.05826.
- Ellis et al., *DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning*, arXiv:2006.08381. Its learned library growing on earlier abstractions is the closest precedent for designed enablement.
- Lake, Baroni, *Generalization without Systematicity*, ICML 2018, arXiv:1711.00350.
