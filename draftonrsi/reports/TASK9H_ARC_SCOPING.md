# Investigation 2 (Task 9H): a richer environment through ARC. Scoping for decision

**Status:** scoping only.
- **Not done:** no ARC data access, no training, no implementation.
- **Runs in parallel with** Task 9G (Investigation 1: fix the recursive mechanism in the controlled linear environment).

**Purpose** (the reviewer's). Test whether a much more diverse problem distribution provides the headroom and variety needed for **successive** improvements. ARC-AGI-2 is reserved for independent transfer evaluation.

## 1. Constraints already in force

| constraint | source |
|---|---|
| Dataset v2 is frozen. **No ARC-AGI-1 task is in any pretraining or meta-training partition.** ARC-AGI-1 appears only in the lifetime splits (`rsi`: 8 generators × 10 lifetimes; `inter_transfer`: 4 × 5). ARC-AGI-2 `final_transfer` is sealed. | `srsi_data/selection_v2.py`; the v2 approval |
| The three-stage structure: **ARC-Mini** (foundational reasoning and learning-mechanism training), **ARC-AGI-1** (autonomous persistent, then recursive, improvement), **ARC-AGI-2** (independent transfer of the improved learning mechanism into a fresh reasoning model) | Task 9 instructions; `TASK9B_DESIGN.md` revision 2 |
| Generating programs, identifiers and research metadata never enter the model's input. Program-derived supervision is allowed only in base pretraining, with an outcome-only control (D1). | Task 9 decisions D1–D5 |
| Retention and anchor units come from fresh familiar-distribution data. Certification is deferred where evidence is insufficient (D5). | D5 |

**Consequence.** An ARC-AGI-1 reasoner cannot be trained on ARC-AGI-1. It has to be built on ARC-Mini (v3) and the v2 `base` / `metatrain` partitions, and then **meet** ARC-AGI-1 only in autonomous lifetimes. So "introduce ARC-AGI-1 as a richer environment" means:
1. build the ARC-Mini foundation first;
2. measure headroom on ARC-Mini;
3. run ARC-AGI-1 lifetimes.

**Decision needed (§5, Q1):** confirm this route, or authorise a change to the v2 protocol.

## 2. State of the prerequisites

| component | status |
|---|---|
| ARC base reasoner | **Does not exist.** 5F: familiar D4 rule induction reached 0.949 with representation supervision. 5G/5H: unfamiliar-rule induction 0.000. No current model is competent on ARC-like tasks. **Blocking.** |
| ARC-Mini v3 hierarchical curriculum (L1–L5, hidden programs, audits) | Designed (`TASK9B_DESIGN.md` revision 2) and approved, including 190 GPU-min / 20 CPU-min for build, profiling, base and admissibility. **The implementation was interrupted at the WIP stage** (`impl/task9`: vendored arc-dsl primitives, the DSL adapter and samplers). No data has been generated and nothing has been trained. |
| Grid solver with a task-local edit space | Exists: the looped Transformer with `AdaptableLinear` layers; the grid `EditSpace` (Task 6B); `srsi_meta.adapt.adapt()` for grid tasks with `Capture` sketches and grid task statistics |
| Generator / updater for grid tasks | `UpdateGenerator` was originally designed for the grid RuleInducer (32 slots for 16 matrices). It has not been trained at scale on grid tasks; G1 exists only for the linear environment. |
| Self-modification machinery | `srsi_meta.selfmod` plus the interface registry (9D–9F). The adapter needs grid-specific slot counts and features (§3). |
| Verification and lifetimes | Frozen verifier, PSV, version store, evidence registry; v2 out-of-process evaluator for ARC-AGI-1 lifetimes |

## 3. Adapting to ARC's grid structure

The reviewer's qualification: ARC is not a drop-in replacement.

1. **Solver.** The ARC-Mini v3 base reasoner: looped Transformer, capacity selected by the execution gate, answer refinement, deep supervision, input-derived object positions (D4). Its task-local learning is a rank-r edit of its `AdaptableLinear` layers through the existing `EditSpace` / `adapt()` machinery. Learning curves are measured over K = 1, 2, 4, 8, 16 task-local updates, using exact match, complete-group accuracy and cell accuracy.
2. **Learning mechanism (generator).** The grid `UpdateGenerator`, with features already defined for grid tasks:
   - Capture gradient sketches;
   - activation statistics;
   - rule vectors from the encoder;
   - 8 grid task statistics.

   It is meta-trained on the v3 **metatrain** partition (families disjoint from base), from a LoRA-Adam-identical initialisation (the 6B property).
3. **Self-modification interface.** The selfmod adapter generalises with:
   - per-slot log α and log σ (32 slots);
   - coord_out;
   - optionally the coord2 LoRA.

   The 9G findings (sensitivity, scaling, the accumulation rule) decide which variant is used. **Nothing from 9G is assumed.**
4. **Evaluation.** The frozen-verifier principle applies, with grid metrics:
   - AULC over the K-curve;
   - exact match at K8 and K16;
   - retention on fresh familiar tasks.

   ARC-AGI-1 lifetimes run through the out-of-process evaluator. Units are episode uids, and certification is deferred when units are insufficient (Task 8 §9; D5).
5. **Solver improvement against learning-algorithm improvement.** These stay distinct throughout:
   - θ (solver knowledge) changes only through task-local edits, and PSV-committed persistent edits in lifetimes;
   - φ (generator / updater) changes only through external meta-training (a reference) or self-modification (recursive arms).
   - **Learning-algorithm gains** are measured by **transplant** (Task 8 §7.2): φ onto a fixed θ_ref, compared with φ₀ on θ_ref, on held-out families.
   - **Stage 3** transplants φ_final into a **fresh** θ′ trained by the same ARC-Mini pipeline with a new seed, evaluated on ARC-AGI-2.

## 4. Staged plan with gates (each stage needs approval; GPU for model training)

| stage | content | gate before the next stage |
|---|---|---|
| H1 | Finish the ARC-Mini v3 implementation from the `impl/task9` WIP: families L1–L5, audits, leak checks, partitions | V2–V4 validity; leak audit (D2 structural probes) |
| H2 | Honest base reasoner on v3 base (plateau criterion; outcome-only control for D1) | V1 execution competence; A1 (9A) |
| H3 | **Headroom on ARC-Mini** (Test A analogue): external meta-training of the grid generator on v3 metatrain, the 9A references (R-global, R-TTT, R-edit, R-full), admissibility A1–A9 | **A2 / A9: substantial and task-specific headroom beyond a single global fix.** If this fails, stop and report: ARC-Mini does not provide the needed headroom. |
| H4 | Recursive Tests B / C on ARC-Mini lifetime-mini, with the 9G-selected mechanism | D − C and proposal change with distance (Test C criteria) |
| H5 | ARC-AGI-1 autonomous lifetimes (v2 `rsi`); PSV; certification deferral | Stage 3 approval |
| (Stage 3) | ARC-AGI-2 independent transfer into a fresh θ′ (sealed, single unsealing) | — |

**Budget.** The approved, unspent 9B budget (190 GPU-min / 20 CPU-min) covers H1–H3 at its planned scale: dataset, profiling, base with a 120 GPU-min cap, admissibility. H4–H5 need new budgets.

## 5. Decisions for the reviewer

| id | question | recommendation |
|---|---|---|
| Q1 | Route to ARC-AGI-1: through ARC-Mini v3, as the three-stage plan and the v2 protocol require, or change the v2 protocol? | **Through ARC-Mini v3.** The v2 rule keeps ARC-AGI-1 an untrained environment for autonomous lifetimes. |
| Q2 | Does the earlier approval of 190 GPU-min / 20 CPU-min for 9B steps 1a–1c still stand for H1–H3? | Confirm, or restate |
| Q3 | Order relative to 9G | Run in parallel: H1 is CPU implementation, H2 is GPU training, 9G is CPU. 9G results inform H4. |
| Q4 | Self-modification interface for the grid generator | Decide after the 9G results |
