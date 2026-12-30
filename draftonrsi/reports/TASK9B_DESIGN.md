# Task 9B design (revision 2): a hierarchical ARC-Mini curriculum and backbone for the three-stage programme

**Status:** design only, for review. Branch `design/task9`, 2026-12-30.
- **Not done:** no training, no data generation, no implementation, no ARC-AGI-1 or ARC-AGI-2 data access.
- **Companions:**
  - `TASK9_LITERATURE.md`: verified literature and reuse decisions;
  - `TASK9A_DESIGN.md`: headroom measurement, references, controls, admissibility.

**What revision 2 changes** (revision 1 was `777ae16`, "Layered Grid Programs"):
- **Superseded:** revision 1 gave the model the symbolic program as input ("Tier E"). That conflicts with the requirement that **generating programs stay hidden from the reasoning model**, so it is superseded.
- **Kept:** revision 1's abstraction DAG, analytic depths and enablement tests carry over, now behind hidden programs and inside an ARC-Mini curriculum.
- **New:** the curriculum reuses established generator frameworks. The flood-fill environment is set aside (the working hypothesis: too little successive headroom).

## 0. Summary

1. **Goal.** A sufficiently rich, **learnable** ARC-Mini environment, in which absorbing one improvement can open further, *different* improvements. It must support three stages:
   - **Stage 1, ARC-Mini:** foundational reasoning and initial learning-mechanism training;
   - **Stage 2, ARC-AGI-1:** autonomous persistent, and eventually recursive, improvement;
   - **Stage 3, ARC-AGI-2:** independent transfer of the improved learning mechanism into a fresh reasoning model.
2. **Curriculum: five levels** (§3), arranged in a prerequisite DAG:
   - **L1 fundamental operations;**
   - **L2 compositions;**
   - **L3 computational shortcuts:** iterative families with closed-form shortcuts and measurable depth scaling;
   - **L4 conditional reasoning;**
   - **L5 higher-order abstractions:** the rule is specified inside the grid by a key, an exemplar or a parameter panel.

   Each family varies its rule's **structure**, not only colours and sizes, which fixes the single-template defect found by our training audit.
3. **Reuse** (§2; `TASK9_LITERATURE.md` §3):
   - the **arc-dsl** primitives (Hodel) as the hidden program language;
   - **COGITAO** for compositions;
   - **Compositional-ARC** split logic for unfamiliar combinations;
   - audited **ARC-TGI** ARC-Mini generators and object utilities for L1;
   - the **`srsi_env`** identifiability and shortcut-audit machinery (5A).

   RE-ARC, BARC seeds and ARC-TGI's ARC-AGI-1 and ARC-AGI-2 folders are kept **out of Stage 1** to avoid leaking Stage 2 and Stage 3 task logic.
4. **Hidden programs** (§4):
   - programs, generator and family identifiers, tags, reasoning chains and difficulty labels **never enter the model's input**, in any stage;
   - during **autonomous learning** (mechanism training, lifetimes), the only training signals are demonstrations and protocol feedback through the out-of-process evaluator;
   - program-derived *auxiliary targets* in base pretraining are **off by default** (decision D1).
5. **Backbone** (§6). The looped Transformer is in the same family as HRM, TRM and VARC, the strongest small-model ARC architectures. Proposed additions for approval:
   - capacity profiled at 2–8M parameters;
   - TRM-style answer re-injection (refinement);
   - optional object positional encoding from **input** segmentation (ViTARC);
   - **no puzzle-identity embeddings**, given the documented memorisation in arXiv:2512.11847.
6. **Honest base** (9A §3): trained to plateau on the base partition, with deep supervision and standard augmentations. It is never weakened. Headroom must come from preregistered held-out structure.
7. **Measurement** (9A, revised): strong conventional references, a successive-increment ladder, enablement factorials, **memorisation controls** and **fixed-global-modification controls**. Admissibility gates A1–A9 must pass before any learning-mechanism training.
8. **Next step, if approved** (§10): build dataset `srsi-arcmini-v3`, profile the backbone, train the honest base, run admissibility. About 20 CPU-min and about 190 GPU-min, then stop for review.

## 1. Requirements and how the design meets them

| requirement | design element |
|---|---|
| fundamental operations, compositions, computational shortcuts, conditional reasoning, higher-order abstractions | levels L1–L5 (§3) |
| learning one abstraction creates opportunities for another; no single fixed modification solves most | prerequisite DAG with **predicted enablement pairs** (§3.6), tested by the 9A factorial. Fixed-global-modification control and capture ratio κ_G (9A A3) must stay ≤ 0.5. |
| programs hidden during autonomous learning | §4, enforced in code: the model-side data path has no field that can carry them (as in `srsi_data/evaluator.py` today) |
| reuse established implementations | §2 |
| strong conventional references; controls against memorisation and fixed global modifications | 9A §4–§5 (revised) |
| no artificial weakening | §6.3 and 9A §3 |
| three-stage structure preserved | §9 |
| no generator retraining on flood fill | none is planned. Flood fill is set aside; the optional 9A flood check is diagnostic only. |

## 2. Generation framework (reuse first)

**Dataset.** A new ARC-Mini dataset version, `srsi-arcmini-v3`. Dataset v2 stays frozen: its ARC-AGI-1 `rsi` / `inter_transfer` and ARC-AGI-2 `final_transfer` splits are unchanged and remain the Stage 2 and Stage 3 data. v3 replaces v2's ARC-Mini partitions **for new work only**; v2 results are preserved.

| component | source | role |
|---|---|---|
| hidden program language | **arc-dsl** `dsl.py` primitives, or the type-safe rewrite `mdda/arc-dsl-llm`, plus a few additions (§3) | Every v3 family is a *program template* over these primitives. Programs are executed by an interpreter on the experimenter side only. |
| composition generator | **COGITAO** (`yassinetb/COGITAO`): 28 atomic transformations, arbitrary depth, object-centric sampling | the L2 composition layer, after a licence check and a wrapper to the v3 schema |
| unfamiliar-combination splits | **Compositional-ARC** split logic: primitives plus level-1 compositions in training; held-out level-2 compositions | the L2 and L4 held-out structure |
| L1 single-rule families | **ARC-TGI** ARC-Mini generators (pinned `a614132f`), **only** those that pass the v3 audit (§5) or can be wrapped into contrastive groups | L1 coverage of established ARC-Mini operations |
| input sampling, objects | ARC-TGI `input_library` and `objectness_library`; COGITAO object placement | input grids with controlled object counts, sizes and colours |
| identifiability, shortcut audit | `srsi_env/identify.py`, `srsi_env/audit.py` (5A) | Demonstrations must determine the query output within the family's hypothesis space. Contrastive and pairing groups; query-only predictors reach 0 at group level. |
| storage, evaluator | `srsi_data` v2 layout, `evaluator.py` (submit-only learner port), `privileged.py` | programs and metadata live only on the privileged side |

**Kept out of Stage 1:**
- **RE-ARC task generators and BARC seeds:** they derive from ARC-AGI-1 training tasks, and Stage 2 uses ARC-AGI-1 Train-task generators.
- **ARC-TGI's ARC-AGI-1 and ARC-AGI-2 folders.**
- **ConceptARC and Mini-ARC:** development diagnostics only; never trained on, never used for a decision.

## 3. The hierarchy (hidden programs; families vary structure, not just appearance)

**Families and notation.** Each family is a program **template** with structural slots: which primitive, which predicate, which composition order, which parameter source. An episode samples an instance of the template, 3–4 demonstrations and 1–2 queries. Grids are ≤ 10 × 10 (the v2 ARC-Mini size policy), and ≤ 15 × 15 in a later size band. "Requires" lists the DAG prerequisites.

### 3.1 L1 fundamental operations (about 20 families)

| group | families (examples) | structural variation within the family | ARC concept tags |
|---|---|---|---|
| geometry | D4 transform of grid / object; translate by (dx, dy) | which D4 element; which axis; which object set | geom, move |
| colour | colour map; colour permutation; recolour by object colour | the map itself (paired demonstrations needed) | recolour_map |
| objects | extract the largest / smallest / unique object; bounding box; outline | selection criterion | crop, frame |
| counting | output a size or colour from counts; tally | what is counted (cells, objects, colours) | count |
| scale and tile | upscale ×k; downscale; tile n × m | k, n, m read from the demonstrations | scale, tile |
| lines | ray from seed until a border or obstacle; connect same-colour pairs | direction set, stop condition | ray, diag |
| regions | fill enclosed regions; frame | 4- vs 8-connectivity, fill colour rule | fill_region, frame |
| Boolean | AND / OR / XOR of two panels | operator | boolean |

### 3.2 L2 compositions (COGITAO / Compositional-ARC)

**Families:**
- sequential compositions of 2–3 L1 operations;
- **object-wise maps** (apply an L1 operation to each object);
- **panel pipelines** (split, operate, combine).

**Splits:**
- **train:** all primitives and a preregistered subset of level-2 pairs;
- **held out:** the remaining level-2 pairs and all level-3 compositions.

A pair may be held out only if both components are trained, which is revision 1's rule (§7).

### 3.3 L3 computational shortcuts (iterative families with measurable depth scaling)

| family | naive computation (depth grows with k or distance) | shortcut (closed form) | requires |
|---|---|---|---|
| repeat-k | apply an L1 operation k times, where k is shown in-grid by a count panel | reduce k by the operation's order (D4: order ≤ 4; colour permutation: its order), then apply once | L1 geometry or colour, L1 counting |
| gravity | move objects one cell per step until contact | per-object ray distance to obstacle, then a single move | L1 objects, L1 lines |
| propagate | extend rays or fronts step by step | direct distance-to-obstacle | L1 lines |
| periodic extension | copy cell by cell to the target size | detect the period, then a modular index | L1 tile |
| symmetric completion | fill missing cells by search | infer the symmetry group, then a reflection map | L1 geometry |
| k-step local rule | k iterations of a fixed local rule (e.g. grow by one cell) | dilation by radius k in one step | L1 regions, L1 counting |

**What is measured.** Depth against k and distance (the depth-scaling exponent β, revision 1 §5 and 8A §4.1) is measured per family. The analytic naive and shortcut depths are **research-only metadata**. Successive computational improvements should appear as **β drops on different families at different times**, not as one global speed-up.

### 3.4 L4 conditional reasoning

**Families:**
- per-object conditionals (if size > t, or shape ∈ S, or touching the border: apply A, else B);
- global case splits (count parity selects the transform);
- selection by predicate (keep the objects satisfying P);
- odd-one-out.

**Within-family variation:** the predicate, the threshold source (the demonstrations), and the branch operations.

**Held out:** predicate × branch combinations never seen together in training.

**Requires:** L1 predicates (size from counting, shape from objects), L2 object-wise maps.

### 3.5 L5 higher-order abstractions (the rule is specified inside the input)

| family | what the model must do | requires |
|---|---|---|
| legend / key | a key panel maps colours or shapes to colours or operations; apply it to the main panel | L1 colour map, L2 panel pipeline |
| exemplar analogy | one exemplar object shows before → after; apply the same transformation to the other objects | L1 geometry or colour, L2 object-wise map |
| parameter panel | a count panel sets k for an L3 family, or a marker sets the direction | L3, L1 counting |
| composition by markers | in-grid markers give the order of two operations | L2, L4 |
| rule-of-rules | the demonstrations vary the exemplar; the query needs the exemplar's rule applied k times (k from a panel) | L5 analogy, L3 repeat-k |

### 3.6 Predicted enablement (tested by 9A D4, never assumed)

| relation | predicted pairs |
|---|---|
| **unlocking** | L1 lines → gravity; L1 counting → repeat-k; L1 objects → L4 per-object conditionals; L2 object-wise → L5 exemplar analogy; L3 repeat-k → L5 parameter panel |
| **additive (controls)** | L1 Boolean ↔ L3 gravity |
| **possible interference** | 4- vs 8-connectivity families |

The environment is admitted only if some predicted unlocking pairs are confirmed at the honest base (9A A5).

## 4. Hidden programs (enforced)

1. **The model-side data path carries only grids** (demonstration inputs and outputs, query inputs) and protocol feedback. Program text, AST, template id, generator or family id, tags, reasoning-chain text (ARC-TGI templates), difficulty labels and analytic depths are stored **only** in privileged files. They are read only by the evaluator and by experimenter-side analysis (the existing `privileged.py` / `evaluator.py` split).
2. **Autonomous learning** covers Stage 1 mechanism training, Stage 1 ARC-Mini lifetimes, and Stages 2–3. There, the learner and its learning mechanism receive **no** program-derived signal: no auxiliary losses, no labels, no grouping hints, and no curriculum signal readable from the stream itself.
   - Families are not marked.
   - The stream order is part of the experiment, set by the experimenter, and **not** visible as data.
3. **Base pretraining (Stage 1a), decision D1.**
   - **Default:** outcome supervision only (target grids).
   - **Alternative:** a program-derived *auxiliary target* (the 5F result: representation supervision fixed demonstration-based induction, 0.949).
   - **If D1 is enabled:** it is used only in base pretraining, only as a loss target and never as input, and it is disclosed. A no-auxiliary base is trained as a control, so the four 9A quantities can be reported for both.
4. **Audit.** A unit test asserts that the model-side batch contains no tensor derived from privileged fields. The evaluator logs every privileged read.

## 5. Shortcut, memorisation and leak audits (before any training)

**Per family, run on the generator** (the training-audit lessons plus the 5A machinery):

| audit | criterion |
|---|---|
| family-identity shortcut | Contrastive groups: same demonstration inputs and query, different answers. Every query-only predictor reaches **0% complete-group accuracy**. |
| demonstrations needed | The demonstrations determine the answer within the family's hypothesis space (bounded enumeration). Pairing groups are measured where applicable. |
| trivial heuristics | copy input, most-common output, size-only, colour-map heuristic, last-operation-only: each ≤ 0.2 exact on lifetime and test splits |
| structural variation | ≥ 3 structural variants per family. A single-template family is allowed only in L1, and only inside contrastive groups. |
| difficulty knobs | each family exposes k, distance, composition depth, object count and grid size, so depth scaling is measurable |

**Memorisation safeguards in the data:**
- fresh procedural instances only, with no repeated episode uid;
- grid-level and program-equivalence deduplication across splits (behavioural equivalence on probe inputs);
- held-out *structures*, not just held-out instances.

**Leak control against Stages 2 and 3:**
- **ARC-AGI-1 (Stage 2) task logic.** Every v3 family template is checked for behavioural equivalence against the arc-dsl `solvers.py` programs of the v2 `rsi` and `inter_transfer` tasks. All 12 are ARC-AGI-1 Train tasks, which `solvers.py` covers.
  - **How:** both programs run on shared random ARC-Mini-style probe inputs. No ARC episode is generated or read.
  - **Exclusion:** a family whose outputs agree with any such solver on ≥ 50% of probe inputs is excluded or redesigned.
- **ARC-AGI-2 (sealed).** Nothing is executed and no ARC-AGI-2 generator code is read. The tag-level overlap is reported. The v3 DSL and families are designed without consulting ARC-AGI-2 tasks.
- **Disclosure (decision D2).** arc-dsl's primitive vocabulary was designed from the ARC-AGI-1 **training** set, the same source as our Stage 2 tasks. Primitives are generic, and the behavioural exclusion removes task-equivalent families, but the vocabulary is a prior informed by ARC-AGI-1 training tasks.
  - **Alternative:** build primitives only from ARC-TGI ARC-Mini plus COGITAO.
  - **Cost:** less coverage of the L3–L5 needs.

## 6. Backbone

### 6.1 Starting point and evidence

Our looped Transformer (`srsi_model/model.py`):
- weight-shared blocks;
- input re-injected every loop;
- a readout at any loop;
- 2D sinusoidal positions up to 30 × 30;
- a canvas output.

It belongs to the recursive small-network family. The ARC literature (`TASK9_LITERATURE.md` §2) shows:
- this family can reach strong ARC-AGI-1 performance at 7–27M parameters;
- refinement and deep supervision matter more than hierarchy (ARC Prize HRM analysis; TRM);
- 2D and object positions matter (ViTARC);
- per-task adaptation is a large share of performance (TTT, VARC, CompressARC);
- puzzle-identity embeddings create memorisation dependence (arXiv:2512.11847).

### 6.2 Proposed configuration (each item needs approval)

| item | current | proposal | evidence |
|---|---|---|---|
| capacity | 409k (d 128, 2 blocks) | Profile {2M, 4M, 8M} on v3 base-partition sizes (≤ 10 × 10, 3–4 demonstrations: about 800 tokens), with per-loop checkpointing on the M5. Choose the **smallest** that meets the V1 execution gate at plateau (§7), then freeze it. | TRM 7M, VARC about 18M, HRM 27M. M5 memory: Tasks 2 and 2B. |
| refinement | h carried across loops; input re-injected | add **answer re-injection**: embed the current predicted canvas, add it to the loop input (TRM's y), with deep supervision at every refinement step | TRM; the HRM analysis (outer loop and deep supervision) |
| positions | 2D sinusoidal | plus optional **object positional encoding** from a deterministic segmentation of the *input* grids (input-derived, not privileged) | ViTARC |
| identity | none | **never** add a puzzle, task or family embedding | standing rule; arXiv:2512.11847 |
| augmentation | none in pretraining | D4 and colour-permutation augmentation applied identically to demonstrations and query (standard ARC practice); recorded per batch | TTT, VARC, ARChitects |
| adaptation interface | LoRA sessions, `AdaptableLinear` | unchanged. This is where conventional per-task adaptation (TTT-style references) and the learning mechanism act. | TTT; Task 7/8 interfaces |

### 6.3 Honest base (9A §3)

- **Plateau.** The base is trained on the v3 **base** partition to the plateau criterion, with deep supervision across loops and refinement steps (the generic efficiency objective) and augmentations.
- **Control.** A continued-pretraining control gets 2× compute.
- **Capacity rule.** Capacity is chosen by the execution gate, not by headroom.
- **No handicaps:** no withheld families beyond the preregistered held-out structure, no truncated training, no removed coverage.
- **No adaptation in the base.** The base is evaluated with and without conventional per-task adaptation (TTT-style), and both are reported as initial competence.

## 7. Partitions (fixed by rule before any training)

| partition | content | role |
|---|---|---|
| **base** | all L1; L2 training pairs; L3 at small k and distance; L4 training combinations; L5 legend and exemplar families at the simplest settings | honest-base pretraining |
| **metatrain** | **different families** from base (as in v2): L2 to L4 combinations disjoint from base, plus L3 at intermediate k | initial learning-mechanism training (Stage 1d). Never used for base training. |
| **devval** | further disjoint families | development decisions |
| **lifetime-mini** | held-out L2 compositions, L3 at large k and distance, held-out L4 combinations, L5 parameter-panel and rule-of-rules families; DAG, reverse-DAG and interleaved orders | Stage 1e ARC-Mini persistent-improvement pilot, before ARC-AGI-1 |
| **test (sealed)** | test_comp (held-out compositions), test_depth (larger k and distance), test_cond (held-out predicate × branch), test_hoa (one held-out L5 family), test_size (11–15) | final reporting only; single unsealing |

**Hold-out rule.** A structure may be held out only if every prerequisite it needs (§3.6) is trained in base, and each prerequisite is used by at least one other base family. Held-out structure is therefore reachable by composing competences the base has. That is the definition of an *unfamiliar combination*, and it does not deprive the base of any abstraction.

**Validity gates** (before admissibility):
- **V1 execution:** base L1 ≥ 0.95 complete-group accuracy; base L2 training pairs ≥ 0.9.
- **V2 trivial heuristics:** each ≤ 0.2 exact.
- **V3 coverage:** the coverage matrix is satisfied.
- **V4 identifiability:** 100% of episodes are identifiable within the family hypothesis space.

## 8. Measuring successive computational improvements

Measurement follows `TASK9A_DESIGN.md` (revision 2), applied to ARC-Mini:
- the four quantities;
- references R-cont, R-gen, R-TTT, R-CompressARC-style, R-edit, R-dense, R-full;
- the successive ladder (free / orthogonal / scale increments);
- capture ratios, including the **fixed-global-modification** capture κ_G;
- enablement factorials on the §3.6 pairs;
- memorisation controls;
- admissibility gates A1–A9.

**ARC-Mini-specific computational metrics, per level:**
- correctness at a loop budget;
- T_dep at the common target;
- β against k, distance and composition depth (L2/L3);
- refinement steps to a stable answer;
- adaptation FLOPs per task.

**What counts as successive improvement.** Successive computational improvements are claimed only as increments that are **non-parallel** and **certifiable**, and that move **different** level or family sets. A DAG-consistent order is supporting evidence, not required.

## 9. The three-stage programme (preserved)

| stage | data | what happens | key gates |
|---|---|---|---|
| **1a** | v3 build | DSL wrapper, families, audits (§5), partitions, sealing | V2–V4; leak checks |
| **1b** | v3 base | honest-base pretraining (§6.3) | V1; plateau; continued-pretraining control |
| **1c** | v3 lifetime-mini and devval | **admissibility** (9A A1–A9): is there successive headroom, and not one global fix? | A1–A9. On failure, stop and report; no weakening. |
| **1d** | v3 metatrain | initial **learning-mechanism** training: the generator (proposer) and the verifier, with PSV integration. The mechanism never sees programs. Trained on base-model states **and** on states along conventional-reference ladders (so proposals are conditioned on the current weights), only if 9A attribution justifies it. | Mechanism-headroom curves (9A D7); transplant baseline |
| **1e** | v3 lifetime-mini | persistent PSV lifetimes on ARC-Mini (the Task 8 machinery): do commits continue past two, with non-parallel increments? | Must show ≥ 3 certified, non-parallel commits before Stage 2 is proposed. |
| **2** | v2 `rsi` (ARC-AGI-1) | autonomous persistent improvement with PSV. Recursion levels L1+ only after L0 meets its criteria (Task 8 design §5). The unit-supply decision (Task 8 report §9.2) is needed. | Task 8 protected core; lifetime FWER 0.05 |
| **3** | v2 `final_transfer` (ARC-AGI-2, sealed) | **Fresh reasoning model θ′:** the same honest Stage 1b pipeline with a new seed, never exposed to Stage 2. Transplant φ_final against φ_initial (and conventional references) onto θ′. A single unsealing. | Transplant contrast with CI > 0 on fresh lifetimes; Task 8 design §7.2 |

## 10. Next-step plan and budget (for review; nothing runs until approved)

| step | content | estimate |
|---|---|---|
| 1a implementation (CPU) | arc-dsl and COGITAO wrappers; about 40 families across L1–L5 with structural slots; identifiability and shortcut audits; behavioural leak exclusion; partitions; privileged storage; tests (including the no-privileged-tensor test) | about 20 CPU-min |
| backbone profiling (GPU) | 3 capacities × with / without answer re-injection; memory and swap; s/step | about 10 GPU-min |
| 1b honest base (GPU) | plateau-criterion training. **Hard cap 120 GPU-min.** V1 at stop; continued-pretraining control in 1c. | ≤ 120 GPU-min |
| 1c admissibility (GPU) | 9A references and ladder on 2 predicted-unlocking pairs and 1 control; κ_G; memorisation controls | about 60 GPU-min |
| **total, then stop for review** | | **about 190 GPU-min, about 20 CPU-min** |

## 11. Decisions for the reviewer

| id | decision | default in this design |
|---|---|---|
| D1 | program-derived auxiliary targets in base pretraining only (never input, never in autonomous learning) | **off** (with an on-arm as a control, if enabled) |
| D2 | arc-dsl primitives (a prior informed by ARC-AGI-1 training tasks, behind a behavioural exclusion), or ARC-TGI ARC-Mini plus COGITAO primitives only | arc-dsl, with exclusion and disclosure |
| D3 | new dataset version `srsi-arcmini-v3`; v2 frozen and kept for Stages 2–3 | yes |
| D4 | backbone additions: capacity profile, answer re-injection, object PE, augmentation | profile all; adopt by the V1 rule |
| D5 | Stage 2 certification unit supply (Task 8 report §9.2) | DEFER until decided |

## 12. Risks

1. **The honest base may already solve held-out compositions,** or show shortcut-level β. That is a finding, and the environment then fails A2–A4. Composition failure is the common outcome in the literature (COGITAO), so outright saturation is less likely than in flood fill.
2. **It may not be learnable on the M5 at 2–8M parameters within the cap.** V1 then stops the stage; the budget is not extended.
3. **Induction may fail on held-out combinations** as on unfamiliar rules (5G/5H). Composition of familiar abstractions differs from new primitives, and Compositional-ARC shows small models can learn it with meta-learning for compositionality. That is not demonstrated for our backbone.
4. **arc-dsl prior (D2).** Disclosed; the alternative is available.
5. **ARC-Mini to ARC-AGI-1 transfer is not implied.** Stage 1e is the bridge test.
