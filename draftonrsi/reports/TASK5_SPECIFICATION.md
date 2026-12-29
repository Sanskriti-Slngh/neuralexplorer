# Task 5: formal specification of the revised RSI training environment

Status: **draft for review**. Nothing here is implemented, generated or trained. All earlier experiments, data and results (dataset v2, Tasks 1–4A, the training audit) are preserved unchanged. ARC-AGI-1 and ARC-AGI-2 evaluation targets are not used.

Conventions:
- **MUST** marks a requirement the implementation will be tested against.
- **[measured]** marks numbers taken from earlier runs on this machine; **[extrapolated]** marks estimates.
- "Loop" means one application of the shared two-block reasoning step. Nothing in this document assumes that one loop corresponds to one symbolic operation.

---

## 0. Why the environment changes

The training audit found that the v2 ARC-Mini data mostly tests **family recognition**:
- 21 of the 36 selected generators are solvable from family identity plus the query.
- Only 3 require pairing demonstration inputs with their outputs.
- Difficulty grows only with grid size.
- No task is built by composing reusable operations.

The backbone learned exactly that shortcut: shuffling demo pairings had no effect (Task 3), and it could not follow a changed rule. The revised environment removes the shortcut by construction, and adds controlled axes for composition and for computational abstraction.

The project is **not** reduced to learning mathematical shortcuts. Algebraic shortcuts are one of three abstraction categories (§5), and abstraction is one of five capacities to be measured (§1).

---

## 1. Scientific objective: five capacities, each with its own measurement

| # | capacity | operational definition | where it is measured | primary metric |
|---|---|---|---|---|
| 1 | **Acquiring knowledge** | after training, the backbone executes operations it was trained on, for new inputs | Level 1, IID dev and eval | exact episode accuracy per primitive |
| 2 | **Inferring unfamiliar rules** | it selects the rule *implied by the demonstrations* when the query alone does not determine it | Level 2 contrastive groups; held-out parameters | contrastive *group* accuracy (every member correct); demonstration-sensitivity diagnostics |
| 3 | **Reusing learned operations** | it solves unseen combinations of trained primitives | Level 3 held-out compositions | exact accuracy on unseen vs seen compositions at matched semantic depth |
| 4 | **Discovering efficient strategies** | its accuracy and its *computation* scale with the task's intrinsic difficulty, not with the naive procedure's cost | Level 4 abstraction families (§5) | accuracy-vs-difficulty and compute-vs-difficulty curves, extrapolation beyond the training range |
| 5 | **Improving the learning mechanism** | a later generator version learns *new* unfamiliar families faster on a *fresh* backbone | generator phase (§10) | area under the learning curve on fresh family streams, fresh backbone copies |

**Separations:**
- Capacities 1–4 are properties of the backbone (with or without adaptation). Capacity 5 is a property of the generator, measured on fresh, identical backbone copies (§10.5).
- Capacity 2 needs **demonstration dependence plus correct use**. Dependence alone, such as accuracy falling when demos are removed, is necessary but not sufficient (Task 3 lesson).

---

## 2. Grid conventions

- **Representation:** ARC representation is retained. Cells take values 0–9 in the ARC palette, and 0 is background. Pilot grids are 1–10 per side (canvas 10, matching the current backbone). Later stages go up to 30 per side, which the positional encoding already supports.
- **Objects:** maximal 4-connected components of equal non-zero colour. The **bounding box** of a grid is that of its non-zero cells.
- **Inputs:** grids are non-square with probability 0.5, so that operations changing dimensions are visible in output shapes (§6.6).

---

## 3. Minimal operation vocabulary V₁ (exact semantics)

Notation: grid `G` with H rows and W columns, cell `G[r, c]` (r down, c right, 0-indexed).

**Group D4 (whole-grid symmetries; all invertible):**

| op | definition | output size |
|---|---|---|
| `ROT90` | `O[r, c] = G[H−1−c, r]` (clockwise) | W × H |
| `FLIPH` | `O[r, c] = G[r, W−1−c]` (left–right mirror) | H × W |
| `FLIPV` | `O[r, c] = G[H−1−r, c]` (up–down mirror) | H × W |
| `TRANSP` | `O[r, c] = G[c, r]` | W × H |

**Translation and propagation:**

| op | definition | output size |
|---|---|---|
| `SHIFT(d)` | d ∈ {up, down, left, right}. Move every cell one step; cells leaving the grid are discarded; vacated cells become 0. Not invertible. | H × W |
| `GRAVITY(d)` | Every non-zero cell moves in direction d until blocked by the border or another non-zero cell. Processed in order of nearest-to-border first, which makes it deterministic. Idempotent. | H × W |

**Colour:**

| op | definition | output size |
|---|---|---|
| `RECOL(a→b)` | a, b ∈ 1–9, a ≠ b: every a-cell becomes b. The parameters must be demonstrated (§6.5). | H × W |
| `SWAP(a↔b)` | a, b ∈ 1–9: exchange colours a and b. An involution. | H × W |

**Objects:**

| op | definition | output size |
|---|---|---|
| `KEEP(p)` | Keep the objects satisfying predicate p; all other cells become 0. p ∈ {`largest`, `smallest`, `colour=c`}. Undefined on ties for `largest`/`smallest`, so the episode is rejected. | H × W |
| `CROP` | Crop to the bounding box of non-zero cells. Undefined if there are none. | bbox |

**Copying:**

| op | definition | output size |
|---|---|---|
| `TILE(nx, ny)` | (nx, ny) ∈ {(2, 1), (1, 2), (2, 2)}: repeat the grid nx times horizontally and ny times vertically. Allowed only if the result is ≤ 10 × 10 in the pilot. | ny·H × nx·W |
| `MIRCAT(axis)` | axis ∈ {h, v}: concatenate G with its mirror (`[G, FLIPH G]` or `[G; FLIPV G]`). | H × 2W or 2H × W |

**Counting:**

| op | definition | output size |
|---|---|---|
| `COUNT` | Output a 1 × n row of colour 1, where n = number of objects. Defined for 1 ≤ n ≤ 10. Also used as the visual count format in Level 4 (§6.7). | 1 × n |

**Size and design notes:**
- **Size:** 13 operation types, 4 + 4 + 72 + 36 + 11 + 1 + 3 + 2 + 1 = **134 parameterised primitives**.
- **Kept small on purpose:**
  - D4 is generated by `ROT90` and `FLIPH`, but `FLIPV` and `TRANSP` are included so that common reflections have depth 1.
  - Depth is always measured relative to V₁ (§4.3), so including them is a definitional choice, not a confound.
- **Held-out primitive:** `TRANSP` is designated a **held-out primitive** (§8.4). It is never in backbone training, and appears only in rule-inference evaluation.

---

## 4. Programs, enumeration and canonicalisation

### 4.1 Programs

A program is a straight-line composition `p = o_k ∘ … ∘ o_1` of parameterised primitives, applied right to left. Level 4 adds three constructs, defined in §5:
- the **power construct** `REPEAT(p, k)` = p^k, with k read from the input (§6.7);
- **conditionals** `IF(test, p, q)`;
- **goal-directed outputs**.

A program is **defined on G** if every step is defined.

### 4.2 Canonicalisation (equivalence classes)

Two programs are **equivalent** if they produce identical outputs on every grid in their common domain. Equivalence is established in two layers:
1. **Exact algebra where known.**
   - D4 elements reduce to one of 8 group elements, using the multiplication table.
   - Colour operations reduce to a colour permutation or map on {1–9}, by composing maps.
   - `GRAVITY(d)∘GRAVITY(d) = GRAVITY(d)`.
   - `SWAP(a↔b)` is self-inverse.
   - `CROP` is idempotent.
2. **Behavioural hashing for everything else.**
   - Each program is evaluated on a fixed **probe set** of 512 grids: random sizes 1–10, non-square, 0–6 objects of mixed colours, including sparse, dense, single-cell, empty-row and symmetric cases.
   - The signature is the tuple of outputs, with a sentinel value where the program is undefined.
   - Programs with equal signatures form a class.

The **canonical form** of a class is its shortest member, with ties broken lexicographically on the op-name order of §3.

**False-equivalence check (MUST):** for every class merged by hashing that is not covered by exact algebra, 4,096 fresh random grids are tested. A mismatch splits the class and is logged. A unit test asserts that the D4 table and the colour algebra agree with hashing.

### 4.3 Semantic depth

**depth(p)** = the length of the canonical (shortest) member of p's class within V₁. Examples:
- `ROT90∘ROT90∘ROT90∘ROT90 ≡ id` has depth 0, and identity is never used as a task.
- `ROT90∘ROT90` has depth 2, but it equals `FLIPH∘FLIPV`, which also has depth 2.
- `RECOL(a→b)∘RECOL(b→c) ≡ RECOL(a→c)` only if no b-cells existed beforehand. In general the two differ, and hashing decides.

All difficulty statements about composition use semantic depth. The generating program's syntactic length is recorded but never used as a difficulty label.

### 4.4 Bounded enumeration

- **Π_D:** the set of canonical classes of depth ≤ D.
- **Parameter handling:** parameters are not enumerated blindly. Colour parameters are restricted to colours present in the demonstrations; `KEEP(colour=c)` is restricted to colours present; `TILE` and `MIRCAT` to size-feasible values. This prunes Π_D per episode.
- **Depths:** D = 2 for Levels 1–2, and D = 3 for Level 3 episodes of depth ≤ 3.
- **Depth-4 episodes:** these are checked against Π₃ plus 20,000 sampled depth-4 classes. They are marked `identifiability = partial` and kept out of evaluation sets until a full check is affordable (§12).

---

## 5. Task categories and levels

| level | content | capacity |
|---|---|---|
| **1** | single primitive; the operation varies across episodes and is never revealed | 1 |
| **2** | contrastive groups of single primitives or short programs | 2 |
| **3** | compositions of semantic depth 2–4, with held-out combinations | 3 |
| **4** | abstraction families, in three categories | 4 |

Every Level 4 family below specifies its naive strategy, a possible efficient strategy, its difficulty axis and the evidence that would show improvement.

**Evidence is behavioural, and loops are not operations.** Computation is measured as **loops-to-correct** (the first loop with a stably correct answer, §9.6), as the **learned-halting stop loop** at a fixed accuracy, and as **measured latency**. A "naive" profile means compute that grows with the naive procedure's cost. An "efficient" profile means compute that grows with the intrinsic difficulty, or stays flat. No claim requires a fixed mapping from loops to symbolic steps; only the **scaling shape** across a controlled difficulty axis is compared. Mechanistic probes, such as a linear probe for `k mod 4` in hidden states, are supporting evidence only.

### 5.1 Algebraic abstraction

| family | task (output = …) | naive strategy | efficient strategy | difficulty axis | evidence of improvement |
|---|---|---|---|---|---|
| **A1 repeated D4 power** | `g^k(G)`, with g a D4 element fixed per episode (shown by demos) and k shown in the count panel | apply g k times | k mod order(g), where order ∈ {1, 2, 4}; for example `(FLIPH∘ROT90)^k` has order 2 | k (train 1–8; evaluation 9–16, 17–64 and 65–255) | accuracy flat across k, including k far beyond the 16-loop budget; loops-to-correct flat in k rather than growing; order-2 elements cheaper than order-4 ones |
| **A2 colour-permutation power** | `σ^k(G)`, with σ a colour permutation implied by the demos (cycle lengths 2–5) and k from the panel | apply σ k times | k mod (cycle length) per cycle | k and the cycle structure | same as A1; additionally, accuracy should depend on lcm(cycle lengths), not on k |
| **A3 periodic extension** | the input shows a periodic pattern with period q along a row; the output is that row extended to length L (with the dimensions changing) | copy cell by cell | index mod q | L and q | compute independent of L at fixed q; extrapolation to L beyond the training range |
| **A4 propagation distance** | a ray or flood from seed cells, stopping at obstacles; the output is the filled grid | step-by-step propagation (cost grows with distance) | direct placement by computing the stop position | distance to the obstacle; number of seeds | loops-to-correct vs distance: slope ≈ 0 for direct placement, positive for stepwise. Reported as a measurement, not a requirement: either profile is informative. |

**Example (A1):**
- Input: a 3 × 4 grid with a count panel showing k = 6 (§6.7).
- Demos: g = `ROT90` with k = 1, 2, 3 and 5.
- Query: k = 6, so the answer is `ROT90²` = rotate by 180°.
- An evaluation item uses k = 101, so the answer is `ROT90¹`.

### 5.2 Compositional abstraction

| family | task | naive strategy | efficient strategy | difficulty axis | evidence |
|---|---|---|---|---|---|
| **C1 unseen combinations** | apply `o₂∘o₁`, where (o₁, o₂) was never seen together in training | memorise composites as units (fails on unseen pairs) | apply learned primitives in sequence | semantic depth 2–4; novelty (pair → triple → unseen parameter values) | unseen-combination accuracy relative to seen at matched depth (ratio → 1); in adaptation, fewer examples to learn a new combination |
| **C2 parameter recombination** | `RECOL(a→b)` / `SWAP` / `KEEP(colour=c)` with held-out colour pairs; `TILE` with a held-out (nx, ny) | colour-specific memorisation | parameter read from the demonstrations | number of held-out parameters per program | held-out-parameter accuracy relative to seen-parameter accuracy |
| **C3 redundancy-invariant cost** | programs whose generator contains cancelling parts (for example `ROT90∘X∘ROT270` with X commuting) have a lower semantic depth than their syntactic length | – (the model only sees input and output) | compute tracks *semantic* depth | semantic depth at matched syntactic length (and vice versa) | loops-to-correct depends on semantic depth only. This tests that difficulty labels are semantic and measures compute scaling with true complexity. |

**Example (C1):** the training set contains `ROT90∘RECOL(·)` and `KEEP(largest)∘FLIPH`. The evaluation set contains `RECOL(·)∘KEEP(largest)`: two trained primitives, a pair never seen together.

### 5.3 Strategic abstraction

The output is the result of the **shortest sequence of allowed moves** that achieves a goal, where the goal is implied by the demonstrations. The model only sees the final grid.

| family | task | naive strategy | efficient strategy | difficulty axis | evidence |
|---|---|---|---|---|---|
| **S1 orientation normalisation** | one marker cell (unique colour) indicates a corner; output = the D4 element that brings the marker to the top-left, applied to the grid | try all 8 orientations and check each | read the marker position and apply the corresponding element directly | grid size; distractors; non-square grids (only some elements are feasible) | compute flat across which of the 8 elements is required; no extra compute for elements of higher depth |
| **S2 shortest path** | two marker cells and obstacles; output = the grid with the shortest 4-connected path drawn. Episodes are kept only if the shortest path is unique (rejected otherwise). | breadth-first search, cost grows with the number of cells explored | straight or L-shaped construction when unobstructed; search only when needed | Manhattan distance; obstacle density; detour length | compute should depend on *detour* complexity (obstructed vs unobstructed at equal distance) rather than distance alone |
| **S3 minimal-move placement** | an object and a target marker; allowed moves are `SHIFT(d)`; the output places the object at the target via the minimal number of moves, with obstacles blocking | simulate moves one by one | compute the displacement and place the object directly | displacement; obstacles | loops-to-correct vs displacement (as in A4), plus correctness when obstacles force a choice |

Two design rules apply to strategic families:
- **Unique answers:** the goal-reaching answer must be unique (unique shortest solution), or the episode is rejected.
- **Distinct goals:** the demos must show at least two different goal instances.

**Example (S2):** on a 9 × 9 grid with markers at (1, 1) and (7, 6) and an obstacle wall at column 4 with a single gap at row 6, the output is the unique shortest path through the gap, drawn in colour 3.

**Strategic abstraction is not only shortcutting.** The efficient strategy involves *choosing* a sequence (which moves, in which order) rather than collapsing a repetition. This is the category closest to ARC-AGI's open-ended problems.

---

## 6. Dataset construction rules

### 6.1 Rule-independent input sampling (MUST)

- **Fixed input distributions:** each level has a fixed family of input distributions D_in(size, number of objects, density, palette) whose parameters are sampled **independently of the program**.
- **Program-specific constraints only reject:** a constraint such as "`KEEP(largest)` needs a unique largest object" is applied by **rejection** after sampling, never by changing the sampler. Rejection rates per program are logged.
- **Audit:** a classifier trained on **demo inputs only** (features: sizes, colour histograms, object statistics) must predict the program class at chance, within a 95% CI, on dev data. If it doesn't, the sampler is revised before training.

### 6.2 Episodes

Each episode has 3–5 demonstrations and 1 query (2 queries in 10% of episodes). The episode's program is privileged metadata and never model-visible, as in v2 (opaque uids, separate privileged files).

### 6.3 Identifiability and ambiguity rejection (MUST)

For an episode with generating program p and enumeration bound D:
1. Compute C = {q ∈ Π_D : q(x_i) = y_i for all demonstrations}.
2. **Accept** only if every q ∈ C yields the same query output, and depth(p) = min over q ∈ C of depth(q), so that no shorter program explains the demos differently.
3. **Reject as ambiguous** if two members of C disagree on the query.
4. **Reject as degenerate** if:
   - the output equals the input for every demo;
   - all demo outputs are identical;
   - the query output equals a demo output (copy shortcut);
   - the query input equals a demo input.

Rejection statistics are reported per program class. Identifiability uses only training-side information and runs experimenter-side; it is not part of the model or of any future verifier.

### 6.4 Contrastive groups (Level 2; MUST)

- **Structure:** a group is 2–4 episodes with **identical query inputs** and **identical demo inputs**. Each episode has a different program p_j, pairwise distinct query outputs, and is itself identifiable. Only the demo *outputs* differ across the group.
- **Effect:** a query-only predictor can get at most one member right, so its group accuracy is 0 by construction.
- **Selection:** candidate program sets are chosen so that each set is individually distinguishable on the shared demo inputs. For example {`ROT90`, `FLIPH`, `TRANSP`-free D4 elements}, {`RECOL(a→b)` for different b}, or {`KEEP(largest)`, `KEEP(smallest)`}.
- **Splitting:** groups are kept together in one split.

### 6.5 Parameters must be demonstrated

Every colour parameter used by p on the query must appear in at least one demonstration in the same role. For example, `RECOL(a→b)` requires an a-cell in some demo input, becoming b. Otherwise the episode is rejected.

### 6.6 Variable output dimensions

- **Shape-changing operations:** `ROT90`, `TRANSP` (on non-square inputs), `CROP`, `TILE`, `MIRCAT` and `COUNT` change dimensions. At least 35% of Level 1–3 episodes have output shape ≠ input shape.
- **Shortcut audit:** the trivial size rule "query shape if demos preserve shape, else last demo output shape" must score **≤ 60%** dimension accuracy on dev. In v2 it scored 100%.

### 6.7 Count encoding without length confounds (Level 4)

k is shown in a **fixed-size count panel** appended above the grid with a divider row of colour 5, so the token count does not depend on k. Two encodings, one per sub-family, never mixed within an episode:
- **E-unary (k ≤ 9):** a 1 × 9 panel with k cells of colour 1 and 9 − k cells of 0. The length is constant, and only the content varies.
- **E-positional (k ≤ 255):** a 1 × 4 panel of base-6 digits, encoded as colours 1–6 (0 for leading zeros). The base is chosen so that `k mod 4` and `k mod 3` are **not** readable from one digit, so the mod computation is real work. Digit semantics are taught in Level 1 by an auxiliary `DECODE` family (panel → 1 × n bar for n ≤ 10), which is excluded from Level 4 evaluation.

**Confound control:** at evaluation, extrapolated k values (17–255) use the same panel size as training. Accuracy is reported per k-bin and per **k mod order(g)**, separating the residue from magnitude.

---

## 7. Composition depth design (Level 3)

- **Depths:** 2, 3 and 4 (semantic), stratified to equal counts per depth in every split.
- **Primitive coverage:** each training primitive appears at each depth and position with roughly equal frequency.
- **Held-out composition sets are defined on canonical programs:**
  - H-pair: 15% of primitive *pairs*, never adjacent in training;
  - H-triple: 10% of depth-3 canonical classes;
  - H-depth4: all depth-4 programs containing a held-out pair.
- **Dev vs eval:** held-out pools for **dev** and **eval** are disjoint, so selecting on dev never touches the evaluation compositions.

---

## 8. Splits

### 8.1 Streams

| stream | definition | use |
|---|---|---|
| **train** | online generation from seeded generator streams, excluding all held-out items (canonical-program hash, plus hashes of (demo set, query)) | backbone training |
| **dev-id** | fixed, in-distribution | checkpoint selection, competence gates |
| **dev-ho** | fixed: held-out parameters, compositions and the dev share of Level 4 extrapolation | diagnostics and gates only |
| **eval-id**, **eval-ho** | sealed, single-use, out-of-process evaluator, unseal phrase; disjoint from dev at the canonical-program and query-hash level | final preregistered evaluation |
| **family streams** | for the generator phase (§10): fit, dev, eval families and successive recursive-evaluation stream sets | generator meta-training and evaluation |

### 8.2 Single-use enforcement

- **Access ledger:** every scoring call on an eval set is recorded in a new append-only ledger (dataset version, split, checkpoint hash, preregistration id). A second scoring of the same eval set with a different checkpoint is refused unless a new preregistration is filed.
- **Dev re-use:** dev sets may be scored repeatedly, but their use count is reported. Reusing instval in Tasks 2B–4A is the failure mode being prevented.

### 8.3 Held-out dimensions

| held-out dimension | content | dev share | eval share |
|---|---|---|---|
| parameters | 20% of (a, b) colour pairs for `RECOL` / `SWAP`; `KEEP(colour=c)` for 2 colours; `TILE (1, 2)` | disjoint halves | disjoint halves |
| compositions | H-pair, H-triple, H-depth4 (§7) | disjoint halves | disjoint halves |
| operations | `TRANSP` never trained (rule-inference test, Level 2 and 3) | – | eval only |
| Level 4 extrapolation | k > 8 (A1, A2), L beyond training (A3), larger distances (A4, S3) | k 9–16 | k 17–255 |
| task families (generator phase) | A2, S2 and C3 reserved entirely from backbone training | – | generator eval families |

### 8.4 Contamination controls

- **No duplicates** across streams, by canonical program plus query hash and by full episode hash.
- **Contrastive groups** never split across streams.
- **No use of v2 data:** the v2 dataset and its result artefacts stay frozen and are not mixed in.

---

## 9. Backbone training protocol

The architecture is unchanged: the 409k-parameter looped Transformer (d = 128, 4 heads, FFN 512, 2 shared blocks, 16 loops, canvas 10, AdaptableLinear hooks). Training starts from scratch, with no v1 or v2 checkpoint.

### 9.1 Randomised length-bucket sampling (MUST)

- **Buckets:** each training shard is sorted into 8 token-length buckets (quantiles).
- **Per epoch (or per shard for online streams):** shuffle within each bucket, pack batches within buckets up to the token budget (8,192), and shuffle the global batch order.
- **Test:** batch membership must differ across epochs; the expected overlap of co-batched pairs is reported.

### 9.2 Per-example loss normalisation (MUST)

- **Per example:** ℓ = mean over that example's target cells of CE(cell) + λ_s · ½ (CE(height) + CE(width)), with λ_s = 1.
- **Batch loss:** the mean of ℓ over examples, so every example has equal weight regardless of output size.
- **Queries:** an episode with 2 queries contributes 2 examples with weight ½ each, so every episode has equal weight.

### 9.3 Balanced depth supervision (MUST)

- **Sampling:** for each batch, sample a target depth d ~ Uniform{1, …, 16}, run d loops and supervise at loop d only. The expected supervision frequency is then equal per depth, and the mean compute is 8.5 loops per step instead of 16.
- **Equal effective weight:** per-depth losses differ in scale (early loops are worse), so the loss at depth d is divided by an exponential moving average m_d of recent depth-d losses. Each depth then contributes a comparable gradient magnitude.
- **Reporting:** realised supervision counts, effective weights Σ(1/m_d) and per-depth gradient norms are logged. A unit test checks the uniform sampling and normalisation.
- **Ablation, reported but not the default:** the v2 depth-weighted multi-read-out (weights ∝ d).

### 9.4 Curriculum and competence gates (dev only)

- **Stages:** training proceeds L1 → L1 + L2 → L1–3 → L1–4. Each later stage keeps ≥ 25% replay of earlier levels.
- **Thresholds are preregistered,** checked on dev-id or dev-ho every 10 minutes of training, and passed when they hold on two consecutive checks.

| gate | requirement |
|---|---|
| G1 (enter L2) | L1 dev-id exact ≥ 0.70 overall and ≥ 0.40 for every primitive; removed-demo accuracy ≤ 0.05; dimension accuracy ≥ 0.90 |
| G2 (enter L3) | L2 contrastive group accuracy ≥ 0.50; shuffled-pairing accuracy ≤ 0.5 × original; held-out-parameter exact ≥ 0.5 × seen-parameter exact |
| G3 (enter L4) | L3 dev-id exact ≥ 0.40 at depth 2 and ≥ 0.20 at depth 3; dev-ho composition ratio reported (no threshold) |

A gate failure stops the stage after a preregistered budget. It is a reported outcome, not a cue to tune on eval.

### 9.5 Standard demonstration-sensitivity diagnostics (every dev evaluation)

| diagnostic | construction | expected if rules are inferred |
|---|---|---|
| original | – | – |
| removed demos | no demonstrations | ≈ chance, given the variable rule |
| shuffled pairings | demo outputs deranged across demo inputs | a large drop (it was 0 in v2) |
| contrastive swap | the demos of another group member with the same query | the *other* member's answer |
| program swap | demos of a different program, same query | that program's answer, not the original |
| counterfactual colour rule | Task 3 cf_output on L1 `RECOL` / `SWAP` | the new-rule answer |

### 9.6 Metrics

Metrics are reported per level, primitive, depth, family and k-bin, at every loop 1–16, using the `srsi_data/metrics.py` definitions:
- exact (per episode and per query) and dimension accuracy;
- cell accuracy (per example, predicted dimensions) and exact accuracy with true dimensions;
- loops-to-correct (first stable correct loop) and learned-halting compute.

**Exact accuracy and reasoning efficiency are never inferred from cell accuracy.** Cell accuracy is a secondary diagnostic only.

### 9.7 Stopping and selection

- **Stopping:** training ends at the budget, or earlier if dev exact accuracy (EMA) changes by less than 0.5 points over 30 minutes while gates remain unmet. The latter is recorded as "plateau".
- **Selection:** checkpoints are chosen on dev only. Eval sets are scored once, through the evaluator, under a preregistration.

---

## 10. Future generator training (specified now, implemented later)

### 10.1 Learning trajectories

A trajectory is a sequence of K experiences (K ≤ 16) on one unfamiliar rule or family. For each t = 1, …, K:
1. The model, with its current temporary adapter Δ_t, predicts the experience example.
2. The target is revealed.
3. The generator, given gradient and activation features, emits an update: Δ_{t+1} = Δ_t + u_t (rank r ≤ 4).
4. The model is scored on M trajectory-eval queries: the same rule, fresh instances, never used for gradients. Before step 1, it is scored with Δ_1 = 0.

The trajectory-eval queries are distinct from the generator's meta-training query set. Only the latter supplies meta-gradients.

### 10.2 Metric definitions

| quantity | definition | notes |
|---|---|---|
| **Learning efficiency** | normalised area under the learning curve: AULC = (1/K) Σ_t acc_t (exact, at a fixed inference depth); also steps-to-threshold, the first t with acc_t ≥ τ | reported for exact accuracy; cell AULC only as a secondary diagnostic |
| **Reasoning efficiency** | acc_t versus inference compute: loops and learned-halting stop loop, plus measured latency, at each t | shallow-depth loss is a training proxy and **not** latency |
| **Retention** | exact accuracy on a fixed prior-skill panel (L1–L3 dev-id items), (a) with the temporary adapter active and (b) after removing it, plus (c) with persistent updates active (§10.3) | (b) must equal the base model exactly (tested) |
| **Recursive improvement** | for generator versions g and g+1: ΔAULC on **fresh** unfamiliar family streams, using **fresh backbone copies** (§10.5) | – |

**Meta-objective (first-order initially):** J = AULC_exact-surrogate − λ_c · compute − λ_r · retention loss. The surrogate is the mean meta-query loss over t. Each term is normalised by a running scale, and the contributions are reported separately.

### 10.3 Persistent updates vs temporary adapters

Two state types, stored separately:
- **Temporary task adapter Δ_task:** created at the start of a trajectory and discarded at its end. It is never written into persistent state.
- **Persistent update Δ_persist:** an explicit, versioned rank-r adapter, or the generator's own parameters θ_g. It changes only through a consolidation step outside the trajectory, which is logged with its source trajectories.

Every evaluation records which state was active: base, base + Δ_task, base + Δ_persist, or base + Δ_persist + Δ_task. A test asserts that removing Δ_task restores the exact prior function.

### 10.4 Recursive improvement protocol (later stage)

- **Versioning:** generator version g+1 is produced from g by a mechanism such as meta-training or self-modification. That mechanism is not specified here.
- **Fresh evaluation streams:** each version is evaluated on a **new** stream of unfamiliar families not used to produce *any* earlier version. These are drawn from the reserved family pools (§8.3) and from parameterised variants of A–S families generated with fresh seeds and held-out parameter ranges.

### 10.5 Fresh identical backbone copies (the knowledge vs mechanism distinction)

Every comparison of learning mechanisms runs on N fresh copies of the same frozen backbone checkpoint (identical hash, Δ_persist = 0). A 2 × 2 design separates the two sources of improvement:

| | generator g₀ (baseline) | generator g_new |
|---|---|---|
| **fresh backbone** (no accumulated knowledge) | reference | **mechanism effect** |
| **backbone + Δ_persist** (accumulated knowledge) | **knowledge effect** | combined |

An improvement counts as an improved *learning mechanism* only if it appears in the fresh-backbone row on families neither version trained on. Accumulated task knowledge appears only in the bottom row.

---

## 11. Compute estimates

### 11.1 Measured on this machine (Apple M5, PyTorch MPS, current backbone) **[measured]**

| quantity | value | source |
|---|---|---|
| Training step, 8,192-token batch, 16 loops, gradient checkpointing | mean 0.668 s (median 0.657); in practice 0.70 s; 18.9 samples/s; 11.8k tokens/s; about 1.1–2.2 GB | Task 2B profile and log |
| Training cost per loop, without checkpointing, 16k tokens | ≈ 0.06 s per loop per step | Task 2 profile |
| Inference, fixed depth, per query | 0.47 / 0.94 / 1.62 / 3.19 / 6.35 ms at 1 / 2 / 4 / 8 / 16 loops (≈ 0.4 ms per loop) | Task 3 latency |
| Validation pass, 1,080 samples, read-outs at 5 depths | 12.9 s | Task 2B profile |
| Adaptation step, 4 examples (LoRA or full), 16 loops | 0.08–0.15 s alone; 0.33–0.38 s inside the evaluation loop | Task 4A |
| ARC-TGI procedural generation (reference) | about 0.13 ms per episode (median) | Task 1 scan |
| Matmul throughput | ≈ 1.9 TFLOPS fp32 | Task 2 check |

### 11.2 Dataset generation and validation, CPU **[extrapolated]**

- **Primitive cost:** a primitive on a ≤ 10 × 10 numpy grid is about 5–20 µs (estimate). The 512-grid probe signatures for canonicalisation, over depth ≤ 3 classes, would take minutes once (cached).
- **Identifiability per episode:** for Π₂ with parameter pruning (about 500–3,000 candidate classes per episode after restricting colours to those present), with early rejection on the first demo, about **5–40 ms**. For Π₃ (Level 3 only), about **0.1–1 s**.
- **Estimate:**

| item | CPU time |
|---|---|
| 200k Level 1–2 training episodes | ≈ 0.3–2.2 CPU-hours |
| 20k Level 3 dev and eval episodes | ≈ 0.6–6 CPU-hours (dominant; parallelisable over 10 cores) |
| Level 4 (analytic answers, small candidate sets) | ≈ minutes |

- **Reducing cost:** online training generation can use the cheaper Π₂ check plus sampled-depth checks. The full checks are reserved for dev and eval.
- **First step:** these numbers must be measured in pilot step P0 (§12) before committing.

### 11.3 Backbone training on the M5 **[extrapolated from measured throughput]**

- **Episode size:** episodes are about 400–700 tokens, similar to v2.
- **Throughput with balanced depth:** mean depth 8.5 instead of 16, and the per-loop cost is roughly linear (measured), so about 1.6–1.8× the samples per hour: **about 110k–120k samples per hour**. At 16 loops it is about 68k per hour (measured 18.9 samples/s).
- **Estimates:**
  - Level 1 competence: 0.2–0.5M samples, about 2–5 hours.
  - Levels 1–3: 1–3M samples, about 9–27 hours.
  - These are highly uncertain. Task 2B reached 26% exact on easier, family-memorisable data after 50k samples.
- **Constraints:** the run must be resumable (it is), on AC power, with the memory checks from earlier tasks.

### 11.4 Backbone training on the TITAN RTX **[extrapolated, unmeasured]**

- **Peak comparison:** 16.3 TFLOPS fp32 peak vs about 1.9 TFLOPS measured on the M5.
- **Realistic range:** at this model size, kernel-launch and Python overheads dominate, so a **2–6×** speed-up over the M5 is a plausible range, not an assumption.
- **Before planning:** measure with a 2-minute profile on the target GPU. This requires interactive login to `mapmaker`, which is currently unavailable to me.

### 11.5 Future generator meta-training **[extrapolated]**

- **Per trajectory step:** about one adaptation forward and backward (0.1–0.4 s, measured scale), M = 8 eval queries (about 0.05 s), the generator forward (small), and first-order meta-backward through the adapted forward (about 2–3× forward). That is **≈ 0.5–1.5 s per step** on the M5.
- **Per trajectory:** K = 8 steps is about 4–12 s, so **≈ 300–900 trajectories per hour**.
- **With retention:** evaluating a prior-skill panel every 4 steps adds about 20%.
- **Scale:** a meaningful pilot (2–5k trajectories) is about 3–15 hours on the M5. Second-order meta-gradients would multiply the memory and time.

---

## 12. Minimal falsification pilot (before any multi-hour run)

**Goal:** falsify the revised approach cheaply. Either the unchanged backbone, trained with the revised protocol, starts inferring rules from demonstrations, or the approach needs rethinking before hours of compute are spent.

**Scope:**
- **Levels:** Level 1 + Level 2 only.
- **Vocabulary subset:** `ROT90`, `FLIPH`, `FLIPV`, `RECOL(a→b)`, `SHIFT(right)`, `CROP`.
- **Grids:** ≤ 8 × 8, with 50% contrastive groups in Level 2.
- **Training:** about 50k samples drawn online.
- **Evaluation:** dev-id (2k episodes) and dev-ho (held-out colour pairs, 1k).
- **No eval-set use.** The pilot is a dev-only experiment.

| step | content | budget |
|---|---|---|
| P0 | implement the V₁ subset, canonicalisation and the identifiability checker; unit tests; generate 5k episodes; measure generation and check throughput, rejection rates and the inputs-only classifier audit (§6.1) | ≤ 15 CPU-minutes |
| P1 | overfit 256 contrastive episodes (sanity check: can the model fit demo-dependent answers at all?) | ≤ 3 GPU-minutes |
| P2 | train from scratch on the M5 with randomised buckets, per-example loss and balanced depth; dev evaluation every 10 minutes with all §9.5 diagnostics | ≤ 50 GPU-minutes |

**Preregistered falsification criteria** (dev only, at the end of P2):

| id | criterion | if it fails |
|---|---|---|
| F1 | L1 dev-id exact ≥ 0.50 overall, and ≥ 0.25 for each of the 6 primitives | the backbone cannot acquire variable operations at this budget, so revisit the training protocol or capacity before scaling |
| F2 | contrastive group accuracy ≥ 0.25. A query-only predictor scores 0 by construction. | rules are not being inferred from demonstrations |
| F3 | shuffled-pairing accuracy ≤ 0.5 × original, and removed-demo accuracy ≤ 0.05 | demonstrations still don't matter in the intended way |
| F4 | held-out colour-pair exact ≥ 0.5 × seen-pair exact | parameters are memorised rather than read |
| F5 | P1 reaches ≥ 0.9 exact on its 256 episodes | an implementation or capacity problem, to fix before P2 |

**Decision:**
- **F1–F4 pass:** proceed to Level 3 and Level 4 pilots, with budgets proposed separately.
- **F2 or F3 fail and F1 passes:** the model executes operations but does not infer them. That is the central risk, and it would be reported as a negative result about the current backbone, before any generator work.
- **F5 fails:** the pipeline is debugged before any interpretation.

---

## 13. Open decisions for the reviewer

1. **Count encoding:** E-positional base-6 digits are unnatural for ARC but avoid length confounds. The alternative, unary only with k ≤ 9, limits extrapolation tests to small k.
2. **Enumeration cost:** depth-3 identifiability may dominate CPU time (§11.2). It could be reduced to sampled checks for training data only.
3. **Balanced depth:** this may hurt final-loop accuracy on deep compositions. Should the v2-style multi-read-out ablation run in the pilot (+15 GPU-minutes) or later?
4. **Hardware:** the M5 is feasible for the pilot. Multi-hour stages would benefit from the TITAN RTX once it is accessible.
5. **Gate thresholds (§9.4, §12):** these are proposals. Please confirm or adjust them before P2, since they are preregistered.

---

## 14. Deliverables of the future implementation (for planning; not produced now)

- **Code:** `srsi_env/ops.py` (V₁ semantics plus unit tests), `canon.py` (algebra, hashing, false-equivalence check), `identify.py` (enumeration, ambiguity rejection), `sample.py` (rule-independent inputs, contrastive groups, count panels), `splits.py` (held-out definitions, hashes, access ledger), `families/` (A1–A4, C1–C3, S1–S3).
- **Dataset card:** every rejection rate, the inputs-only classifier audit, the dimension-shortcut audit and per-split statistics.
- **Training:** a revised trainer (bucket sampler, per-example loss, balanced depth, gates, diagnostics) behind the existing model, and evaluator integration with the access ledger.
