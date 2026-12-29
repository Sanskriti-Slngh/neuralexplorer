# Training and dataset audit (paused before Task 4B)

Date: 2026-12-29.
- **Compute:** CPU only, 21 CPU-s (`runs_audit/cpu_ledger.json`). No training, no GPU.
- **Data:** read only from dataset v2 `base/train` and `metatrain/train`, plus previously stored result files.
- **Not touched:** ARC-AGI-1 and ARC-AGI-2 data.
- **Scope:** no replacement architecture or dataset is proposed.

**Task 4B status.** Task 4B had not started when it was paused: no code, no runs, no checkpoints. HEAD was `c04b4aa` (Task 4A) and the working tree was clean. Nothing was deleted or overwritten.

**Evidence.**
- **Automatic analysis:** `scripts/training_audit.py` → `runs_audit/audit.json`. It reads the pinned upstream generator code (ARC-TGI `a614132f`), regenerates episodes from their seeds (100% match with stored data), and executes each generator's own `transform_input`.
- **Visual examples:** `runs_audit/contact_sheet_base.png`, `runs_audit/contact_sheet_metatrain.png` (per generator: demo 1 in→out, query→target) and `runs_audit/examples/*.png` (full episodes).

## Summary of findings

1. **Each generator is a single fixed rule template.** Only colours and grid sizes vary across episodes; no generator varies the rule's structure.
2. **For 21 of the 36 selected generators, identifying the family and reading the query is enough to produce the answer.**
   - 14 have no varying rule parameter.
   - 7 have only grid-size parameters, which the query's shape reveals.
   - In all 21, demonstrations are needed only to recognise which family the episode belongs to.
   - Only **3 generators require input→output pairing** (conditional colour maps).
   - The backbone solves exactly the first kind and fails the second. Task 3 showed it ignores demo pairing.
3. **Difficulty varies mainly through grid size and the object count that tracks it.** There are no difficulty controls for depth, composition or number of operations.
4. **Compositions are fixed within a generator and not systematic.** Operations recur across generators (rays, diagonals, recolouring), but no generator is built by composing other generators' operations.
5. **Shortcuts exist:**
   - family-identity shortcuts;
   - a trivial output-size rule (100% dimension accuracy);
   - a colour-map heuristic (solves 3 generators);
   - copy-input cell inflation;
   - fixed-size generators;
   - one rule-text/code mismatch.
6. **Training design issues:**
   - **Fixed batch composition:** batches are packed once by length, so the same samples always share a batch.
   - **Cell weighting:** the cell loss is weighted per cell, not per sample, so the two `BmszN4Ff` families together carry about 1% of the cell loss.
   - **Partial training:** the backbone saw 2.2 epochs, cut by the budget and a power loss.
7. **The generator is not implemented.** Only the functional low-rank hook (`AdaptableLinear.set_delta`) and the Task 4A LoRA sessions exist.
8. **Contamination concerns:**
   - **Internal validation:** instval has been reused heavily across Tasks 2B–4A.
   - **Held-out sets:** each held-out set was evaluated twice in full.
   - **Metatrain:** every metatrain family was used for Task 4A evaluation.
   - **Shared primitives:** metatrain and dev families share primitives with base families.

## 1. Transformation rules of every selected generator

The rule column condenses the upstream rule text (`gen.transformation_reasoning_chain`, instantiated on a real episode), checked against the executed code. "Varies" lists the task variables that `transform_input` reads and that take more than one value across the 875 training episodes. "Source" says where those values can be obtained:

| source | meaning |
|---|---|
| **none** | no rule parameter |
| **shape** | grid dimensions, readable from the query |
| **query+role** | colours visible in the query, but which colour plays which role is set per episode and must be read from the demos |
| **demo-out** | values that appear only in demo outputs (no pairing needed) |
| **pairing** | a conditional mapping that requires matching each demo input to its output |

"Fam-only" is the fraction of episodes solved by running the family's own `transform_input` on the query with **another episode's** parameters (60 episodes × 12 alternatives each), i.e. with no use of the episode's demonstrations. The last column is Task 2B held-out exact accuracy at loop 16, read from the stored report.

**Base (24 generators):**

| generator | rule (verified against code) | varies | source | fam-only | 2B exact |
|---|---|---|---|---|---|
| bNToUif2 | rotate 90° clockwise, then recolour the object: colour a → c, colour b → d | 4 colours | **pairing** | 0.01 | 0.00 |
| TKboHv7E | downscale: each 2×2 block → one cell | grid sizes | shape | 0.36 | 0.00 |
| QBfDBScs | recolour the single 2×2 object: colour a → c, colour b → d | 4 colours | **pairing** | 0.02 | 0.01 |
| 4odGuajv | each coloured cell → plus shape, overlap priority rule | – | none | 1.00 | 0.01 |
| fGQvY4EC | diagonal rays from coloured cells until blocked; colours processed in a fixed per-episode order | 3 colours | query+role | 0.02 | 0.00 |
| efuWq63Q | fill a framed interior with concentric squares in a 4-colour order | 4 colours | demo-out | 0.01 | 0.00 |
| BmszN4Ff | per-row majority colour → H×1 column | – | none | 1.00 | 0.27 |
| QyGcGH5Y | recolour each row by its count of filled cells (2 → yellow, 3 → grey, 4 → pink) | – | none | 1.00 | 0.00 |
| BmszN4Ff_1 | main diagonal → H×1 column | grid size | shape | 0.16 | 0.62 |
| XzUjuEvz | fill each row with its majority colour | – | none | 1.00 | 0.26 |
| A9KQWNur | fill every column whose **first-row** cell is colour c (text says "contains a c cell"); a distractor colour is present | 1 colour | query+role | 0.10 | 0.00 |
| EtNkMm8Q | fill the empty 8-neighbours of every c-cell with colour f | c, f, grid size | demo-out (f) | 0.00 | 0.00 |
| NhQ2VK7K | orthogonal rays from coloured cells until blocked, colour order c1 then c2 | 2 colours | query+role | 0.01 | 0.00 |
| NAcaAjFv | fill the main diagonal and super-diagonal with their colours | grid size | shape | 0.17 | 0.00 |
| daCbhyzc | fill n diagonals with a per-episode 8-colour sequence | 8 colours | demo-out | 0.00 | 0.28 |
| 9NqP9sGU | fill each row with its diagonal cell's colour | grid size | shape | 0.17 | 0.99 |
| e5vP8V72 | recolour each column to its first-row colour | – | none | 1.00 | 0.00 |
| WXFqRz6U | extend each coloured cell rightwards until blocked | – | none | 1.00 | 0.59 |
| dTdkTfHe | from each row's first filled cell, fill right until blocked; colour by row parity (2 colours) | 2 colours | query+role | 0.01 | 0.00 |
| cLpAqHMF | fill between the first and last coloured cell in each row | – | none | 1.00 | 0.63 |
| 46doKrgA | rows with more than one colour → strip colour s | 1 colour | demo-out | 0.12 | 0.25 |
| cenVXPA4 | copy each main-diagonal cell to its right-hand neighbour | grid size | shape | 0.16 | 0.52 |
| QfFKb3t2 | empty every cell below the main diagonal | – | none | 1.00 | 0.97 |
| gVmQ7zac | each row's colour → one diagonal cell of a rows×rows output | rows | shape | 0.16 | 0.96 |

**Metatrain (12 generators):**

| generator | rule | varies | source | fam-only |
|---|---|---|---|---|
| 5PJUgdax | append copies of rows 1 and 3 (3 → 5 rows) | – | none | 1.00 |
| W8tGS5zK | repeat the single input row r times | r (output height), width | demo-out (r) | 0.14 |
| Ept4U7XM | cells of colour a or b → colour e | 3 colours | demo-out (e) | 0.01 |
| RCdwdHBG | recolour the right half of the object: colour a → c, colour b → d | 4 colours | **pairing** | 0.04 |
| VUoN2Euv | object colour a → b; empty cells filled by a grid-size-parity colour | 5 values | demo-out | 0.00 |
| YV6g77BS | multi-coloured cells → red if in the top half, pink if in the bottom half | colours, size | query+role | 0.00 |
| P497R3Hy | swap the two rectangles | – | none | 1.00 |
| Q27925pd | shift coloured cells to connect columns | – | none | 1.00 |
| 6gaAGVbc | vertical strips → horizontal strips, left-aligned | grid size | shape | 0.17 |
| f6gsVEQt | insert an empty row and column between every row and column | – | none | 1.00 |
| YP3iGGtt | tile the top-left 2×2 block over the grid | – | none | 1.00 |
| MCvs8GJd | single cells → 2×2 blocks where there is space | – | none | 1.00 |

Most other task variables only shape the inputs (grid dimensions, distractor colours, object counts) and are not read by the rule. They are listed per generator in `audit.json → taskvars`.

## 2. Fixed versus genuinely varying rules

- **Rule structure is fixed** within every generator: the same `transform_input` code path applies. No generator samples among different operations or directions across episodes.
- **Parameters that vary:**
  - colours: 19 generators;
  - grid dimensions: 7 generators;
  - output height: `W8tGS5zK`.
- **No varying parameter (14 of 36):** `4odGuajv`, `BmszN4Ff`, `QyGcGH5Y`, `XzUjuEvz`, `e5vP8V72`, `WXFqRz6U`, `cLpAqHMF`, `QfFKb3t2`, `5PJUgdax`, `P497R3Hy`, `Q27925pd`, `f6gsVEQt`, `YP3iGGtt`, `MCvs8GJd`. Every episode of these families is the same rule.

## 3. Is family identity plus parameters sufficient?

| source class | generators | backbone held-out exact (base families, Task 2B) |
|---|---|---|
| none (family identity alone) | 8 base + 6 metatrain | mean 0.34 (range 0.00–0.97) |
| shape (family + query shape) | 6 + 1 | mean 0.52 (0.00–0.99) |
| query+role (role from demos) | 4 + 1 | 0.00 for all four base families |
| demo-out (value shown in demo outputs) | 4 + 3 | mean 0.13 (0.00–0.28) |
| pairing (input→output correspondence) | 2 + 1 | 0.00 and 0.01 |

**Yes, for 21 of 36 generators.** Knowing the family, plus the query (whose shape fixes any size parameter), determines the answer. The demonstrations matter only for recognising the family, so solving these episodes does not require interpreting demonstration input–output relationships.

**For the other 15, the demonstrations must be read, and only 3 need true pairing.**
- **query+role and demo-out (12 generators):** the needed value or role can be read from demo outputs or from colour co-occurrence, without pairing inputs to outputs.
- **pairing (3 generators: `QBfDBScs`, `bNToUif2`, `RCdwdHBG`):** these genuinely require matching each demo input to its output, because the mapping is conditional on the input colour.

**The backbone fits this picture.** It does best where family identity suffices and fails where parameters must be extracted. It solves none of the pairing families, which matches Task 3's finding that shuffling demo pairings does not change its accuracy. Where it fails on parameter-free families (`4odGuajv`, `QyGcGH5Y`, `e5vP8V72`), the transformation itself is the bottleneck.

## 4. Difficulty escalation beyond grid size

Difficulty varies through native generator parameters only:

| what varies | detail |
|---|---|
| Grid size | 5–10 per side in most generators |
| Fixed size | `efuWq63Q` (9×9, 2 demos), `Ept4U7XM` (4×4, 2 demos), `daCbhyzc` (5–8) |
| Object count | varies in about half the generators, and there it tracks grid size: the correlation of visible cells with query objects is 0.6–0.9 in `TKboHv7E`, `BmszN4Ff`, `XzUjuEvz`, `9NqP9sGU`, `e5vP8V72`, `QfFKb3t2`, `gVmQ7zac` and others |
| Constant object count | `fGQvY4EC` (3), `NhQ2VK7K` (2), `NAcaAjFv` (2), `EtNkMm8Q` (3), `QBfDBScs` (1), `P497R3Hy` (1), `MCvs8GJd` (2), `6gaAGVbc` (2), `YP3iGGtt` (4) |
| Number of demonstrations | 2–6 per episode, sampled independently of difficulty |

There is **no parameter for the number of operations, composition depth, chained rules or required reasoning steps**. The only depth-like variation is propagation length (rays, fills, diagonals), which grows with grid size. Existing generators therefore provide **no controlled difficulty escalation beyond size and object count**.

## 5. Compositions of reusable operations

- **Fixed two-step rules exist within single generators:**
  - `bNToUif2`: rotate, then a conditional recolour;
  - `VUoN2Euv`: recolour, then a parity fill;
  - `6gaAGVbc`: transpose the strips, then align them;
  - `RCdwdHBG`: split the object, then recolour;
  - `dTdkTfHe`: row fill, then a parity colour;
  - `QyGcGH5Y`: count, then recolour;
  - `46doKrgA`: test row uniformity, then fill.
- **Reusable operations recur across generators**, for example:
  - rays: `WXFqRz6U`, `NhQ2VK7K`, `fGQvY4EC`, `A9KQWNur`, `dTdkTfHe`, `cLpAqHMF`;
  - diagonals: `NAcaAjFv`, `9NqP9sGU`, `cenVXPA4`, `QfFKb3t2`, `gVmQ7zac`, `daCbhyzc`, `BmszN4Ff_1`;
  - recolour maps: `QBfDBScs`, `bNToUif2`, `Ept4U7XM`, `VUoN2Euv`, `RCdwdHBG`;
  - row statistics: `BmszN4Ff`, `XzUjuEvz`, `QyGcGH5Y`, `46doKrgA`.
- **But they are never systematically composed.** No generator is built from other generators' operations, and there is no factorial design (operation A, operation B, A∘B). The data therefore cannot test reuse of learned operations in new compositions.

## 6. Shortcuts and alternative algorithms

| shortcut | where | evidence |
|---|---|---|
| Family identity plus query, with demos used only to recognise the family | 21 of 36 generators (§3) | Task 3: shuffled pairings unchanged (27.9%); removing demos → 0 |
| Trivial output-size rule (query shape if demos preserve size, else last demo output shape) | all base generators | 100% dimension accuracy on held-out (Task 2B) |
| Cell-wise colour map read from the demos | `QBfDBScs`, `Ept4U7XM`, `VUoN2Euv` (100%) | audit `colour_map_solves` |
| Copy-input inflates cell accuracy | dimension-preserving "copy then edit" rules (27 of 36 preserve shape) | copy-input cell accuracy 0.54 on held-out vs 0 exact |
| Fixed size or near-fixed output | `efuWq63Q`, `Ept4U7XM`; `BmszN4Ff` and `BmszN4Ff_1` output H×1 | – |
| Small instance spaces | removed at construction by the memorisation guard (`6HgqM5w6` excluded) | Task 1B |
| Rule-text vs code mismatch (alternative algorithm) | `A9KQWNur`: the text says "columns containing a c cell", the code checks only the first row. The two coincide only if c never appears below row 0. | code inspection |

## 7. Backbone loss, depth weights, sampling and exposure (Task 2B, as run)

**Loss** (per depth d in {1, 2, 4, 8, 16}):
- **Per-depth loss:** L_d = CE(cells) + 0.5 · [CE(height) + CE(width)].
- **Cell CE:** averaged over **all valid target cells in the batch**, with cells outside the true target dimensions ignored on the 10×10 canvas.
- **Size CEs:** 30-way, averaged over samples.
- **Total:** Σ w_d L_d with w_d = d/31 = 0.032, 0.065, 0.129, 0.258, 0.516.

**Optimiser:** AdamW (β = 0.9, 0.95), weight decay 0.05, gradient clip 1.0, lr 1e-3 peak with 212 warm-up steps, cosine to 1e-4 over a planned 4,243 steps, seed 0, per-loop gradient checkpointing.

**Sampling:**
- **Samples:** one training sample per query, giving 22,545 samples from 20,040 episodes. `QBfDBScs`, `bNToUif2` and `WXFqRz6U` have 2 queries per episode, so they get 1,670 samples each against 835 for the others.
- **Batches:** `token_budget_batches` sorts all samples by token length and packs them greedily up to 8,192 tokens (at most 64). Each epoch shuffles **only the order of batches**, so the same samples always share a batch. There are 1,698 batches per epoch, with 13.3 samples (3–39) and 5.5 families per batch on average. 5.4% of batches contain a single family, and the mean within-batch length spread is 0.6 tokens.
- **Per-family weight in the cell loss:** 0.5% (each `BmszN4Ff` variant, H×1 outputs) up to 9.3% (`QBfDBScs`). Size-loss weight is per sample.

**Exposure:** 3,749 optimiser steps, 49,705 sample presentations (**2.20 epochs**), 29.4M tokens. The run was interrupted at step 2,567 by power loss and resumed from a checkpoint, with identical optimiser state, schedule and data order. It ended at lr 1.33e-4, at 88% of the planned schedule, with validation accuracy still rising.

## 8. Proposed generator architecture and differentiation path

**Not implemented.** Task 4B was paused before any code was written. What exists:
- **`AdaptableLinear.set_delta(A, B, scale)`** on all 8 shared block projections. It adds `scale · (x Aᵀ) Bᵀ` functionally. If A and B were outputs of a generator with an autograd graph, gradients would flow through the backbone forward into the generator; this path has **not** been tested with generator outputs, only with leaf LoRA parameters (Task 4A, `tests/test_model.py::test_lowrank_delta_hook`).
- **`srsi_model/adapt.py`:** LoRA and full-parameter sessions, the target gate, timing.
- **The Task 4B specification** (not built): a small shared factorised network reading current adapter factors, detached gradients, gradient statistics, activation summaries and step information. It would emit rank-4 deltas through a residual parameterisation initialised near a gradient step, trained first-order.

## 9. Proposed meta-objective and what it would measure

The Task 4B specification combines three normalised terms. None of it has been implemented.
- **New-task prediction loss:** the loss on held-back meta-query examples after one generated update. This measures **learning from the given examples**.
- **Shallow-depth prediction loss:** intended to target **reasoning efficiency**. It overlaps the backbone's existing depth-weighted loss, and Task 4A already found LoRA's exact gains complete by loop 4. It is a proxy, not latency.
- **Retention loss** on a familiar-family sample, with the update active. This targets **retention**.

**How the terms separate:**
- **Learning efficiency** (examples or steps needed) is not a term. It is controlled only structurally: one update per episode, a fixed number of adaptation examples.
- **Reasoning efficiency** is only the depth-weighted proxy.
- **Retention** is a separate term, but per-task adapters can be detached, which makes zero forgetting trivial unless updates persist.

**Data caveat.** Given §§2–3, 6 of the 12 metatrain families are a single fixed rule. A generator meta-trained on episodes from such a family could learn *a family-specific update keyed by recognising the family*, not a general learning rule. A family-level split of only 12 families leaves very few unseen families for evaluation.

## 10. Contamination and repeated-evaluation register

| item | concern | detail |
|---|---|---|
| base instval (960 episodes) | **heavily reused development set** | Task 2B: selection plus 5-minute curves. Task 3: all of Part A, oracle analysis, halting thresholds (cross-fitted) and the reported results. Task 4A: changed-rule dev and evaluation (184 episodes in 5 families) and retention (38). It is no longer a clean validation set. |
| base/heldout_instances, devval/eval | **evaluated more than once** | Each full set was scored twice: the Task 2 diagnostic model (3.4-minute training) and the Task 2B frozen model. 20 episodes of each were also scored in a CPU smoke test (Task 2). No selection was made on them, but they are no longer single-use. |
| final_transfer (and v1 transfer) | targets read by the dataset audits | The audits unsealed them for fixed heuristic baselines and figures (Tasks 1, 1B). No model has seen them. |
| inter_transfer, rsi | never accessed by models | – |
| metatrain families | **all 12 used for Task 4A evaluation** | 120 episodes per family (64 adaptation / 16 dev / 40 evaluation). The sweep used dev episodes of 3 of these families. Any family-level evaluation partition for a generator would reuse families already evaluated in Task 4A, though instances can be fresh. |
| Task 4A changed-rule adaptation data | drawn from base/train | The backbone was trained on these episodes under the original rule. |
| Task 4A sweep rule | changed after seeing dev results | The tie-break was revised after an all-zero exact first sweep; dev data only, documented. |
| Shared primitives across partitions | near transfer | Metatrain and devval families share primitive types with base families, for example recolour maps (`QBfDBScs`/`bNToUif2` vs `Ept4U7XM`/`VUoN2Euv`), stamps (`4odGuajv`/`EtNkMm8Q` vs `MCvs8GJd`), scaling (`TKboHv7E` vs `f6gsVEQt`) and frames (`efuWq63Q` vs dev `X6HCwSYD`/`RUScYCCv`). "Unfamiliar family" therefore often means a new combination of familiar primitives. |
| v1 vs v2 | 14,400 shared episodes | No v1-trained model exists. |
| Target separation | API and process level only | Target files are readable on disk. The audit and test code read them through the privileged module, and the learner code is statically checked. |
| Duplicates across splits | none | v2 audit: 0 shared episodes and 0 shared query pairs. |

## Representative visual examples

- `runs_audit/contact_sheet_base.png`: all 24 base generators.
- `runs_audit/contact_sheet_metatrain.png`: all 12 metatrain generators.
- `runs_audit/examples/<split>__<generator>.png`: full episodes, with every demo and the query/target.

![metatrain generators](../runs_audit/contact_sheet_metatrain.png)
![base generators](../runs_audit/contact_sheet_base.png)
