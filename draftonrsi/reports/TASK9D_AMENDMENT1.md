# Task 9D, Amendment 1 (pre-execution; reviewer notes on `20d707f`)

`TASK9D_DESIGN.md` is preserved, and this document overrides it where they differ.

**Budget:** 800 CPU-s for the whole experiment, including calibration, in a new ledger `runs9d/exp_ledger.json`. Final evaluation is reserved before substantive runs.

**Not done:** no GPU, no ARC, no architecture redesign, no additional learned networks.

## 1. Self-proposals: post-trajectory versus in-trajectory scaling

K_self = 2 and scales {0.01, 0.03, 0.1} are kept. Two scaling modes are compared on independent calibration data.

**Post-trajectory scaling (existing).** One learned trajectory Δ₁, Δ₂, unscaled, then a candidate c · Δ₂. The second gradient is computed at θ + Δ₁, the **unscaled** first step.

**In-trajectory scaling (new).** One trajectory **per scale c**:

    Δ_k = Δ_{k−1} + c · (U.step(Δ_{k−1}, g_k, …) − Δ_{k−1})

So g_{k+1} is computed at θ + Δ_k, the **scaled** position.

**State handling, explicit:**

| state | how it is handled |
|---|---|
| Adam first and second moments (m, v), bias correction | built from the gradients g_k only, so unaffected by c |
| sketch EMAs (3 rates) and second-moment EMA | built from the sketches (= g_k), so unaffected |
| previous-update state `du` (feeds the features "previous update", "sign agreement", "cosine with momentum" and the context "rms of the previous update") | **overwritten with the increment actually applied**, c · (U.step − Δ_{k−1}), so the features describe the real trajectory |
| relative self-edit size `rel` | computed from the actual Δ_{k−1} |
| state lifetime | re-initialised by `U.init` for every proposal; no state is shared between candidates, batches or generations |

**Calibration** (namespaces `9d_cal:b` for construction and `9d_cal_ho:b` for held-out; b = 0, 1, 2; never used by the experiment):
- **Setup:** G1 is both updater and object (the generation-0 condition). Construction batches of 16 tasks, held-out sets of 64 tasks, both independent draws from the declared distribution (§4).
- **Score:** the frozen verifier's clipped AULC gain over G1 on the held-out set, for each mode and scale.

**Pre-declared choice rule:**
- score(mode) = mean over the 3 batches of max over scales of the held-out AULC gain. This mirrors the experiment's selection among scales.
- The mode with the larger score becomes the **primary rule**.
- If the scores differ by < 0.001, or both are ≤ 0, the existing post-trajectory rule is kept.

The choice is frozen and committed before any substantive run.

## 2. Unchanged

The single-slot mapping (all self tensors in slot 1, factor "B") and first-order performance gradients.

## 3. Accounting

No equal-gradient-budget claim is made, because the operators differ:
- **AdamW (arm B):** 3 independent trajectories (one per learning rate) per batch.
- **C and D, post-trajectory:** 1 trajectory reused at 3 scales.
- **C and D, in-trajectory:** 3 trajectories.

Reported per generation and per arm:
- **task-level gradient evaluations:** K_self × tasks × trajectories;
- **candidate count;**
- **K-curve task evaluations** for selection, acceptance and reporting;
- **CPU time** for proposals, selection, verification and reporting.

Equal-compute comparisons are reported from these measured quantities.

## 4. Task sampling

**The defect.** `mixed_task` indexed the cell by i mod 8 and the family by ⌊i/8⌋ mod 6, restarting at i = 0 in every namespace. With 16 construction tasks, only families C0 and C1 were ever used.

**The fix.** Every task is an **independent draw from the declared distribution**:
- the cell is uniform over the 8 structure × rank cells;
- for structured cells, the family is uniform over the 6 construction families;
- the draw uses a per-task RNG keyed by (namespace, index).

This applies to construction, selection, acceptance and per-generation reporting tasks. The PSV acceptance units are therefore i.i.d. A new test checks that all families occur across generations and seeds.

## 5. Fresh 9D evaluation

**Primary final sets** (namespace `9d_final`):

| set | content |
|---|---|
| S_in r1–4 | construction families, family drawn uniformly per task |
| **S_heldnew r1–4** | **new held-out families H9D0–H9D3** (fresh 4-dimensional subspaces, keys `srsi-9c|fam9d|…`), never used anywhere else |
| U r1–4 | unstructured |
| orig_in | original F_train (retention) |
| orig_out | original F_test |

40 tasks per set. The 9C final sets are **secondary historical comparisons only**, run at a reduced size if the budget allows.

**Per-generation reporting** (namespace `9d_report:s`; fixed within a seed; never used for selection or acceptance): 48 i.i.d. mixed tasks (K-curve) and 24 original-distribution tasks (retention). The head is re-evaluated after every generation in which it changed.

## 6. Acceptance

Progression uses **provisional** acceptance. **Formal certification** (a PSV window) is reported separately. The protected statistical criteria are unchanged.

## 7. Arms

- **A:** frozen G1.
- **B:** external AdamW.
- **C:** frozen original updater.
- **D:** latest accepted updater.

3 task-stream seeds, 6 generations each, with identical data across B, C and D. The stage-3-only control is kept.

**Exact sharing (efficiency, no change to results).** While D's head equals C's head **and** D's updater equals C's updater (both G1, i.e. before the first acceptance), D's generation is computed once and its outcome applied identically to both stores. This is valid because the computation is deterministic and the two arms are identical under these conditions (tested). Sharing stops at the first acceptance. Shared generations are flagged in the output.

## 8. Diagnostics (computed by the analysis; priority below the A–D comparisons)

- whether recursion initiates (any C or D acceptance), and the first generation at which C and D diverge;
- persistence: the gain of an accepted head on the fresh reporting tasks at acceptance, and at every later generation, against its acceptance-set gain;
- per-generation learning curves (K = 1–16) on the reporting tasks;
- cumulative improvement relative to G1;
- D against C on the primary final sets (paired, seeds as clusters; exploratory);
- per generation: proposal magnitude, cosine with the first-step negative gradient, and cosine between successive generations' selected proposals;
- retention and K = 16 changes relative to both the previous head and G1;
- total compute (proposal, selection, verification, reporting, final evaluation).

**Interpretation rule.** A failure to initiate recursion is reported as "recursion not initiated". It is **not** evidence against recursive benefit.

## 9. Budget and order

1. Calibration, then the frozen rule (committed).
2. Seeds 0 to 2: arms C and D (in lockstep, with exact sharing), then arm B.
3. Final evaluations of A and of every final head.
4. Stage-3 control.
5. Secondary 9C comparison (only if the budget remains).
6. Analysis.

**Reserve:** before each arm and seed, its estimated cost plus a reserve for final evaluation (10 versions), the stage-3 control and analysis must fit. Otherwise it is skipped and reported.
