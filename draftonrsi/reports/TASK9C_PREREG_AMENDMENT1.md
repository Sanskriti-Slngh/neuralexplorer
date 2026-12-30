# Task 9C preregistration, Amendment 1 (recorded before substantive runs)

**Status.** This amendment follows the reviewer's notes on `9edf386`. The original preregistration, `TASK9C_PREREG.md`, is **preserved unchanged**, and this document overrides it where they differ.

**What had run before this amendment:**
- **Pilot:** the meta-lr pilot ran on the defective mixed stream (item 4). Its output is preserved in `runs9c/superseded_pre_amendment1/` and is superseded: the pilot is re-run on the corrected stream.
- **Conventional tuning:** ran on validation only, and is unaffected by item 4.
- **Stopped seed-0 run:** a seed-0 run started before the amendment arrived and was **stopped** after frozen-G1 evaluation and two D_small stage snapshots. Its partial outputs are preserved in the same superseded folder and are **not used**. Its CPU is charged conservatively as its wall-clock time, 56 s (`runs9c/cpu_ledger.json`).

No other result exists, and the cap stays at 1,200 CPU-s.

## Changes

1. **H1–H6 are not a hard gate for implementing RSI.** Each hypothesis is reported separately with its evidence. **H5 is diagnostic:** if D merely matches a single global modification (E), that does not invalidate recursive self-improvement, and it is reported as such. The "environment suitable" sentence of §5 is replaced by the classification in item 2 and the per-hypothesis report.
2. **Classification:**
   - **Full generator succeeds, subset fails:** if the full generator shows successive improvement (H3 for D_full) but the 70-parameter subset does not (H3 or H2 for the small subset), the outcome is classified as an **editable-interface limitation**, not an unsuitable environment. A more expressive low-rank generator interface can be considered in Task 9D.
   - **Neither succeeds:** if neither shows successive improvement, the failure taxonomy of §5 applies unchanged.
3. **Three separate conclusions,** each stated on its own:
   - **learning efficiency:** residual against number of updates, AULC, updates to matched error;
   - **wall-clock efficiency:** CPU time to matched error, with equal-compute comparisons;
   - **retention:** orig_in at K = 8.

   Superiority over conventional optimisers **at equal compute is not required** for the initial mechanism proof of concept. Equal-compute comparisons are still reported. H6's compute clause becomes: per-update cost unchanged, and updates to matched error reported. It is not a gate.
4. **Mixed-stream sampling corrected.**
   - **Defect:** the C-stream (and the pilot stream) chose the family by `(8s + j) mod 6` and the cell by `mod 8`. Each structured rank therefore saw only 3 of the 6 construction families: ranks 1 and 3 got {C0, C2, C4}, ranks 2 and 4 got {C1, C3, C5}. Family was confounded with rank.
   - **Fix:** the family index now advances once per pass over the 8 cells, so every rank cycles through all 6 families. A new test checks this: `test_mixed_stream_covers_all_families_for_every_rank`.
   - **Unaffected:** the stage groups (arms D and E), the validation sets and the final sets already cycled families correctly within every cell.
   - **The pilot is re-run** on the corrected stream (separate namespace `pilot`, validation scoring only).
5. **D-versus-E optimisation confounds.**
   - **The confound:** in the original design, D reset AdamW and its warm-up-plus-cosine schedule at each of its 3 stages, while E ran one 240-step schedule.
   - **Now matched:** E uses **the same pattern as D**: 3 cycles × 80 steps, with an AdamW reset and its own warm-up plus cosine in each cycle. Each cycle draws minibatches from the shuffled **union** of D's three groups. E keeps a single global ball of radius 0.30 × ‖editable(G1)‖ **around G1** (the anchor is fixed at G1 across cycles; test `test_e_anchor_is_g1_across_cycles`).
   - **What still differs between D and E** (disclosed confounds):
     - (a) data order: staged versus mixed, which is the contrast of interest;
     - (b) bound geometry: D composes three balls of radius 0.10, each around its own stage start, which is a subset of E's single 0.30 ball around G1. E has at least D's freedom.
   - **Data and budget:** the same tasks (768), the same number of minibatch presentations, and the same number of steps.
6. **Exploratory status.** With three task-stream seeds, all statistical results are **exploratory**. CIs are reported for description only. **No certification claims** are made, and the PSV evidence estimate (§5) is a planning number.

**Not changed:** the dataset, architecture, arms, budget (1,200 CPU-s) and scope. The thresholds of §5 still define what each hypothesis reports.
