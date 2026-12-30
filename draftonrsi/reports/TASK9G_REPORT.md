# Task 9G: Tests A–C, headroom, exploration and recursive capability

**Run:** branch `impl/task9g`; plan in `TASK9G_DESIGN.md` rev 2 and `TASK9G_AMENDMENT1.md`.
**Budget:** 1,250 CPU-s approved, **765.1 used** (ledger `runs9g/cpu_ledger.json`). A ~2 s sanity check run outside the ledger is disclosed here.
**Not run:** E1–E3; about 484 CPU-s remains.
**Status:** every result is exploratory; no certification was requested.
**Sign convention:** gain = G1 − X on clipped losses, so positive means better than G1. In-family scores average the distribution's three cells.

## Summary

1. **Headroom (Test A).**
   - Richer distributions give external training about 3× the 9F improvement: I1 +0.054 AULC on R2, against +0.017 in 9F.
   - The improvement persists on unseen subspaces: 97% of the in-family gain for I1 on R2.
   - The preregistered "substantial" test is **not met** on any distribution. It needs both conditions:

     | distribution | I1 gain (needs ≥ 0.034) | full-generator gain (needs ≥ 0.072) |
     |---|---|---|
     | R1 | passes | 0.044, fails |
     | R2 | passes | 0.059, fails |
     | R3 | fails | 0.040, fails |

   - The headroom is **one direction of improvement**, not several. Specialists trained on different cells improve all cells almost equally (0 of 3 cells is functionally distinct).
2. **Exploration (Test B).**
   - With per-step acceptance removed, cumulative self-modification recovers **93% (recursive) and 96% (frozen updater) of the external improvement** after 40 steps. The conservative 9D/9F rule recovers 10%.
   - The 9F shortfall (24–26%) is therefore explained by step size and per-step acceptance, not by the self-modification failing to find the right direction.
   - The recursive and frozen updaters reach the same place: **D − C ≈ 0** at every matched step.
3. **Permanent acceptance (Test B).** **No checkpoint was accepted**, so the best verified checkpoint is G1 for every route and seed.
   - Every rejection comes from the long-horizon criterion: K16 gain ≥ −0.005.
   - The **external** improvement has the same K16 cost (−0.008), so it would also be rejected.
   - In this environment the available direction trades longer-horizon loss (K16) for faster early adaptation (AULC). The acceptance rule, not the search, is what stops it being adopted.
4. **Recursive capability (Test C).**
   - Generators changed by self-modification do not get better at improving themselves further. Their subsequent self-improvement is no larger than that of frozen-route generators at the same seed and step: mean difference −0.0006, 3 of 9 pairs positive, SD 0.009.
   - All modified generators show less subsequent improvement than G1. This is largely because they have already used up the headroom.
   - Proposal quality at matched functional norm is essentially constant (0.00070–0.00080) and already about 83% of the external direction's quality.
   - **Recursive improvement is not demonstrated under the tested conditions.**

## Test A: is there more to discover? (requirement A)

**Setup.**
- Every run starts from the same untouched G1.
- Matched compute: 240 meta-steps × 8 fresh tasks, AdamW, warm-up + cosine schedule, gradient clipping at 1.0, 2 seeds.
- Learning rates were fixed before running.
- Evaluation is independent: fresh final sets of 32 tasks per cell, 32 tasks on held-out subspaces (families H9G0–3), and 24 retention tasks.

| distribution | interface | in-family AULC gain (seeds) | held-out subspaces | held / in | K1 | K16 | retention K8 |
|---|---|---|---|---|---|---|---|
| R1 (weak cells) | I0 | +0.043 (0.041, 0.046) | +0.041 | 0.94 | ≈0 | −0.009…−0.013 | +0.013 |
| | I1 | +0.041 (0.041, 0.041) | +0.038 | 0.94 | ≈0 | −0.009…−0.011 | +0.011 |
| | full | +0.044 (0.042, 0.047) | +0.037 | 0.83 | +0.007 | −0.004…−0.006 | +0.017 |
| **R2** (wider ρ, chosen) | I0 | +0.053 (0.051, 0.056) | +0.055 | 1.03 | +0.002 | −0.010 | +0.010 |
| | I1 | **+0.054** (0.058, 0.050) | +0.052 | 0.97 | +0.006 | −0.006…−0.008 | +0.011 |
| | full | +0.059 (0.058, 0.061) | +0.052 | 0.87 | +0.009 | +0.001…−0.003 | +0.016 |
| R3 (n_S = 12) | I0 | +0.031 | +0.027 | 0.87 | ≈0 | −0.026…−0.029 | +0.008 |
| | I1 | +0.032 | +0.027 | 0.86 | −0.003 | −0.034…−0.037 | +0.012 |
| | full | +0.040 | +0.029 | 0.72 | +0.001 | −0.005…−0.015 | +0.013 |

The paired per-task standard error of the in-family gain is about 0.002 for every run.

**Amount of improvement.**
- There is genuine headroom: about 3× the 9F value for I1, and it holds up on unseen subspaces.
- On every distribution the full generator adds little beyond the 70- and 198-parameter interfaces: +0.006 on R2, +0.008 on R3. The bottleneck is not the interface.
- The preregistered "substantial" criterion is **not met** (full ≥ 0.072 fails everywhere).

**Tradeoff.**
- Almost all of the gain lies in the middle of the learning curve.
- K1 barely changes.
- K16 gets *worse* for I0 and I1, by up to −0.037 on R3.
- Only the full generator roughly preserves K16 on R2.

**How many distinct directions?** Each I1 specialist was trained for 80 steps on one cell. Gains on each evaluation set:

| R2 specialist trained on | U_r3 | U_r4 | S_r4 | held-out |
|---|---|---|---|---|
| U_r3 | 0.048 | 0.055 | 0.044 | 0.045 |
| U_r4 | 0.053 | 0.061 | 0.050 | 0.051 |
| S_r4 | 0.025 | 0.026 | 0.024 | 0.022 |

- No specialist is best on its own cell beyond noise (diagonal dominance −0.026 to +0.006; typical paired SE 0.0035). The same holds on R1 and R3.
- The structured-cell specialist is simply a weaker version of the same improvement, even though its parameter cosine with the others is only 0.23–0.31.
- **Conclusion: one functional direction**, shared by every cell and by the held-out subspaces. Under requirement A's caution, this is "one large improvement", not evidence of room for successive distinct improvements.

**Distribution chosen for Tests B and C:** R2, by the preregistered rule (largest I1 gain).

## Test B: can cumulative self-modification reach it? (requirement B)

**Setup.**
- Interface I1 on R2, 3 seeds, and fresh reporting sets the routes never read: 48 in-family, 24 held-out, 24 retention.
- Checkpoints after 2, 5, 10, 20 and 40 steps are **experimental**, and they were allowed to get worse.
- To be **accepted**, a checkpoint must pass separate acceptance sets against G1: retention ≥ −0.01 and K16 ≥ −0.005.
- G1 and the best verified checkpoint are stored with every route.

Reporting-set AULC gain, mean of 3 seeds (seed values in brackets for the recursive route):

| step | B2 recursive | B2-C frozen updater | D − C | fraction of B3 (recursive) | distance from G1 | accepted |
|---|---|---|---|---|---|---|
| 2 | +0.009 [0.018, 0.003, 0.006] | +0.009 | +0.0001 | 16% | 0.05 | 0 / 6 |
| 5 | +0.014 [0.005, 0.021, 0.015] | +0.014 | −0.0003 | 25% | 0.09 | 0 / 6 |
| 10 | +0.011 [0.024, 0.000, 0.008] | +0.011 | −0.0003 | 19% | 0.12 | 0 / 6 |
| 20 | +0.032 [0.039, 0.039, 0.019] | +0.024 | +0.008 (0.018, 0.005, 0.002) | 58% | 0.23 | 0 / 6 |
| 40 | **+0.052** [0.047, 0.058, 0.052] | **+0.053** | −0.0014 | **93%** (frozen: 96%) | 0.46 | 0 / 6 |

For comparison:
- **B1 conservative** (9D/9F rule, 6 generations): +0.0058 (seeds 0.003, 0.005, 0.009) at distance 0.008–0.028. That is **10%** of B3.
- **B3 external I1 trajectory** (seed 0):

  | meta-step | AULC gain | distance from G1 |
  |---|---|---|
  | 20 | +0.021 | 0.07 |
  | 60 | +0.043 | 0.20 |
  | 120 | +0.053 | 0.28 |
  | 240 | +0.056 | 0.32 |

**Other measurements at step 40.**
- Held-out subspaces: +0.040 (recursive), +0.040 (frozen), +0.048 (B3). So 76% of the in-family gain persists, against 86% for external training.
- Retention: +0.006 / +0.004.
- K16: −0.006 / −0.008, against −0.008 for B3.
- ‖BA‖/‖W₂‖: 0.057 / 0.067, against 0.041 for B3. The LoRA channel is used once steps are allowed to accumulate.

**Findings.**
- Exploration works. Unverified accumulation of the updater's own proposals reaches the external level of improvement. It takes a longer path (distance 0.46 against 0.32), and the route is non-monotone (step 10 is below step 5). This is the behaviour the experimental/accepted split was designed to allow.
- **D − C ≈ 0.** The recursive updater reaches exactly what the frozen G1 updater reaches. The one positive matched step (k = 20: +0.008, positive on all 3 seeds) disappears by k = 40. Recursion adds nothing measurable here.
- **Accepted checkpoints: none (0 / 30).** Every rejection is from K16: acceptance-set K16 gains range from −0.005 to −0.028. Retention passes at most later checkpoints, from +0.005 to +0.018. Rollback therefore returns G1 for every route and seed. External training has the same K16 cost, so the environment's AULC-improving direction is itself rejected by the long-horizon requirement.

## Test C: do proposals get better at producing subsequent improvement? (requirement C)

**Setup.**
- 28 generators.
- Inputs are identical for all: common object G1, cached starting gradient, 16 construction tasks.
- Quality is measured at a matched functional norm (1%) on 32 fresh tasks.
- Subsequent improvement: U modifies itself for 5 cumulative steps (c = 0.1). The measure is the gain of U⁽⁵⁾ over U on 32 independent tasks.

| class | n | distance | proposal cos vs G1 | proposal rel. change | quality (AULC, 1% norm) | subsequent self-improvement |
|---|---|---|---|---|---|---|
| G1 | 1 | 0 | 1 | 0 | 0.00070 | **+0.0247** |
| conservative (B1 heads) | 3 | 0.015 | 0.999 | 0.05 | 0.00072 | +0.0119 |
| self-improved (B2, k = 5/20/40) | 9 | 0.26 | 0.94 | 0.37 | 0.00074 | +0.0021 |
| frozen-updater route (B2-C) | 9 | 0.25 | 0.94 | 0.39 | 0.00073 | +0.0027 |
| external (finals and trajectory) | 6 | 0.24 | 0.97 | 0.37 | 0.00077 | −0.0037 |

**Reference directions** at the same functional norm on the same tasks:

| direction | quality |
|---|---|
| external direction | 0.00084 |
| best of 8 random | 0.00076 |
| negative gradient | 0.00055 |
| mean random | 0.00013 |

**Findings.**
- **Proposals do change with distance.** Relative change against distance: r = 0.93. Cosine with the external direction against distance: r = 0.88 (from 0.09 to 0.18).
- **Better proposals do not follow from that change.** Quality is flat, r = 0.20 against distance, between 0.00060 and 0.00080.
- **G1's proposal is already good:**
  - 83% of the external direction's quality;
  - above the negative gradient (0.00055);
  - level with the best of 8 random directions (0.00076).

  Updater similarity (cosine ≥ 0.84 everywhere) is therefore largely **benign**: every updater proposes a direction near the best one available at this step size.
- **Subsequent self-improvement**, the critical measure, falls with distance (r = −0.32). Every modified class is below G1.
  - The matched comparison (self-improved against frozen route, same seed and step, 9 pairs): −0.0006 mean, 3 positive, SD 0.009.
  - So **self-improved generators are not better at producing subsequent improvement**, either than G1 or than generators modified by the frozen updater.
  - The fall relative to G1 is confounded by **remaining headroom**: a generator that has already gained about +0.05 has little of the about +0.056 external ceiling left. Per the standing rule, this is not read as failure of the mechanism. The matched comparison is the clean contrast, and it is null.

**Recursive-feedback criterion (preregistered):** "proposal change and alignment grow with distance **and** C(B2) > C(B2-C)". The first half holds and the second fails. **Not demonstrated under the tested conditions.**

## The three levels of success, kept separate

| level | what was measured | result in 9G |
|---|---|---|
| **Solver improvement:** task performance after adaptation (K16 / K8) | K16 on reporting and final sets | **Not achieved.** K16 gets slightly worse for every I0/I1 route, external included (−0.006 to −0.008 on R2); only the full generator keeps it level. |
| **Learning improvement:** speed and quality of adaptation (AULC) | Test A, Test B | **Achieved** by external training (+0.054) **and** by cumulative self-modification (+0.052 recursive, +0.053 frozen updater). Not accepted under the long-horizon criterion. |
| **Recursive improvement:** an updater that improves its own ability to improve | Test B D − C; Test C matched subsequent improvement | **Not demonstrated.** D − C ≈ 0; matched C difference −0.0006 (3/9 positive). |

Self-modifying weights is not reported as improved learning ability. The learning improvement found by self-modification is equally available from the frozen updater, so it is not evidence of recursion.

## Answer to the 9F question

The 9F question was: "Why can external training discover changes that substantially alter future proposals, while the self-modification cannot?"

In this environment, the self-modification **can** discover them once it is allowed to accumulate unverified steps (Test B: 93–96%).

- **Shortfall.** The 9F shortfall came from the **magnitude/selection** throttle: small scaled steps plus per-step acceptance. It did not come from proposals pointing the wrong way. G1's proposal is near-best at matched norm (Test C).
- **Updater change.** Changes to the updater do change its proposals, but they do not make them better. Recursion has nothing to add when the starting updater already proposes nearly the best available direction and the headroom is a single direction.
- **Acceptance.** The improvement trades K16 for AULC, so a K16-protecting acceptance rule rejects it, whoever finds it.

## Disclosures and limitations

**Departures from the preregistered plan:**
- **Diversity was not implemented.** The design's Test C diversity measure (pairwise cosines across 4 objects × 2 batches) was not run. It was never a decision criterion.
- **C-measure uncertainty is limited.** Test C stored only per-generator means, so its uncertainty is the spread across seeds and steps, not per-task SEs. The C measure varies by about ±0.01 between neighbouring checkpoints (e.g. external trajectory m20 −0.009, m60 −0.018, m120 +0.000), so single comparisons with G1 are weak. The matched-pair contrast is the reliable one.
- **Step scale changed.** c = 0.1 per step was used, not rev-2's c = 1 (Amendment 1). Larger per-step scales were not tested.

**Scope of the tests:**
- **B3 is one external trajectory** (seed 0). The Test A I1 finals (2 seeds) agree with it: +0.058 and +0.050.
- **Headroom is measured within this linear environment only.** "One direction" is a property of R1–R3; it may not hold elsewhere.

**Budget accounting:**
- The ~2 s sanity check (full-generator external step timing) ran outside the ledger.
- Stage CPU (ledger): Test A 381 s; Test B 283 s; Test C 102 s; choose 0 s; analysis 0.01 s (`/usr/bin/time` gives 0.6 s for the analysis process including imports; `runs9g/process_time.log`).

## Possible next steps (not run; need your decision)

1. **E2 with the remaining ~484 CPU-s:** exact reconstruction of the saved trajectories, with the magnitude/direction/selection/invariance classification. Tests B and C already suggest the answer is magnitude and selection.
2. **A K16-aware objective.** Change the objective the generator improves so it includes K16 (e.g. AULC plus a K16 term), then check whether an accepted improvement exists at all. This changes the preregistered objective and needs approval.
3. **For the ARC mechanism decision:** 9G supports carrying **cumulative unverified exploration with checkpoint acceptance and rollback** (B2-style) into ARC, rather than per-step acceptance. It gives **no** support for the recursive updater over a frozen updater.
