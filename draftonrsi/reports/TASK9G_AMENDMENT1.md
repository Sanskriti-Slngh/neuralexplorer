# Task 9G, Amendment 1 (pre-execution; implements the reviewer's requirements A–C; approved budget 1,250 CPU-s)

`TASK9G_DESIGN.md` revision 2 is preserved; this document fixes the implementation details before any run.

**Run setup:**
- **Branch:** `impl/task9g`.
- **Worktree:** `draftonrsi_9g`, separate from the ARC worktree; separate ledger (`runs9g/cpu_ledger.json`, cap 1,250) and data namespaces (`9g_*`).
- **Code:** `scripts/task9g.py`.

**Priority:** Test A (R1, R2, R3) → Test B (3 seeds) → Test C → E2 / E1 / E3 only with leftover budget.

## Requirement A: Test A genuinely establishes headroom

- **Same untouched starting checkpoint:** every external run starts from G1, unchanged and never weakened.
- **Matched compute:** each run uses the same 240 meta-steps × 8 fresh tasks, AdamW, warm-up + cosine, gradient clipping at 1.0.
- **Interfaces:** I0, I1 and the full generator; 2 seeds each.
- **Learning rates:** fixed before running from earlier pilots: 3e−3 for I0 and I1 (the 9F pilot), 1e−3 for the full generator (the 9C pilot).
- **Independent evaluation:** fresh final sets per distribution, under namespace `9g_final_<dist>`:
  - the distribution's in-family cells (32 tasks each);
  - a **held-out subspace** set (new families H9G0–3, structured rank 4; 32 tasks): persistence on unseen structures;
  - retention (original F_train; 24 tasks).
- **Amount of improvement:** in-family AULC gain over G1, per interface. "Substantial" uses the preregistered thresholds: full ≥ 3 × 0.024 and I1 ≥ 2 × 0.017.
- **How many distinct directions:** an **I1 specialist per cell** of the distribution (80 steps on that cell only, from G1). The analysis reports:
  - the **cross-cell transfer matrix**: the gain of specialist i on cell j;
  - **functional distinctness**: whether each specialist's own-cell gain exceeds its gains on the other cells, i.e. diagonal dominance;
  - the parameter-space cosines between specialist increments, as a diagnostic only.

  A single large improvement that every specialist shares counts as **one** direction.
- **Choosing the distribution for Tests B and C:** the distribution with the largest I1 external in-family gain (the interface used in B and C). This is recorded whether or not it meets the "substantial" thresholds.

## Requirement B: exploration separated from permanent acceptance

Interface I1. Four routes from G1, 3 seeds:

| route | rule |
|---|---|
| **B1 conservative** (recursive) | The 9D / 9F rule, unchanged: scales {0.01, 0.03, 0.1}; per-generation provisional acceptance; 6 generations. A frozen-updater conservative arm is not repeated, since in 9F it was identical to D. |
| **B2 cumulative recursive** | Each step: the current state's generator proposes (2 learned self-steps) on **fresh** construction tasks. The proposal is scaled by **c = 0.1** and projected to the 0.10 trust radius, then applied with **no per-step statistical acceptance**. 40 steps. |
| **B2-C cumulative, frozen updater** | Identical, except G1 always proposes |
| **B3 external** | I1 external trajectory on the same distribution (seed 0), with checkpoints at meta-steps 20, 60, 120 and 240 |

- **Step scale.** Revision 2 said c = 1. The 9D calibration showed that a scale of ≥ 0.3 per step sharply worsens the objective (for example +80% at 0.3). So c = 0.1, the largest scale in the 9D candidate grid, is used per step, and *cumulative* movement comes from 40 unverified steps. That allows up to about 40× the total movement of a 9D acceptance.
- **Experimental checkpoints** (steps 2, 5, 10, 20, 40) **may be worse than G1.** They are evaluated on fresh reporting tasks (48 in-family, 24 held-out subspace, 24 retention) that the route never reads.
- **Accepted checkpoints** must also pass, on separate fresh acceptance tasks (48 + 24 retention) against G1:
  - retention gain ≥ −0.01;
  - K16 gain ≥ −0.005.
- **Best verified checkpoint:** the accepted checkpoint with the largest acceptance-set AULC gain. If none improves, it is G1.
- **Recoverability:** G1 and the best verified checkpoint are always recoverable; their parameters are stored with every route.
- **Certification:** none per step. Results are exploratory.

## Requirement C: Test C measures actual recursive capability

**Generators compared:**
- **original G1;**
- **externally improved G1:** the Test A I1 finals, and the B3 trajectory checkpoints;
- **self-improved G1:** B2 recursive checkpoints at steps 5, 20 and 40, and the B1 conservative heads;
- **frozen-updater route:** B2-C checkpoints at steps 5, 20 and 40.

**For each generator U, on identical inputs** (common object G1, cached starting gradient):
1. **proposal change:** relative to G1's proposal, and its cosine;
2. **proposal quality:** the AULC gain of U's proposal applied to G1 at a **matched functional norm** (1% relative change of the induced solver edits), on 32 fresh tasks;
3. **alignment:**
   - cosine with the external direction (G1 → external final);
   - cosine with the negative gradient;
   - the quality of three references: the external direction, the negative gradient, and the best of 8 random directions at the same functional norm. This tests whether high similarity between updaters is benign, meaning near the best available direction.
4. **the critical measure: subsequent improvement.** U improves **itself** for 5 cumulative self-steps (c = 0.1) on fresh tasks. The AULC gain of U⁽⁵⁾ over U is measured on 32 independent tasks. "Better at producing subsequent improvements" means this gain is larger for U than for G1, at matched distance from G1, and larger for self-improved generators than for the frozen-updater route.

**Not rewarded:** diversity of proposals is reported but not rewarded.

**Separating the three levels of success:**
- **Solver improvement:** the task performance of the solver after adaptation.
- **Learning improvement:** the generator's adaptation quality, i.e. AULC of the learning curve.
- **Recursive improvement:** measure 4, read only through comparisons at matched distance with the frozen-updater route.

Weight self-modification alone is never reported as improved learning ability.
