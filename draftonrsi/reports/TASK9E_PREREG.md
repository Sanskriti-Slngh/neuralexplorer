# Task 9E preregistration: does improving the generator improve its ability to propose further improvements?

Branch `impl/task9e`, from `9edb474`. Written **before** any substantive run.

**What has run so far:**
- **Checkpoint verification** (`runs9e/verify.json`): 38 checkpoints load; the 9D heads match their stored hashes; a 9C evaluation spot-check reproduces exactly.
- **Profiling** (`runs9e/profile.json`).

**Scope:**
- **Diagnostic only:** no generator training, no architecture change, no ARC, no change to earlier results.
- **Budget:** CPU only, hard cap 600 CPU-s (`runs9e/cpu_ledger.json`).
- **Exploratory, no certification.**

**Research objective, as clarified by the reviewer.** This is a proof of concept of autonomous recursive self-improvement. Outperforming externally supervised optimisation is **not** required. **Recursive advantage** (D against C: does a modified updater propose better changes?) and **competitive advantage** (against external or conventional optimisation) are reported as **separate claims**.

Two interpretation rules:
- **Small absolute gains** are judged against the available headroom.
- **Reaching supervised performance alone** is not evidence that recursion caused it.

## 1. Checkpoints (`registry()` in `scripts/task9e.py`)

| family | versions | trajectory clusters |
|---|---|---|
| G1 | original 6C-T rank-4 G1 | G1 |
| 9C C_small, C_full | seeds 0–2 | one cluster per arm and seed |
| 9C D_small stages 1–3 | seeds 0–2 (training seed 0), and stream seed 0 with training seeds 1, 2 | one cluster per (seed, training seed): stages of one trajectory share a cluster |
| 9C D_full stages 1–3 | seeds 0–2 | one cluster per seed |
| 9D final heads | B (AdamW) s0–2; C s0–2; D s2 (D s0, s1 are identical to C s0, s1 and are not duplicated) | one cluster per arm and seed |

**Unavailable:** the intermediate accepted 9D versions of seed 2 (only their hashes were stored). They are not regenerated.

## 2. Measurements

**Common settings:**
- **Self-proposals:** the 9D frozen rule: 2-step learned proposal, single-slot adapter, first-order gradients.
- **Native candidate:** 0.03 × the raw proposal, the scale 9D selected most often.
- **Norm-matched candidate:** normalised to ‖Δ‖ = 0.012, the typical accepted 9D magnitude.

**Tasks** are fresh i.i.d. draws from the declared distribution (`task9d.mixed_task`), with namespaces `9e_*` and separate namespaces per role. Metrics come from the 9D frozen verifier (clipped AULC over K = 1–16, K1, K8, K16, retention at K8), paired per task.

**M1. Controlled updater × object matrix** (priority 1).
- **Objects:** G1, 9C C_small s0, 9C C_full s0, 9C D_full stage 3 s0.
- **Updaters:** all 38 checkpoints, plus three controls:
  - plain gradient descent (lr 0.05, 2 steps);
  - AdamW (lr 3e-3, 2 steps);
  - random directions (3 draws, norm-matched only).
- **Identical inputs per object:** the same 16 construction tasks and the **same cached starting gradient** for every updater.
- **Recorded per cell:**
  - raw, native and matched norms;
  - cosine with the negative starting gradient;
  - immediate AULC, K8, K16, K1 and retention change (native and matched) on 32 evaluation tasks and 12 retention tasks per object;
  - CPU time and gradient evaluations;
  - pairwise cosines between proposals (from the saved vectors);
  - whether native candidates exceed the 0.10 trust radius.

**M2. Headroom** (priority 2). Fresh cell-stratified tasks: 16 per structure × rank cell, plus 24 retention tasks.
- **Evaluated:** G1, 9C C_small (same 70-parameter interface: the **externally achievable improvement**), 9C C_full (full-generator ceiling), and the 9D heads (self-modified C and D; AdamW B).
- **Per cell:**
  - **headroom** = G1 − external (C_small, and separately C_full);
  - **fraction recovered** = (G1 − 9D self-modified) / (G1 − external).
- Reported by rank (1 → 4) and by structure, to show persistence across difficulty.

**M3. A: solver-teaching ability** (priority 3). Each updater's own learning curve (AULC, K8, K16) as the task-local learner on 32 fresh solver tasks.

**M4. B: generator-improvement ability.** From M1: mean matched-norm (primary) and native AULC gain across the 4 objects.

**M5. C: recursive potential** (priority 4). For each updater U:
1. U proposes a modification of **itself** (16 fresh tasks), giving U′ = U + 0.03 × Δ.
2. U and U′ then each propose for G1 on **independent** fresh construction tasks (identical cached starting gradient).
3. The matched-norm gain is evaluated on 32 independent evaluation tasks.

C = gain(U′) − gain(U).

**M6. Sensitivity** (priority 5).
- **Proposal sensitivity:** with G1's starting gradient fixed, the relative change of the self-proposal under a 5% perturbation of each group:
  - log α[0] and log α[1];
  - log σ[0] and log σ[1];
  - W_out and b_out;
  - two non-editable groups for reference.

  This is done for updaters G1 and 9C C_full s0.
- **Slot-0 share:** the fraction of each checkpoint's editable change lying in the slot-0 entries, which the single-slot mapping never reads.
- **Trust region:** whether it ever bound in 9D (max scaled candidate norm against the radius).

**M7. Two-step lookahead** (priority 6). Object G1, with 8 candidates:
- native proposals of G1, 9C C_small s0, C_full s0, D_small stage 3 s0, D_full stage 3 s0, 9D D s2, 9D B s2;
- plus an AdamW proposal.

For each candidate O′ = G1 + candidate:
- **immediate score:** selection-set AULC gain;
- **lookahead score:** selection-set gain of O″ = O′ + 0.03 × (O′'s self-proposal on fresh tasks);
- **reporting** (32 untouched tasks): the subsequent improvement O″ − O′ and the total O″ − G1.

## 3. Preregistered comparisons (all exploratory)

| id | comparison | statistic |
|---|---|---|
| Q1 | Do improved generators propose better modifications than G1? (direction at matched norm) | Per object: each updater's matched-norm AULC gain minus G1's, summarised by family. Paired over the same evaluation tasks. Uncertainty from a task bootstrap, plus cluster-level variation across checkpoints. |
| Q2 | Are learned proposals better than the controls? | Matched-norm gain of each updater against GD, AdamW and random (mean of 3 draws), per object |
| Q3 | Relation of A (solver teaching), B (generator improvement) and C (recursive potential) | Spearman correlations across checkpoints. Trajectory-**cluster bootstrap** (resampling clusters, 5,000 draws). Also correlations of cluster means. |
| Q4 | Is C > 0 for any family? | Mean C per family with a cluster bootstrap CI |
| Q5 | Headroom and recovery | Per cell: headroom and fraction recovered. Correlation of recovered gain with headroom across cells. Trend with rank. |
| Q6 | Does the single-slot mapping suppress generator improvements? | Slot-0 sensitivity (expected exactly 0 by construction) and the slot-0 share of each checkpoint's change |
| Q7 | Does lookahead change the ranking, and pick candidates with greater subsequent improvement? | Kendall τ between the immediate and lookahead rankings. Reporting-task subsequent and total improvement of the top-1 candidate under each criterion. |

**Claims kept separate:**
- **Recursive advantage:** Q1, Q4, and 9D's D against C.
- **Competitive advantage:** Q2, and the 9D comparison against B.
- **Headroom-relative recovery:** Q5.

**Order** (priority; budget gate at each stage): matrix → headroom → solver → recur → sensitivity → lookahead → analyze.
