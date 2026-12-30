# Task 9E report: does improving the generator improve its ability to propose further generator improvements?

**Branch and rules.** Branch `impl/task9e`, from `9edb474`. The run follows the preregistration `TASK9E_PREREG.md` (`26f8e57`), committed before any substantive run. Diagnostic only, on existing checkpoints:
- **Not done:** no generator training, no architecture change, no ARC.
- **Budget:** CPU, about 412 of 600 CPU-s (`runs9e/cpu_ledger.json`).
- **Exploratory, no certification.**

**Reporting rules** (per the reviewer's clarification):
- **Recursive advantage** (does an improved updater propose better changes?) and **competitive advantage** (against conventional or external optimisation) are separate claims.
- Gains are judged **relative to the available headroom**.

## 1. Summary

**Where the lack of recursive benefit in 9D comes from:**

| candidate cause | evidence | verdict |
|---|---|---|
| **Self-proposals are almost invariant to which generator proposes** | On object G1, the 38 learned updaters' proposals have pairwise cosine 0.99 on average (minimum 0.96). Improved 9C generators, including full-generator meta-training, propose almost exactly G1's direction. A 5% perturbation of any editable group changes the proposal by only 1.4–3.5%. | **Main cause.** The self-proposal is dominated by fixed computation on the identical starting gradient (the conventional Adam-like term), and differences between updaters barely reach it. |
| Mismatch between solver-learning ability and self-improvement ability | A (solver teaching) against B (generator improvement): Spearman −0.09 [−0.33, 0.20]. A against C (recursive potential): −0.25 [−0.59, 0.10]. Cluster bootstrap, 22 trajectory clusters. | **Present.** Better solver-learners are not better generator-improvers, nor better recursive improvers. |
| Insufficient updater change (9D) | 9D changed its updater by < 1.4%. But even 9C generators that changed far more, with A gains up to 0.054 AULC, propose the same direction. | **Contributes, but is not sufficient to explain the result.** |
| Single-slot mapping | Slot-0 entries have exactly zero effect, by construction. They hold on average 4.4% (maximum 33%) of the improved checkpoints' squared editable change. | **Minor.** |
| Trust region | Never binds: maximum scaled candidate norm 0.058 against radius 0.287, in 9D and in this matrix. | **Not a cause.** |

**Recursive advantage** (Q1, Q4). Not demonstrated under the tested conditions:
- **Q1:** improved generators against G1 as updaters, matched norm: AULC +0.00002 [−0.000002, 0.00004].
- **Q4:** recursive potential C (does U's own self-modification make it a better proposer?): mean −0.00003 [−0.00005, 0.0000003]; 18 of 38 checkpoints positive.

**Competitive advantage** (Q2), matched-norm direction quality:
- **Against controls:** learned proposals beat AdamW (+0.0003) and random directions (+0.0005).
- **Against gradient descent:** learned proposals beat it by +0.0029, but this control overshot: its second step reversed direction (§4.2).
- **Size:** all absolute differences are small.

**Headroom-relative recovery** (Q5):
- **Externally achievable improvement:** 9C C_small, the same 70-parameter interface, trained externally, gives AULC headroom of 0.017 over G1. The full-generator ceiling (9C C_full) gives 0.024.
- **Fraction recovered:**

  | 9D head | share of the 70-parameter headroom | share of the full ceiling |
  |---|---|---|
  | self-modified C heads (mean of 3 seeds) | **28%** | 20% |
  | recursive D head, seed 2 (4 accepted modifications) | **64%** | — |
  | AdamW B heads | 94% | — |

- **Across cells:** recovered gain correlates moderately with headroom (Spearman 0.48 over 8 cells).
- **Across difficulty:** recovery has no clear rank trend (fractions 0.12–0.41 per cell; §3).

**Lookahead** (Q7). Two-step lookahead **changes the ranking** (Kendall τ = 0.00). Its top-1 candidate had slightly larger subsequent and total improvement on untouched reporting tasks than the immediate top-1 (0.00203 against 0.00188 subsequent). The differences are tiny, and selecting the candidate matters little: every candidate's subsequent self-update gained about 0.002.

## 2. Controlled updater × object matrix (M1; `runs9e/matrix.json`)

**Setup:** 38 learned updaters plus GD, AdamW and random, across 4 objects. For each object, every updater received identical construction tasks and an identical cached starting gradient. Evaluation used 32 tasks plus 12 retention tasks.

**Matched-norm AULC gain** (‖Δ‖ = 0.012; positive = better), selected updaters:

| updater ↓ \ object → | G1 | 9C C_small s0 | 9C C_full s0 | 9C D_full stage 3 s0 |
|---|---|---|---|---|
| G1 | +0.0026 | +0.0016 | −0.0003 | −0.0024 |
| 9C C_full s0 | +0.0025 | +0.0015 | −0.0003 | −0.0024 |
| 9C D_small stage 3 s0 | +0.0024 | +0.0014 | +0.0002 | −0.0024 |
| 9D D s2 (recursive) | +0.0025 | +0.0016 | −0.0001 | −0.0024 |
| 9D B s2 (AdamW-modified) | +0.0022 | +0.0015 | +0.0002 | −0.0023 |
| GD (control) | −0.0071 | −0.0011 | −0.0011 | −0.0010 |
| AdamW (control) | +0.0007 | +0.0006 | +0.0005 | −0.0014 |
| random (3 draws, control) | −0.0003 | −0.0001 | 0.0000 | −0.0000 |

**Family means over objects** (matched-norm AULC gain): every learned family lies between +0.00035 and +0.00045. G1 is at +0.00039 and the 9D D head at +0.00044. Native-scale gains are similar (+0.0004 to +0.00055).

**Main observations:**
- **Proposals barely depend on the updater:**

  | object | mean pairwise cosine of learned proposals | minimum |
  |---|---|---|
  | G1 | 0.990 | 0.962 |
  | C_small | 0.985 | 0.924 |
  | C_full | 0.973 | 0.881 |
  | D_full stage 3 | 0.959 | 0.811 |

  The cosine of learned proposals with the AdamW control is 0.29–0.50, so the learned rule does *not* simply reproduce AdamW.
- **Improvement depends on the object:** learned proposals improve the unimproved objects (G1, C_small) but **harm the already improved D_full stage-3 object** (about −0.0024 for every learned updater). Less headroom remains there, and the same direction overshoots.
- **Raw proposal norms** are 0.33–0.52. Their cosine with the negative starting gradient is 0.53–0.77.
- **Efficiency on object G1:** learned updaters give about 8e−5 matched AULC per task-gradient evaluation (32 evaluations), against AdamW's 2e−5. Per proposal CPU-second, native learned proposals gain about 0.024, against AdamW's 0.0006. These efficiency figures are dominated by the native step sizes and are not an equal-magnitude comparison.

## 3. Headroom and fraction recovered (M2; `runs9e/headroom.json`; 16 fresh tasks per cell)

Values are AULC gains over G1. "70-param ext." is 9C C_small (mean of 3 seeds); "full ext." is 9C C_full; "9D C" is the self-modified heads (mean of 3 seeds).

| cell | G1 AULC | headroom: 70-param ext. | headroom: full ext. | 9D C (self-mod) | 9D D s2 | 9D B (AdamW) | fraction 9D C / 70-param |
|---|---|---|---|---|---|---|---|
| S r1 | 0.300 | 0.0155 | 0.0107 | 0.0018 | 0.0072 | 0.0163 | 0.12 |
| S r2 | 0.370 | 0.0196 | 0.0315 | 0.0061 | 0.0132 | 0.0173 | 0.31 |
| S r3 | 0.400 | 0.0193 | 0.0265 | 0.0049 | 0.0091 | 0.0136 | 0.25 |
| S r4 | 0.426 | 0.0144 | 0.0145 | 0.0043 | 0.0108 | 0.0157 | 0.30 |
| U r1 | 0.354 | 0.0126 | 0.0185 | 0.0051 | 0.0109 | 0.0140 | 0.41 |
| U r2 | 0.425 | 0.0185 | 0.0289 | 0.0070 | 0.0131 | 0.0147 | 0.38 |
| U r3 | 0.437 | 0.0154 | 0.0314 | 0.0041 | 0.0105 | 0.0157 | 0.26 |
| U r4 | 0.484 | 0.0212 | 0.0329 | 0.0052 | 0.0127 | 0.0215 | 0.24 |
| **mean** | | **0.0170** | **0.0244** | **0.0048** | **0.0109** | **0.0161** | **0.28** |

**Reading the table:**
- **Headroom is small everywhere.** It is about 4–5% of G1's AULC, and similar across ranks (0.014–0.019 by rank).
- **Self-modification recovers a consistent fraction in every cell.** The recursive head with the most accepted modifications (D s2) recovers about two thirds.
- **Retention** (orig_in, K8): 9D self-modified heads 0.054–0.058; G1 0.059; external C_small 0.048–0.051.
- **Interpretation rule (Amendment):** reaching a large fraction of externally achievable improvement is a headroom-relative measure. It is **not** by itself evidence that recursion caused the improvement. In 9D the frozen-updater arm C reached the same result as the recursive arm D.

## 4. A, B and C, and their relationships (M3–M5; `runs9e/solver.json`, `runs9e/recur.json`)

### 4.1 Results

**Definitions:**
- **A:** AULC gain of each updater over G1 as a task-local learner on 32 fresh solver tasks. Range −0.003 to +0.054; the 9C full-generator checkpoints are the best solver-learners.
- **B:** mean matched-norm generator-improvement gain over the 4 objects (§2).
- **C:** recursive potential: U modifies itself (U′ = U + 0.03 Δ); then U′ and U each propose for G1 on independent fresh tasks, and C = gain(U′) − gain(U).

**Relationships** (Spearman across 38 checkpoints; trajectory-cluster bootstrap over 22 clusters; also correlations of cluster means):

| pair | Spearman | cluster bootstrap 95% | cluster-mean Spearman |
|---|---|---|---|
| A – B | −0.09 | [−0.33, 0.20] | 0.06 |
| A – C | −0.25 | [−0.59, 0.10] | 0.05 |
| B – C | −0.15 | [−0.49, 0.16] | −0.10 |

**C by family** (cluster bootstrap): most families' CIs include 0. Two exceptions are **negative**:
- 9C D_small stage 3: −0.00020 [−0.00023, −0.00017];
- 9D B: −0.00011 [−0.00013, −0.00007].

No family shows C > 0 with a CI excluding 0. Overall: 18 of 38 positive, mean −0.00003.

### 4.2 Controls: limitation

The GD control used a fixed learning rate of 0.05, chosen before the run. On objects G1 and C_full, its two-step trajectory **overshot and reversed**: cosine with the negative starting gradient −0.98 and −0.80. Its matched-norm direction is therefore an artefact, and the large learned-over-GD margin should not be read as a direction-quality result. The AdamW and random controls are unaffected.

## 5. Sensitivity (M6; `runs9e/sensitivity.json`)

Relative change of G1's self-proposal (object G1, fixed starting gradient) under a 5% perturbation of each group:

| group | updater G1 | updater 9C C_full s0 |
|---|---|---|
| log α[0] (slot 0) | **0** | **0** |
| log α[1] (slot 1) | 0.026 | 0.023 |
| log σ[0] (slot 0) | **0** | **0** |
| log σ[1] (slot 1) | 0.035 | 0.014 |
| W_out (coord_out.weight) | 0.022 | 0.029 |
| b_out (coord_out.bias) | 0.031 | 0.019 |
| FiLM (non-editable) | 3e−7 | 2e−6 |
| coord2 (non-editable) | 0.092 | 0.116 |

**What this shows:**
- **Slot 0** has exactly zero effect, as designed. That holds only 4.4% of the checkpoints' editable change on average, so the single-slot mapping is a minor suppressor.
- **The editable subset has a sub-proportional effect** on proposals: 5% → 1.4–3.5%.
- **FiLM is inert** for self-proposals (1e−7 to 1e−6). The self-level context therefore has essentially no modulating effect, which is consistent with FiLM saturation reported in 6C-T.
- **The non-editable coordinate MLP (coord2) has the largest effect** (9–12%), and it is outside the 70-parameter interface.

## 6. Two-step lookahead (M7; `runs9e/lookahead.json`; object G1, 8 candidates)

| candidate (proposer) | immediate (selection) | lookahead (selection) | reporting: subsequent O″ − O′ | reporting: total O″ − G1 |
|---|---|---|---|---|
| G1 | −0.00008 | 0.00170 | 0.00212 | 0.00234 |
| 9C C_small s0 (**top-1 immediate**) | 0.00029 | 0.00139 | 0.00188 | 0.00215 |
| 9D D s2 (**top-1 lookahead**) | 0.00014 | 0.00175 | 0.00203 | 0.00234 |
| others | see file | | | |

**Findings:**
- **Ranking:** Kendall τ (immediate against lookahead) is 0.00, so the rankings differ substantially.
- **Top-1 choice:** the lookahead top-1 had slightly greater subsequent improvement on untouched tasks.
- **But every candidate's subsequent self-update gained about 0.0018–0.0021,** an order of magnitude more than the immediate differences between candidates. The second self-update's gain depends on its construction batch far more than on which candidate preceded it.
- **Immediate predicts little:** the correlation of the immediate score with subsequent improvement is 0.12.

## 7. Interpretation

1. **The central obstacle to recursive benefit:** in this mechanism, the generator's self-proposal is **nearly invariant to the generator's own parameters**.
   - Improved generators, whether by external meta-training (9C) or self-modification (9D), produce proposals with cosine ≥ 0.96 to G1's on the same inputs.
   - So improving the generator cannot materially change the next proposal. The recursive loop has almost no channel through which its improvement can matter.
   - The editable subset reaches the proposal only weakly. The FiLM context path is inert, and the most influential network (coord2) lies outside the editable interface.
2. **Solver-learning ability and self-improvement ability are unrelated** across 38 checkpoints and 22 trajectories. Training the generator to adapt solvers better (9C) did not make it a better self-modifier.
3. **Self-modification does recover part of the available improvement:** 28% on average, and 64% in the run with four acceptances, relative to externally trained improvement of the same interface, consistently across task cells. That is a **competitive or recovery** result, not a recursive one: the frozen updater (C) reached the same result as the recursive one (D) in 9D.
4. **Construction-batch variance dominates updater differences** (lookahead §6; 9D calibration). Proposal quality is limited by data noise in the 16-task construction batch more than by the proposer.

**Exploratory, no certification.** "Not demonstrated under the tested conditions" applies to every recursive-advantage claim.

## 8. Deviations from the preregistration

- **Q1 uncertainty:** per-task values were not stored in the matrix (only per-cell means). Q1 and Q2 uncertainty therefore comes from variation across checkpoints and trajectory clusters (and across objects), not from a per-task bootstrap.
- **GD control:** it overshot at its pre-fixed learning rate (§4.2).
- **9D intermediate versions:** the seed-2 intermediate accepted versions were unavailable (only hashes were stored) and were not regenerated.

## 9. Files

- `reports/TASK9E_PREREG.md`, `reports/TASK9E_REPORT.md`
- `scripts/task9e.py`, `scripts/task9e_analyze.py`
- `srsi_meta/selfmod.py` (cached starting gradient; GD control)
- `runs9e/`: `verify.json`, `profile.json`, `matrix.json`, `headroom.json`, `solver.json`, `recur.json`, `sensitivity.json`, `lookahead.json`, `analysis.json`, `cpu_ledger.json`, `process_time.log`, `log_*.txt`
