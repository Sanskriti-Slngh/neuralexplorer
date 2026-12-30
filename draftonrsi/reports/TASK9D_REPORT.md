# Task 9D report: first recursive generator self-modification experiment

**Branch and rules.** Branch `impl/task9d`. The run follows `TASK9D_DESIGN.md` (`20d707f`) as amended by `TASK9D_AMENDMENT1.md` (`f063dab`). The frozen rule and code (`e764b06`) were committed **before** substantive execution.
- **Not done:** no GPU, no ARC, no architecture change, no new learned network.
- **Exploratory:** three task-stream seeds. Progression used **provisional** acceptance. **No modification was formally certified.**

**Compute:**
- **experiment:** 581.2 of 800 CPU-s (`runs9d/exp_ledger.json`, including 1.9 s of tests);
- **implementation and calibration of the earlier task:** 19.0 of 300 (`runs9d/cpu_ledger.json`).

## 1. Summary

| question | answer (exploratory) |
|---|---|
| Does recursion initiate? | **Yes, in all 3 seeds.** The shared generation-0 candidate was provisionally accepted in every seed, so from generation 1 D's proposals came from its **modified** generator, and C's from G1. |
| First generation where C and D diverge | **Generation 1** in every seed, numerically: different proposals and selection scores. **Functionally, C and D never diverged:** in all 18 generations they selected the same candidate label and reached the same decision. |
| Does D improve over C? | **No measurable difference.** Final-set AULC D − C = +0.0000 [0.0000, 0.0001]; K8, K16 and retention are also ≈ 0. The accepted generation-0 change to D's updater was tiny: 0.4–1.4% relative change of the editable subset. |
| Cumulative improvement relative to G1 (fresh 9D final sets) | **C and D:** AULC −0.0054 [−0.0115, −0.0018] (about 1.3%); K8 −0.0018; K16 worse by 0.0009 (CI [−0.0011, 0.0032], not significant); retention improves by 0.0017. **B:** AULC −0.0166 [−0.0292, −0.0072] (about 4%); K8 −0.0052; **K16 worse by 0.0039 [0.0013, 0.0068]**; retention improves by 0.0043. |
| Do accepted improvements persist on independent reporting tasks? | **Mostly yes, with small magnitudes.** 5 of 6 acceptances in each of C and D replicated in sign on the fresh reporting tasks. Seed 2's generation-5 acceptance (+0.0003 on acceptance tasks) did **not** replicate (−0.0009). |
| Learned self-modification against external AdamW | **B gained more AULC than C/D** (D − B = −0.0112 [−0.0175, −0.0042]), but **this is not an equal-compute comparison**: B used 3× the gradient evaluations and took larger steps, and it **degraded K16** where C/D did not. |
| Formal certification | **Never achieved** (0 of 19 provisional acceptances: 6 in C, 6 in D, 7 in B). Every PSV window remained open at 64 + 32 units, as expected (9C §6). |
| Stage-3 control (9C) | Stage 3 **directly from G1** reaches K8 0.0612 against 0.0608 after stages 1 → 2 → 3 (means over seeds). **Stages 1–2 added little to the final result.** 9C's larger stage-3 increment (0.0147 against 0.0105 from G1) arose because stages 1–2 first *worsened* the generator (0.0720 → 0.0754). |

**Interpretation.** In this environment, recursion is mechanically initiated, but it **does not yet produce a measurable recursive benefit**. Three things explain this:
- **(i) Tiny accepted modifications:** the selection favoured the smallest useful scales (0.01–0.1 of a proposal). D's updater therefore stayed within about 1% of G1, and its proposals barely changed.
- **(ii) Small available gains:** C/D's cumulative AULC gain is about 1.3%. This matches Task 9C's finding that the available headroom is limited and concentrated.
- **(iii) Weak self-step:** the learned rule's own self-step is a weak optimiser for its parameters at its native step size (the pre-registered calibration finding).

Per the amendment, the absence of a D − C difference is **not** evidence against recursive benefit in general. It shows that this configuration produced updater changes too small to matter.

## 2. Calibration and frozen rule (pre-execution; `runs9d/calibration.json`)

Post-trajectory against in-trajectory scaling, from G1, on 3 independent calibration batches (16 construction / 64 held-out tasks). The values are held-out AULC gains; positive is better.

| batch | post 0.01 / 0.03 / 0.1 | in 0.01 / 0.03 / 0.1 |
|---|---|---|
| 0 | −0.0015 / −0.0060 / −0.0280 | −0.0019 / −0.0058 / −0.0235 |
| 1 | +0.0018 / +0.0042 / +0.0063 | +0.0025 / +0.0037 / +0.0064 |
| 2 | +0.0006 / +0.0015 / +0.0036 | +0.0006 / +0.0014 / +0.0037 |

- **Scores** (mean of each batch's best scale): post 0.00280, in 0.00275.
- **Choice:** the difference is below 0.001, so the pre-declared rule keeps **post-trajectory** scaling.
- **The two modes are practically equivalent at these scales.** In-trajectory proposal norms (0.004–0.037) are about c × the unscaled norm (0.37–0.42).

## 3. Per-generation outcomes (selected candidate → provisional decision)

**C and D** (identical labels and decisions in every generation):

| seed | g0 | g1 | g2 | g3 | g4 | g5 |
|---|---|---|---|---|---|---|
| 0 | ×0.03 **accepted** (shared) | no-change | no-change | ×0.03 rejected | no-change | ×0.01 rejected |
| 1 | ×0.03 **accepted** (shared) | no-change | no-change | no-change | no-change | no-change |
| 2 | ×0.1 **accepted** (shared) | ×0.1 rejected | ×0.1 **accepted** | ×0.01 **accepted** | no-change | ×0.01 **accepted** |

**B (AdamW):**

| seed | g0 | g1 | g2 | g3 | g4 | g5 |
|---|---|---|---|---|---|---|
| 0 | lr 0.01 rejected | lr 0.01 **accepted** | no-change | lr 0.001 rejected | no-change | no-change |
| 1 | lr 0.01 **accepted** | rejected | no-change | rejected | rejected | no-change |
| 2 | lr 0.01 **accepted** | rejected | **accepted** | **accepted** | **accepted** | **accepted** |

**Counts:**
- **Accepted:** C 6, D 6 (the same generations), B 7.
- **Certified:** 0.
- **Rejected:** rejections came from the verifier's K16 or retention criteria, or a non-positive AULC on the acceptance tasks. Example: seed 2, g1, where acceptance K16 was −0.011 and retention −0.011.

## 4. Persistence and per-generation learning curves (fresh reporting tasks; never used for selection or acceptance)

Change of the head relative to G1 on the reporting tasks (48 mixed + 24 retention per seed; positive = better), after the last generation:

| seed | arm | AULC | K1 | K8 | K16 | retention |
|---|---|---|---|---|---|---|
| 0 | C = D | +0.0018 | +0.0005 | +0.0010 | +0.0002 | 0.0000 |
| 0 | B | +0.0153 | +0.0029 | +0.0047 | −0.0003 | −0.0027 |
| 1 | C = D | +0.0025 | +0.0003 | −0.0003 | +0.0042 | +0.0012 |
| 1 | B | +0.0076 | +0.0016 | +0.0004 | +0.0037 | +0.0012 |
| 2 | C | +0.0129 | +0.0016 | +0.0062 | +0.0005 | +0.0085 |
| 2 | D | +0.0131 | +0.0017 | +0.0063 | +0.0013 | +0.0088 |
| 2 | B | +0.0298 | +0.0017 | +0.0071 | −0.0037 | +0.0071 |

**Persistence:**
- **Accumulation:** improvements were kept across later generations because the head changed only on acceptance.
- **Replication:**
  - 5 of the 6 acceptances in each of C and D showed a reporting-task AULC change of the same sign as their acceptance-set gain.
  - Seed 2, g5 did not replicate (acceptance +0.0003, reporting −0.0009).
  - B's acceptances all replicated in sign: reporting gains of +0.001 to +0.015 per acceptance.

**K16 and retention against the previous head and against G1.** Per generation, in `runs9d/analysis.json`:
- **C and D:** never worse than G1 at K16 at the end of a seed, and never worse in retention.
- **B:** ends worse than G1 at K16 in seeds 0 and 2. On the final sets: K16 worse by 0.0039 [0.0013, 0.0068].

## 5. Final evaluation (fresh 9D sets, 40 tasks per set; held-out subspaces H9D0–H9D3 new)

Paired against A (positive = better). Means are taken over the 3 seeds' final heads.

| metric | C | D | B | D − C | D − B |
|---|---|---|---|---|---|
| AULC, primary (8 cells) | +0.0054 [0.0018, 0.0115] | +0.0054 [0.0018, 0.0116] | +0.0166 [0.0072, 0.0292] | +0.0000 [0.0000, 0.0001] | −0.0112 [−0.0175, −0.0042] |
| AULC, new held-out subspaces + orig_out | +0.0060 | +0.0060 | +0.0171 | — | — |
| K8, primary | +0.0018 | +0.0018 | +0.0052 | −0.0000 | −0.0034 |
| K16, primary | −0.0009 [−0.0032, 0.0011] | −0.0009 | **−0.0039 [−0.0068, −0.0013]** | +0.0000 | **+0.0030 [0.0009, 0.0049]** |
| K1, primary | +0.0005 | +0.0005 | +0.0011 | +0.0000 | −0.0006 |
| retention (orig_in, K8) | +0.0017 [0.0001, 0.0043] | +0.0017 | +0.0043 [0.0007, 0.0090] | — | — |

**Absolute means:** A has AULC 0.4001 and K8 0.0711. The final C/D heads reach AULC 0.3886–0.3984; B's reach 0.3707–0.3930.

**Secondary 9C sets** (20 per set, historical): the ranking is the same (AULC on the primary cells): A 0.406; C ≈ D 0.393–0.404; B 0.376–0.398.

**Editable drift from G1** (relative): C and D 0.4% / 0.4% / 2.5% (seeds 0 / 1 / 2); B 5.3% / 3.6% / 14.0%.

## 6. Proposal direction and magnitude across generations

**C and D:**
- **Magnitude:** unscaled 2-step proposals had norms of 0.36–0.58. Their cosine with the first-step negative gradient was 0.51–0.85, with no trend across generations.
- **Successive selections:** the cosine between successive *selected* proposals varied from −0.29 to 0.89, with no consistent direction.
- **D versus C:** D's proposal norms differed from C's in the third decimal after generation 0. That is the measurable trace of the modified updater.

**B:** AdamW proposals had norms of 0.015 (lr 0.001) to 0.15 (lr 0.01), with cosine 0.15–0.57.

## 7. Compute (reported separately; no equal-budget claim)

Per seed (6 generations):

| arm | task-level gradient evaluations | candidates | K-curve task evaluations (selection + acceptance) | CPU proposals (s) | CPU generation total (s) | shared with C |
|---|---|---|---|---|---|---|
| C | 384 | 42 | 1,136–1,648 | 2.4–2.7 | 27–38 | — |
| D | 384 | 42 | same as C | 2.4–2.6 | 27–38 | 1 generation (g0) |
| B | **1,152** (3 trajectories per batch) | 42 | 1,392–1,776 | 7.5–7.7 | 37–46 | — |

**Where the CPU went:**
- per-generation reporting: 1.1–5.6 s per arm and seed;
- final evaluation: 112.9 s;
- stage-3 control: 47.2 s;
- secondary 9C: 57.3 s;
- calibration: 28.9 s.

**Per-update cost** of every generator version is unchanged (same architecture). Selection and verification dominate the cost of a generation, not proposal construction.

## 8. Stage-3 control (Task 9C; identical stage-3 experience and settings; `runs9d/s3_control.json`)

K8 on the 9C primary cells:

| seed | G1 | stage 3 only (from G1) | stages 1 → 2 | stages 1 → 2 → 3 | stage-3 increment from G1 | stage-3 increment after 1 → 2 |
|---|---|---|---|---|---|---|
| 0 | 0.0720 | 0.0618 | 0.0759 | 0.0618 | 0.0102 | 0.0141 |
| 1 | 0.0720 | 0.0613 | 0.0758 | 0.0605 | 0.0107 | 0.0152 |
| 2 | 0.0720 | 0.0612 | 0.0746 | 0.0599 | 0.0108 | 0.0147 |

**Findings:**
- **Final performance:** stage 3 only is nearly the same as stages 1 → 2 → 3 (difference 0.0000–0.0013, favouring the full sequence).
- **Why the increment looked larger:** it is larger after stages 1–2 mainly because those stages first degraded K8.
- **K16:** both routes degrade it relative to G1 (0.0349–0.0363 and 0.0325–0.0340, against 0.0263).
- **Bound:** binding (49–55 of 80 steps projected).

**Conclusion:** Task 9C's stage sequence did **not** produce successive improvement beyond what stage 3 alone gives.

## 9. Limitations and what this does not show

- **Seeds:** three; all CIs are exploratory. **No certification**, so no statistical guarantee applies to any accepted modification.
- **Scale grid:** the only tested scales were calibrated on G1. As a consequence, the accepted D updater changes were tiny, so this experiment **could not test** whether a substantially modified updater proposes better modifications.
- **B versus C/D confounds:** gradient count (3×), step-size range and candidate structure differ, so B's advantage is not an equal-compute result. B's gains came with a K16 cost.
- **Coverage:** one environment (the 6C-T linear environment), one editable interface (70 parameters), one gradient order (first).

## 10. Files

- `reports/TASK9D_AMENDMENT1.md`, `reports/TASK9D_REPORT.md`
- `srsi_meta/selfmod.py`, `scripts/task9d.py`, `scripts/task9d_analyze.py`, `tests/test_task9d.py` (9 pass)
- `runs9d/`:
  - `calibration.json`, `frozen_config.json`
  - `exp_s{0,1,2}.json` (full histories, versions, accounting, reporting curves)
  - `final_eval.json`, `s3_control.json`, `secondary_9c.json`, `analysis.json`
  - `exp_ledger.json`, `process_time.log`, `log_*.txt`
