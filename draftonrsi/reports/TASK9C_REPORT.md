# Task 9C report: generator-level successive improvement headroom

**Branch and rules.** Branch `impl/task9c`, from `design/task9` at `e344daa`. The run follows `TASK9C_PREREG.md` (`9edf386`) as amended by `TASK9C_PREREG_AMENDMENT1.md` (`45711a7`). Both were committed before any substantive run.
- **Not done:** no GPU, no ARC data, no new backbone, no recursion, no change to earlier results or to the Task 8 protected core.
- **Exploratory:** the results come from three task-stream seeds. CIs are descriptive (hierarchical bootstrap over stream seeds, then tasks), and **no certification is claimed**.

**Budget:** 868.5 of 1,200 CPU-s (`runs9c/cpu_ledger.json`). That includes a conservative 56 s charge for the seed-0 run stopped for Amendment 1. Whole-process CPU logged with `/usr/bin/time` is 821.6 s, excluding the stopped run and two short test invocations.

## 1. Summary

| question | answer |
|---|---|
| Does G1 have measurable room to improve? (H1) | **Yes.** Meta-training the full generator on the mixed distribution (C_full) cuts the primary K = 8 residual from 0.0720 to 0.0612: −0.0108 [−0.0138, −0.0081], or 15%. |
| Can the 70-parameter subset express useful improvements? (H2) | **Yes.** C_small: −0.0085 [−0.0102, −0.0069], or 12%. That is 78% of the full generator's gain. |
| Are ≥ 2 successive improvements achievable beyond the first? (H3) | **Not demonstrated under the tested conditions**, for the small subset **or** the full generator. Of D's three stages, only the third (unstructured rank 3–4) produced a meaningful gain on its own cells: +0.040 [0.036, 0.045], 27%. Stage 1 (structured r1–4) and stage 2 (unstructured r1–2) gave none: −0.0001 and −0.0002, with CIs including 0. |
| Do improvements transfer to unseen tasks? (H4) | **Yes**, for all four C and D arms. Held-out families show reductions with CI > 0, of 59–93% of the in-family relative gain. |
| Do gains survive a single global fix? (H5, diagnostic) | **D beats the schedule-matched single global modification E:** small κ_G = 0.71, D − E = 0.0033 [0.0015, 0.0052]; full κ_G = 0.73. The advantage comes from where D spends its budget (§4.3), not from accumulating several increments. |
| Retention (H6) | **No forgetting.** Original-distribution residual change ≥ −0.0011, CI upper bounds of the worsening < 0.01. C_full, D_small and D_full slightly *improve* retention. |
| Classification (Amendment 1) | **No successive improvement demonstrated under the tested conditions.** It is *not* an editable-interface limitation, because the full generator fails H3 too. The headroom that exists is concentrated in **one functional improvement**: better handling of high-rank unstructured edits, G1's documented out-of-distribution weakness (6C-T §9). |

## 2. Starting point and environment (before any training)

**Integrity:**
- `runs6ct/rank4/ckpt/main_G1.pt` has sha256 `341f827a…abce9e`;
- the stored validation residual 0.0604571 is reproduced exactly.

**Reproduction on fresh equivalent tasks** (100 per set, K = 8):

| set | 9C | published |
|---|---|---|
| familiar structured | 0.060 ± 0.004 | 0.057 |
| unfamiliar structured | 0.050 ± 0.003 | 0.050 |
| unstructured rank 4 | 0.172 ± 0.007 | 0.165 |

**Environment** (`srsi_meta/env9c.py`). This is the 6C-T environment: same W0 and original families, d = 16, rank-4 edit space, τ = 0.5. Structure and rank vary independently:
- structured edits of rank 1–4 from new 4-dimensional latent families;
- unstructured edits of rank 1–4.

All checks pass (`runs9c/envcheck.json`):
- every support is full rank;
- every edit has exactly its intended rank;
- every target is inside the trust region, analytically recoverable, and representable in the rank-4 space;
- no task is shared across namespaces.

**Held-out subspaces are only partly separated** from the construction families (largest principal cosine 0.94 / 0.90).

**Amendment 1 fixes** made before the runs:
- **Mixed-stream defect:** each structured rank had been sampled from only 3 of the 6 families (family parity tied to rank). It is corrected and tested, and the pilot was re-run on the corrected stream.
- **E schedule:** E was matched to D's optimiser resets and schedules.
- **Stopped run:** the pre-amendment seed-0 run is preserved in `runs9c/superseded_pre_amendment1/` and is not used.

## 3. Results

### 3.1 Normalised residual by number of updates

Primary set: 8 in-family cells, 320 tasks. Means over 3 stream seeds.

| version | K = 1 | 2 | 4 | **8** | 16 | AULC | held-out K = 8 | orig_in K = 8 | drift (rel., edited set) |
|---|---|---|---|---|---|---|---|---|---|
| A: G1 frozen | 0.897 | 0.716 | 0.345 | **0.0720** | 0.0263 | 0.399 | 0.0559 | 0.0509 | — |
| B_full: continued, original distribution | 0.896 | 0.716 | 0.349 | 0.0725 | 0.0251 | 0.399 | 0.0567 | 0.0520 | 0.012 |
| C_small | 0.893 | 0.691 | 0.310 | 0.0635 | 0.0257 | 0.381 | 0.0507 | 0.0507 | 0.104 |
| C_full | 0.892 | 0.680 | 0.300 | 0.0612 | 0.0253 | 0.375 | 0.0481 | 0.0464 | 0.016 |
| D_small: successive, bounded | 0.894 | 0.667 | 0.284 | 0.0608 | **0.0331** | 0.369 | 0.0505 | 0.0478 | 0.110 |
| D_full | 0.893 | 0.633 | 0.263 | **0.0572** | **0.0300** | **0.354** | 0.0492 | **0.0450** | 0.020 |
| E_small: single global, schedule-matched | 0.893 | 0.679 | 0.302 | 0.0640 | 0.0266 | 0.376 | 0.0525 | 0.0511 | 0.148 |
| E_full | 0.893 | 0.674 | 0.299 | 0.0612 | 0.0241 | 0.373 | 0.0499 | 0.0479 | 0.019 |
| rank-4 least-squares oracle | — | — | — | 3e-30 | — | — | — | — | — |

**Notes:**
- **B:** continued meta-training on G1's own distribution changes nothing. G1 had converged there.
- **D's horizon trade-off:** **D is worse than G1 at K = 16** (small 0.033, full 0.030, against 0.026), while better at K = 2–8. The final, rank-3–4 stage shifted the generator toward the meta-training horizon K = 8.
- **K = 1:** every version is about 0.89–0.90, which is little better than no edit.

### 3.2 Successive increments of D (K = 8; positive = better)

| increment | own cells | gain on own cells | rel. | share of positive primary gain on own cells | change on earlier stages' cells | change, primary set |
|---|---|---|---|---|---|---|
| **small 1** (structured r1–4) | S_in r1–4 | −0.0001 [−0.0013, 0.0013] | −0.2% | 0.60 | — | −0.0009 [−0.0021, 0.0003] |
| **small 2** (unstructured r1–2) | U r1–2 | −0.0002 [−0.0011, 0.0008] | −0.4% | 0.35 | stage 1: −0.0014 [−0.0029, −0.0001] (within the 0.01 margin) | −0.0025 [−0.0041, −0.0011] |
| **small 3** (unstructured r3–4) | U r3–4 | **+0.0403 [0.0357, 0.0450]** | **27%** | 0.67 | stage 1: +0.0061; stage 2: +0.0062 | +0.0147 [0.0128, 0.0166] |
| full 1 | S_in r1–4 | +0.0006 [−0.0010, 0.0024] | 1.2% | 0.21 | — | +0.0017 [−0.0015, 0.0042] |
| full 2 | U r1–2 | −0.0000 [−0.0037, 0.0047] | 0.0% | 0.14 | stage 1: +0.0016 | +0.0007 [−0.0051, 0.0055] |
| full 3 | U r3–4 | **+0.0367 [0.0298, 0.0446]** | **27%** | 0.65 | stage 1: +0.0046; stage 2: +0.0034 | +0.0123 [0.0085, 0.0169] |

**Functional novelty** (primary measure; correlation of per-task gain vectors between successive increments):
- small: inc1–inc2 0.09, inc2–inc3 −0.52;
- full: inc1–inc2 −0.29, inc2–inc3 −0.27.

Only one increment carries signal, so these correlations show no repeated *useful* increments, different or alike.

**Parameter-space cosine** between successive increments (diagnostic only): −0.55 to 0.69, varying across seeds.

### 3.3 Learning efficiency, wall-clock efficiency and retention (three separate conclusions; Amendment 1)

**Learning efficiency (per update).**
- **Matched error:** the target is A's primary K = 8 mean, 0.0720. Improved generator versions reach it in 7.6–7.8 updates against G1's 8.0, a 2–5% saving.
- **AULC:** improves from 0.399 to 0.354 (D_full), an 11% gain.
- **Against conventional optimisers at equal updates,** every generator version is better than all of them: SGD_dense needs 8.7 updates to reach the target, LoRA-Adam 18.3, Adam_dense 24.1, LoRA_SGD 41.0. This repeats 6C-T's equal-update result.

**Wall-clock efficiency.**
- **CPU time to matched error:** a generator update costs 0.64 ms, so G1 needs 5.10 ms and the best improved version (D_full) 4.85 ms. SGD_dense needs 0.53 ms, LoRA-Adam 1.43 ms, Adam_dense 1.58 ms.
- **At equal compute,** conventional optimisers reach near-zero residual: SGD_dense at K = 83 gives 0.0002; LoRA-Adam at K = 65 gives 0.0015.
- **Conclusion:** the generator is **not** competitive at equal compute, before or after improvement. Per Amendment 1 this is reported, not required.

**Retention** (orig_in, K = 8). No arm forgets:
- largest worsening: B_full, 0.0011 [−0.0031, 0.0011];
- C_full: +0.0045 [0.0018, 0.0071] better;
- D_full: +0.0059 [0.0024, 0.0094] better.

## 4. Interpretation (exploratory)

### 4.1 Where the headroom is

G1's residual is already low on structured edits of every rank and on low-rank unstructured edits:

| cell group | G1 K = 8 residual |
|---|---|
| structured r1–4 | 0.028–0.077 |
| unstructured r1–2 | 0.028–0.058 |
| unstructured r3 / r4 | **0.113 / 0.159** |

All reliable gains concentrate on the last group. Where other cells improve, the improvement appears **as a side effect of training on the hardest cells**:
- U r2 does not improve during stage 2 (0.056 → 0.058);
- it does improve after stage 3 (to 0.045);
- C_full reaches 0.044 on it.

On this environment, the available generator improvement behaves like **one functional improvement**: better adaptation to high-rank unstructured edits.

### 4.2 Why stages 1 and 2 gave nothing

They were **not trust-region-limited**: 0 projections in every stage-1 and stage-2 run.

**Optimisation failure cannot be separated cleanly from absent headroom.** The preregistered optimisation check uses single-minibatch training-objective values. Those are too noisy to classify, so the check is reported in `runs9c/analysis.json` but not used.

**The held-out evaluation suggests little independent headroom in those cells** for this optimiser and budget:
- 80 steps on their cells did not improve them;
- training on harder cells did.

### 4.3 Why D beats E (H5)

D and E have the same tasks, steps, optimiser resets and schedules. D's final stage spends all 80 steps on the one high-headroom group (unstructured r3–4), while E spreads its 240 steps over all cells.

So D's gain, about 40% larger than E's (κ_G = 0.71), comes from a **budget-allocation (and recency) effect** of the curriculum order. It is not evidence of several accumulated increments.

Two confounds are untested:
- **order:** only increasing-difficulty order was run, as preregistered;
- **bound geometry:** D's stage-3 small-subset run was bound-limited (54–59 of 80 steps projected).

### 4.4 Variation

On gains over A (primary set, small subset):

| arm | s.d. across task streams | s.d. across training seeds |
|---|---|---|
| D_small | 0.0010 | 0.0005 |
| E_small | 0.0008 | 0.0008 |

Both are small relative to the gains of about 0.008–0.011. With three seeds, seed-level variance is only roughly estimated.

## 5. Failure classification (preregistered taxonomy, Amendment 1)

| label | status |
|---|---|
| insufficient headroom | **no**, overall: H1 passes, 15% |
| limited editable parameters | **no**: H2 passes, 78% of the full gain |
| editable-interface limitation | **no**: the full generator fails H3 too |
| optimisation failure | **not determinable** from the preregistered check (too noisy). Stages 1–2 were not bound-limited. |
| forgetting | **no**: H6 passes for every arm. **But** D trades K = 16 performance for K ≤ 8 gains (§3.1). |
| captured by a single global fix | **no**: D is better than E. Diagnostic only. |
| insufficient evidence | **no** for the main contrasts: their CIs are tight. **Yes** for any conclusion about seed-level variance (3 seeds). |
| **What failed** | **successive improvement (H3):** only one of three successive generator modifications produced a functional gain. The headroom is concentrated in one functional dimension. |

## 6. PSV evidence requirements (planning only; no certification)

**Unit:** one independent lifetime, i.e. a full D run on one task stream, scored by its mean paired gain on the fixed primary set. Observed D_small gains: μ = 0.0112, s.d. = 0.0010 (3 lifetimes).

**Preregistered estimate** (betting e-process from `srsi_persist/psv.py`, gain range [−1, 1]):

| arm | H₀: gain ≤ 0, α₁ = 0.0304 | H₀: gain ≤ 0, α₂ = 0.0076 | H₀: gain ≤ 0.005, α₁ |
|---|---|---|---|
| D_small | about 389 lifetimes | about 527 | about 704 |
| D_full | about 297 | about 402 | about 451 |

**Post-hoc sensitivity, not preregistered** (`runs9c/posthoc_psv_range.json`):
- **What drives the estimate:** the betting fraction is capped by the assumed outcome range, and that cap dominates.
- **Narrower ranges:** with a range of ±0.1 the requirement falls to about 41 lifetimes; with ±0.05, about 22 (D_small, α₁).
- **Condition for using them:** a narrower range is valid only if it is fixed a priori, for example by a preregistered clip of the lifetime gain.

**Implication for generator self-modification.** Verifying generator changes with lifetimes as units is expensive. Its practicality depends on:
- **outcome range:** a justified narrow range;
- **per-lifetime cost:** cheap lifetimes (each D lifetime here cost about 60 CPU-s of meta-training and evaluation).

## 7. Implications for the next task (generator self-modification)

1. **G1 is improvable,** by about 15% at K = 8 on a broader distribution, and the 70-parameter subset expresses most of it (78%). That is enough to exercise a self-modification loop mechanically.
2. **Successive *functional* improvements were not demonstrated in this environment.** A self-modification loop here should be expected to produce **one** real improvement and then plateau. That parallels the Task 8 flood-fill result at the generator level. Distinguishing "the mechanism stops improving" from "the environment ran out" will need the global-fix and per-cell controls used here.
3. **Watch the horizon trade-off.** Improvements targeted at K = 8 degraded K = 16. Acceptance should evaluate the full learning curve, or a declared horizon, not a single K.
4. **Trust radius matters** for the small interface: stage 3 was bound-limited.
5. **Wall-clock dominance** of conventional optimisers at equal compute is unchanged by these improvements.

## 8. Files

- `reports/TASK9C_PREREG.md`, `reports/TASK9C_PREREG_AMENDMENT1.md`, `reports/TASK9C_REPORT.md`
- `srsi_meta/env9c.py`
- `scripts/task9c.py`, `scripts/task9c_analyze.py`
- `tests/test_task9c.py` (10 pass)
- `runs9c/`:
  - `verify.json`, `envcheck.json`, `profile.json`, `pilot.json`, `tune.json`, `baselines.json`
  - `evals_s{0,1,2}_t0.json`, `evals_s0_t{1,2}.json`
  - `analysis.json`, `posthoc_psv_range.json`
  - `ckpt/` (41 generator versions)
  - `cpu_ledger.json`, `process_time.log`, `log_*.txt`
  - `superseded_pre_amendment1/` (not used)
