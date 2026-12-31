# S0 report: end-to-end prototype of the looped self-improvement architecture on ARC-Mini (2026-12-31)

**Plan:** `reports/LOOPED_RSI_S0_PLAN.md`, approved with the isolation correction (§3.2).
**Branch:** `impl/looped-rsi-s0`.
**Compute:** Mac only, 1,233.7 of 3,600 Mac-s. No rental and no GPU credits used. No S1 training, no ARC-AGI-2 download.

## Verdict

**S0 passes.** All 19 acceptance tests pass, plus 18b, a check that the isolation test detects a planted leak: 18 test functions, 0 failures.

The preregistered 12-task prototype run went through the whole architecture end to end:
1. load a problem with no test output exposed;
2. run the looped base and capture its trajectory;
3. adapt on demonstrations;
4. generate a persistent trunk modification;
5. verify it on held-out demonstrations of *other* tasks;
6. accept or reject;
7. exact rollback;
8. carry an accepted modification into a second, different problem.

**No scientific claim is made.** The base and the head are smoke-trained only, and P1 accuracy is 0 of 12.

## 1. What was built (`srsi_lrsi/`)

| file | role |
|---|---|
| `trm_lite.py` | TRM port (MIT notice kept): weight-shared 2-layer recursion, deep-supervision steps, Q-halt; 8 trunk matrices plus φ₀ as editable "matrices"; `StepRecord` per step |
| `sources.py` | `LearnerTask` (demonstrations without h(σ), test inputs; no outputs); `ReservedVault` with one capability per role; ARC-Mini v3 checked against `manifest.json` |
| `evaluator.py` | out-of-process evaluator (spawn): primary submission once per uid, checkpoint receipts, report only after close |
| `fast_state.py` | invertible D8 × colour augmentations; `adapt` (AdamW on the per-task prefix); voting `solve` |
| `trajectory.py` | per-step features: error map on demonstrations only, confidence, entropy, answer change, q, pooled z_H and z_L; test inputs without an error map |
| `head.py` | `observe` (learner-side inputs); `ImprovementHead`: Perceiver latents per (matrix, rank), free head plus gradient-span head, zero first edit, cap. Modes: traj / notraj / final / const (U) |
| `ledger.py` | `VersionStore` (float64 rebuild, sha256 per version) over 9 matrices; the subclass handles zero-norm φ₀ |
| `verifier.py` | `Verifier` (V1 buffer, V2 probation) and `HeadEvaluator` (E): the only holders of capabilities; role checks; M1 alignment probes |
| `metatrain.py` | first-order cotangent meta-gradient (J on training targets, `MetaTargets` refuses non-training partitions); `surrogate_step`, shared with J_dep |
| `stream.py` | the lifetime runner (design §6): roles, probation, head windows (J_dep update, then gate), retention checkpoints, replay hook, resume, full step timing |
| `metrics.py` | P1, P2, M1 join, diversity, collapse flags |
| `ingest_arcagi1.py` | ARC-AGI-1 at fchollet/ARC-AGI `39903044` (Apache-2.0); dev/confirmation split; seal and unseal with an access log |
| `budget.py` | S0 Mac ledger (cap 3,600 s; AC power required) |

**Scripts:** `lrsi_s0_prereg.py`, `lrsi_pretrain_smoke.py`, `lrsi_metatrain_smoke.py`, `lrsi_s0_demo.py`, `lrsi_profile_s1.py`.
**Tests:** `tests/test_lrsi.py`.

## 2. Data

**ARC-AGI-1** (`data/reference/arcagi1_eval_split.json`, committed before use):
- 400 training tasks; the 400 evaluation tasks split into 200 development and 200 confirmation, with no overlap;
- seed 20261231, with sha256 of every source file and store;
- the confirmation tasks are sealed *with their visible parts*;
- `TaskSource.arcagi1("confirm")` refuses, and `unseal` requires the phrase plus an allow-listed preregistration. The allow-list is empty.

**The 12-task stream** (`runs_lrsi/s0/stream_prereg.json`, sha256 `7acb4fe6…a6c`, committed before any run):
- ARC-Mini `lifetime`;
- 4 families, interleaved (cond_recolor, param_panel, repeat_k, sym_complete);
- roles V V E V V E V E V V E V.

## 3. Acceptance tests (all pass)

| # | requirement | result |
|---|---|---|
| 1 | no test output exposed | `LearnerTask` has no output field. Audited file opens in the learner process: no `privileged/` or `sealed/` path. Static check: only evaluator, meta-trainer and ingestion reference them. The learner port has no report or close |
| 2 | trajectory capture | step records for every step and input; logits are bitwise equal to the plain forward; feature shapes finite; no error map on test inputs |
| 3 | adaptation and overfit check | demonstration loss falls; θ and φ₀ are bitwise unchanged by adaptation; a small TRM-lite overfits one task's demonstrations exactly (stop rule not triggered) |
| 4 | persistent edit | every mode: exactly zero before training, non-zero after warm-up; the applied edit is exactly W₀ + BA (float64); outputs change; provenance is the proposing task only |
| 5 | held-out verification | verifier evidence is role V only, head evidence role E only; a V1 proposal's own task is never in its units; scoring an E task, or a proposal's own task, raises |
| 6 | accept / reject | a harmful random edit is rejected. A gradient-step fixture on the V buffer is accepted (test-only fixture, labelled as such) |
| 7 | exact rollback | commit then rollback: the hash equals the parent's, and outputs are bitwise identical |
| 8 | carry-over | the committed edit is deployed on the next, different task (hash matches); submission precedes proposal; task 3's adaptation differs from the counterfactual without the edit |
| 9 | data roles | V and E evidence sets are disjoint; every vault access matches its role |
| 10 | confirmation guard | refusal without the phrase or the allow-listed preregistration; the real access log is unchanged; the stores match the recorded split |
| 11 | evaluator | receipts only; double submission refused; no report before close; P2 table |
| 12 | M1 join | demonstration-based gain joined to the evaluator-only true gain for V1 and E units |
| 13 | diversity | synthetic checks (identical vectors give cosine 1 and participation ratio 1; orthogonal give 0 and n); the swap test ran |
| 14 | ablation modes | notraj ignores trajectory tokens; final ignores non-final steps; const ignores the task; traj uses all steps |
| 15 | first-order meta-gradient | the cotangent gradient equals autodiff of L(W + BA(ψ)) with adaptation fixed (rtol 1e-4) |
| 16 | compute ledger | step components cover ≥ 98% of measured step time |
| 17 | resume | a stream interrupted after task 4 and resumed reproduces the uninterrupted run's records exactly |
| **18** | **adversarial isolation of h(σ)** | (1) No vault or capability is reachable from learner objects, and forged, missing or wrong-role capabilities are refused. (2) With every h(σ) replaced by random grids, and the sanctioned channels replayed, adaptation results, head inputs, proposals and answers are bitwise identical. (3) Positive control: the verifier's held-out scores change. (4) Replacing all test outputs changes nothing the system computes |
| 18b | the isolation test detects a planted leak | planting a V1 gain into the head's history makes the head-input digests differ |
| 19 | preregistered allocation | the run matches the committed preregistration (sha256, uids, roles); rollback is exact |

**The sanctioned channels in test 18.** The verifier's accept, revert and keep decisions, and the head update computed from role-E evidence, legitimately depend on h(σ): that is what the verifier and head evaluator are for. The test therefore replays them from the first run and requires everything else on the learner side to be identical. This is a refinement of the planned test, noted here.

## 4. The prototype run (`runs_lrsi/s0/demo/`: transcript, results)

**Setup:**
- smoke-trained base: 3,806 steps on 2,000 `base` tasks, 870 s;
- traj head smoke-meta-trained for 20 steps;
- MPS; K = 16, batch 8, 8 augmentations, V1 buffer ≤ 4, probation k = 2, E window 2.

**Paths that occurred naturally:**

| path | occurred |
|---|---|
| V1 with no evidence (task 1) | yes |
| V1 with evidence | yes |
| V1 provisional | yes: the proposals from tasks 3 and 5 |
| probation revert | yes, twice |
| probation commit | **no**. The commit path is exercised by test 6, and by the forced commit before the rollback demonstration |
| probation busy | yes |
| head window 1 → J_dep update | yes |
| head window 2 → gate | yes; it kept the update |
| retention checkpoints | yes |
| forced rollback | yes |

**Carry-over (requirement 8, natural):**
- the provisional edit from task 3 (repeat_k) was deployed on task 4 (sym_complete);
- the hash at task 4 equals the edit's hash, and the edit's provenance is {task 3};
- task 4 submitted before it proposed;
- task 4's adaptation differed from the counterfactual without the edit, but **its submitted answer did not**.

**Rollback (requirement 7):** a forced commit (labelled), then rollback to S0:
- the hash equals S0's;
- outputs on a fixed batch are bitwise equal to S0's;
- the edit had changed outputs.

**Metrics** (no claim: the smoke-trained base solves nothing):
- **P1:** 0 / 12.
- **P2:** 0 at both checkpoints.
- **M1:** 30 paired units, but none changed the true test outcome, because both versions scored 0. **The alignment measurement is empty until the base solves tasks.** It needs S1.
- **Diversity:**
  - mean pairwise cosine 0.054 (max 0.187);
  - participation ratio 10.6 of 12;
  - no collapse flag;
  - swap test: own vs mismatched cosine 0.01–0.06, with own − mismatched gain +0.0001.

**Compute (s):**

| component | seconds |
|---|---|
| adaptation (task-local, learner) | 17.2 |
| verification (V1 + V2 + swap) | 51.9 |
| head evaluation | 7.5 |
| retention | 2.9 |
| head | 0.5 |
| reasoning | 0.3 |
| ledger | 0.5 |
| step total | 80.8 |
| wall | 85.7 |

## 5. Findings that matter for later stages

1. **Verification dominates compute.**
   - Measured: verification plus head evaluation is about 3.5× the tasks' own adaptation (59.4 s vs 17.2 s). The design assumed about 1.5×.
   - The V1 buffer, probation shadows and the swap test each re-adapt other tasks.
   - The S1+ estimates must use the measured ratio, or shrink the buffer and probation.
2. **Mac step times at S1 sizes** (`runs_lrsi/s0/profile_s1.json`; 31×31, n = 6, T = 3; one deep-supervision step):

   | d | parameters | tokens per step | step time | MPS memory |
   |---|---|---|---|---|
   | 256 | 1.71M | 15.6k | 1.70 s | 6.5 GB |
   | 512 | 6.84M | 7.8k | 2.36 s | 6.5 GB |

   S1 pretraining on the Mac alone would take many hours (for example 20k steps at d = 256 is about 9.4 h). The 4090 was not profiled (no rental).
3. **The empty alignment signal** (M1) is not a failure of the pipeline: it needs a base that solves some tasks.

## 6. Implementation issues found and fixed (all before the reported run)

1. **A real isolation leak, in my own code, caught while writing test 18.** The head's history tokens carried the V1 mean gain, a scalar computed from reserved targets. History now carries decisions only. Test 18b plants this leak and confirms the test catches it.
2. **NaN gradient at an exactly-zero edit:** the norm in the cap (sqrt at 0); fixed with a safe norm.
3. **Division by zero in drift:** `VersionStore` divides by each matrix's initial norm, and φ₀ starts at 0. Fixed in a subclass; the reused `srsi_persist` code is unchanged.
4. **No float64 on MPS** in `flat_edit`. The first prototype attempt crashed on task 0. It was charged an estimated 30 s, its duration was not measured, and it left no results.
5. **A test bug:** the "before" hash was taken while a candidate was live.

## 7. Ledger (`runs_lrsi/s0/mac_ledger.jsonl`)

| stage | seconds |
|---|---|
| pretraining smoke | 870.4 |
| meta-training smoke | 101.6 |
| prototype run | 85.7 |
| failed prototype attempt (estimated) | 30.0 |
| S1-size profiling | 91.0 |
| test suites | 55.0 |
| **total** | **1,233.7 of 3,600** |

## 8. Not done (outside S0)

- No S1 base training and no GPU rental.
- No ARC-AGI-2 download.
- No ARC-AGI-1 stream.
- No claims about whether edits help.

Next is the S1 proposal: base pretraining on the ARC-AGI-1 training split plus ARC-Mini v3, with Gate B. It needs your approval.
