# S0 report, revision 3 (CLOSED): end-to-end prototype of the looped self-improvement architecture on ARC-Mini (2026-12-31)

**Plan:** `reports/LOOPED_RSI_S0_PLAN.md` (approved, with the isolation correction).
**Branch:** `impl/looped-rsi-s0`.

**Revision 2** follows the user's code review of revision 1 (commit b8b74c0). It:
- fixes a real isolation flaw;
- formalises verifier feedback;
- separates natural results from fixture and forced demonstrations;
- analyses verification cost and revises the S1 estimate.

**Compute:** Mac only, 1,371.8 of 3,600 Mac-s. No GPU rental, no S1 training, no ARC-AGI-2 download, no confirmation-set access. The sealed access log does not exist: no unseal was ever attempted.

## Verdict

**S0 is ready to close as an engineering milestone,** subject to the remaining concerns in §8.
- All 22 acceptance tests pass.
- The corrected architecture runs end to end on the preregistered 12-task stream.
- The reserved-demonstration guarantee now holds against indirect access through the source, its records and the runner. Detector tests confirm the audit would have caught the original flaw.

**S0 makes no scientific claim:**
- the base and the head are smoke-trained only;
- P1 is 0 of 12;
- no edit was shown to be beneficial.

## 1. The isolation flaw found in review, and its fix

**The flaw (confirmed before fixing).** After `TaskSource.load()` moved h(σ) into the vault, the source's internal record still held **all three demonstrations**, so the reserved pair could be recovered from `source._records`.
- The source also kept a reference to the vault (`source._vault`).
- The Stream held `vault.role`, a bound method whose `__self__` is the vault.
- The revision-1 test 18 walked tasks, head and model, but **not the source**, so it did not see this.
- The revision-1 report overstated the guarantee.

**The fix: separation at ingestion.** `sources.open_stream(partition, roles)` reads the visible file once and splits each role task's last demonstration off before anything is stored.
- The `TaskSource` keeps only the learner-visible demonstrations, with no vault reference and no raw lines.
- The reserved pairs go only into a new `ReservedVault`, which has no method to add pairs later.
- `Stream` passes the vault only to the `Verifier` and `HeadEvaluator`. It keeps a plain copy of the public role table, not a bound method.
- A role source refuses `load_full`.
- Tasks receive copies of the source arrays.

**Tests added:**

| test | what it checks |
|---|---|
| 18, extended | everything reachable from the `Stream` except the two evidence services contains no vault, no capability, and no array equal to a reserved input or target (attributes, slots, dicts, sequences, bound methods; depth 40). Positive control: the walk from the verifier does find the vault and a capability |
| 18c | each role task's source record has one demonstration fewer than the file, and none equals the reserved pair; no vault reference; `load_full` refused; the vault cannot be refilled; tasks hold copies |
| 18d, detector | re-planting each original leak path (a vault reference on the source, a bound `vault.role` on the Stream, full demonstrations in the source records) makes the audit fail; removing them makes it pass |
| 18, non-interference (unchanged, still passes) | replacing every h(σ) at ingestion, with the sanctioned channels replayed, leaves adaptation, head inputs, proposals and answers bitwise identical; verifier scores change |

## 2. The verifier feedback channel (`srsi_lrsi/feedback.py`; design revision 3, §3.2 and §3.3)

**Assessment.**
- **Value:** discrete accept/reject feedback is valuable to the RSI architecture. It lets the head condition later proposals on the fate of its earlier ones, which N2 (improving the improver) needs.
- **Leakage:** it adds almost no new information. An accepted, reverted or committed edit changes the deployed weights, and the learner observes those through adaptation anyway.

It is therefore **kept and formalised**, not removed.

| channel | permitted | forbidden |
|---|---|---|
| verification → head **inputs** (history tokens) | `Feedback` events: `v1:{provisional, reject, no_evidence, busy}`, `settle:{commit, revert}`; plus the head's own proposal norm and the stream position | held-out losses, gains, exact flags, scores, cotangents or gradients, reserved inputs or targets, unit records, free-text reasons, any tensor (`Feedback` and `history_row` raise `ForbiddenFeedback`) |
| head evaluation → head **parameters** (J_dep) | the role-E first-order update, gated at head level | any role-V or proposal data. Stage S4 only, off by default (`head_update=False`). The S0 preregistration turns it on to exercise the path |

**Tests added:**
- **20:** the whitelist accepts the six events and rejects strings like `v1:0.0123`, floats, tensors and None. Different decisions give different history rows, and different head outputs.
- **21:** every raw verifier and head-evaluator score is perturbed (losses +17, exact flags flipped) while decisions are replayed. Head inputs, proposals, answers and feedback stay bitwise identical. Every history row, live and in the saved checkpoint, uses only permitted codes.

**Other state:**
- The runner's records and `state.pt` hold verifier unit scores, for analysis. No learner-side function receives them; tests 18 and 21 cover the paths into the head.
- The transcript prints decisions only.
- On resume, the history is restored from the checkpoint, and test 21 checks its codes.

**The design now matches the implementation.** Revision 3 of the design removes "probation gain" from the history tokens and adds the permitted-feedback table.

## 3. Natural results vs fixture and forced demonstrations

**Prototype run:** preregistered stream `stream_prereg.json`, sha256 `7acb4fe6…a6c`, under the corrected code, in `runs_lrsi/s0/demo/`. The revision-1 run is kept in `runs_lrsi/s0/demo_v1/`. Both runs made the same decisions on every task. Digests differ from task 2 onward, only because the history encoding now distinguishes "no evidence" and "busy".

| item | what happened | natural? | evidence of benefit? |
|---|---|---|---|
| proposals | 12, one per task, from the smoke-trained head (20 meta-steps) | **natural** | no |
| V1 provisional acceptance | 2 of the 7 V1 evaluations that had evidence (tasks 3 and 5); mean held-out loss gains +0.0016 and +0.0020 on 2 and 3 buffer units. Task 1 had no evidence; tasks 4 and 6–8 were busy (probation open) | **natural** | **no.** Gains this small on this few units are within noise, and both were reverted on probation |
| probation (V2) | both provisional edits settled as **revert** | **natural** | – |
| permanent commitment | **none occurred naturally** | – | – |
| cross-task carry-over | the provisional edit from task 3 (repeat_k) was deployed on task 4 (sym_complete): hash matched, provenance task 3 only, submission before proposal, adaptation differed from the counterfactual; **the submitted answer did not** | **natural mechanics** | **no.** It shows a deployed edit reaches the next, different problem, not that it helped |
| head-level path | window 1: J_dep update; window 2: gate kept it | natural | no |
| commit then exact rollback (run) | **forced**: the last natural proposal was committed by the script (labelled `forced_commit`), then rolled back; hash and outputs bitwise equal to S0 | forced | – |
| commit, acceptance, rollback, carry-over (test 6–8) | a **constructed fixture**, a normalised gradient step on the V buffer's held-out loss, was accepted by V1, committed, carried into the next task, then rolled back exactly | **fixture** | **no.** The fixture uses verification data and is never a method. It shows the persistence mechanism works, **not** that the head discovered a beneficial edit |

**No naturally discovered beneficial edit exists in S0.** The prototype shows mechanics only.

## 4. Verification compute (`runs_lrsi/s0/verification_cost.json`)

**Where the time goes:**
- Verification plus head evaluation took 62.2 s, against 18.2 s for the 12 tasks' own adaptation: **3.4×**.
- That is 84 held-out scorings at 0.74 s each. Each scoring re-adapts a task (K = 16) and scores h(σ); the alignment-probe solve costs 0.025 s.

| scoring calls | count | share |
|---|---|---|
| V1 (22 units × base + candidate) | 44 | 52% |
| swap test (diagnostic, R4) | 22 | 26% |
| V2 probation (4 units × 2) | 8 | 10% |
| head evaluation (4 units × 2) | 8 | 10% |
| J_dep cotangents | 2 | 2% |

**Options.** Nothing is changed yet; this is the comparison requested.

| option | saving in this run | effect on decisions and statistics | leakage / independence | complexity |
|---|---|---|---|---|
| **A. Cache incumbent scores** by (committed version, task, seed): the base side of every paired comparison | 19 of 30 base scorings (23% of all) | **none.** Exactly the same deterministic quantity; same decisions | none: same role data, same version | low |
| **B. Early reject** on the first retention violation (min gain < −δ_r, or an exact lost) | 2 units here (most rejections were on the mean) | **none:** that rule is a conjunction, and any violation already decides reject. Exact | none | low |
| **C. Subsample the swap test** on a preregistered schedule (for example every 3rd V1) | about 15 scorings (17%) | no decision depends on it. R4 support-dependence diagnostics get about 3× fewer units (wider CIs) | none | low |
| **D. Smaller V1 buffer** (4 → 2) | 9 units (9 candidate scorings after A) | **changes decisions:** in this run 2 of 10 V1 decisions (tasks 11 and 12) would flip from reject to provisional. Fewer units, noisier gates (standard error ∝ 1/√n), more false provisionals for V2 to catch | none | trivial |
| **E. Adaptive frequency** (V1 only every k-th task, or only when no probation is pending) | the busy rule already skips V1 during probation; every-other-task would halve the candidate scorings | fewer candidates examined: lower chance of finding good edits. The decision rule itself is unchanged | none | low |
| **F. Warm-start candidate adaptation** from the cached incumbent fast state, with fewer steps | up to about 3/4 of each candidate's adaptation | **changes the estimand:** the candidate is scored at a differently adapted state. Bias toward the incumbent. Not exact | none | medium |
| **G. Batch the buffer tasks** into one vectorised adaptation | wall-clock only (same FLOPs), large on a GPU | none (exact up to floating point) | none | medium |
| **H. First-order (Taylor) screening** of candidates before full scoring | skips full scoring for clearly negative candidates | screening errors reject some good candidates; the final decisions are still full-scored | none | medium |

**Combined effect:**
- **Exact options (A + B + C):** about 36 fewer scorings (19 + 2 + 15). Verification falls from 3.4× to about **2.0×** own adaptation, with the same decisions (C trades diagnostic power only).
- **Adding D:** about 1.6×, but decisions change.
- **Recommendation for S2:** adopt A, B and C; treat D and E as preregistered protocol choices; avoid F unless validated.

## 5. Updated compute estimates for S1

**Basis.**
- **Measured Mac step times** (`profile_s1.json`; one deep-supervision step, forward and backward of the last cycle; n = 6, T = 3, 31×31 grids):
  - d = 256: 1.70 s per step at batch 16 (15.6k tokens);
  - d = 512: 2.36 s per step at batch 8.

  From the FLOP count, that is about 1.5 TFLOPS effective on the M5.
- **The 4090 is not measured.** At 20–50 TFLOPS effective, a d = 256 batch-16 step would take about 0.05–0.15 s. This is an assumption; 10 minutes of profiling would be the first item of the S1 request.

| S1 item | assumption | 4090-hours | cost at $0.445/h |
|---|---|---|---|
| profiling (first) | – | 0.2 | $0.09 |
| base pretraining, d = 256 | 40k steps at batch 64 (0.2–0.6 s per step) | 2.2–6.7 | $1.0–3.0 |
| Gate B: A1 (reset-TTT) on 200 development tasks | K = 100 adaptation steps × deep supervision 4 × batch 32 → 0.4–1.2 s per step → 40–120 s per task | 2.2–6.7 | $1.0–3.0 |
| Gate B: A0 (frozen) | inference only | < 0.1 | – |
| **S1 total** | | **4.6–13.6** | **$2.1–6.1** |

**Ways to cut Gate B by about 4×:** K = 50 and deep supervision 2 during adaptation. That changes A1's strength, so it would be fixed in the preregistration.

**For later stages,** the design's per-task estimate (45 s) was too low:
- **Adaptation** costs 40–120 s per task once deep supervision is counted.
- **Verification** costs 3.4× the task's own adaptation as measured, or about 2.0× with options A–C.
- **A verified arm** on 200 tasks would therefore take about (1 + 2.0) × (40–120 s) × 200 ≈ 6.7–20 4090-hours.

S2–S4 must be re-budgeted at the S1 review, for example with a 100-task development subset, K = 50, and options A–C. The design's whole-programme figure (about $14–20) is likely an underestimate by a factor of 2–5 at the current settings.

## 6. Tests (22, all pass; `tests/test_lrsi.py`)

**Tests 1–19 as before.**
- Test 18's audit is now much stronger (§1).
- Test 19 checks the new run against the preregistration.

**Added:**
- 18b: the planted history leak is detected;
- 18c: the source holds no reserved demonstration;
- 18d: the audit detects the original leak paths;
- 20: the permitted feedback channel works;
- 21: forbidden signals cannot reach the head.

**Also confirmed:**
- **Resume and replay determinism** is intact (tests 17, 18, 21).
- **The sealed-confirmation guard** is intact (test 10). There have been no real unseal attempts.
- **No S1 or confirmation work has started.** The ledger stages are tests, pretraining smoke, meta-training smoke, two prototype runs (plus the charged failed attempt), and S1-size profiling.

## 7. Ledger (`runs_lrsi/s0/mac_ledger.jsonl`)

| stage | seconds |
|---|---|
| pretraining smoke | 870.4 |
| meta-training smoke | 101.6 |
| prototype run 1 | 85.7 |
| prototype run 2 (corrected code) | 90.1 |
| failed prototype attempt (estimated) | 30.0 |
| S1-size profiling | 91.0 |
| test suites | 103.0 |
| **total** | **1,371.8 of 3,600** |

## 8. Remaining security and isolation concerns

1. **The isolation is by construction and audit within one Python process, not a sandbox.**
   - Code that deliberately reaches into the evidence services' private attributes (`stream.verifier.vault`) could read reserved demonstrations.
   - The guarantee holds for the components as written, and the tests would flag new reference paths from learner-side state.
   - A hard boundary would require running the verifier and head evaluator as a separate process, as the evaluator already is. That is a medium-to-high cost, because they need the model weights.
2. **The sanctioned channels exist by design:**
   - the verifier's discrete decisions (into history and deployment);
   - the head-level J_dep update (into the head's parameters, S4 only).

   Both are documented and tested.
3. **Runner records and checkpoints contain verifier scores** for analysis. Future code must not feed them to the head; test 21 guards the current head inputs.
4. **Determinism:** the isolation and resume tests run on CPU. MPS runs are not asserted bitwise.
5. **No ARC-AGI-1 stream has run yet.** The file-open audit (test 1) covers ARC-Mini only, and must be repeated for the first ARC-AGI-1 stream.
6. **The alignment measurement (M1) is still empty.** The smoke base solves nothing, so the deployment signal's validity (G-align) is untested.

## 9. Changed files (revision 2)

| file | change |
|---|---|
| `srsi_lrsi/sources.py` | ingestion-time split (`open_stream`), vault without later insertion, no vault on the source |
| `srsi_lrsi/feedback.py` (new) | the whitelist and the history encoder |
| `srsi_lrsi/stream.py` | vault passed only to the services; role table copy; feedback events; `head_update` off by default |
| `scripts/lrsi_s0_demo.py` | the new source API |
| `tests/test_lrsi.py` | 18 extended; 18c, 18d, 20 and 21 added |
| `reports/LOOPED_RSI_DESIGN.md` | revision 3: permitted feedback; history tokens corrected |
| this report | |
| `runs_lrsi/s0/demo/` | the re-run |
| `runs_lrsi/s0/demo_v1/` | the first run, moved |
| `runs_lrsi/s0/verification_cost.json` | the cost breakdown |

## 10. Closure (2026-12-31)

**S0 is closed as an engineering milestone.** The user accepted in-process isolation for closing S0. It carries no scientific claim.

**Isolation statement.**
- The guarantees in §1–§2 are **in-process isolation**: enforced by construction and audited by tests 18–22 (`srsi_lrsi/audit.py`).
- **It is not a security sandbox.** Code that deliberately reaches into the evidence services' private attributes could read reserved data.
- **Separate-process isolation is required before S2**, when scientific claims about verified persistent self-improvement begin. Interface and test plan: `reports/LOOPED_RSI_VERIFIER_SERVICE_DESIGN.md`. The service receives candidate snapshots and returns only approved discrete decisions.
- That design also flags a conflict for S4: the planned head self-update uses gradients from reserved data, so it needs a decision before S4.

**ARC-AGI-1 development-stream audit** (required before S1; `runs_lrsi/s0/arcagi1_dev_audit.json`, also test 22):
- **Stream:** the first 6 development tasks in sorted id order, roles V V E V V E; a tiny untrained model on CPU; no training.
- **Result: passed.** All of the following were confirmed:
  - no privileged or sealed opens by the learner process;
  - vault accesses role-matched (30);
  - verifier and head evidence in-role and disjoint;
  - no proposer used as its own evidence;
  - nothing reserved reachable from learner-side state;
  - one demonstration fewer per role task than the file;
  - the sealed access log does not exist.
- It took 12.7 s.

**Correction: the sealed store had been hashed.**
- Until this closure, `ingest_arcagi1.verify()`, which test 10 calls, also **hashed the bytes** of `sealed/confirm.jsonl.gz` to check its integrity.
- No task was parsed, decoded or inspected, and no unseal was attempted. But reading the bytes is access to the sealed store, so it is reported.
- Routine verification now skips the sealed store. Its hash is checked only by an approved `unseal`. Test 22 asserts that `verify()` opens nothing under `sealed/`.

**Final state:**
- 23 tests pass.
- Mac ledger 1,478.5 of 3,600 Mac-s.
- No GPU rental, no S1 training, no ARC-AGI-2 download, no confirmation access since the correction.

**Before S1** (to be approved separately):
- the S1 plan, including about 10 minutes of 4090 profiling first;
- re-budgeting S2–S4 with the measured verification ratio;
- implementing the verifier service before S2.
