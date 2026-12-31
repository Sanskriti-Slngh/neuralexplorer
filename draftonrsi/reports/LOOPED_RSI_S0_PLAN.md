# S0 implementation plan: an end-to-end prototype of the looped self-improvement architecture on ARC-Mini (approved 2026-12-31, with the correction in §3.2)

Date: 2026-12-31. This implements stage S0 of `reports/LOOPED_RSI_DESIGN.md`, revision 2.

**Compute:** Mac only, with no rental and no GPU credits. Nothing is implemented until this plan is approved.

## 1. Purpose and scope

**Purpose.** Validate the **actual architecture working end to end**, not isolated components. One stream of ARC-Mini problems goes through:

1. load a problem, with its test output never exposed;
2. run the looped base and capture its trajectory;
3. adapt on the demonstrations;
4. generate a persistent trunk modification;
5. verify it on held-out demonstrations;
6. accept or reject;
7. demonstrate exact rollback;
8. carry an accepted modification into a second, different problem.

It also builds what later stages depend on, so no prerequisite work is redone:
- the ARC-AGI-1 ingestion with the recorded, sealed 200/200 split (D1);
- the data roles P/V/E (R2);
- the logging of primary metrics (R3), alignment (R1) and diversity (R4);
- the head's required ablation and control modes (R5, U).

**Not in S0:**
- **No base training beyond a smoke run.** The prototype base only has to make adaptation measurably reduce demonstration loss.
- **No head training beyond a smoke run** that proves the meta-gradient path works and yields a non-zero proposal.
- **No scientific claims.** Whether edits help is a question for S2/S3.
- **No ARC-AGI-1 training or streams.** ARC-AGI-1 is ingested and guarded only.
- **No ARC-AGI-2 download.**
- **No 4090 profiling,** which needs rental. It would be the first item of the S1 request.

## 2. Where the code goes

- **Branch:** `impl/looped-rsi-s0`, from `design/looped-rsi`, in the worktree `draftonrsi_lrsi/`. The branch `impl/modelrsi` is not touched.
- **New package:** `draftonrsi/srsi_lrsi/`.
- **Reused code** (§4) is brought onto the branch with `git checkout <branch> -- <path>`. Its origin is recorded in the commit message:
  - `srsi_persist/` from `impl/persistent-psv`;
  - `srsi_data/evaluator.py`, `srsi_meta/adapt.py`, `srsi_meta/hyperlora.py` and `srsi_model/` already on the base commit.
- **ARC-Mini v3 data** is read in place from `draftonrsi_arc/draftonrsi/data/arcmini_v3/`. The files are gitignored and regenerate byte-identically. The loader verifies every file against the committed `manifest.json` sha256 before use.
- **TRM source:** the five files read for this plan (`trm.py`, `layers.py`, `common.py`, `losses.py`, `sparse_embedding.py`), from github.com/SamsungSAILMontreal/TinyRecursiveModels. They are pure PyTorch with `scaled_dot_product_attention`, so they run on MPS.
  - They are ported, not vendored, with the MIT notice kept in each ported file.
  - The sparse puzzle-embedding table and the distributed sign-SGD optimiser are replaced by our fast-task-state module.

## 3. Components, files and interfaces

| file | contents | reuses |
|---|---|---|
| `srsi_lrsi/sources.py` | `TaskSource`, the **learner-visible** reader. It returns `Task(uid, demos[(x, y)], test_inputs[x])` and never the test outputs. Readers: ARC-Mini v3 `visible/*.jsonl.gz`, and the ARC-AGI-1 visible store (§3.1). Every task carries `split`, `source` and a sha256 provenance tag | – |
| `srsi_lrsi/ingest_arcagi1.py` | downloads ARC-AGI-1 (github.com/fchollet/ARC-AGI, `data/training`, `data/evaluation`) and writes three stores (§3.1); records the split | – |
| `srsi_lrsi/evaluator.py` | out-of-process evaluator: the only process that opens `privileged/`. **Primary submission:** one per uid; feedback "none" (receipt only) for stream partitions. **Checkpoint receipts** (new): `checkpoint(tag, uid, preds)` for retention re-solves, also receipt only. **Report** after close: per-uid exact, pass@2, and the checkpoint table | pattern and `LearnerPort` / `ControlPort` from `srsi_data/evaluator.py` |
| `srsi_lrsi/trm_lite.py` | ported TRM inner model plus wrapper (details below) | TRM (MIT); `AdaptableLinear` idea from `srsi_model/model.py` |
| `srsi_lrsi/fast_state.py` | `FastState`: the task-embedding prefix e_τ ∈ ℝ^{16×d} (and an optional task LoRA), initialised from the persistent φ_0; `Adapt_K` (AdamW on the demonstration loss with augmentation, K steps; returns a log) | – |
| `srsi_lrsi/augment.py` | invertible D8 and colour permutations (colour 0 fixed), applied consistently to demonstrations and test input; `vote()` across augmentations, which inverts them back | – |
| `srsi_lrsi/trajectory.py` | `capture()` and `featurise()` (details below) | `srsi_meta/adapt.py` `Capture` |
| `srsi_lrsi/head.py` | `ImprovementHead`: the H1 Perceiver trunk plus the mixing head. Token types: trajectory (demonstrations), test trajectory, gradient, adaptation result, history. **Modes:** `traj` (all inputs), `notraj` (no trajectory tokens of either kind), `final` (final-loop state only), `const` (control U: learned constant tokens, no task input). Output: a persistent LoRA (A, B) for each of the 8 trunk matrices, plus Δφ_0. Zero initialised, with a safety cap (binding logged) | `srsi_meta/hyperlora.py` (structure, tests ported) |
| `srsi_lrsi/roles.py` | `role(uid, seed) ∈ {V, E}` by sha256; held-out demonstration h(σ) = the last demonstration; `Evidence` tags (P, V, E) attached to every loss computation | – |
| `srsi_lrsi/verifier.py` | rule-based V1 (buffer of past V tasks, paired with vs without Δθ; retention margin δ_r, mean gain > 0), V2 probation on the next k V tasks (shadow without Δθ), V4 cost. `decide()` → reject, provisional, commit or revert, with every signal recorded. **Asserts that its inputs carry only V tags** | PSV probation idea from `srsi_persist/psv.py` |
| `srsi_lrsi/ledger.py` | persistent-edit ledger for the 8 trunk matrices: W = W_0 + ΣBA rebuilt in float64, sha256 of the materialised weights, `propose` / `commit` / `reject` / `rollback`, drift cap; plus the `ComputeLedger` by component (reasoning, adaptation, verification, head, meta-training) | `srsi_persist/versioning.py` `VersionStore`, `compute.py` |
| `srsi_lrsi/metatrain.py` | first-order meta-objective J on training streams (targets read by the **meta-trainer only**, never by the deployed system). Cotangent method: c_τ = Σ_σ ∇_θ L*_σ at adapted states; ∇_ψ = Σ⟨c_τ, ∂Δθ_τ/∂ψ⟩. Also a J_dep variant on role-E held-out demonstrations (for M4 later) | the cotangent method of HyperLoRA Stage 1–2 (ported from MLX to PyTorch, about 40 lines) |
| `srsi_lrsi/stream.py` | the lifetime runner of design §6: solve → submit → observe → propose → verify → settle probations → log. Checkpoints and resume at every task (state: ledger, fast-state initialisation, head, buffers, roles, RNG) | – |
| `srsi_lrsi/metrics.py` | P1 and P2 (from the evaluator report), diversity (pairwise cosine, cosine of successive accepted edits, participation ratio), the swap test, the M1 alignment table (joined after close), collapse flags | – |
| `scripts/lrsi_pretrain_smoke.py` | Mac smoke pretraining of the base on ARC-Mini `base` (training-partition targets are allowed for pretraining) | – |
| `scripts/lrsi_s0_demo.py` | **the end-to-end prototype run** (§6): a short ARC-Mini stream with a provenance-annotated transcript | – |
| `tests/test_lrsi_*.py` | the acceptance tests (§5) | – |

### 3.1 ARC-AGI-1 ingestion and the recorded split (D1)

- **Stores written:**
  - `data/arcagi1/visible/{training,dev}.jsonl.gz`: demonstrations and test inputs only;
  - `data/arcagi1/privileged/{training,dev}.jsonl.gz`: test outputs, opened only by the evaluator process and by the meta-trainer for the training split;
  - `data/arcagi1/sealed/confirm.jsonl.gz`: the **entire** confirmation tasks, visible parts included.
- **Split:**
  - the 400 evaluation-task ids are sorted, shuffled with `random.Random(20261231)`, and the first 200 become development, the rest confirmation;
  - `data/reference/arcagi1_eval_split.json` (committed) holds both id lists, the seed, the source commit of the ARC-AGI repository, and the sha256 of every source file and every store.
- **The confirmation guard:**
  - `TaskSource` and the evaluator refuse sealed uids unless given an unseal phrase plus the sha256 of a committed preregistration file;
  - every sealed access is logged to `data/arcagi1/sealed_access.log` (committed);
  - a test asserts that no module except the unsealer opens `sealed/`.
- **The data files themselves are gitignored** (ARC-AGI-1 is Apache-2.0, checked 2026-12-31; the stores are regenerable from the recorded source commit); only the manifest, split and hashes are committed.

### 3.2 Isolating the reserved demonstration h(σ) (correction required at approval)

Every stream task has role V or E, so every task has a reserved demonstration h(σ): its last demonstration.

**The interfaces enforce isolation by construction:**
- **What the learner gets.** `TaskSource.load()` returns a `LearnerTask(uid, demos, test_inputs)` whose `demos` already **exclude h(σ)**.
  - The reserved pair goes into a `ReservedVault`.
  - No other path returns it. `LearnerTask` holds no reference to the vault.
- **What may read the vault.**
  - Only `vault.open(capability)` reads it.
  - Two capability objects exist, constructed by the stream runner: one handed only to the `Verifier` (V tasks) and one only to the `HeadEvaluator` (E tasks).
  - A capability opens only its own role's tasks; any other call raises.
- **The learner side never receives a capability or the vault:** `fast_state.adapt`, `trajectory.capture` / `featurise`, `head.ImprovementHead` and `stream.solve`.
  - Fast-state adaptation, the head's inputs and the submitted answer therefore depend only on the `LearnerTask`: demonstrations without h(σ), and the test inputs.
  - Test inputs may feed trajectory features. Test outputs exist only in the evaluator process.
- **Inside the verifier and head evaluator, h(σ) is used only as a held-out target:**
  - the fast state is adapted on `LearnerTask.demos` (h excluded) and then scored on h;
  - their results (gains, decisions) are the only values passed back. No tensor derived from h is returned to the learner side.

**Adversarial acceptance test (test 18).** It attacks isolation in four ways and fails if any information from h(σ) reaches adaptation or the head:
1. **Direct access:**
   - learner-side objects (`LearnerTask`, adaptation, featuriser, head, solver) are searched recursively by attribute for a vault or capability reference; any found fails;
   - calling `vault.open` without a capability, or with the wrong role's capability, must raise.
2. **Non-interference:** the same stream is run twice. Between runs, every reserved demonstration is replaced by different random content: input, target, size and colours.
   - Must be **bitwise identical:** every fast-state adaptation result, every head input token, every proposed edit and every submitted answer.
   - May differ: only verifier and head-evaluator outputs.
3. **Positive control:** the verifier's held-out scores *do* change between the two runs. This shows the test can detect dependence.
4. **Test outputs:** the privileged test outputs are replaced, and everything the system computes must be bitwise identical, except the evaluator report.

### 3.3 The 12-task stream: deterministic and preregistered

The selection script runs on the experimenter side. It may read ARC-Mini family labels, which the system never sees:
- it picks 12 `lifetime` tasks from 4 families, 3 each, interleaved, with seed 20261231;
- it writes `runs_lrsi/s0/stream_prereg.json`, committed **before** the run. The file holds the uids in order, the roles, k, the buffer size and every threshold.

**Roles and positions** (fixed by hand so that every path is exercised; not drawn by hash in S0):

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| role | V | V | E | V | V | E | V | E | V | V | E | V |

8 V and 4 E. Probation k = 2 V tasks, head-evaluation window 2 E tasks, V1 buffer ≤ 4 past V tasks, at most one open probation.

**What each path requires, and where it is guaranteed:**
- **V1 with an empty buffer** (task 1): the proposal is rejected for lack of evidence.
- **V1 with evidence:** from task 2 on.
- **Probation:**
  - a provisional edit opens a 2-V-task window and settles at its second V task;
  - the stream has room for at least two windows (V tasks 4–5, 7–9, 10–12).
- **Head evaluation:**
  - E tasks 3 and 6 close window 1;
  - one first-order J_dep head update is then proposed;
  - E tasks 8 and 11 close window 2, which keeps the head update if the window-2 gain is not lower, otherwise reverts it.
- **A forced rollback** after task 12 (requirement 7).
- **Carry-over check** (requirement 8): on the first accepted edit and the next task from a different family.

Natural outcomes may skip a path (for example, no proposal passes V1). Tests 6 and 7 force the accept, reject and rollback paths on fixtures, and the transcript reports which paths occurred naturally.

### 3.4 Changes to the TRM port (`trm_lite.py`)

**Kept unchanged:**
- one weight-shared `L_level` (2 layers: attention qkv/o, SwiGLU gate-up/down, RMSNorm, RoPE);
- the latent z_L and answer state z_H recursion: L_cycles latent updates, then the answer update; H_cycles − 1 of them without gradient, the last with;
- the deep-supervision `step()` that carries (z_H, z_L) detached;
- the Q-halt head (BCE on correctness; the eval mode runs every step).

**Changed:**
- **Puzzle embedding:** a dense `FastState` prefix replaces the sparse table. Pretraining keeps one embedding per (task, augmentation), as TRM does. New tasks start from φ_0.
- **Persistent edit slots:** every trunk matrix (8) is an `EditableLinear` computing W x + B A x, with the persistent delta loaded from the ledger. Its effective-weight hash is checked against the ledger.
- **Instrumentation:** each supervision step t returns `StepRecord(logits, p_t, conf_t, q_t, pooled z_H, pooled z_L)`. It is captured by `trajectory.capture()` without changing the forward pass. A test checks bitwise equality with and without capture.
- **Size:** variable grid size, padded to the maximum side plus an EOS border: 11×11 for ARC-Mini (max 10×10), 31×31 for ARC-AGI-1 later.
- **Precision:** float32 on MPS for S0, because bf16 on MPS is not needed at this size.

**Trajectory features** (`featurise()`). For each demonstration and the test input, and each step t, the token holds:
- the error map against the known output (demonstrations only), pooled into 3×3 regions;
- the cell error rate;
- mean max-probability and entropy, separately on cells that are now right and cells that are wrong (demonstrations only);
- the fraction of cells whose answer changed since step t − 1;
- pooled z_H and z_L, projected;
- q_t.

These are computed before adaptation (φ_0) and after it (φ_τ). The test input gets the same features without the error map.

## 4. The prototype configuration (S0 only; not the S1 model)

| part | S0 setting |
|---|---|
| base | d = 128, 2 layers, 4 heads, H_cycles 2, L_cycles 2, N_sup 4 steps; about 0.4M trunk parameters |
| smoke pretraining | ARC-Mini `base` partition, a 2,000-task subset, 8 augmentations, until training demonstration loss falls clearly or **≤ 900 Mac-s** |
| task-local adaptation | K = 32 AdamW steps on the fast state, batch 16 augmented demonstration samples |
| head | d_h = 64, rank 4; 8 trunk matrices |
| head meta-training smoke | 20 meta-steps on ARC-Mini `metatrain` streams (targets for meta-training only), k = 2 future tasks, **≤ 300 Mac-s** |
| verifier | buffer of up to 4 past V tasks, probation k = 2 V tasks, δ_r = 0.02 |
| stream | 12 ARC-Mini `lifetime` problems from 4 families, preregistered order and roles (§3.3) |

## 5. Acceptance tests

These are what "S0 passes" means. Tests 1–8 are your eight requirements, in order. Each runs on the real prototype objects, not mocks, unless marked.

| # | requirement | test |
|---|---|---|
| 1 | load without exposing the test output | `Task` objects have no output field. A runtime audit (wrapping `open` / `gzip.open` in the learner process) shows `privileged/` and `sealed/` are never opened by the learner. A static check: `srsi_lrsi` imports no privileged reader outside `evaluator.py` and `metatrain.py`. The learner port's `submit` returns receipts only |
| 2 | run the looped base and capture the trajectory | For a task: `StepRecord`s for every step and every demonstration and test input. The forward pass is bitwise identical with capture on and off. The features have the documented shapes and are finite |
| 3 | adapt on demonstrations | `Adapt_K` lowers the demonstration loss on the task. On a tiny base it overfits one task's demonstrations to exact match within N steps (overfit check; stop rule: if this fails, stop and diagnose). The fast state is confined to that task: θ and φ_0 are bitwise unchanged by adaptation |
| 4 | generate a persistent trunk modification | After the smoke meta-training the head yields a non-zero Δθ (and Δφ_0) from task 1's P data only, in each mode `traj` / `notraj` / `final` / `const`. Applying it changes the effective weights to exactly W_0 + BA (float64 check) and changes the model's outputs. Its provenance records P(task 1) only |
| 5 | verify on held-out demonstrations | V1 runs on the buffer of past V tasks using h(σ) held out, paired with vs without Δθ. Every loss computation inside the verifier carries a V tag, and asserting this fails the test if any P or E data is used. V2 opens probation on the next V tasks. The decision record holds every signal |
| 6 | accept or reject | Both paths are exercised on real objects. (a) The head's proposal is decided by the rule, whatever the outcome. (b) Fixtures force each path: a deliberately harmful edit (large random) must be rejected; a fixture edit made from one gradient step on the V buffer's own held-out demonstrations must be accepted. The fixture is labelled as a test of the accept path only: it uses verification data and is never a method |
| 7 | exact rollback | Commit a provisional edit, run a problem, then revert, because probation failed or by forcing it. The sha256 of the materialised trunk equals the pre-edit hash; outputs on a fixed batch are bitwise identical; the ledger shows the chain |
| 8 | carry an accepted modification into a second, different problem | Task 1 (family A) yields an accepted edit. Task 2 (a different family B) then: (i) the trunk hash equals the committed version; (ii) task 2's trajectory and predictions differ from a counterfactual run without the edit; (iii) the edit's provenance includes no task-2 data; (iv) task 2's answer was submitted before any task-2-derived edit existed |
| 9 | data roles (R2) | Over a whole stream: a provenance audit shows (a) proposal inputs ⊆ P(τ); (b) verifier evidence ⊆ V ∖ {τ}; (c) head-evaluation evidence ⊆ E; (d) no overlap of V and E evidence for the same decision |
| 10 | confirmation guard (D1) | Reading any confirmation uid without the unseal phrase and the preregistration hash raises an error; the access log is unchanged; the split file's hashes match the stores |
| 11 | evaluator and metrics (R3) | Checkpoint receipts carry no score to the learner. After close, the report gives P1 (per-task pass@2 at first submission) and P2 (checkpoint re-solves minus the first score) |
| 12 | alignment logging (R1) | For each proposal, M1 records the demonstration-based gain and, after close, joins the evaluator-only true gain. The join is done only in the analysis process |
| 13 | diversity and support dependence (R4) | The swap test runs at each V task. Pairwise cosine, participation ratio and the collapse flags are computed (correctness checked on synthetic vectors) |
| 14 | ablation modes (R5) | `notraj` receives no trajectory tokens of either kind; `final` receives only the last step; `const` receives no task input (its output is identical for any two tasks) |
| 15 | first-order meta-gradient | On a tiny model, the cotangent gradient equals autodiff of the unroll with stop-gradient features (< 1e-4), and equals the exact gradient for one step |
| 16 | compute ledger | Every component's time is attributed, and the sum equals the measured wall time within 2% |
| 17 | resume | A stream interrupted after task t and resumed reproduces the uninterrupted run's per-task records exactly |
| 18 | reserved-demonstration isolation, adversarial (§3.2) | (1) No vault or capability is reachable from learner-side objects, and `open` without or with the wrong capability raises. (2) Replacing every h(σ) leaves adaptation results, head inputs, proposals and submitted answers bitwise identical. (3) Positive control: verifier scores change. (4) Replacing test outputs leaves everything the system computes unchanged |
| 19 | preregistered allocation (§3.3) | The run's uids, roles and thresholds match the committed `stream_prereg.json` (sha256 recorded at start); the transcript lists which paths occurred naturally |

## 6. The end-to-end prototype run (`scripts/lrsi_s0_demo.py`)

This runs on 12 ARC-Mini `lifetime` problems and writes `runs_lrsi/s0/`:
- a transcript with one block per problem: roles, adaptation curve, trajectory summary, proposal norm and diversity, V1/V2 decisions, commits and reverts, trunk hash before and after, and evidence tags;
- the ledger chain;
- the compute table;
- after close, the evaluator report with the M1 join, P1 and P2.

It also includes:
- one forced rollback (requirement 7);
- the explicit task-1 → task-2 carry-over check (requirement 8).

The transcript is the S0 deliverable, together with the tests. **No accuracy claim is made from it.** The base and head are smoke-trained only.

**Also measured** for the S1 request: Mac step times for the S1-size base (d = 256 and 512, 31×31 grids, n = 6, T = 3) over 20 steps each.

## 7. Budget and safeguards

- **Mac only; 0 rental.**
- **Ledger cap for measured runs: 3,600 Mac-s,** in total:
  - smoke pretraining ≤ 900;
  - head meta-training smoke ≤ 300;
  - prototype stream ≤ 600;
  - S1-size profiling ≤ 300;
  - test suites the rest.
- **Run conditions:**
  - AC power is required (the ledger guard);
  - `vm.swapusage` is checked before runs;
  - every run is resumable.
- **Implementation effort:** about 1,800–2,500 lines including tests. Pushed after each change, per the standing rule.
- **Stop rules:**
  - if the overfit check (test 3) fails, stop and diagnose before anything else (the 5B review rule);
  - if a cap would be exceeded, stop and report; caps are not extended.

## 8. Risks specific to S0

- **The smoke-trained head may propose edits the verifier always rejects.** That is acceptable for S0: test 6 forces both paths, and the prototype reports the real decisions as they come out.
- **Downloading ARC-AGI-1** is a network fetch of a public dataset; no personal information is sent. If GitHub is unreachable, S0 still completes on ARC-Mini, and the ingestion tests run on a synthetic fixture.
- **MPS numerics:** float32 throughout; bitwise-equality tests compare on the same device.

## 9. What approval of this plan authorises

- Implementing the components and tests above on `impl/looped-rsi-s0`.
- Downloading ARC-AGI-1 and recording the split.
- Mac runs within the 3,600 Mac-s cap.

**Not authorised:** any GPU rental, S1 base training, or ARC-AGI-2 download. Each needs its own approval.
