# Verifier service: separate-process verification for S2/S3 (design only; nothing implemented)

Date: 2026-12-31.

**Requirement** (set by the user at S0 closure): separate-process isolation is mandatory before S2. That is when the project begins making scientific claims about verified persistent self-improvement.

**Where things stand:**
- S0 and S1 keep the current in-process isolation, which is audited but is not a sandbox.
- This document specifies the interface and the test plan, for review together with the S1 plan.

## 1. Goal and threat model

**The guarantee:**
- **Never received by the learner process:**
  - any reserved demonstration h(σ) (input or target), or any target;
  - any held-out loss, gain, exact flag or score;
  - any gradient or cotangent computed from reserved data;
  - any test output.
- **Received from verification:** only approved discrete decisions about candidates it proposed.

The learner process covers the stream runner, the base model, adaptation, the solver, featurisation and the improvement head.

**Assumed adversary:** a learner-side bug or future code change, not a malicious OS-level attacker.
- The boundary is the process: separate address spaces, communication only by validated messages.
- It is not a hardware or OS sandbox. A program running as the same user could still read files on disk, so the reserved and privileged stores must also stay off every path the learner opens. The file-access audit enforces this.

## 2. Processes and data

| process | holds | opens |
|---|---|---|
| **evaluator** (exists, `srsi_lrsi/evaluator.py`) | test outputs | `privileged/` |
| **evidence service** (new) | the reserved store; the role table; a replica of the base model and of the edit ledger; the verifier and head evaluator | `reserved/` for this stream; the base checkpoint; its own ledger directory |
| **learner** (the stream runner) | the learner-visible store; model; head; its own ledger | `visible/` for this stream; the base checkpoint; its own ledger directory; the head checkpoint |

**Offline split before the run** (a change from S0). The S0 `open_stream` reads the visible file, which contains h(σ), and splits it in memory. For S2 the split becomes an ingestion step run before the stream:
- `prepare_stream(prereg)` writes `runs/<stream>/visible.jsonl.gz` (demonstrations without h(σ), plus test inputs) and `runs/<stream>/reserved.jsonl.gz` (h(σ) only);
- each file's sha256 is recorded in the preregistration;
- the learner process opens only `visible.jsonl.gz`. The original ARC-Mini or ARC-AGI-1 visible file is never opened by the learner during the run.

## 3. Interface

The learner holds an `EvidenceClient`. Messages go over a spawn-context pipe (as in the evaluator), with schema validation on both sides.

**Learner → service:**

| message | content | when |
|---|---|---|
| `hello(base_sha256, config_sha256, prereg_sha256)` | integrity binding | start; the service refuses on any mismatch |
| `task_arrived(pos, uid)` | the uid only. The service loads its own reserved pair; the learner sends no data | after the learner has submitted task `pos`'s answer |
| `candidate(pos, parent_vid, A[9], B[9])` | the learner's own proposal: low-rank factors (about 0.1–1 MB), plus the parent version id | after `task_arrived(pos)` |
| `close()` | – | end of the stream |

**Service → learner** (the only message types accepted; anything else raises):

| message | content |
|---|---|
| `decision(pos, vid, event)` | `event ∈ {v1:provisional, v1:reject, v1:no_evidence, v1:busy}`, about the candidate the learner just sent; `vid` = content hash of that candidate (computable by the learner itself) |
| `settlement(pos, vid, event)` | `event ∈ {settle:commit, settle:revert}`, for an earlier provisional edit |
| `ack(pos)` | the protocol step is complete; no content |

**Not in any learner-bound message:** floats; arrays; free text; reasons; timings; evidence uids.

The learner's `feedback.Feedback` whitelist is applied to every received event. A non-conforming message aborts the run, which is logged as a protocol violation.

**Ledger replication.** Both processes keep a `LedgerStore` and apply the same events in the same order:
- `candidate` → propose;
- `decision` → keep provisional or reject;
- `settlement` → commit or reject;
- forced rollbacks are experimenter-only.

After each step the service checks that the replica's weight hash for `vid` equals the hash of rebuilding the learner's factors on its own base. A mismatch aborts the run. The hash is of the learner's own weights, so it carries no privileged information.

**Experimenter control port** (as in the evaluator):
- `close()`, then `report()`, returns everything privileged: unit scores, gains, M1 alignment probes, the service compute ledger;
- the learner never holds this port.

## 4. Side channels and mitigations

| channel | risk | mitigation |
|---|---|---|
| **response timing** | early reject or cache hits make latency depend on held-out outcomes (a few bits per decision) | the learner waits for `ack(pos)` at a fixed protocol point, and the service responds only after its fixed-cost work for that step. Or: pad to a fixed latency per step type. Compute is reported only after close |
| error messages | free text could carry data | a fixed error enum; details only in the service's own log |
| decision ordering | none beyond the decision itself | decisions are returned at fixed protocol points (after the learner's submission of `pos`) |
| shared files | the learner could open `reserved/` or `privileged/` | the file-access audit (as in tests 1 and 22) on the learner process, run against a real stream |
| GPU sharing | none for data. Two PyTorch processes on one GPU are normal; the earlier faults were MLX-specific and under 4–5 processes | the service and the learner each run one process; memory for a ≤ 7M-parameter replica is small |

## 5. The S4 conflict (to be decided before S4; S2/S3 are unaffected)

**The problem.** The planned deployment-time head update (J_dep) uses **gradients computed from role-E reserved data** to change the head's parameters. That contradicts "the learner must not receive gradients or privileged evaluation data".

In S2 and S3 the head is frozen during deployment, so no conflict arises there.

**Options for S4:**
- **(a) Train the head inside the service.** The service holds the head optimiser and returns an updated head snapshot. This is a parameter channel derived from privileged gradients. It needs explicit approval as a sanctioned exception, with the head snapshot treated as privileged until verified.
- **(b) Learner-side head proposals, service-side discrete gating.** The learner proposes head updates from its own data, for example perturbations or a proposal-data-only objective. The service accepts or rejects them on role-E evidence and returns only `head:keep|revert`. This is zeroth-order and slower, but consistent with the rule.
- **(c) Defer the head self-update.**

## 6. Tests required before S2

1. **Learner file-access audit** on a real stream: no `privileged/`, `sealed/` or `reserved/` opens, and no original visible file. This is test 22, extended.
2. **Message schema:** fuzz the service with valid and invalid states. Every learner-bound message is one of the three types, with no floats or arrays (property test over a full stream).
3. **Non-interference:** replace every reserved pair in the service's store. With decisions replayed, learner state is bitwise identical. This is test 18, across processes.
4. **Positive control:** the service's private report changes when the reserved pairs change.
5. **Replica agreement:** ledger hashes agree after every step. A corrupted candidate or a wrong parent is rejected with an abort.
6. **Timing:** per-step latency distributions do not differ between accept-heavy and reject-heavy fixture streams beyond a preregistered tolerance (or fixed latency is enforced).
7. **Crash and resume:** a service restart reproduces its state from its own checkpoint, and the learner resumes without resending past data.
8. **Equivalence:** on the S0 stream, the service backend and the current in-process backend produce identical learner records.

## 7. Implementation plan and cost (for approval with S2, or earlier)

**Code:**
- `srsi_lrsi/evidence_client.py`: one interface, with two backends: `InProcess` (current) and `Service`.
- `srsi_lrsi/evidence_service.py`: the process, its replica, its control port.
- `prepare_stream()` in `sources.py`.
- The tests above.

**Size and cost:**
- about 700–1,000 lines including tests;
- Mac only;
- about 1–2 h of implementation, plus a ≤ 600 Mac-s test budget;
- compute overhead per task: interprocess messaging is negligible, and the service's verification work is the same as today's;
- memory: one extra model replica.
