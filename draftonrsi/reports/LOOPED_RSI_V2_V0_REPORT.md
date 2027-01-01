# Base learner v2, V0 (implementation only): report (2027-01-01)

**Scope (user-approved):** implement the v2 base learner while keeping the recursive trunk and the RSI components; no training. The cap was 1,800 Mac-s; 117 s were used (`runs_lrsi/v2/mac_ledger.jsonl`). Branch `impl/looped-rsi-v2`. No GPU, no development scoring, no confirmation access.

## What was built

- **`srsi_lrsi/v2.py`:**
  - **`DemoEncoder`:** the shared demonstration encoder. It fuses each cell's input and output token embeddings, runs 2 trunk-type Blocks at canvas positions, takes a masked mean over cells, then over pairs (order-invariant), and ends in a zero-initialised output layer. At initialisation the prefix is exactly phi0, so an S1-initialised model starts at its A0.
  - **`V2Sampler`:** the hold-one-pair-out objective. It draws a task, a fresh augmentation and a target pair; the context is the other pairs under the same augmentation. It refuses `base_val` tasks.
  - **`V2Trainer`:** S1's deep-supervision carry across optimiser steps, with `act.act_step` unchanged, and one slot group per bucket. The prefix is recomputed from the context by the shared encoder at every step. There are no per-example or per-task parameters, so the embedding is fixed within an example.
    - Also: AdamW/EMA with TRM settings, exact save/resume, export, probe-gated `run`.
    - Initialisation from the S1 trunk (`base.pt`, or `last.pt` EMA/live weights), or from scratch.
  - **Bucketed grids:** sides 11/16/21/31. Cells keep their 31 × 31 canvas position ids through `TRMLite.rope_at`; this is new, and the `pos=None` behaviour is unchanged and tested.
  - **Deployment:** `solve` and `refine` (optional per-augmentation position-0 refinement on top of the encoder, hold-one-out on the visible demonstrations, the same augmentations for refinement and voting), and `gateb_solver`, which plugs into the unchanged Gate B through a new `solver` hook.
  - **Probes:** per-step exact, valid-grid rate and loss; exactness at the model's own halting step (deployable); a **pairing check** (context outputs rotated across context pairs, and another task's context); a **loop-benefit check** (exact at the last loop minus loops 1 and 2, and the loss change).
  - **V1 targets as set by the user:** 80% familiar, 50% held-out familiar-rule instances, 30% pilot continuation (`V1_TARGETS`, `v1_gate`, `v1_verdict`).
- **Changes to existing code, all backward compatible:**
  - `trm_lite` and `act`: optional position ids;
  - `gateb`: the optional `solver` hook, whose name is recorded in the prediction config;
  - `synthetic`: a synthetic `base_val` split;
  - the S0 static access allow-list: `v2.py` added, because it reads training-partition targets and the approved `base_val` probe targets only.
- **Scripts:**
  - `scripts/lrsi_v2_train.py` (V1/V2 launch: ledger-guarded, wall-capped, resumable, probe-gated, exports);
  - `scripts/lrsi_v2_gateb.py` (Gate B for a v2 base: the same protocol, audit and out-of-process scoring);
  - `scripts/lrsi_v2_synthetic_e2e.py`;
  - `scripts/lrsi_v2_checks.py`.

**Reused:** the trunk, the ACT step, the stablemax loss, the augmentations, Gate B, the evaluator process, the budget guard, the access-audit pattern, exact-resume checkpoints, and the launch-script conventions (the `__main__` guard for the spawn evaluator, export whenever training stops, a wall cap over the whole invocation).

## Verification

- **Tests:** 73 pass. That is 18 new in `tests/test_lrsi_v2.py` plus all 55 earlier ones (S0 23, S1 15, the S1 fixes 9, the diagnostic 8). The new tests cover:
  - the trunk unchanged without explicit positions;
  - a bucket equalling a crop of the canvas at canvas positions;
  - the encoder being order-invariant, ignoring masked pairs and starting at phi0;
  - the target never in its own context, with the same augmentation for context and target;
  - `base_val` and development/confirmation ids never entering training, and other ARC-Mini splits refused;
  - **no per-example parameter, with a running example's prefix unchanged when the shared weights are not updated**;
  - gradient reaching the encoder and the trunk;
  - exact resume;
  - initialisation from S1 `base.pt`/`last.pt` and from scratch, with a config mismatch refused;
  - the probes reporting per-step curves, pairing gaps and loop benefit;
  - the pairing control breaking input–output pairing;
  - the V1 gate and verdict, and training stopping at the pilot gate;
  - the refinement running;
  - Gate B running with the v2 solver under the same protocol, and export/load;
  - the real data counts and separation.
- **Synthetic end-to-end run through the launch scripts** (`runs_lrsi/v2/synthetic_e2e.json`; engineering only):
  - the wall cap fired at step 174 and the run resumed at 174;
  - the V1 kill rule stopped an untrained model at step 20;
  - initialisation from an S1-format trunk worked;
  - export worked;
  - Gate B prediction was audited (2 files opened, no violations) and scored out of process, with the solver recorded in the report config.
- **Real-data checks** (`runs_lrsi/v2/v0_checks.json`; no training):
  - the 400 ARC-AGI-1 training, 23,000 ARC-Mini base and 1,380 `base_val` tasks load, with no id overlaps;
  - ARC-AGI-1 buckets: 178 at side 11, 88 at 16, 76 at 21, 58 at 31. All ARC-Mini tasks are at 11, which is 0.14 of the canvas sequence length;
  - for 99% of ARC-AGI-1 training tasks, the last output fits the bucket chosen from the visible grids alone (deployment coverage);
  - the real S1 `base.pt` and `last.pt` (EMA) load as the trunk.
- **Bucketing does change what the S1 trunk computes.** It agrees with the full canvas on 74% of in-bucket tokens, since attention no longer sees PAD-only cells. So S1 initialisation is a warm start, not an equivalent start (both are 0 exact on the probe items).
- **Step time on the Mac** (MPS, fp32, d = 256, H = 3, L = 6, ARC-Mini bucket 11, S1-initialised):

  | batch | seconds per step | memory |
  |---|---|---|
  | 64 | 0.85 | 6.2 GB |
  | 128 | 1.93 | 11.2 GB, too close to this Mac's thrashing point |

**Untested assumption:** the changing-embedding explanation for S1's loop drift is still an unverified hypothesis. V0 removes that mechanism, and V1's loop-benefit check measures whether loops help, rather than assuming it.

## V1: what to approve (not launched)

**Proposed V1:**
- **Setup:** ARC-Mini base only, S1-initialised trunk, d = 256, H = 3, L = 6 (the S1 trunk configuration), batch 64 at bucket 11, n_max 16.
- **Probes:** 64 familiar items (training tasks' own last pairs, from their other pairs) and 64 `base_val` queries. Each probe runs the correct context plus the two pairing controls, and gives the per-loop curve.
- **Gates:** the kill rule at the pilot step (both probes ≥ 30% exact at the halting step, else stop); targets 80% familiar and 50% `base_val`.
- **Reading of `base_val`:** new instances of familiar rules only, never unfamiliar-rule generalisation.

**Cost, Mac vs GPU:**
- At 0.85 s per step, with each example occupying a slot for about 13 steps, the Mac draws about 5 new examples per step. That is about 21,000 examples per hour, roughly **0.23 passes over ARC-Mini's 92,000 pairs per hour**. That is the same thin-coverage problem S1 had.
- On the Mac:
  - a 3-hour V1 gives about 12,700 steps, 0.7 passes;
  - the pilot gate would sit at about 4,000 steps (about 1 hour).
- On the RTX 4090, in bf16: from the S1 profile, the same step should be roughly 10–15× faster (not measured for bucket 11).
  - The same 12,700 steps would take about 15–25 minutes, under about $0.50 with setup.
  - The same wall time would buy several passes.

**Launch command (Mac version, after approval):**
```
python scripts/lrsi_v2_train.py --out runs_lrsi/v2/v1 --data arcmini --init s1 --device mps --batch31 64 --max-batch 64 \
  --steps 12700 --seconds 10800 --probe-every 1000 --pilot-step 4000 --n-probe 64 \
  --ledger runs_lrsi/v2/mac_ledger.jsonl --cap-s <approved> --export runs_lrsi/v2/v1/base_v2.pt
```
The GPU version is the same with `--device cuda --bf16 true`, a larger `--steps`, and the GPU ledger, under the S1 rental rules: stop the instance, sync, no new instance.
