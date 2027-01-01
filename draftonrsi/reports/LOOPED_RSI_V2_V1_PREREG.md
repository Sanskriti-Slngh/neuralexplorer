# V1: functional-learner check on ARC-Mini. Preregistration (2027-01-01, written before any V1 run)

**Approved by the user:**
- RTX 4090, trunk initialised from the S1 checkpoint (`runs_lrsi/s1/base.pt`), demonstration encoder and trunk trained jointly;
- **at most 45 minutes of GPU compute** (GPU ledger `runs_lrsi/v2/gpu_ledger.jsonl`, cumulative cap 2,700 s) and **at most $1 of rental** including setup and idle time (at $0.445/h, about 2.2 h of instance time);
- not to run: a scratch comparison, further diagnostics, or ARC-AGI-1 training;
- the instance is stopped promptly when V1 finishes or reaches its cap.

**Data:**
- training: ARC-Mini v3 `base` only (23,000 tasks, 92,000 pairs), bucket 11;
- probes: ARC-Mini v3 `base_val`, 1,380 tasks. It holds new instances of familiar rules, and is **not evidence of unfamiliar-rule generalisation**;
- no ARC-AGI-1 data, no development or confirmation data.

## Step 1: measure before training
- `scripts/lrsi_v2_profile.py` runs the real workload: S1-initialised, encoder and trunk jointly, bf16, batches 64, 128, 256 and 512, with 20 warm-up and 40 timed optimiser steps each.
- Measured per batch: seconds per optimiser step, peak GPU memory, and hold-one-pair-out examples drawn per second, which gives passes per hour over the 92,000 training pairs. One probe (16 + 16 items, 3 modes) is timed.
- **Batch rule (fixed now):** the batch with the most examples drawn per second among those with peak memory ≤ 16 GB.

## Step 2: training (`scripts/lrsi_v2_train.py`)
- **Wall cap:** the training time is 2,700 s minus the GPU ledger total so far (profile and instance tests) minus 300 s, reserved for the final probe, export and margin.
- **Probes** use the EMA weights. There are 64 familiar items (ARC-Mini base tasks' last pair, predicted from their other pairs) and 64 `base_val` queries (predicted from their demonstrations). Each probe reports:
  - exact accuracy per loop (1–16), valid-grid rate and loss per loop;
  - **exactness at the model's own halting step (the deployable number)**;
  - the **pairing check** (the context's outputs rotated across its pairs, and another task's context);
  - the **loop benefit** (last loop minus loops 1 and 2, in exact accuracy and loss);
  - exposure: examples drawn and passes.
- **Probe spacing:** about every 5 minutes of training, with the number of steps set from the measured step time. The probe size is reduced from 64 only if the measured cost would exceed 20% of training time, and the reduction is logged.
- **Checkpoints:** saved at each probe and synced to the Mac at the same time.
- **Minimum training exposure before the kill rule:** **1.0 pass over the 92,000 training pairs, or 60% of the training wall time, whichever comes first.** The exposure reached is always reported.
- **Kill rule (the user's 30% minimum):** once the minimum exposure is reached, training stops at the next probe unless **both** probes are ≥ 30% exact at the halting step.
- **Targets (the user's):** familiar ≥ 80% and `base_val` ≥ 50% exact at the halting step on the final probe.

## Reading of the result (fixed now)
- **Functional for this purpose:** both targets met, supported by **pairing dependence** (the shuffled-output and other-task controls each at least 0.10 below the correct context at the halting step) and a **non-negative loop benefit** (exact at loop 16 ≥ at loop 2).
- **Partially functional:** both probes ≥ 30% but at least one target unmet. Whether to continue is the user's decision.
- **Not functional:** the kill rule fires, or either probe is below 30% at the end.
- Loss is never read alone. The retrospective best loop is reported as an oracle, separately from the halting step.
- The changing-embedding explanation for S1's loop drift remains an unverified hypothesis. V1's loop-benefit numbers are reported as measured.

## Rental procedure
- The user starts the instance.
- Sync: the code, ARC-Mini `base`/`base_val` (visible and privileged) and the manifest. The sealed/test files are never copied.
- Run the v2 tests on the instance, then the profile, then training.
- A Mac-side monitor syncs at each probe and stops the instance (`vastai stop instance`) when training ends, when the GPU ledger cap is reached, or at 2.1 h of instance time, whichever comes first.
- No new instance, and no automatic billing.

## Step 1 result and the settings it fixes (2027-01-01, before training started)
- **Profile** (`runs_lrsi/v2/v1/profile.json`): RTX 4090 (the card reports 48 GB; the 16 GB rule was kept as written), bf16, S1-initialised, real ARC-Mini workload.

  | batch | s per step | examples/s | passes/h | peak GB |
  |---|---|---|---|---|
  | 64 | 0.093 | 44.4 | 1.74 | 2.35 |
  | 128 | 0.105 | 79.0 | 3.09 | 4.64 |
  | 256 | 0.195 | 82.9 | 3.24 | 9.13 |
  | 512 | 0.442 | 73.6 | 2.88 | 18.09 |

  **Chosen: batch 256.**
- **Probe cost:** 0.35 s per item per mode, so a 64 + 64 item probe with 3 modes takes about 133 s. At one probe per 5 minutes that is about 40% of training, above the 20% limit. So, per the rule, the periodic probes use **28 items each**. The **final verdict probe keeps 64 items each**, inside the 220 s final reserve.
- **Ledger:** profile 101.8 s, plus the on-instance tests 6.5 s (19 passed, 1 skipped; they ran outside the guard and are charged by their measured time): 108.3 s.
- **Training:**
  - wall cap 2,532 s, so the ledger total stays ≤ 2,700;
  - probes and checkpoints every 1,500 steps (about 5 minutes);
  - kill-rule exposure floor: 1.0 pass, or 1,375 s (60% of the training wall time);
  - step upper bound 20,000 (the wall cap is expected to bind first).
