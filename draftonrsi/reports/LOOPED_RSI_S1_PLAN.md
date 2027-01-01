# S1 plan: base-model capability (2026-12-31)

**Approval status:**
- **S1a**, profiling, is approved.
- **S1b**, base pretraining, and **S1c**, Gate B, need separate approval. Their budgets will be filled in from the S1a measurements.

**Unchanged:** the design (revision 3), D1–D5, the data rules, the sealed confirmation set, and Mac-only work outside approved GPU sessions.

## 1. Purpose

Establish a looped base model capable enough that testing an improvement head on it means something. That is Gate B (D3). It must be done with costs measured, not estimated, so that S2–S4 are budgeted before they start.

## 2. S1a: RTX 4090 profiling (approved; about 10 minutes of rental)

**Run:** `scripts/lrsi_profile_gpu.py`, on random tokens; no ARC data, no training.
- **Pretraining step**, the TRM-style single deep-supervision step: d ∈ {256, 512} × fp32 (TF32) / bf16 autocast × batch {16, 32, 64}.
- **Adaptation step:** prefix only, deep supervision over 4 steps, batch 32.
- **Inference:** 4 steps, batch 8.
- **Peak memory**, and out-of-memory events.
- **Numerics:** CUDA vs CPU fp32 loss, and bf16 vs fp32.

**Session:**
1. You start the instance.
2. I sync the code and run the CPU test suite on the instance (CPU only, about 30 s).
3. The profile runs, with a hard cap of 480 s of measured GPU work (`runs_lrsi/s1/gpu_ledger.jsonl`, cap 900 s for S1a).
4. Sync, then stop the instance.

**Rental:** about 10 minutes, about $0.08. About $1.33 of the $5 credit remains.

## 3. S1b: base pretraining (for approval after S1a)

**Data.** Only the D1-permitted training data:
- the ARC-AGI-1 **training** split: 400 tasks, demonstration pairs plus test pairs with targets (training data);
- the ARC-Mini v3 `base` partition: 23 families.
- **Never used:** any ARC-AGI-1 evaluation task (development or confirmation), and any ARC-AGI-2 data. A test asserts no evaluation id enters the pretraining manifest.

**Recipe:**
- **TRM-style:** one learned prefix per (task, augmentation); D8 × colour augmentations (ARC-AGI-1 training: up to 100 per task; ARC-Mini: 8); a deep-supervision carry across optimiser steps (one supervision step per step, up to 16, halting by the Q-head trained with BCE); EMA 0.999; AdamW (β 0.9/0.95, weight decay 0.1); trunk lr 1e-4, prefix lr 1e-2 (TRM's values).
- **Code:** the carry scheme is ported from TRM's ACT wrapper. The S0 smoke script ran all steps per batch instead.
- **Model size:** d = 256 or 512, chosen from S1a by cost: the largest that fits the approved hours.
- **Checkpoints:** every 30 minutes, synced to the Mac, resumable.

**Budget:** steps × measured s/step, capped in GPU-hours at approval. No extensions.

## 4. S1c: Gate B (for approval with S1b)

**Arms, on the 200 development tasks (`arcagi1_eval_split.json`):**
- **A0:** the frozen base; prefix φ₀, no adaptation.
- **A1:** reset test-time training; per task, K AdamW steps on the prefix, then reset.

**Protocol:**
- **Primary: deployment protocol.** Each task's last demonstration is held out from adaptation, as it will be in every S2 arm. The gate therefore measures the base that S2 starts from.
- **Secondary:** A1 with all demonstrations.
- **Predictions:** an augmentation vote, 2 attempts, scored by the evaluator only.
- **Settings:** K, batch, deep supervision during adaptation and the number of augmentations are preregistered from S1a (proposal: K = 100, batch 32, deep supervision 4, 8 augmentations).

**Criterion (D3):**
- pass@2(A1) ≥ 8%, with A1 > A0 shown by a paired 95% bootstrap CI over tasks whose lower bound is above 0.
- **Breakdowns,** reported with CIs:
  - output same size as input vs different;
  - largest grid side (≤ 10, 11–20, 21–30);
  - number of demonstrations.

**Stop rule.** If Gate B fails: stop and report. There is no open-ended base work. The options would go to you.

**Isolation.** The file-access and data-role audit (`srsi_lrsi/audit.py`) runs on the Gate B run itself.

## 5. After S1a: the S2–S4 re-budget (step 3)

**Basis:**
- S1a's measured s/step;
- the S0 verification ratio: 3.4× own adaptation, or about 2.0× with the exact savings A–C;
- the stream sizes of design §9.

`reports/LOOPED_RSI_BUDGET.md` will give, for each stage:
- the arms;
- tasks × (adaptation + verification) at the measured speeds;
- 4090-hours and $;
- what must be cut (development-subset size, K, buffer, seeds) to fit a ceiling you set.

It will be reviewed before any S2 work.

## 6. Before S2 (step 4)

The separate-process verifier service (`reports/LOOPED_RSI_VERIFIER_SERVICE_DESIGN.md`) is implemented and tested on the Mac, with its 8 required tests. S2 does not start without it.

## 7. S1a results (2026-12-31) and the S1b/S1c request

**S1a ran:** 170.8 GPU-s in the ledger, including an 85-second segment that crashed on out-of-memory and is charged; about 6 minutes of rental, about $0.04.
- Results: `runs_lrsi/s1/profile_4090.json`.
- The full budget, S1 and S2–S4: `reports/LOOPED_RSI_BUDGET.md`.

**Deviations:**
- **Script fix:** the first profiling run kept the pretraining model alive during the d = 512 adaptation measurement and crashed on out-of-memory. The script now frees it first and records out-of-memory as a result. The d = 256 numbers are transcribed from that first run's log.
- **Test suite not run on the instance.** It needs the ARC-Mini data paths, which are absent there. It passes on the Mac.

**Proposed for approval:**
- **S1b:** d = 256, bf16, 40k steps at batch 64: 3.3 h, $1.49.
- **S1c:** Gate B, A0 and A1, primary protocol, K = 100: 2.7 h, $1.18.
- **Optional:** the all-demonstrations secondary arm, +2.7 h.
- **Total:** about 6.3 h, about **$2.80**.

**Constraint:** this exceeds the remaining credit (about $1.29).

**Why d = 512 is not proposed:**
- an fp32 adaptation step does not fit in memory;
- a bf16 adaptation step needs 35 GB, which leaves no room for the S2 verifier service on the same GPU;
- it costs about 2.5×.

## 8. Implementation (Mac), revised cost, and launch commands, for review (2026-12-31)

### 8.1 What is implemented

**Pretraining recipe** (`srsi_lrsi/act.py`, `srsi_lrsi/pretrain.py`):
- **Carry across optimiser steps:** persistent slots, one deep-supervision step per optimiser step, carry kept.
- **Loss:** stablemax CE on non-PAD cells (TRM `ignore_label_id = 0`) + 0.5 × the Q-halt BCE against exact correctness.
- **Halting:** at 16 steps, or q > 0 (TRM's 10% exploration of the minimum halt step); a slot is refilled with a fresh carry only on halting.
- **Prefix table:** TRM's per-(task, augmentation) one-vector table at prefix position 0 (sparse sign-SGD, lr 1e-2, weight decay 0.1).
- **Optimiser:** AdamW, lr 1e-4 after a 2,000-step warm-up, β 0.9/0.95, weight decay 0.1, clip 1. EMA 0.999.
- **Checkpoint and resume:** exact.
- **Export:** EMA weights, with φ₀ = φ₀ + the mean ARC-AGI-1-training row.
- **Deviation from TRM:** no random-translation augmentation.

**Data** (real, measured):
- ARC-AGI-1 training: all 400 tasks, every demonstration and test pair, 100 augmentations: 171,800 examples.
- ARC-Mini v3 `base`: 23,000 tasks, 3 demonstrations plus the query, 8 augmentations: 736,000 examples.
- 224,000 prefix ids.
- Refuses any development or confirmation id (`LeakError`).

**Gate B** (`srsi_lrsi/gateb.py`):
- A0 and A1 use the same 200 development tasks, fixed per-task augmentations (seeded by task), the same voting at 16 steps, and the same evaluator scoring.
- A1 adapts the prefix only (the ACT loop; K = 100, batch 32, lr 1e-2).
- **Primary protocol:** the held-out demonstration is split off at ingestion and the vault discarded unopened.
- Predictions are stored and resumable. Scoring happens afterwards in the evaluator process.
- Statistics: paired bootstrap and category breakdowns.
- An optional `--audit` records every file the prediction process opens.

### 8.2 Tests

**38 pass:** 15 in `tests/test_lrsi_s1.py`, 23 in `tests/test_lrsi.py`.

| area | tests |
|---|---|
| loss | matches TRM's stablemax formula; PAD ignored |
| carry | gradient flows only within the current step; the carry advances, is detached and persists; it differs from a fresh start |
| halting | at the cap; on q > 0; exploration minimum; refill resets only halted slots |
| Q-head | learns correctness on an easy example and halts before the cap. A tiny model diverges at lr 3e-3, so the test uses 1e-3 |
| table | sign-SGD updates only the rows used |
| resume | exact: model, table, EMA, slots, optimiser state |
| optimiser | warm-up and EMA arithmetic |
| bf16 | finite and within 5% of fp32 |
| grids | decode round-trip at every size up to 30×30; invalid frames give None |
| evaluator | second attempt counts; a shape mismatch is wrong; only 2 attempts count |
| Gate B | same tasks; A0 and A1 deterministic; resume skips done tasks; replacing every reserved demonstration leaves A0, A1 and the adapted prefix bitwise unchanged (positive control: replacing a visible demonstration changes the prefix); refuses confirmation ids |
| pipeline, synthetic | access audit (data building opens only the permitted files; training opens no data file; Gate B prediction opens no privileged or sealed file); leak guard |
| pipeline, real | counts (400 and 23,000); id disjointness from development and confirmation; audit; content check of training grids against development *test inputs*. The sealed set is not inspected |

### 8.3 Synthetic end-to-end run (`runs_lrsi/s1/synthetic_e2e.json`; engineering only, not ARC evidence)

It ran through the actual launch scripts:
- pretraining stopped at step 43 by its time cap, then `resumed at step 43` and finished at 200;
- export;
- Gate B prediction interrupted after 1 of 8 tasks, resumed to 8;
- evaluator scoring.

The first attempt **crashed**: the Gate B script started the spawn-context evaluator without a `__main__` guard. Both launch scripts now have one. The failed attempt was charged at 49 s, estimated.

### 8.4 Measured inputs (`runs_lrsi/s1/overheads.json`, Mac, actual implementation, real stores)

| item | value |
|---|---|
| data build | 5.6 s, 0.48 GB |
| sampler | 0.26 ms per 4 examples |
| loop overhead beyond the bare model step (CPU) | 1.2% |
| checkpoint | 273 MB, written in 0.44 s |
| development tasks | 1.04 test inputs on average (max 2) |

### 8.5 Revised S1 cost (RTX 4090; step times from S1a)

| item | basis | hours |
|---|---|---|
| pretraining, 40,000 steps | 0.301 s per step (batch 64, d = 256, bf16) × 1.05 overhead | 3.51 |
| data build + 20 checkpoints + export | measured | < 0.01 |
| Gate B primary, 200 tasks | adaptation 100 × 0.125 s × 1.05 = 13.1 s; votes 1.04 inputs × 2 arms × 0.44 s (16 steps) = 0.9 s; 14.0 s per task | 0.78 |
| session: sync, store verification, instance tests, final sync | estimate | 0.25 |
| **subtotal** | | **4.54** |
| **with a 25% margin** | | **5.7 h, about $2.53** |
| with the all-demonstrations secondary | | 6.65 h, about $2.96 |

The adaptation step is now one ACT supervision step at batch 32. At most 0.125 s, the profiled full-parameter step, is used as an upper bound. The earlier four-step estimate (0.476 s) no longer applies.

**Hard limits in the commands:**
- pretraining wall cap `PRE_S = 15200` s (1.2 × expected);
- Gate B prediction deadline `GB_S = 3400` s per protocol;
- GPU ledger cap `CAP_S = 19000` s.

If a cap is hit, the run stops, exports and reports the steps actually done.

### 8.6 Launch commands, for review. Nothing runs until approved.

**On the Mac, after you start the instance:**
```bash
cd /Users/sanskritisingh/experiments/exp2/draftonrsi_lrsi/draftonrsi
H="ssh -o BatchMode=yes -p 32548 root@38.146.30.19"; S="ssh -o BatchMode=yes -p 32548"
M=../../draftonrsi_arc/draftonrsi/data/arcmini_v3
$H 'mkdir -p /root/lrsi/data/{reference,arcagi1/visible,arcagi1/privileged,arcmini_v3/visible,arcmini_v3/privileged} /root/lrsi/runs_lrsi/s1'
rsync -a --exclude __pycache__ -e "$S" srsi_lrsi srsi_persist scripts tests root@38.146.30.19:/root/lrsi/
rsync -a -e "$S" data/reference/arcagi1_eval_split.json root@38.146.30.19:/root/lrsi/data/reference/
rsync -a -e "$S" data/arcagi1/visible/training.jsonl.gz data/arcagi1/visible/dev.jsonl.gz root@38.146.30.19:/root/lrsi/data/arcagi1/visible/
rsync -a -e "$S" data/arcagi1/privileged/training.jsonl.gz data/arcagi1/privileged/dev.jsonl.gz root@38.146.30.19:/root/lrsi/data/arcagi1/privileged/
rsync -a -e "$S" $M/manifest.json root@38.146.30.19:/root/lrsi/data/arcmini_v3/
rsync -a -e "$S" $M/visible/base.jsonl.gz root@38.146.30.19:/root/lrsi/data/arcmini_v3/visible/
rsync -a -e "$S" $M/privileged/base.jsonl.gz root@38.146.30.19:/root/lrsi/data/arcmini_v3/privileged/
rsync -a -e "$S" runs_lrsi/s1/gpu_ledger.jsonl root@38.146.30.19:/root/lrsi/runs_lrsi/s1/
```
The sealed confirmation store is **not** copied. Only the training and development stores go.

**Stage 1, pretraining** (on the instance, in the background):
```bash
$H 'cd /root/lrsi && (STAGE=pretrain PRE_S=15200 CAP_S=19000 setsid nohup bash scripts/lrsi_s1_session.sh > /root/s1_pretrain.out 2>&1 < /dev/null &)'
```

**While it runs:** sync checkpoints and logs to the Mac every 30 minutes:
```bash
rsync -a -e "$S" root@38.146.30.19:/root/lrsi/runs_lrsi/s1/ runs_lrsi/s1/
```

**Stage 2, Gate B** (after `runs_lrsi/s1/base.pt` exists):
```bash
$H 'cd /root/lrsi && (STAGE=gateb GB_S=3400 setsid nohup bash scripts/lrsi_s1_session.sh > /root/s1_gateb.out 2>&1 < /dev/null &)'
```
Add `SECONDARY=1` for the all-demonstrations arm.

**Final sync, then stop the instance:**
```bash
rsync -a -e "$S" root@38.146.30.19:/root/lrsi/runs_lrsi/s1/ runs_lrsi/s1/
$H 'vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY'
```

**Before Gate B is scored,** the Gate B report format and the D3 criterion are already fixed in `gateb.py` (`FLOOR = 0.08`; paired bootstrap seed 20261231, 10,000 resamples).

## 9. S1b/S1c results (2026-12-31): Gate B NOT passed

**Verdict.** Gate B (pass@2 ≥ 0.08 with A1 > A0, paired CI) is **not passed**. Under the tested conditions, a base capability adequate for S2 was not demonstrated. Per the plan, work stops here: no further base training, no S2, no re-tuning of the Gate B protocol. The next step is the user's decision.

**S1b pretraining** (`runs_lrsi/s1/pretrain.log`, `s1_pretrain.out`): it completed all 40,000 steps at d = 256 in bf16, batch 64, in 12,516.6 s wall time (data 36.7 s, compute 12,414.8 s, 0.313 s per step). Before it ran, `verify()` passed (no sealed store on the instance) and the S1 tests passed (14 passed, 1 skipped). The training loss fell from 1.85 (step 200) to about 0.23–0.27. ~~By the end, halted training slots were mostly exact (for example 4 of 4 at step 40,000): the model fits its training tasks.~~ **Correction (S1 review):** this claim is not supported. `exact_halted` counts only the few slots that halted at the logged step (for example 4 of 64), not a training-set accuracy. Training-set accuracy is measured in §11. It was exported as `runs_lrsi/s1/base.pt` (EMA, with phi0 set to the mean of the training-table rows). `pretrain/last.pt` (368 MB) is kept on the Mac and is not committed.

**S1c Gate B, primary held-out-demonstration protocol** (`runs_lrsi/s1/gateb/gateb_report_heldout.json`): 200 development tasks, K = 100, batch 32, lr 1e-2, 8 augmentations for adaptation and 8 for voting, 16 supervision steps.

| arm | pass@2 | 95% CI |
|---|---|---|
| A0 (frozen phi0) | 0.000 (0/200) | — |
| A1 (prefix adaptation) | 0.010 (2/200: 1a2e2828, e872b94a) | [0.000, 0.025] |
| A1 − A0 | 0.010 | [0.000, 0.025] |

- The discordant pairs are 2 where only A1 solved the task and 0 where only A0 did. The paired CI includes 0, and A1 is far below the 0.08 floor.
- Adaptation reduced the adaptation-set loss on all 200 tasks, with a median from 0.886 to 0.348. So the prefix fits the remaining demonstrations but does not produce the exact held-out test output.
- By category:
  - different-size tasks: A1 0.034 (n = 59);
  - same-size tasks: 0.000 (n = 141);
  - by side: ≤ 10 gives 0.000 (n = 41), 11–20 gives 0.019 (n = 103), 21–30 gives 0.000 (n = 56).
- The access audit opened 1 file (its own predictions file) with 0 violations. Scoring ran in the out-of-process evaluator. The confirmation set was not accessed.
- The all-demonstrations secondary was not run, because `SECONDARY` was not set.

**Stated differences from the TRM reference, relevant when reading the result.** These are descriptive. None of them is tested here.
1. Under D1, no development-task demonstrations enter pretraining. TRM's published ARC-AGI-1 numbers come from training with the evaluation tasks' demonstrations as puzzle ids.
2. This run used 40,000 steps, against TRM's much longer schedule.
3. A1 adapts only the prefix vector, for K = 100 steps.
4. There is no translation augmentation.

**Compute and cost.**
- GPU ledger (`runs_lrsi/s1/gpu_ledger.jsonl`):
  - S1a: 85.0 s (crashed) + 85.8 s;
  - S1b: 12,516.6 s;
  - S1c: 1,975.9 s for prediction and 8.2 s for scoring;
  - about 4.1 h measured in total.
- The instance was billed from about 15:58 to 21:53 PST, about 5.9 h at $0.445/h, or about $2.63, against the $2.53 estimate. The overrun is mostly an idle gap of about 1 h 50 min (about $0.81) after pretraining: the first monitor's process check matched its own command line. The replacement monitor synced the results and stopped the instance at 21:53 PST.

**Erratum, bf16 (S1 review).** `gateb_report_heldout.json` shows `"bf16": false`. That is the scoring process's default config: scoring was launched without `--bf16`, and the report wrote its own config. Prediction ran in bf16.
- **Evidence:** the launch script passed `--bf16` to prediction. The observed adaptation step took 0.082 s on the 4090, against a profiled one-supervision-step cost of about 0.12 s in bf16 and about 0.29 s in fp32 (`profile_4090.json`, batch 32).
- **Preserved:** the original report and predictions are kept unchanged. Fix 1 in §10 prevents this in future runs.
- **Also confirmed:** 1 test input had no valid grid candidate under A0, and 12 under A1, out of 208.

## 10. Engineering fixes after the S1 review (2026-12-31)

1. **bf16 reporting** (`srsi_lrsi/gateb.py`):
   - every prediction record stores the config it was made with (including precision, device and torch version);
   - the report takes `config` from the records (`config_source`), never from the scoring process;
   - a resumed prediction run with a different config is refused, and records from before the fix are reported as not recorded.
2. **Fail-fast launch** (`scripts/lrsi_s1_session.sh`):
   - `set -euo pipefail`, so a failing test run stops pretraining, and a failed or incomplete prediction run stops scoring (failures piped into `tee` included);
   - Gate B prediction and scoring now take the cumulative cap `CAP_S`;
   - `VENV`/`ROOT` are overridable for the test.
3. **Cumulative budget accounting, crashes included** (`srsi_lrsi/budget.py: guarded`, used by `scripts/lrsi_s1_pretrain.py` and `scripts/lrsi_s1_gateb.py`):
   - a stage is refused if the cumulative ledger total plus its reserve exceeds the cap;
   - an open entry is written before the stage runs and closed in a `finally` with the measured seconds and a status, so crashes, interrupts and SIGTERM are charged;
   - an entry never closed (hard kill, lost instance) counts at its full reserve;
   - entries written before the fix still count;
   - the pretraining wall cap now covers the whole invocation, data building and export included.

**Tests:** `tests/test_lrsi_s1_fixes.py`, 9 tests, all passing:
- report config from predictions; mixed-resume refusal; pre-fix records;
- the guard: cumulative refusal, crash charge, unclosed reserve, SIGTERM charge;
- the launch script, run through a fake venv: a failing test run blocks pretraining, a failing prediction blocks scoring, and both stages get the cap.

The full suite: 47 passed (9 + 15 S1 + 23 S0), 43 Mac-s (ledger entry `s1_fix_tests`).
