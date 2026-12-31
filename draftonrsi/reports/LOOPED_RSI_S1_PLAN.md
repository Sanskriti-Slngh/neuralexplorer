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
