# Task 7H-B report: structured LoRA hypernetwork H1 vs G1

**Protocol:** TASK7HA_DESIGN.md §5, as approved, with the reviewer's pre-training requirements.
- **Scope:** validation only; no sealed data (the sealed access log is unchanged).
- **Unchanged:** backbone S0, environment, rank-4 edit space (τ = 0.1), training stream and evaluation framework.
- **H1:** a Doc-to-LoRA-style Perceiver hypernetwork with MEND-style gradient-factor inputs (`srsi_meta/hyperlora.py`).
- **Runs:** supervised and end-to-end runs were independently initialised. One seed.

**Power:** mostly on battery under your instruction (allowed above 10%; it fell from 92% to 75%, with Low Power Mode off), and on AC for the last stages (`runs7hb/power_log.jsonl`).

## 1. Verdict

| claim (preregistered) | result |
|---|---|
| **"A stronger generator than G1"** (E1 ∧ E2) | **yes** |
| **"Task-conditioned"** (additionally E4) | **no**: H1's improvement is **generic** (support-independent) |
| S1, supervised C1 reproduction (diagnostic, not a gate) | not reached (relative error 0.471 against a threshold of 0.45; "partial") |

**What H1 achieves (held-out half of val_in, 64 episodes × 64 queries; deployment depth chosen on the other half; α₀ = 0.8953):**

| method | W | T_dep | accuracy at T_dep | acc(8) | retention acc(8) (val_ret) |
|---|---|---|---|---|---|
| S0 | 4.56 | 8 | 0.905 | 0.905 | 0.969 |
| G1 (7-PoC) | 3.87 | 7 | 0.917 | 0.938 | 0.976 |
| Adam_dense (K = 4) | 3.60 | 7 | 0.900 | 0.908 | 0.942 |
| **H1** | **2.33** | **5** | **0.941** | 0.992 | 0.992 |
| H1-const (no episode input) | 2.39 | 5 | 0.929 | 0.994 | 0.998 |
| C1 (constant edit, 7-PoC) | 1.96 | 5 | 0.965 | 0.996 | 0.994 |

**The criteria:**
- **E1 (beyond G1): pass.** W_G1 − W_H1 = **1.54 [1.46, 1.62]**, and T_dep is 5 vs 7 (2 loops earlier).
- **E2 (correctness and retention): pass.**
  - acc(8): H1 − S0 = +0.087 [0.072, 0.103];
  - retention: H1 − S0 = +0.023 (zero-width CI: neither model's retention varies across episodes; see §4);
  - **at matched deployment depth**, H1's accuracy at T_dep 5 minus S0's at T_dep 8 = **+0.036 [0.024, 0.048]**.
- **E3 (beyond conventional): pass.** W_AdamDense − W_H1 = 1.28 [1.14, 1.42].
- **E4 (uses the support): FAIL.**
  - shuffled-family support − own support: W difference −0.006 [−0.014, 0.003], so no dependence;
  - H1-const − H1: +0.065 [0.030, 0.099], positive but far below anything task-specific;
  - the cross-family matrix rows are identical: matched 2.320, mismatched 2.315.
- **Against C1:** H1 is worse, by −0.36 [−0.39, −0.33]. Matching C1 was not required.

**Interpretation:**
- **H1 is a functioning, much stronger generator than G1** in this setting. Its edits cut reasoning depth from 8 to 5 loops at the common accuracy target, raise final accuracy, and keep retention. A G1-like coordinate-wise rule only reached 7.
- **The gain is generic.** H1's output is effectively the same edit for every episode (§4), as with C1 and with H1-const. **No task-conditioned learned weight modification is shown.**

## 2. Pre-training verification (`tests/test_task7hb.py`, 10 passed; `runs7hb/check.json`)

- **Gradient reconstruction:** the captured (u, δ) pairs reconstruct the support gradient exactly. In float64, Σ_i δ_i u_iᵀ = autograd dL/dΔW to 1e-9 relative, for all 8 matrices.
  - **Masking:** padded positions removed; padded positions carry exactly zero gradient (separate test).
  - **Loop accounting:** exactly 8 captures per matrix (one per loop), equal token counts per loop.
- **Initialisation:** every mode starts with an exactly zero edit (s_B = 0), on CPU and MPS.
- **Gradient flow with the zero B scaler:** at initialisation **only s_B** receives gradient, because B = 0 blocks the A path and the B head is multiplied by s_B = 0. **After one optimiser step every parameter group receives gradient** (tested). In the real e2e runs every group stays nonzero to step 1,000.
- **The constant-input control receives no episode information:** H1-const never reads the support. Its output is identical for different supports and for `None` (tested).
- **Non-constant modes:** they depend on the support and refuse metadata.
- **MPS vs CPU (all 5 modes):**
  - edits agree within 1e-3 relative, gradient cosine ≥ 0.999, gradients finite;
  - one end-to-end meta-step on MPS is finite (`check.json → passes: true`).
- **Renamed control:** "H1-grad" from the design is now **`ud`**: u and δ tokens without the global context.
- **New control:** a genuinely gradient-only mode **`gonly`** (rows and columns of the aggregated support gradient G_l only) is implemented and tested, but **not run** (budget, §6).

## 3. Profile (`check.json → profile`; MPS unless noted; measured)

| quantity | value |
|---|---|
| parameters | H1 (full) **2,639,248**; ud 2,584,720; u 2,289,808; gonly 2,583,824; const 2,060,048; no-self-attention 2,573,200; **G1 40,098**. The design's 1.5M estimate was low: the output heads and input projections dominate. |
| tokens per matrix per support | 8,656 (after masking padding; 8 loops) |
| adaptation latency per episode | **H1 0.100 s**, H1-const 0.006 s, **LoRA-Adam K = 4 0.132 s**, **G1 K = 4 0.205 s** |
| adaptation latency, CPU 1 thread | H1 0.245 s, H1-const 0.002 s, LoRA-Adam 0.549 s, G1 0.671 s |
| adaptation FLOPs | support forward + backward 62.2 GFLOPs + H1 forward 18.5 GFLOPs = **80.7 GFLOPs**. LoRA-Adam K = 4 backbone estimate: 88.9 GFLOPs. |
| end-to-end meta-step (4 episodes) | H1 0.92 s; H1-const 0.46 s |
| MPS driver memory | 1.61 GB |

The estimated speed advantage over G1 holds: about 2× faster adaptation than G1 and about 24% faster than LoRA-Adam on MPS.

## 4. Support dependence: why the result is generic (measured; the causes are hypotheses)

**Measured:**
- **Shuffled-family support:** W 2.321 vs own support 2.327.
- **Cross-family matrix:** every row equals the same column profile (for example, DN queries 1.81–1.82 from any family's support).
- **Retention:** H1's per-episode retention under its own edits is identical across episodes (hence the zero-width retention CI).
- **Edit size:** in both e2e runs the edits sit **at the trust-region bound on all 8 matrices** (relative norm 0.100; projection binding in 100% of matrices at the end).
- **Training curves:** H1 and H1-const are nearly indistinguishable. Objective 0.38 → 0.10 for both; compute surrogate 0.35 → 0.09.

**Hypotheses** (not established; per the 6C-T T3 rule):
1. In this environment most of the attainable gain comes from one global edit (C1, H1-const). The objective is therefore minimised by a support-independent solution, and there is little *task-specific* headroom for a hypernetwork to exploit (cf. Task 7B: specialisation headroom was never measured).
2. The binding trust region normalises edit magnitude, which may also suppress support-driven variation.
3. Nothing in the objective rewards using the support **beyond** a learned constant. A baseline-subtracted objective (gain over the best constant edit) would.

## 5. Supervised C1 reproduction (diagnostic; `sup_H1.json`, `sup_const.json`; 8 val_in episodes per family)

| arm | dense error (cosine) | W | T_dep | retention | W predicted by the 7-PoC-D dose curve | verdict |
|---|---|---|---|---|---|---|
| H1, 150 steps | 0.471 (0.882) | 3.66 | none | 0.949 | 2.92 | partial |
| H1-const, 150 steps | 0.471 (0.882) | 3.66 | none | 0.949 | 2.92 | partial |
| *(7-PoC-D) G1 network, σ₀ = 1 / σ₀ = 4* | *0.97 / 0.98* | *3.90 / 3.88* | | | | *did not reproduce* |
| *(7-PoC-D) free table, σ₀ = 4* | *0.31* | *2.79* | *6* | | | *reaches* |

**Readings:**
- **Much closer to C1 than G1 got.** In the same 150 steps, H1 reaches cosine 0.88, against G1's network at 0.20–0.25. The structured generator *can* largely represent C1's coordinated edit, which answers the 7-PoC-D limitation directly.
- **The full architecture behaves like the constant control.** Both identical-by-construction arms land on the same numbers, because the supervised target is a constant.
- **Error doesn't predict the depth gain here.** At an error of 0.47, the depth gain is lower than the dose-response curve predicts (W 3.66 vs 2.92), so the remaining error falls in directions that matter for depth.
- **Not run (budget):** the 600-step continuation and the ud, u, gonly and no-self-attention arms (§6).

## 6. Deviations and incidents (all reported)

1. **Interrupted constant-control run.** At 1,424 GPU-s I foresaw that the evaluation, as written and ordered, would not fit after the constant-input control. I interrupted the run cleanly with SIGINT: 236.8 GPU-s charged, checkpoint at step 400. The control was then **completed to 1,000 steps** (322.4 GPU-s more; identical schedule and stream, resumed from the checkpoint).
2. **Priority-evaluation bug.** I added a budget-aware evaluation with priority order (core → controls → Adam_dense → C1 → latency → LoRA_Adam → rest). It had a bug: it **skipped** the first, most important component ("core": H1, H1-const, G1, S0) because its 110 s estimate plus a 10 s margin exceeded the 117 s left. It then ran the cheaper H1 controls, Adam_dense and C1 (78.2 GPU-s). A skipped priority component should have stopped the stage. That is the error.
3. **CPU completion.** The core component was then evaluated **on CPU** (`stage_eval_cpu`, single thread, 255.3 of 300 CPU-s):
   - H1, S0, G1, H1-const on both val_in halves, at loops 1–8 (all W and T_dep need);
   - retention for those four on the first 16 held-out episodes.
   - MPS/CPU agreement was verified (§2), so device differences should be at the float32 level.
4. **Not evaluated (budget):** LoRA-Adam, SGD_dense, LoRA_SGD, C2 and S1 on this validation split (they are in 7-PoC on test); val_out and val_hard; loops 9–16; **fresh latency measurement**.
   - **Inference latency** is therefore taken from the 7-PoC measurement on the same hardware, which a merged edit leaves unchanged (equal within 1% in 7-PoC):
     - at T = 5 (H1, H1-const, C1): **0.187 ms per example (MPS, batch 256)**, **1.28 ms (CPU, 1 thread, batch 1)**;
     - at T = 8 (S0): 0.293 / 2.03 ms;
     - at T = 7 (G1, Adam_dense): 0.257 / 1.78 ms.
   - That is **36% lower latency than S0** and 27% lower than G1, at higher accuracy.
5. **Optional ablations not run:** ud, u, gonly, no-self-attention (supervised and e2e); the supervised 600-step continuation. As instructed, H1 and the e2e constant control were prioritised.
6. **The charged CPU smoke run was not repeated:** the development smoke run alone used about 420 CPU-s (recorded as uncharged).

## 7. Compute

| ledger | cap | used |
|---|---|---|
| GPU `runs7hb/gpu_ledger.json` | 2,100 s (35 min) | **2,061.2 s**: check 24.9; sup_H1 54.6; sup_const 16.7; pilot 472.3; e2e_H1 855.3; e2e_const 236.8 (interrupted) + 322.4; eval 78.2 |
| CPU `runs7hb/cpu_ledger.json` | 300 s | **255.3 s** (CPU evaluation completion) |
| uncharged development CPU (`runs7hb/uncharged_dev_compute.json`) | – | 545.3 s (tests, development smoke run, evaluation dry run) |

**Amortisation:**
- **Against S0:** the 3-loop inference saving is about 0.19 GFLOPs per query (6×6), against 80.7 GFLOPs of adaptation per episode: about 430 queries per episode to break even. In MPS wall-clock, 0.100 s ÷ 0.106 ms ≈ 940 queries.
- **H1-const and C1 need no per-episode adaptation,** and give the same depth (T_dep 5). Since H1's edit is support-independent, the per-episode adaptation is **unnecessary cost**, and a constant edit dominates on total compute.
- **One-off meta-training:** about 1,330 GPU-s for H1 (pilot share plus main).

## 8. What this establishes and what it does not

**Established** (one seed, validation):
- A structured hypernetwork (Perceiver latents → coordinated LoRA rank components) trained end-to-end produces depth-reducing weight edits far better than the coordinate-wise G1: −1.54 W, 2 loops earlier at higher accuracy, with retention kept. It also comes much closer to C1 under supervision (cosine 0.88 vs 0.20–0.25).
- **The generator is now strong enough to express the useful edits** in this edit space.

**Not established:**
- **Task-conditioned adaptation:** the support has no measurable effect. A constant input or C1 does as well or better.
- **Generalisation** beyond in-family validation (val_out and val_hard not evaluated); confirmation on sealed data.
- **Robustness across seeds.**
- **Any abstraction or RSI claim.**

**For the next design (not started):**
- an objective that rewards support use **beyond** a learned constant (for example, training against the residual over a frozen C1/H1-const edit);
- an environment or task split with measured task-specific headroom;
- a check on whether the binding trust region suppresses input dependence.

## 9. Artefacts

| path | contents |
|---|---|
| `runs7hb/check.json` | MPS check and profile |
| `runs7hb/sup_H1.json`, `runs7hb/sup_const.json` | supervised arms, with curves and health |
| `runs7hb/pilot.json` | the meta-learning-rate pilot |
| `runs7hb/e2e_H1.json`, `runs7hb/e2e_const.json` | e2e curves, monitors, health |
| `runs7hb/eval.json` | methods, controls, criteria, the CPU completion record, skipped components |
| `runs7hb/eval_arrays/` | evaluation arrays |
| `runs7hb/ckpt/` | all checkpoints |
| `runs7hb/power_log.jsonl`, `runs7hb/run_stdout*.log` | power and run logs |
| `scripts/task7hb.py`, `srsi_meta/hyperlora.py`, `tests/test_task7hb.py` | code and tests |

**Checkpoints:**
- **Committed:** weights-only copies (generator state and step), `runs7hb/ckpt_slim/`, about 70 MB.
- **Kept locally only:** the full resumable checkpoints, with optimiser state, in `runs7hb/ckpt/` (203 MB), and the toy-size smoke checkpoints.
