# Task 2 report: looped reasoning backbone, implementation and initial pilot

Date: 2026-12-28. Dataset v2 (`e0d52fe`) is frozen and its files are unchanged. The earlier RSI project is untouched. No generator, verifier, halting or self-modification was implemented.

## Status against the success criteria

| criterion | status |
|---|---|
| All architecture tests pass | **met**: 8/8 model tests, 1 separation test, and 26/26 dataset tests |
| Small-subset overfitting succeeds | **met, with a caveat**: on 16 fixed training samples, 14/16 exact (87.5%), 99.3–99.7% cell and 100% dims at 2–16 loops after 530 steps |
| Held-out instance accuracy meaningfully above trivial baselines | **not met**: the pilot stalled (see §5); the only trained model had 3.4 minutes of training and is below every baseline |
| Whether more loops help some families | **not established**: no model trained enough to test this |

No claim about reasoning, computational abstraction or loop benefit is made from these runs.

## 1. Hardware and budget (measured; `runs/gpu_ledger.json`)

The TITAN RTX hosts (`mapmaker`, `orcd-login`) need password or keyboard-interactive SSH, which I could not complete non-interactively. All GPU work ran on the local **Apple M5 GPU via PyTorch MPS**. It has 16 GB of unified memory shared with the OS and other apps, and about 1.9 TFLOPS fp32 in a matmul check, so it is **not** TITAN RTX-equivalent.

| budget | cap | used |
|---|---|---|
| CPU preparation | 15 CPU-min | about 3 CPU-min (tests, split, CPU eval smoke test, plots) |
| GPU smoke tests and profiling | 10 min | 9.7 min |
| Initial training (including evaluation) | 60 min | 58.9 min: stalled pilot 54.0, diagnostic run 3.6, evaluation 1.3 |

Hard limits: every run had an in-loop wall-clock deadline plus a SIGALRM watchdog, and the watchdog is what stopped the stalled pilot. The budget was not extended.

## 2. Architecture (`srsi_model/model.py`), 409,030 parameters

- **Size:** d = 128, 4 heads, FFN 512, **2 pre-norm transformer blocks reused at every loop**, up to 16 loops.
- **Recurrence:** h₀ = 0 and h_t = B₂(B₁(h_{t−1} + x)), with the input re-injected each loop. The state stays a continuous, differentiable tensor across loops.
- **Tokens:** one token per grid cell. Embedding = colour + role (demo input, demo output, query input, output canvas, size token) + pair id (demos 0–5, query 6) + a **fixed factorised 2D sinusoid**: half the channels encode the row and half the column. The sinusoid is parameter-free and defined for any index below 64.
- **Output:** predicted non-autoregressively. One size token gives 30-way height and 30-way width; each of the C×C canvas tokens gives a 10-way colour; the prediction is the canvas cropped to the predicted size. **One shared head** is readable after any loop.
- **Masking:** a key-padding mask removes padded tokens from attention.
- **Low-rank hook:** all 8 block linear layers are `AdaptableLinear` and accept an optional low-rank delta (A, B, scale) without any architecture change.

## 3. Data use

- **Training:** only `base/train` (ARC-Mini, 24 families). `scripts/make_backbone_splits.py` makes a deterministic, disjoint split by per-generator sha256 order: **20,040 training episodes (22,545 samples) and 960 instance-validation episodes (1,080 samples)**, 40 per family (`configs/backbone_splits_v2.json`).
- **Evaluation:** `base/heldout_instances` (2,400 episodes; familiar families, new instances) and `devval/eval` (300; unfamiliar families). Both are scored through the **out-of-process evaluator**. The training and evaluation processes never hold their targets, and scores came back only through the control port after `close()`.
- **Never accessed:** metatrain, ARC-AGI-1 or ARC-AGI-2 partitions.
- **Provenance:** checkpoints record dataset v2, the manifest hash and the split-file hash. `--init` refuses anything else, so no v1-trained model can be reused; none existed.

## 4. Implementation validation

`tests/test_model.py` runs on CPU with synthetic tensors only:

| check | result |
|---|---|
| Configuration and parameter count; count independent of `max_loops`; positions are buffers, not parameters | pass |
| Variable grids from 1×1 to 10×10; token counts, canvas and size masks; target padding | pass |
| Padding invariance: a sample's outputs are identical alone or batched with longer samples; changing pad contents has no effect | pass |
| Weight sharing: each of the 2 blocks is called exactly n_loops times | pass |
| Gradient through 16 loops: with loss on loop 16 only, every loop state from loop 1 receives a non-zero gradient, as do all block weights | pass |
| 30×30 synthetic shape-only inputs (demos 30×30 and 17×23→29×30, 30-side canvas): runs, all 900 positions distinct, no new parameters | pass |
| Low-rank hook: a zero delta leaves the output unchanged; a non-zero delta changes it and receives gradients; clearing restores it | pass |
| Shared head read at 1, 2, 4, 8, 16 loops; a single set of head modules | pass |

`tests/test_separation.py` statically checks that `srsi_model/` never uses privileged target access, the family map, target or sealed files, or the evaluator control port.

**Profile** (`runs/profile_mps.json`; M5 MPS; 16k-token batches; one training step = forward plus backward with deep supervision up to that depth):

| loops | train step (s) | train tokens/s | inference (s) | activation memory after forward (GB) | MPS driver (GB) |
|---|---|---|---|---|---|
| 1 | 0.18 | 91k | 0.012 | 0.29 | 2.1 |
| 2 | 0.14 | 114k | 0.021 | 0.58 | 2.1 |
| 4 | 0.27 | 59k | 0.040 | 1.11 | 3.2 |
| 8 | 0.53 | 30k | 0.077 | 2.19 | 4.2 |
| 16 | 1.00 | 16k | 0.153 | 4.33 | 6.2 |

Cost per loop is about 0.06 s per training step and 0.0095 s per inference pass at 16k tokens, with about 0.27 GB of activations per loop without checkpointing. The 1-loop row includes some warm-up. With per-loop gradient checkpointing and 8k-token batches, the diagnostic run held about 2.1 GB of driver memory at 16 loops and 0.66 s per step.

**Overfit** (`runs/overfit16*`; 16 fixed training samples; 16 loops; lr 3e-3): after 530 steps, exact accuracy at loops 1 / 2 / 4 / 8 / 16 was 0.50 / 0.875 / 0.875 / 0.875 / 0.875, cell accuracy 0.96–0.997, and dims 1.0. A first attempt on 32 samples at lr 1e-3 reached 0.06 exact in 222 steps, so convergence is slow at about 1 s per step on MPS. The overfit test shows the pipeline can fit data, though the last 2 of 16 samples were still unsolved.

## 5. Initial pilot: failed (`runs/pilot/`, `runs/pilot_stdout.log`)

**Configuration** (`configs/pilot.json`): AdamW (β = 0.9, 0.95; weight decay 0.05), lr 2e-3 with 200 warm-up steps and cosine decay, 16k-token batches, 16 loops. Deep supervision at depths 1, 2, 4, 8, 16 with **weights proportional to depth** (1, 2, 4, 8, 16 over 31), so the deepest read-out carries 52% of the loss and the later loops cannot be ignored.

**What happened:**
- Steps 0–75 ran at about 1.45 s per step, slower than profiled.
- The process then **stalled for about 47 minutes** and reached only step 85.
- The first validation, due at 8 minutes, ran at 49 minutes. The watchdog killed the run at 54 minutes (exit 3) before the final checkpoint; the last checkpoint is `runs/pilot/last.pt` at step 85.

**Cause:** memory starvation. After the run, swap stood at 9.4 of 10 GB used, with about 8 GB held by Chrome. The training process (about 6.2 GB of MPS driver memory at 16k tokens and 16 loops) pushed the 16 GB machine into swap thrashing.

**A second warning sign:** batch loss fell from 6.26 (step 0) to 4.46 (step 25), then rose back to 6.1 (step 75) during warm-up. That is possible early instability at this learning rate.

**Diagnostic run with the remaining budget** (`configs/diag_lean.json`, `runs/diag_lean/`): 8k-token batches, per-loop gradient checkpointing, lr 1e-3, 3.4 minutes. It ran **without stalling** at a steady 0.66 s per step and 2.1 GB, for 308 steps. Loss dropped from 5.9 to about 2.5–4.4 (noisy, no divergence).

### Diagnostic-model results (not a result about the architecture)

Episode-level metrics. "Exact" requires every query grid of the episode to be exact; "cell" is the fraction of target cells reproduced at the same position.

| set | metric | model, 1 loop | 2 | 4 | 8 | 16 | copy input | last demo output | modal demo output | constant fill | colour map |
|---|---|---|---|---|---|---|---|---|---|---|---|
| instval (familiar, n = 960) | exact | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.002 | 0 | 0.042 |
| | cell | 0.400 | 0.398 | 0.395 | 0.391 | 0.387 | 0.533 | 0.417 | 0.411 | 0.448 | 0.047 |
| | dims | 0.083 | 0.073 | 0.081 | 0.084 | 0.086 | 0.839 | 0.917 | 0.917 | 1.000 | 0.042 |
| held-out instances (familiar, n = 2400) | exact | 0 | 0 | 0 | 0 | 0 | 0 | 0.001 | 0 | 0 | 0.042 |
| | cell | 0.392 | 0.390 | 0.387 | 0.384 | 0.380 | 0.533 | 0.424 | 0.414 | 0.445 | 0.047 |
| | dims | 0.080 | 0.085 | 0.090 | 0.093 | 0.101 | 0.845 | 0.917 | 0.917 | 1.000 | 0.042 |
| dev families (unfamiliar, n = 300) | exact | 0 | 0 | 0 | 0 | 0 | 0 | 0.037 | 0.023 | 0 | 0 |
| | cell | 0.603 | 0.603 | 0.600 | 0.597 | 0.595 | 0.754 | 0.622 | 0.619 | 0.638 | 0.012 |
| | dims | 0.010 | 0.030 | 0.040 | 0.047 | 0.053 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

- **Below every baseline.** The model is below all trivial baselines on exact, cell and dims accuracy. Its size head is essentially untrained: 8–10% dimension accuracy, versus 84% for copying the input size.
- **No loop effect.** exact@16 − exact@1 = 0 on every set, with paired-bootstrap 95% CI [0, 0]. Cell accuracy drifts *down* slightly with more loops (about 0.01). Per-family results are in `runs/diag_lean/eval.json`, and none shows a loop effect.
- **Baseline levels, which are valid on their own.** The colour-map heuristic solves `QBfDBScs` (4.2% of held-out episodes overall). Copying the last demo output solves 3.7% of dev-family episodes (`RUScYCCv`). Any useful model must clear these.

Figures (diagnostic run): `runs/diag_lean/figures/` contains `training_curves.png`, `accuracy_vs_loops.png` (dashed lines are the best trivial baselines) and `per_family_loops.png`.

## 6. Evaluation-separation fix (from your review)

- **Fix:** the in-process Oracle exposed correctness via `Oracle.log` before close, and its target dictionary was reachable. Targets now live only in a spawned evaluator process (`srsi_data/evaluator.py`, commit `c513fe9`).
  - The **learner port** can only `submit`: no log, no targets, no report.
  - The **control port** stays with the experimenter: `close` → `report` → `shutdown`.
- **Audit-only access:** the audit and tests read targets through `srsi_data/privileged.py`, which requires a stated purpose and still needs the unseal phrase for sealed splits.
- **Remaining weakness:** the target files remain readable on disk. Separation is enforced at the process and API level and by the static test, not by file permissions.

## 7. What a valid pilot needs (not run; needs your approval of a new GPU budget)

1. **Memory:** use the measured lean settings (8k-token batches, per-loop gradient checkpointing; about 2.1 GB, no stall). Close memory-heavy apps first, or run on the TITAN RTX after you log in to `mapmaker`.
2. **Optimisation:** lr 1e-3 (2e-3 showed a loss rebound during warm-up), cosine decay over the measured step count. At 0.66 s per step, 52 minutes is about 4,700 steps, or about 3.4 epochs of the 22,545 training samples.
3. **Same evaluation:** `scripts/eval_backbone.py` (out-of-process; loops 1–16; baselines; per-family; paired-bootstrap loop gains) and `scripts/plot_backbone.py`.

The size head learned slowest. If it is still weak after a full pilot, a simple change is to weight its loss more heavily. That is a training-loss choice, not a hand-coded shortcut.
