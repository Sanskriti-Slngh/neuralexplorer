# Task 7B report: computational self-improvement pilot (stopped for review after S1)

Executed from `7b3bcf0` plus Addendum P1 (`964ae6b`, written before any training). AC power was on throughout (`runs7b/power_log.jsonl`). Sealed targets were never accessed: `runs7b/data/sealed_access_log.jsonl` does not exist.

## 1. Outcome

The pilot **stopped after S1 training and the generic-efficiency stage**, before the family specialists. Two of the reviewer's stop conditions were met.

1. **The fixed-episode overfit criterion (Gate O) cannot be met.**
   - On the four fixed overfit episodes, S1's remaining wrong-loop area is **W = 0.55 loops** (0.34, 0.72, 0.81 and 0.34 per episode).
   - The preregistered criterion needs a reduction of **≥ 1.0 loop** relative to S1, and W cannot go below 0, so no generator can pass it.
   - The criterion is not relaxed after the fact. As specified, the pipeline therefore cannot reach the transferable meta-learning pilot.
2. **S1's efficiency gain came with a substantial loss of correctness on the base task.** On the 5D-R base distribution (val_ret), loop-8 exact accuracy fell from **0.969 (S0) to 0.818 (S1)**, while in-family correctness rose (0.905 → 0.999).
   - **Diagnosis (§4.3):** the loss sits on grids with a side of 3. That grid size is absent from every training family; family sides are 4–6.
   - **Mechanism:** the size head predicts side 4 where the true side is 3. The flood computation itself is retained: cells inside the target area are 99.3% correct.

Stopping here, rather than spending about 20 GPU-minutes on the specialist and rank-4 gates, leaves the decisions in §6 with the reviewer.

**Not run:** the full-parameter specialists, Gate F, rank-4 specialists and shared edit, Gate R, conventional tuning, the overfit check and the meta-learning-rate pilot. **No generator was trained.**

**Scope (amendment D):** the environment varies input distributions, not the computational rule. Nothing here bears on algorithm discovery, abstraction or recursive improvement.

## 2. GPU integration check (Addendum P1; `runs7b/mps_check.json`): **passed**

| check | result | tolerance |
|---|---|---|
| G1 at initialisation vs LoRA-Adam on MPS (4 steps) | **bitwise identical** | relative ≤ 1e-5 |
| metasgd at initialisation vs LoRA-Adam on MPS | **bitwise identical** | relative ≤ 1e-5 |
| LoRA-Adam edit, MPS vs CPU | relative error 4.3e-5, cosine 0.99999994 | ≤ 1e-3, ≥ 0.9999 |
| one complete meta-step (meta-batch 4), MPS vs CPU | finite on both devices, no non-finite stop. Objective 0.616168 vs 0.616168; meta-gradient relative error 1.4e-6, cosine 1.0; parameter change after the step 8.9e-8 | ≤ 1e-2 / ≥ 0.999; ≤ 1e-3 |
| merged vs unmerged edit on MPS | 6.5e-5 maximum absolute logit difference; weights restored bitwise | ≤ 1e-3 |
| external-training loss, MPS vs CPU | relative 2.3e-7 | ≤ 1e-4 |

**Meta-gradients at step 1:** only the output layer (`coord_out`) and the step sizes (`log_alpha`) receive gradient, as at initialisation on CPU. The CPU test shows every group nonzero by step 3.

**Accounting slip:** this check was meant to charge its own ledger. A missing code branch charged it (6.59 s) to the main 7B GPU ledger instead. That is the more conservative accounting, since it counts against the 2,400 s cap. The branch is fixed for any future check.

## 3. S1 training (`runs7b/train_S1.json`, `runs7b/ckpt/S1.pt`)

- **Training:** S0 fine-tuned on the four-family mixture with the multi-depth objective. 4,800 steps × 32 instances; AdamW 3e-4; 248 GPU-s; finite throughout.
- **Training loss** (multi-depth): 0.78 at step 1; 0.034 at 600; 0.014 at 2,400; 0.009 at 4,800.
- **W on a small validation subset during training** (2 episodes per family): 1.40 at step 1,000, 0.97 at 2,000, 0.83 at 3,000, 0.78 at 4,000, 0.74 at 4,800.

## 4. Generic efficiency: S0 vs S1 (`runs7b/generic.json`, arrays in `runs7b/eval_arrays/`)

### 4.1 Accuracy at every loop and wrong-loop area (val_in: 128 episodes × 64 queries)

| model | loop 1 | 2 | 3 | 4 | 5 | 6 | 7 | **8** | 12 | 16 | **W** | oracle first-correct | sustained to 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 0.000 | 0.000 | 0.021 | 0.265 | 0.601 | 0.796 | 0.872 | **0.905** | 0.897 | 0.853 | **4.54** | 5.21 (5.9% never) | 5.28 |
| S1 | 0.430 | 0.902 | 0.986 | 0.998 | 0.999 | 0.999 | 0.999 | **0.999** | 0.999 | 0.997 | **0.69** | 1.67 (0.1% never) | 1.69 |

- **W:** S0 − S1 = **3.85 loops [3.78, 3.92]**.
- **Loop-8 accuracy:** S1 − S0 = +0.094.
- **Correct at loop 8, wrong at a later loop:** 6.9% for S0, 0.2% for S1.

**Per family** (W; exact at loops 1 / 2 / 3 / 4 / 8):

| family | S0 W | S0 exact | S1 W | S1 exact |
|---|---|---|---|---|
| R | 4.24 | 0 / 0 / 0.06 / 0.32 / 0.95 | 0.62 | 0.52 / 0.89 / 0.99 / 0.995 / 0.997 |
| SH | 5.35 | 0 / 0 / 0 / 0.10 / 0.82 | **0.95** | 0.22 / 0.86 / 0.97 / 1.00 / 1.00 |
| RM | 4.35 | 0 / 0 / 0.01 / 0.40 / 0.89 | 0.70 | 0.41 / 0.91 / 0.99 / 1.00 / 1.00 |
| DN | 4.22 | 0 / 0 / 0.01 / 0.25 / 0.96 | 0.49 | 0.58 / 0.95 / 1.00 / 1.00 / 0.999 |

### 4.2 Common target and deployable policies (amendments B and C)

- **Common target:** α = pooled val_in acc_S1(8) − 0.01 = **0.9888** (`runs7b/common_target.json`; frozen).
- **Deployment depth chosen on validation:** **T_dep(S1) = 4 loops**. **S0 fails to reach the target** within 8 loops on val_in, val_out, val_hard and val_ret.
- **Matched-accuracy illustration:** S0's best within-8 accuracy is 0.905, at loop 8. S1 is at 0.902 by loop 2.
  - **Measured latency** (`runs7b/profile.json`): 0.67 vs 2.53 ms (CPU, 1 thread, batch 1); 0.082 vs 0.273 ms per example (MPS, batch 256). Inference FLOPs scale with executed loops (62.9 MFLOPs per loop at 6×6).
  - **What this is:** a realised, deployable fixed-depth acceleration from **ordinary external training**. It is not evidence about any generator.
- **Stability halting** (deployable, simulated from cached predictions; executed loops reported):
  - S1, k = 1: accuracy 0.995 at a mean of 3.25 executed loops; k = 2: 0.9985 at 4.63.
  - S0, k = 1: 0.883 at 6.75.
- **Distinctions (amendment C):** W is a frontier summary. The executed-loop and latency figures above are the compute actually spent. Oracle first-correct depth (1.67 for S1) is not deployable.

### 4.3 Held-out splits and retention (validation; exact at loops 1 / 2 / 3 / 4 / 8 / 16)

| split | S0 W | S0 exact | S1 W | S1 exact | S1 T_dep |
|---|---|---|---|---|---|
| val_out (DG, held-out family) | 4.43 | 0 / 0 / 0.04 / 0.22 / 0.92 / 0.89 | **1.39** | 0.35 / 0.67 / 0.90 / 0.93 / **0.94** / 0.93 | **fails to reach α** |
| val_hard (SH, d ≥ 14) | 7.22 | 0 / 0 / 0 / 0 / 0.59 / 0.84 | **2.39** | 0 / 0.05 / 0.60 / 0.97 / **0.996** / 0.99 | 5 |
| val_ret (5D-R base distribution) | 3.92 | 0 / 0.002 / 0.10 / 0.41 / **0.969** / 0.96 | 2.27 | 0.35 / 0.62 / 0.74 / 0.78 / **0.818** / 0.83 | fails to reach α |

**Paired W differences (S0 − S1):** val_out 3.04 [2.83, 3.26]; val_hard 4.83 [4.77, 4.88].

**Retention loss, broken down** (512 val_ret grids, loop-8 exact):

| subset | n | S0 | S1 |
|---|---|---|---|
| shorter side = 3 | 149 | 1.000 | **0.389** |
| shorter side ≥ 4 | 363 | 0.956 | **0.994** |
| d 1–2 / 3–4 / 5–6 / 7–8 / ≥ 9 | about 102 each | 0.97 / 0.99 / 0.99 / 0.98 / 0.91 | 0.63 / 0.69 / 0.83 / 0.96 / 0.98 |

**Where the errors are** (`runs7b/check_S1_retention_side3.json`; inference only, 0.38 CPU-s on `runs7b/cpu_ledger_checks.json`):
- On the 149 three-sided grids, S1's predicted dimensions are correct in **0.396** of cases, against 1.000 for S0.
- Its cells inside the target area are correct in **0.993**.
- Every dimension error is a predicted side of 4 where the true side is 3, for example 6×3 → 6×4 (30 cases) and 3×4 → 4×4 (12).

**Interpretation:** S1 forgot how to *output* side length 3, which never occurs in its fine-tuning distribution. It did not forget flood fill. This is a **coverage artefact of the family design**: every family's grid sides start at 4 or 5. It is not an efficiency–correctness trade-off within the reasoning computation. It is nonetheless a real loss of base-task correctness, measured on the preregistered retention set.

### 4.4 Remaining headroom after S1, and attainability of the gates

**Fixed overfit episodes** (outer query sets, 32 queries each):
- S0: W = 4.36; exact 0 / 0 / 0.03 / 0.21 / 0.65 / 0.88 / 0.92 / 0.95 at loops 1–8.
- S1: **W = 0.55**; exact 0.50 / 0.945 / 1.0 / 1.0 / … at loops 1–8.
- **The ≥ 1.0-loop criterion is unattainable in principle** (`criterion_attainable_in_principle: false`). Only loops 1–2 remain to improve, where S1 is at 0.50 and 0.945.

**Gate F (not run): projected attainability.** It needs H_f ≥ 0.5 loops, which requires a specialist to reach W ≤ 0.12 (R), ≤ 0.45 (SH), ≤ 0.20 (RM) and ≤ 0 (DN). DN is impossible, and R and RM would need near-perfect loop-1 accuracy. **This is a projection, not a result.**

**Where headroom remains:** in the held-out and harder splits (val_out W 1.39, with S1 never reaching α; val_hard W 2.39), not in the training families.

## 5. Compute

| ledger | cap | used | entries |
|---|---|---|---|
| GPU `runs7b/gpu_ledger.json` | 2,400 s | **295.8 s** | profile 20.7, mps_check 6.6 (see §2 slip), s1 248.2, generic 20.4 |
| CPU `runs7b/cpu_ledger.json` | 600 s | **322.3 s** | build 209.4, cache 41.5, smoke 71.5 |
| CPU checks `runs7b/cpu_ledger_checks.json` | 60 s | 0.38 s | S1 retention diagnosis |
| uncharged development CPU (`runs7b/uncharged_dev_compute.json`) | – | 469.4 s (279.4 measured, 190.0 estimated) | development smoke runs, test runs, small checks |
| Task 7A checks (`runs7a/cpu_ledger_checks.json`) | 120 s | 12.97 s | inspection |

**Cumulative for Tasks 7A + 7B:** 295.8 GPU-s; 335.6 ledgered CPU-s plus 469.4 uncharged development CPU-s.

**Amortisation (generic training, not a generator):** S1 cost about 2.1·10¹⁴ training FLOPs (4,800 × 32 × 3 × 8 loops × about 57 MFLOPs) with no per-episode cost. At S0's accuracy, S1 saves 6 loops per query (about 0.34 GFLOPs), so it breaks even after about 6·10⁵ queries.

## 6. Decisions for the reviewer (none taken)

1. **S1 as the primary base, given its retention loss on three-sided grids.**
   - **Option a:** accept it as diagnosed (a size-head coverage artefact) and continue the preregistered sequence.
   - **Option b:** retrain S1 with base-distribution instances or three-sided grids in its training mix. This is a protocol change.
   - **Option c:** add three-sided grids to the families. This means rebuilding the data, including the sealed sets.
2. **Gate O is unattainable with base S1.** Generic multi-depth training already removed about 85% of the wrong-loop area (4.54 → 0.69). The 1.0-loop criterion was set before S1 existed.
   - Keeping it means the generator pilot cannot run on this base.
   - Any change (for example, a criterion relative to S1's remaining W, or the overfit check on held-out or harder episodes where headroom remains) is the reviewer's decision.
3. **Whether to run Gate F and Gate R as preregistered** (about 15 GPU-min of the remaining 2,104 s) to measure specialisation headroom directly, knowing that Gate O, as specified, cannot pass afterwards.
4. **Where headroom is left:** the in-family headroom is now small, so the informative regime for task-conditioned depth reduction may be the held-out families and long-path instances (val_out, val_hard). Using them for meta-training would change the design.

**What a failed or unattainable gate means here:** evidence about this environment and protocol. Specifically, ordinary multi-depth training captures nearly all in-family depth headroom. It is not evidence that computational self-improvement is impossible.

## 7. Artefacts

| path | contents |
|---|---|
| `runs7b/mps_check.json` | GPU integration check |
| `runs7b/train_S1.json` | S1 training curves |
| `runs7b/ckpt/S1.pt`, `S1.train.pt` | S1 checkpoints (with optimiser state) |
| `runs7b/generic.json` | generic-efficiency results |
| `runs7b/common_target.json` | the frozen common target |
| `runs7b/eval_arrays/*.npz` | per-example exact and stability matrices, loops 1–16, for S0 and S1 on every validation split |
| `runs7b/check_S1_retention_side3.json` | retention diagnosis |
| ledgers | `runs7b/gpu_ledger.json`, `runs7b/cpu_ledger.json`, `runs7b/cpu_ledger_checks.json`, `runs7b/uncharged_dev_compute.json` |
| `runs7b/power_log.jsonl` | power log |

Sealed test sets have not been accessed.
