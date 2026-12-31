# Looped RSI compute budget, measured (2026-12-31)

**Basis.** The RTX 4090 profile (`runs_lrsi/s1/profile_4090.json`; S1a, 170.8 GPU-s) and the S0 verification ratio (`runs_lrsi/s0/verification_cost.json`). Rental is $0.445/h.
**Status:** for review. Nothing beyond S1a has been run or approved.

## 1. Measured (RTX 4090, 31×31 grids, n = 6, T = 3)

**Pretraining step:** one deep-supervision step, all parameters.

| d (parameters) | precision | batch 16 | batch 32 | batch 64 | peak memory at batch 64 |
|---|---|---|---|---|---|
| 256 (1.71M) | fp32 / TF32 | 0.134 s | 0.289 s | 0.621 s | 20.3 GB |
| 256 | **bf16** | **0.090 s** | **0.125 s** | **0.301 s** | 11.5 GB |
| 512 (6.84M) | fp32 / TF32 | 0.337 s | 0.708 s | 1.418 s | 40.5 GB |
| 512 | bf16 | 0.148 s | 0.345 s | 0.712 s | 23.0 GB |

**Adaptation and inference:**

| d | precision | adaptation step: prefix only, deep supervision 4, batch 32 | peak memory | inference: 4 steps, batch 8 |
|---|---|---|---|---|
| 256 | fp32 | 1.115 s | 31.0 GB | 0.141 s |
| 256 | **bf16** | **0.476 s** | 17.7 GB | 0.109 s |
| 512 | fp32 | **out of memory** (48 GB) | – | 0.347 s |
| 512 | bf16 | 1.304 s | 35.2 GB | 0.162 s |

**Numerics.** CUDA and CPU fp32 losses are identical. bf16 differs from fp32 by 0.14% relative. **bf16 is proposed.**

**Speed vs the Mac M5:** 12.7× at d = 256 fp32 batch 16 (1.70 → 0.134 s per step), and 19× with bf16.

**Memory.**
- The adaptation step holds the graphs of all 4 deep-supervision steps at once.
- With the verifier service from S2 on, two adaptations run concurrently on one 48 GB GPU, one per process. That fits at d = 256 bf16 (2 × 17.7 GB), not at d = 512.
- Backpropagating per supervision step would give the same gradient with about 1/4 of the memory. It is not yet implemented.

## 2. S1: base model and Gate B (d = 256, bf16; proposed)

| item | setting | 4090-hours | cost |
|---|---|---|---|
| S1b pretraining | 40k steps at batch 64 (0.301 s per step; 2.5B tokens) | 3.3 | $1.49 |
| S1c Gate B, A1, primary (held-out-demonstration protocol) | 200 tasks × K = 100 × 0.476 s, plus the vote | 2.7 | $1.18 |
| S1c Gate B, A0 | inference | < 0.1 | – |
| S1c Gate B, A1 with all demonstrations (secondary) | optional | 2.7 | $1.18 |
| setup, checkpoint syncs, audit | – | 0.3 | $0.13 |
| **S1 total** | without the secondary arm | **6.3** | **$2.80** |
| | with it | 9.0 | $4.00 |

**At d = 512** for comparison: pretraining 7.9 h plus Gate B 7.2 h, about 15.4 h or $6.90. That is not recommended: it costs more and leaves no room for two processes on the GPU.

## 3. S2–S4 at the design's full specification (no cuts)

**Per-task cost at d = 256 bf16, K = 100:**
- own adaptation: 47.6 s;
- a verified arm: 47.6 × (1 + r), where r is the verification ratio (measured 3.4; about 2.0 with the exact savings A–C).

**Per arm, per 200-task stream (r = 2.0):**

| arm type | hours |
|---|---|
| A1 | 2.7 |
| A2 (continual adaptation, estimate) | about 3.5 |
| verified arm | 7.9 |

**Head meta-training** (S3, per head, 288 meta-steps; one meta-step is 3 adaptations): about 11.4 h at K = 100.

| stage | design arms | seeds (stream orders) | 4090-hours | cost |
|---|---|---|---|---|
| S2 | A1, A2, A3 | 3 | 42 | $19 |
| S3 | meta-train 4 heads (H-traj, H-notraj, H-final, U) once: 45.6 h; deploy 4 verified arms × 3 orders: 94.8 h | 3 | about 140 | $62 |
| S4 | H-self (+ H-traj reused) | 3 | 28 | $13 |
| confirmation | best arm, A1, A3 on 200 tasks; ARC-AGI-2 transfer on 120 | 1 | 30 | $13 |
| **total, with S1** | | | **about 247** | **about $110** |

**This does not fit.** It is about 22× the original $5 rental budget and about 5–8× the design's own estimate ($14–20).

## 4. A reduced programme (proposal; every cut is an explicit protocol choice)

**Cuts:**
- the development stream: a fixed 100-task subset of the 200 development tasks, preregistered;
- K = 50 for all adaptation;
- verification with the exact savings A–C (r ≈ 2.0);
- head meta-training: K = 25, 144 meta-steps;
- **1 stream order for development comparisons; 3 only for the key comparisons:** A3 vs A1 in S2; H-traj vs A3 and vs U in S3.

| stage | content | 4090-hours | cost |
|---|---|---|---|
| S1 | as in §2 | 6.3 | $2.80 |
| S2 | A1 + A2 + A3, 1 order (3.6 h); A3 and A1, 2 more orders (5.3 h) | 8.9 | $4.00 |
| S3 | meta-train 4 heads (5.8 h); deploy H-traj, H-notraj, H-final, U, 1 order (8.0 h); H-traj and U, 2 more orders (8.0 h) | 21.8 | $9.70 |
| S4 | H-self, 1 order (2.4 h); 2 more orders if G-align passes (4.8 h) | 2.4–7.2 | $1.10–3.20 |
| confirmation | best arm, A1, A3 on the 200 sealed tasks, K = 50 (about 9.3 h); ARC-AGI-2 120 tasks (about 5.6 h) | 15 | $6.70 |
| **total** | | **about 54–59** | **about $24–26** |

**What the cuts cost scientifically:**
- **K = 50 makes A1 weaker.** Gate B is run at the same K, so the gate reflects it.
- **100 development tasks** give about ±0.08 for a 95% CI on a pass@2 rate near 0.2, against about ±0.06 with 200.
- **One order for most arms** means order effects are seen only for the key comparisons.
- **r ≈ 2.0 assumes the exact savings A–C are implemented.** They are exact: the same decisions.

**Further levers, if needed** (each needs a decision):
- a smaller V1 buffer (r ≈ 1.6; changes decisions);
- fewer head ablations in the 3-order runs;
- K = 25 for the development arms;
- skipping A2, which is expected to forget (CoTTA, our S0 evidence).

## 5. What needs deciding before S1b

1. **A programme ceiling.** The full design is about $110; the reduced programme about $24–26; S1 alone about $2.80. About $1.29 of rental credit remains, so S1 does not fit without more credit.
2. **S1b and S1c approval at d = 256 bf16** (§2), with or without the secondary all-demonstrations arm.
3. Whether the S2–S4 cuts of §4 are acceptable. They can be decided at the S1 review; S1 is the same either way.

## 6. S1 revised with the implementation (2026-12-31)

See `LOOPED_RSI_S1_PLAN.md` §8.5.
- **S1 is about 5.7 h with a 25% margin, about $2.53** (primary Gate B only), or about $2.96 with the secondary arm.
- Gate B is cheaper than §2 assumed: the implemented adaptation is one ACT supervision step per optimiser step, not four.
- §3–§4 (S2–S4) used the four-step adaptation cost of 0.476 s per step. At the implemented one-step cost (≤ 0.125 s), per-task adaptation is about 3.8× cheaper.
- The S2–S4 figures will be recomputed with it before S2 is proposed. Verification overhead (r) is unchanged.
