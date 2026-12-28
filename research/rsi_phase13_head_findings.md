# Phase 13 headroom check: findings (evaluation only)

Written 2026-12-28. Plan: `research/rsi_phase13_head_plan.md` (frozen in commit ae50ac8; one dated deviation, recorded before any
decomposition number was seen). Code: `experiments/rsi/p13_head.py`. Report: `results/rsi/p13/head/report.txt`. Compute: 3,351 of the
10,800 CPU-s cap (0.93 of 3 CPU-h; ledger `results/rsi/p13/cpu_ledger_head.json`), including a first privileged run of 1,466 CPU-s
that stopped at the integrity check (see the deviation). Nothing was trained.

## Integrity

- The privileged streams equal the evaluation streams on xp, yp, xq, yq, xn and yn, for every stratum.
- The writer-path network reproduces T16a's stored fixed-suppression λ = 0 run exactly (max |Δ| = 0) at D = 16. Against the stored native
  evaluation the mean |Δ| is 1.4–1.7e-6 (D = 16) and 1.6–1.7e-7 (D = 4); max 4–8e-4 and 4–9e-5. Level differences are 0.0000.
- Index alignment: the network's write is closest to the true-gradient write of the same task (cosines below), on every seed.

## The decomposition (split b, e(1-10), GP R\* readout; fractions of e_I − e_P; seed 0, other seeds within ±0.002)

| term | D = 4 | D = 16 |
|---|---|---|
| e_I − e_P (total headroom) | 0.172 | 0.333 |
| I → net (the network's own learning) | 0.083 (48%) | 0.189 (57%) |
| net → dir (the learned writer) | 0.007 (4.1%) | 0.009 (2.7%) |
| dir → t5 (true gradients at the same 5 inputs) | 0.037 (21%) | **0.099 (30%)** |
| t5 → t40 (8× more examples, true gradients) | 0.0003 (0.2%) | 0.0003 (0.1%) |
| t40 → tP (AGOP vs the true projector) | 0.015 (8.5%) | 0.005 (1.5%) |
| tP → P (the accumulation schedule) | 0.030 (17.5%) | 0.031 (9.2%) |

All CIs exclude 0 (report). Per seed at D = 16:

| seed | H_priv5 = net − t5 | dir − t5 | capture (net − dir) / H_priv5 |
|---|---|---|---|
| 0 | 0.108 [0.102, 0.113] | 0.099 | 0.085 |
| 1 | 0.108 [0.102, 0.114] | 0.098 | 0.086 |
| 2 | 0.108 [0.102, 0.114] | 0.100 | 0.073 |

At D = 4: H_priv5 = 0.044 on every seed (Stage 0-E's 0.044 on e0, reproduced on b), capture 0.161 / 0.179 / 0.172.

Cosine between the network's per-task write and the true-gradient write of the same task: **0.83 at D = 4, 0.53 at D = 16**.

## Readings (frozen rules)

- **R1: H_priv5 ≥ 0.05 at D = 16 on all seeds, so a large privileged gap remains and the writer's capture is the limit.**
  H_priv5 grows 2.5× from D = 4 to D = 16, while the writer's absolute gain barely moves (0.0075 → 0.0088). So its capture halves
  (17% → 8%). The opportunity grows with dimension; this writer does not grow with it.
- **R2: the largest term that perfect gradients do not remove is the accumulation schedule** (tP → P, 9% at D = 16). More examples per
  task are worth nothing once the gradients are true (t5 → t40 ≈ 0.0003). AGOP versus the projector is small at D = 16 (1.5%).
  Whatever limits the geometry at D = 16 is almost entirely in the quality of the per-task gradient directions.
- **R3 (dimension).** The network's gradients degrade with D (write cosine to the truth 0.83 → 0.53), and that is where the headroom
  appears. The learned writer corrects only a small, roughly constant amount of it.
- dir does not beat t5 on any seed. H_priv5 is not exceeded.

## CE1 (network undertraining): ruled out by the frozen rule, narrowly

e(2,500) − e(5,000) on split a = +0.0027 / +0.0016 / +0.0029, all below the 0.003 threshold. The network was still improving in the
second half of training, by about 20–30% of the writer's gain. An undertraining contribution to the writer's gain cannot be fully
excluded, but it is too small to explain it.

## What this does and does not show

- t5 is privileged. Five true gradients of a function in U already lie in U, so t5 is within 0.005 of the true projector tP.
  H_priv5 is therefore close to "knowing each task's subspace". **Whether any learner can reach a substantial part of it from 5 noisy
  examples plus the lifetime's history is not established here.** In Stage 0-E (D = 4), every conventional estimator (GP gradients,
  secants) was worse than the network's own gradients.
- The result moves the question. The bottleneck is **per-task gradient-direction estimation at higher D**, not the combination of
  gradients into the geometry (t40 → tP and t5 → t40 are small) and not readout. A learned *correction of the AGOP write* that sees only
  the network's own gradients and a few Gram features captures 8% of it at D = 16.
- Implication for P1: the −0.010 threshold is not out of reach by construction (H_priv5 = 0.108). The current writer is the limit.
