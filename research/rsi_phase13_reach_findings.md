# Phase 13 reachability check: findings (evaluation only)

Written 2026-12-28. Plan: `research/rsi_phase13_reach_plan.md` (frozen, commit before computing). Code `experiments/rsi/p13_reach.py`.
Report `results/rsi/p13/reach/report.txt`. Compute: 1,343 of the 3,600 CPU-s cap (0.37 CPU-h). Nothing trained. Integrity: streams paired
exactly; identity map vs stored network mean |Δ| 1.5–1.6e-6.

## Results (D = 16, split a, e(1-10), GP R\* readout, same network / schedule / readout; seeds 0 / 1 / 2)

H_priv5 (net − t5) on split a = 0.114 on every seed (split b: 0.108).

| write | net − write (95% CI, seed 0) | ρ = share of H_priv5, seeds 0 / 1 / 2 | write cosine to the true-gradient write |
|---|---|---|---|
| net (the network) | — | 0 | 0.42 |
| dir (learned writer) | +0.0093 [+0.0076, +0.0111] | +0.081 / +0.086 / +0.086 | **0.48** |
| gp5 (GP gradients, 5 examples) | −0.0622 [−0.0672, −0.0578] | −0.55 / −0.55 / −0.54 | 0.17 |
| gp5M (GP gradients, 5 examples, current geometry) | −0.0306 [−0.0345, −0.0272] | −0.27 / −0.25 / −0.26 | 0.31 |
| gp40M (the same, 40 examples; reference) | +0.0486 [+0.0458, +0.0516] | **+0.43 / +0.43 / +0.43** | 0.83 |
| poolnet (equal-weight mean of the network's writes in the current world; semi-privileged) | −0.0137 [−0.0167, −0.0111] | −0.12 / −0.12 / −0.11 | — |
| t5 (true gradients, privileged) | +0.1140 | 1 | 1.00 |

(The cosines here are over all written tasks on split a; the headroom check's 0.53 was a single stratum on split b.)

## Readings (frozen rules)

- **Q1: no causal conventional estimator reaches the gap.** GP gradients from the 5 examples are far worse than the network's own
  gradients (ρ = −0.54 without and −0.26 with the current geometry). **Closing the gap needs learning. No new C\* candidate.**
- **Q2: the gap is data-limited for a conventional estimator.** With 8× the examples per task the same GP estimator reaches 43% of H_priv5
  (cosine 0.83). At 5 examples per task the information for good per-task directions is scarce. The network's pretrained predictor
  already extracts far more of it than a GP does.
- **Q3: the writer's gain does partly come from better directions.** Its writes are closer to the true-gradient writes than the network's
  (0.48 vs 0.42 on every seed). M0 at D = 4 found the gain carried by the strength along the dominant direction. At D = 16 the writer also
  moves directions toward the truth. The two are not exclusive; matched_u1 at D = 16 would separate them.
- **Q4: naive pooling of the network's writes is worse than its own η schedule** (ρ ≈ −0.12), even with the world boundaries known. The
  schedule term of the headroom check (tP → P) is not reached by pooling the network's writes.

## Consequence

The remaining opportunity at D = 16 is per-task direction estimation from scarce data. The network beats conventional estimators at it,
and the current learned writer improves it a little (cosine +0.06, 8% of H_priv5). Any further gain must come from extracting more
information from the same 5 examples plus the lifetime's history. That is what a learned estimator (or a sequence model) could do, and
it is what the redesign tests.
