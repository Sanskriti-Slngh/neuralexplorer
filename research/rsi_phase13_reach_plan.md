# Phase 13 reachability check (evaluation only) — frozen plan

Frozen 2026-12-28, before computing. Approved by the user on 2026-12-28 ("Reachability + redesign"): about 1 CPU-h, evaluation
only, then a written (not run) redesign of T16b, then stop for approval. Enforced cap: 1 CPU-h (3,600 CPU-s), ledger
`results/rsi/p13/cpu_ledger_reach.json`. Code `experiments/rsi/p13_reach.py`. Nothing is trained.

## Question

The headroom check (`rsi_phase13_head_findings.md`) found H_priv5 = 0.108 at D = 16: perfect gradients at the 5 stored inputs would cut
the error by that much, and the learned writer reaches about 8% of it. **How much of H_priv5 can non-privileged estimators reach from the
same data?** And does the writer's gain come from better per-task directions at all?

## Split

**Split a** (the selection split), D = 16, seeds 0–2, every environment and held-out class. Split a is used because any estimator that beats
the network here becomes a conventional arm (a C\* candidate) in T16b and must not have been chosen on split b. H_priv5 is recomputed on a.

## Writes (all through the same frozen network, η schedule and GP R\* readout; writer path)

| name | per-task write | information |
|---|---|---|
| net | the network's AGOP write (identity map) | causal |
| dir | the learned writer at its T16a-selected step | causal |
| gp5 | AGOP of the evidence-weighted GP posterior-mean gradients at the 5 stored examples, identity input map | causal |
| gp5M | the same with the input map from the current geometry (A = Q(Macc) / λmax), as Stage 0-E `wgp` | causal |
| gp40M | gp5M from 40 examples of the task (the 5 stored plus 35 extra) | causal, 8× the data (reference) |
| poolnet | geometry = equal-weight mean of the network's writes within the current world (no η schedule) | **semi-privileged** (world boundaries) |
| t5 | AGOP of the true gradients at the 5 stored inputs | privileged (H_priv5) |

## Measures

- ρ(X) = (e_net − e_X) / H_priv5, where H_priv5 = e_net − e_t5 (all on split a, e(1-10), paired CIs for e_net − e_X).
- **Direction quality.** Mean cosine (Frobenius) between a write and the true-gradient write t5 of the same task, over every written task,
  for net, dir, gp5, gp5M and gp40M (descriptive).

## Frozen readings

- **Q1.** If every causal estimator (gp5, gp5M) has ρ ≤ 0.05, conventional estimation does not reach the gap, and closing it needs learning.
  If any causal estimator has ρ ≥ 0.10 (above the writer's ≈ 0.08), it is a stronger conventional arm than the learned writer. It enters
  T16b as a C\* candidate, and the writer's claim is measured against it.
- **Q2.** gp40M versus gp5M shows whether more data closes the gap for a conventional estimator (data-limited vs estimator-limited).
- **Q3.** If dir's cosine to t5 is not higher than net's, the writer's gain does not come from better per-task directions. That is
  consistent with M0 (strength along u1). If it is higher, the writer partly improves directions.
- **Q4.** poolnet (semi-privileged) is descriptive. It shows how much a better accumulation of the network's own writes would gain, with
  world boundaries known.

## Integrity

The streams of `p12_s0.streamsx` equal those of `p12_lw.eval_streams` on split a. The identity map equals the stored split-a network
evaluation to mean |Δ| ≤ 1e-5 (same code-path caveat as the headroom check). Profile first; stop if the projection exceeds the cap.
