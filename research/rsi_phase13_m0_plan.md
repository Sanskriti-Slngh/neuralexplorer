# Phase 13 M0: mechanism interventions at D = 4 (plan, frozen before computing)

Date: 2026-12-27. **Evaluation only**, approved ("Run M0 + implement"). No training.

- Hard cap: 2 CPU-h for M0 and I1 together (ledger `results/rsi/p13/cpu_ledger_m0i1.json`).
- Code: `experiments/rsi/p13_m0.py` (compute) and `p13_m0_analyse.py` (report), producing `results/rsi/p13/m0/`.
- The interventions are defined in `experiments/rsi/p13_mech.py` (property-tested) and in `research/rsi_phase13_plan.md` section 4.

## Design

- Writer: the frozen direction writer dir@sel for each seed (SHA-256 verified).
- Splits: b and c1. 3 seeds × 28 strata × 40 lifetimes, as in follow-ups D and E.
- Interventions, applied to every write during the lifetime: matched_u1, complement, eig_net, eig_writer, perm_y, perm_g,
  no_history.
- Learners: GP R* and Q7's own learner with fresh states. Metric: NMSE e(1-10), with e(1-3) also reported.
- net and dir curves are taken from follow-up D (`supp/{split}/mech_s{seed}.pt`, the same streams). A recompute of dir on one
  stratum must match exactly.
- Also per intervention: the B3 recovery fraction and the follow-up D per-write statistics (ρ1 and share2), so that each
  intervention's geometry is confirmed to do what it claims.

## Quantities

- **gain retained** R = (e_net − e_int) / (e_net − e_dir), as a point estimate per seed.
- With CIs: e_int − e_net, and e_dir − e_int.
- **Additivity check:** R(matched_u1) + R(complement) against 1.

## Readings (frozen; per learner, both splits, all three seeds)

- **CARRIES THE GAIN:** R ≥ 0.8 on every seed, and the CI of e_dir − e_int includes 0 or is positive on at least two of three seeds.
- **CARRIES NONE:** R ≤ 0.2 on every seed, and the CI of e_int − e_net includes 0 on at least two of three seeds.
- **PARTIAL:** anything else; report R.

Interpretation by intervention:

| intervention | type | high R means | low R means |
|---|---|---|---|
| matched_u1 | transplant: only the writer's strength along u1 | the u1-axis change is the mechanism | it is not (Gate 0 expects low) |
| complement | transplant: everything except the u1-axis change | the off-u1 direction changes are the mechanism | — |
| eig_net | writer eigenvectors with the network's spectrum | directions carry the gain | — |
| eig_writer | network eigenvectors with the writer's spectrum | the spectrum carries the gain | — |
| perm_y | ablation: labels decoupled from inputs | labels are not needed beyond gradients | the writer uses labelled examples |
| perm_g | ablation: gradients decoupled from inputs | the pairing is not needed | the writer uses the example↔gradient pairing |
| no_history | ablation: the writer sees no accumulated geometry | experience is not needed | the writer uses experience |

For no_history, also report R by tasks since change (≤ 3 versus ≥ 8) and new versus returning world. This tests whether
experience helps or restricts discovery: if R > 1 just after a change, experience restricts discovery there.

## Budget

About 7 interventions × 28 strata × 2 CPU-s per split and seed, about 0.7 CPU-h, run serially under the cap.
