# Phase 13 M0: mechanism interventions at D = 4 (findings)

Date: 2026-12-27. Evaluation only, on frozen checkpoints; no training. Plan frozen before computing:
`research/rsi_phase13_m0_plan.md` (commit f8c37ba).

- Code: `experiments/rsi/p13_m0.py`, `p13_m0_analyse.py`, `p13_mech.py` (interventions, property-tested).
- Report: `results/rsi/p13/m0/report_m0.txt`; numbers: `summary_m0.json`.
- Coverage: **6 of 6 outputs, 0 failed.** Pairing with follow-up D was exact (0.0) on every job.
- Compute: **0.73 CPU-h** of the 2 CPU-h M0 + I1 cap, which is enforced automatically (ledger `results/rsi/p13/cpu_ledger_m0i1.json`).

## Headline: the writer's gain is almost entirely a per-task change of strength along the dominant direction

Gain retained R = (e_net − e_int) / (e_net − e_dir), e(1-10), seeds 0 / 1 / 2 (CIs in the report):

| intervention | GP c1 | GP b | own c1 | own b | frozen reading (GP / own) |
|---|---|---|---|---|---|
| **matched_u1**: the writer's exact per-task strength along u1; the network's remaining directions | **0.86 / 0.83 / 0.91** | **0.83 / 0.84 / 0.86** | **0.91 / 0.84 / 1.13** | **0.89 / 0.88 / 1.06** | PARTIAL / **CARRIES THE GAIN** |
| complement: the writer's off-u1 changes; the network's strength along u1 | 0.23 / 0.17 / 0.13 | 0.23 / 0.28 / 0.23 | 0.25 / 0.13 / 0.16 | 0.23 / 0.32 / 0.27 | PARTIAL / PARTIAL |
| eig_net: the writer's eigenvectors, the network's spectrum | 0.86 / 0.93 / 0.90 | 0.89 / 0.92 / 0.93 | 0.92 / 0.91 / 1.03 | 1.00 / 1.00 / 1.05 | PARTIAL / CARRIES THE GAIN |
| eig_writer: the network's eigenvectors, the writer's spectrum | 0.04 / 0.05 / 0.03 | −0.02 / 0.01 / −0.02 | 0.04 / −0.04 / −0.03 | −0.03 / 0.01 / −0.04 | CARRIES NONE / CARRIES NONE |
| perm_y: labels shuffled within the task | **−1.03 / −1.53 / −1.65** | −1.28 / −1.58 / −1.28 | −0.84 / −0.98 / −1.43 | −0.38 / −0.52 / −0.21 | PARTIAL (R < 0: worse than the network) |
| perm_g: example↔gradient pairing shuffled | 0.90 / 0.88 / 0.90 | 0.85 / 0.87 / 0.92 | 0.82 / 0.82 / 0.96 | 0.81 / 0.88 / 0.96 | PARTIAL |
| no_history: the writer sees no accumulated geometry | −1.05 / −0.42 / −1.13 | −1.01 / −0.26 / −0.71 | −0.61 / −0.13 / −0.79 | −0.36 / +0.12 / −0.06 | PARTIAL; own b: CARRIES NONE |

- Additivity: R(matched_u1) + R(complement) = 1.00 to 1.09 (GP) and 0.97 to 1.33 (own). The decomposition is close to additive.
- Readings: on GP, matched_u1 retains ≥ 0.83 on every seed but falls short of "CARRIES THE GAIN". The remaining 10–17% is
  significant (the CI of dir − matched_u1 excludes 0). On Q7's own learner it meets the frozen rule on both splits.

## What this establishes

1. **Mechanism: per-task control of the dominant direction's strength.**
   - Transplanting only the writer's per-write strength along the dominant direction u1 into the network's write reproduces 83–91%
     of the GP gain and 84–113% of the own-learner gain. The network's distribution over the remaining directions is kept.
   - The writer's changes among the remaining directions carry 13–32%.
   - The spectrum alone carries nothing (eig_writer ≈ 0).
   - eig_net ≈ matched_u1 because rescaling the weight on u1 changes the write's eigenvectors, not its spectrum shape.
2. **This corrects follow-up E.** Gate 0 concluded that "the u1-axis pattern is not the source of the gain". That was wrong.
   - The u1-axis change *is* the main mechanism when applied with the writer's exact per-task strength.
   - What Gate 0 showed is that this strength **cannot be predicted** from the accumulated spectrum ratio and the write's agreement
     with u1. A 3-parameter rule on those features found nothing better than λ = 0.
   - The writer computes the strength from richer evidence. Dated addenda are added to the follow-up D and E findings and to the
     assessment.
3. **Labelled examples are essential; the gradient pairing is not.**
   - Shuffling labels within a task, with gradients unchanged, makes the writer *worse than the network* (R −0.2 to −1.7).
   - Shuffling which gradient belongs to which example barely matters (R 0.81–0.96).
   - The writer decides the strength from how the labels relate to the inputs (e.g. the label-weighted mean b and the y statistics),
     not from the per-example gradients themselves.
4. **Experience helps overall but restricts discovery right after a change.**
   - Removing history makes the writer worse than the network overall (GP R −0.3 to −1.1).
   - By tasks since the latest change, no_history − dir on the GP (CIs in the report):
     - in the first 3 tasks of a new world it is **negative**: c1 −0.0062 / −0.0041 / −0.0049 (CIs below 0); b −0.0074 / −0.0023 /
       −0.0052 (2 of 3 CIs below 0);
     - after 4–7 tasks it is +0.005 to +0.010;
     - after ≥ 8 tasks it is +0.015 to +0.026.
   - So stale experience misleads the writer at first contact with a new world, then becomes valuable.
   - Caveats: on Q7's own learner the first-3-tasks contrast is inconsistent (CIs include 0; b seed 1 is +0.010). This analysis was
     added after seeing R (labelled descriptive).

## Consequences for Phase 13

- **Hypothesis for D = 16.** The learned rule is a *learned, label-informed, history-dependent scalar gate on self-reinforcement of
  the dominant feature direction* in recursive feature learning (an AGOP write). This is a candidate general principle for larger
  networks (Paper 1, item 4). It is testable:
  - A new learned arm **lam** (`p13_arms.LamWriter`, implemented and tested) has the writer's inputs but outputs **one number per
    task**, the strength along u1.
  - If lam matches dir at D = 16, the contribution reduces to a learned scalar control, which is a cleaner and more general claim.
  - If not, the off-u1 component grows with D.
- **History gating.** The first-contact deficit suggests that a writer which down-weights history when the incoming task disagrees
  with it could recover the no_history advantage after changes. That would be a new design; it is noted, not proposed for this
  phase.
- **Gate 0** remains valid as a statement about *simple* conditional rules: conventional features do not predict the strength.
  This strengthens the novelty case, because the learned component is not a re-derivation of a hand rule.

## Not claimed

Exploratory mechanism results at D = 4, on the existing frozen checkpoints. No RSI claim. Registered verdicts are unchanged.
