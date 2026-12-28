# Phase 13: conventional per-task strength baseline (DRAFT, 2026-12-28; not frozen, not approved, not run)

**Status.** This is a draft written at the R0 gate, waiting for approval. Approval would cover eval plus small fits only, under a 2 CPU-h
cap, with no training of the network or the writers. It is frozen (committed with a "frozen" label) only after approval, and before any
computation.

## Question

R0 and M0 show that most of the writer's gain (D = 4: 83–91%; D = 16: 67–78%) comes from one thing: its **per-task strength along the
dominant direction u1** of the accumulated geometry, ρ(Gw, u) = uᵀ Gw u / tr Gw. Gate 0 (D = 4) showed that a 3-parameter rule on the
spectrum ratio and the write's u1 agreement cannot predict this strength. M0 showed that the writer sets it from **label–input relations**.

Can a conventional, low-parameter rule on **label-dependent** causal statistics set the strength as well as the writer?
- If yes, the learned writer reduces to a simple, interpretable regulator: a mechanistic, largely negative contribution.
- If no, the writer computes something that no simple rule over these statistics captures.

## Interventions (same congruence as `p13_mech.congruence_to`)

Each rule outputs a predicted ρ̂ per write. Its write is the network's write congruence-rescaled to ρ̂, with the network's other directions
preserved. The best such write is matched_u1 itself (ρ̂ = ρ(Gw, u)).

**Features.** About 8 rotation-invariant scalars, computed per task from causal inputs only:
- ρ(Gn, u);
- λ2/λ1 of Mcur;
- the alignment of the label-weighted mean b with u: (u·b)²/|b|²;
- |b| (normalised);
- mean and variance of y;
- the correlation of y with x·u;
- cos²(ḡ, u).

The list is fixed before fitting.

| rule | fit | what it answers |
|---|---|---|
| S-distil | ridge regression of logit ρ(Gw, u) on the features; fitted on the writer's **training** streams (`train_batch` generator, seed 0); λ by 5-fold CV on those streams | is the writer's strength a simple function of these statistics? |
| S-direct | the same linear logit-ρ̂ form, with coefficients chosen by CMA-ES (as CondSupp2) to minimise future-task GP error on the training streams; no writer involved | the fair conventional baseline: the best simple rule fitted to the objective itself |

## Evaluation

- Split b, seeds 0–2, D = 16 (T16a networks and dir checkpoints). D = 4 also, if the profile fits the cap.
- GP R\* readout, e(1-10), paired cluster bootstrap.
- Reported for each rule: e_rule − e_net, e_rule − e_dir, and R_rule = (e_net − e_rule)/(e_net − e_dir), alongside matched_u1's R on the
  same streams.

**Reading (to be frozen with the plan; split b is an estimation split, not P1's conf worlds):**
- R_rule ≥ 0.5 on every seed, with CI(e_rule − e_net) < 0: a conventional per-task strength rule captures most of the writer's gain.
- R_rule ≤ 0.2 on every seed: the writer's strength computation is not captured by these statistics.
- Otherwise: partial.

S-direct is the baseline for any claim. S-distil is diagnostic only.

## Compute

Profiled before running. The estimate is about 1–1.5 CPU-h, mostly the CMA-ES fits and 3 seeds × 2 rules of evaluation, under a 2 CPU-h
enforced cap (ledger `results/rsi/p13/cpu_ledger_strength.json`).

## Not in scope

- No new training of the network or the writers.
- No conf-world generation.
- P1 is unchanged.
