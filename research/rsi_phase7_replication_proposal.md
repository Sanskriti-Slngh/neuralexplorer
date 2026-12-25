# Phase 7 replication proposal (DRAFT, awaiting approval; nothing has run)

Date: 2026-12-24. On approval this text becomes a dated addendum to `research/rsi_phase7_plan.md`, committed before any seed 1–2 run starts. Until then the seed-0 rules and verdict (rung 4) stand unchanged.

## Why
In the seed-0 pilot, trained Q7 showed large gains once 4 or 12 target examples had been seen, and beat AGOP in absolute terms. Those were secondary cells and only one seed, so they establish nothing yet (`research/rsi_phase7_findings.md`, section 5).

## Runs
- Q7, Q7r and N7 at seeds 1 and 2, using the same code, streams, 5,000 steps and lr 0.003.
- Evaluations as at seed 0 (N = 300), with Q7init references at seeds 1 and 2.
- Cost: about 7 CPU-h per seed for all three arms, laptop CPU only. Option: Q7 and N7 only, about 5 CPU-h per seed.

## Primary cells (new; fixed before the runs)
Announced, held-out classes, early error after n_t = 4 and after n_t = 12 target examples. Both cells must pass, on each of seeds 1 and 2 separately; seed 0 counts as exploratory only.

| Rule | Criterion, per seed and cell |
|---|---|
| R-S1 | Δ(Q7) ≤ −0.02 with upper bound < 0 on ≥ 3 of 4 held-out classes |
| R-B1 | g(Q7) − g_c(AGOP, same cell) ≥ 0.02, interval excluding 0, **and** absolute e(same48, Q7) < e_AGOP(same48), interval excluding 0 |
| R-T | Δ(Q7) − Δ(Q7init) ≤ −0.02, interval excluding 0 (training adds to the built-in mechanism) |
| R-M | swapQ share ≥ 0.5 with the interval of e(swapQ) − e(fsame48) excluding 0; Δ(Q7) − Δ(Q7r) ≤ −0.02; Δ(Q7) − Δ(N7) ≤ −0.02 |

## Verdict
- **All rules pass on both seeds:** a replicated lifetime mechanism that beats the conventional learner once a few examples have been seen. This is worth building on, though still not an RSI claim. The update's form is hand-designed, and the held-out classes share the world structure.
- **Anything less:** the seed-0 secondary effect is not confirmed.
- n_t = 0 is reported as before, and its failure is stated alongside the verdict.
