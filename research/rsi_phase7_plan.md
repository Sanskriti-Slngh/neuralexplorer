# Phase 7 plan: pre-registered rules (fixed 2026-12-24, before any Phase 7 training)

Approved by the user on 2026-12-24: Q7, Q7-reset and N7, seed 0. No seed 1–2 replication and no further redesign without approval. The design follows `research/rsi_phase7_proposal.md`. Code:
- `experiments/rsi/p7_model.py`, `p7_tasks.py`, `p7_train.py`;
- evaluation in `p7_cross.py`, which runs `p6_cross.py` unchanged plus swapQ and Q capture;
- tests in `test_p7.py` (`results/rsi/p7/tests.txt`, all pass).

## Arms (seed 0, matched to Phase 6)

All arms use 5000 steps, 12 streams × 480 examples, lr 0.003, the same frozen backbone (seed 0), and the Phase 7 streams.

| Arm | Model |
|---|---|
| Q7 (`p7-Q7-0`) | bankAI plus the lifetime-written input metric Q (see `p7_model.py`) |
| Q7r (`p7-Q7r-0`) | as Q7, but at every write Macc is replaced by the last task's G (no accumulation across tasks) |
| N7 (`p7-N7-0`) | bankAI without Q, trained on the Phase 7 streams |
| L6 (Phase 6) | reference, not retrained |

**Training streams:** Phase 6 world streams. In each stream, the tasks that start in the last 60 examples (about 8 tasks) come from a training kind that the stream has not used before, with loss weight × 2. The held-out classes (quad, bump, abs, sine-two) stay unseen.

## Decisions made during implementation, before training

1. **Q7-reset.** The proposal said "Q reset to I at every task". Read literally, Q would never be used with any content, so the arm would be identical to N7. Q7r therefore keeps the per-task write but removes accumulation: Q holds exactly one task's input-gradient structure. M2 then asks whether *accumulating* the written learning-mechanism state across tasks matters.
2. **Capture metric.** The proposal's ‖Q U‖² / ‖Q‖² depends on the learned ε. With ε = e² at initialisation, even a perfect in-U write gives 0.30 against 0.25 by chance (test 2c). The primary capture is therefore taken on the written content Macc: ‖Macc U‖² / ‖Macc‖², where isotropic = r/D and fully inside U = 1. The Q-based capture is reported as secondary.

## Rules

Cells, statistics and streams are those of Phase 6:
- primary cell: announced, n_t = 0;
- metric: early error n = 1–3 / D, mean of the 4 held-out classes;
- statistics: paired per stream, 1000 bootstrap resamples, 95% intervals.

Δ(arm) = e(same48) − e(P0).

- **S1 (unchanged):** for Q7, Δ ≤ −0.02 with upper bound < 0, on ≥ 3 of 4 held-out classes.
- **B1 (unchanged):** g(Q7) − g_c ≥ 0.02 with the interval excluding 0. Here g = e(P0) − e(same48), and g_c is the AGOP reference gain (+0.050) from `results/rsi/p6/refs.pt`.
- **M1 (mechanism), both parts required:**
  - **(a)** Macc capture after the flushed same-world prefix, minus capture after the different-world prefix (both against U), ≥ 0.10 with the interval excluding 0.
  - **(b)** G6 = e(fdiff48) − e(fsame48) has lower bound > 0, and swapQ carries share ≥ 0.5 of G6 with the interval of e(swapQ) − e(fsame48) excluding 0. If G6's lower bound is ≤ 0, (b) fails.
- **M2 (accumulation):** Δ(Q7) − Δ(Q7r) ≤ −0.02, interval excluding 0.
- **M3 (architecture vs objective):** Δ(Q7) − Δ(N7) ≤ −0.02, interval excluding 0.

**Secondary (no rules):**
- the same tables for Q7r, N7 and L6;
- Δ(N7) − Δ(L6) (effect of the objective without Q);
- Q-based capture;
- the unannounced cell and n_t = 4 and 12;
- the training-class diagnostic (`p7_cross.py ... train`) for Q7 and N7.

## Verdict ladder (fixed now)

1. **S1 + B1 + M1 + M2:** the network writes its own learning-mechanism state during its lifetime, and this makes it better at unseen problems than a conventional statistical learner. That is a mechanism worth building on, as a single-seed claim pending a 3-seed replication. No claim of recursive self-improvement.
2. **S1 + M1 without B1:** a working self-written mechanism that still trails a hand-coded statistical learner. Worth building on only if the gap closes with scale; reported as such.
3. **S1 without M1:** positive transfer by some other route. Not attributed to Q.
4. **S1 fails:** not a mechanism worth building on in this form.

M3 is reported at every rung: whether Q, rather than the new objective, is responsible.

## Note (2026-12-24 14:35, after training started, before any trained result; no rule changed)

A dry run of the evaluation on an *untrained* Q7, on 6 streams, gave Macc capture of 0.94 for the same world against 0.33 for a different world. The written input-gradient statistic recovers the subspace by construction, even before training. M1(a) therefore tests the hand-specified write, not anything learned.

To keep the reading honest, one evaluation-only reference is added: **Q7init**, untrained Q7 with the same backbone and parameters at initialisation (`p7-Q7-0`, seed 0 initialisation). It gets the same `p7_cross.py` evaluation. What training contributes is read from Q7 − Q7init (secondary). The rules and the verdict ladder are unchanged.
