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

---

# Addendum (2026-12-24, after the seed-0 pilot, before any replication training): corrected n_t reading and the seeds 1–2 criteria

The seed-0 pilot and its verdict above stand unchanged: **rung 4**, S1 and B1 failed at n_t = 0. Nothing in this addendum revises a seed-0 rule, number or conclusion. It fixes a reporting error and fixes the criteria for the replication before it runs.

## A. Correction: n_t counts tasks, not examples

`p6_cross.targets` reads `t["xt"][:, n_t]`, one **target-family task** per step, each of `p4_tasks.SHORT = 5` examples (verified: `xt` is [N, 12, 5, 4]).

| n_t | target-family tasks read | examples of the held-out family seen before the probe |
|---|---|---|
| 0 | 0 | 0 |
| 4 | 4 | 20 |
| 12 | 12 | 60 |

`research/rsi_phase7_findings.md` as first written described these as "4" and "12" *examples*. That was wrong and is corrected there and in `p7_report.py`, `p7_cells.py` and the replication proposal. The underlying numbers are unaffected: no measurement changes, only its name.

**Consequence for interpretation (check 6).** Only **n_t = 0** is transfer to a family the lifetime has never seen. At n_t = 4 and 12 the probe is a new *function* from a family the lifetime has by then experienced, through 20 or 60 examples. The held-out families are still absent from meta-training in both cases. These are therefore two different claims and are reported separately and named separately from here on:

- **immediate cross-family transfer** (n_t = 0);
- **improvement after accumulated target-family experience** (n_t = 4, 12).

The project's goal statement ("better at learning previously unseen problems") is addressed by the first. The second is a weaker claim, and passing it does not establish the goal.

## B. Reference matching (check 2), verified, no change needed

AGOP at each cell is built as `Ap[:, PMAX-P:].sum(1) + At[:, :n_t].sum(1)` on the *same* streams the networks get (`p6_tasks.cross_streams`), so at every cell it has the same 48-task prefix and the same n_t target tasks. g = e(P0) − e(same48) and g_c are therefore formed at matched n_t, and both isolate the effect of the 48-task same-world prefix with target-family history held fixed.

Two limits of the AGOP and oracle references at n_t > 0, recorded now so they are not read as upper bounds later:
- AGOP uses the target tasks **only through its metric**, while the networks also carry them in mu, Sig and A. At n_t > 0 the network therefore has a strictly richer channel, so "beats AGOP" at those cells is not purely a statement about the metric.
- The oracle GP gets the true subspace but **no** target-family history, so it is not a ceiling at n_t > 0. In the pilot Q7 already beats it at n_t = 12 (0.537 against 0.605). The oracle ceiling of 0.134 used by B1 is an n_t = 0 construct and stays that way.

## C. Fresh evaluation worlds (check 4)

The pilot's n_t = 4 and 12 cells were secondary and were chosen *after* seeing them on the pilot's evaluation worlds. The replication therefore uses independent evaluation worlds: `p6_tasks.CROSS_TAG`, set by `RSI_CROSS_TAG`, namespaces the stream seeds. The replication uses **`cross-rep7`**; every arm and seed in the replication shares that one tag, so streams stay paired for the paired bootstrap, and the AGOP/fresh/oracle references are rebuilt on those same streams (`p6_refs.py N OUT_DIR` with the tag set). `test_p7.py::test_8` checks that the replication worlds are not the pilot's, that no stream's world coincides with its pilot world, that mean subspace overlap matches independent draws, and that the streams are reproducible across arms.

## D. Pre-registered criteria for seeds 1 and 2 (fixed now, before training)

Arms: Q7, Q7r, N7 at seeds 1 and 2 (six trainings), plus untrained Q7init at each seed (evaluation only). Same code, streams, 5,000 steps, lr 0.003, N = 300. Statistics as before: paired per stream, 1,000 bootstrap resamples, announced, 4 held-out classes, early error (probe examples 1–3) / D.

**Claim 1 — immediate cross-family transfer (n_t = 0).** Rules S1 and B1 exactly as above, now required **on each of seeds 1 and 2 separately**. The pilot failed both; they are rerun unchanged so the replication can confirm or overturn that failure.

**Claim 2 — improvement after accumulated target-family experience (n_t = 4 and 12).** Required at **both** cells, on **each** seed separately:

| Rule | Criterion |
|---|---|
| **R1 transfer** | Δ(Q7) ≤ −0.02 with upper bound < 0 on ≥ 3 of 4 held-out classes |
| **R2 vs AGOP, gain** | g(Q7) − g_c ≥ 0.02 at the same cell, interval excluding 0 |
| **R3 vs AGOP, absolute** | e(same48, Q7) < e_AGOP(same48) at the same cell, interval excluding 0 |
| **R4 training adds** | Δ(Q7) − Δ(Q7init) ≤ −0.02, interval excluding 0 |
| **R5 accumulation** | Δ(Q7) − Δ(Q7r) ≤ −0.02, interval excluding 0 |
| **R6 Q not objective** | Δ(Q7) − Δ(N7) ≤ −0.02, interval excluding 0 |
| **R7 mechanism** | at n_t = 0: G6 lower bound > 0 and swapQ share ≥ 0.5, interval of e(swapQ) − e(fsame48) excluding 0 |

**Reported with every cell, no rule attached (check 5):** absolute e(P0), e(same48), e(diff48) for every arm including Q7init and L6; the different-world control e(diff48) − e(same48); fresh-GP, oracle and AGOP references; and the unannounced cells.

## E. Verdict ladder for the replication (fixed now)

1. **Claim 1 passes on both seeds** (with R7): replicated immediate cross-family transfer from a lifetime-written mechanism, beating the conventional learner. This is the result the project's goal asks for, at 3 seeds, still with a hand-designed update form.
2. **Claim 1 fails, Claim 2 passes in full on both seeds:** a replicated lifetime mechanism that improves learning of new functions once the family has been experienced, but not on first contact. Worth building on; **does not** meet the goal statement.
3. **Claim 2 passes at n_t = 12 only, or on one seed only:** suggestive, not replicated.
4. **Otherwise:** the pilot's secondary effect does not survive independent worlds and fresh seeds.

Seed 0 remains exploratory throughout and is never pooled with seeds 1–2.

---

# Addendum 2 (2026-12-25, after the seeds 1–2 replication; evaluation only, written before the confirmatory evaluation runs)

Nothing above is revised. The pilot verdict (rung 4) and the replication verdict (rung 2: Claim 1 fails, Claim 2 replicated) stand. This addendum adds one evaluation-only test on the existing nine trained networks. No training, no architecture change.

## A. The post hoc observation that prompts it

Claim 1 uses the window fixed since Phase 6: error on probe examples 1–3. Reading the full saved probe curves (0–10 examples) of the replication evaluation at n_t = 0, averaged over seeds 1 and 2, shows:

| probe examples k | 1 | 2 | 3 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| Q7, no history | 0.877 | 0.822 | 0.763 | 0.729 | 0.577 | 0.510 | 0.451 |
| Q7, 48 same-world tasks | 0.907 | 0.782 | 0.646 | 0.537 | 0.366 | 0.294 | 0.234 |
| AGOP, 48 same-world tasks | 0.752 | 0.639 | 0.560 | 0.521 | 0.439 | 0.380 | 0.331 |
| N7, no history | 0.750 | 0.705 | 0.651 | 0.620 | 0.538 | 0.474 | 0.403 |

With experience Q7 is worse on the first one or two examples of an unseen-family task and better from about the fourth, ending below every other learner measured. **This was seen after the fact, on the `cross-rep7` worlds, and the choice to look beyond example 3 was made after seeing it.** It therefore counts for nothing until tested on worlds that were not looked at, with the measure and rules fixed first.

## B. Claim 3 (new, separate from Claims 1 and 2): faster learning of the first task of an unseen family

- **Cell:** announced, n_t = 0 (no example of the held-out family before the probe), 4 held-out classes.
- **Measure, fixed now:** the *whole* probe learning curve, the mean error / D over probe examples k = 1, …, 10 ("curve error"). No window is selected; the examples where experience hurts are included.
- **Worlds:** a third independent set, `RSI_CROSS_TAG=cross-rep7b`, with references rebuilt on it. Never generated or inspected before this addendum is committed.
- **Networks:** the existing checkpoints, Q7, Q7r, N7 and untrained Q7init at seeds 0, 1, 2. Each seed judged separately; all three must pass.
- Statistics as before: paired per stream, N = 300 per class, 1,000 bootstrap resamples. Δ = e(same48) − e(P0) on the curve error.

| Rule | Criterion (per seed) |
|---|---|
| **T1 transfer** | Δ(Q7) ≤ −0.02 with upper bound < 0 on ≥ 3 of 4 held-out classes |
| **T2 vs AGOP, gain** | g(Q7) − g_c ≥ 0.02, interval excluding 0 (g_c = AGOP fresh − AGOP same48, same measure) |
| **T3 vs AGOP, absolute** | e(same48, Q7) < e_AGOP(same48), interval excluding 0 |
| **T4 vs the best inexperienced learner** | e(same48, Q7) < e(P0, N7), interval excluding 0 (experience must more than repay Q7's worse fresh start) |
| **T5 training adds** | Δ(Q7) − Δ(Q7init) ≤ −0.02, interval excluding 0 |
| **T6 accumulation** | Δ(Q7) − Δ(Q7r) ≤ −0.02, interval excluding 0 |
| **T7 Q not objective** | Δ(Q7) − Δ(N7) ≤ −0.02, interval excluding 0 |
| **T8 world-specific, carried by Q** | e(diff48) − e(same48) > 0 with interval excluding 0, and swapQ share of e(fdiff48) − e(fsame48) ≥ 0.5 with the interval of e(swapQ) − e(fsame48) excluding 0 |

**Reported with it, no rule:** the original S1 and B1 on examples 1–3 on these worlds (expected to fail again; a pass would be reported as such); the per-example curve for every arm; the error on examples 1–2 alone (the early cost); the late window k = 6–10; the unannounced cell; absolute errors with different-world and untrained controls.

## C. Verdict for Claim 3 (fixed now)

- **T1–T8 pass on all three seeds:** confirmed, on independent worlds, for the three existing trained networks: experience written into Q during the lifetime, with no gradient step, makes the network learn the first task of a family it has never seen faster than without that experience, faster than the conventional learner given the same history, and faster than the best learner with none. Claim 1 as originally registered (examples 1–3) still fails, and that is stated next to any Claim 3 result.
- **Otherwise:** not confirmed; the observation in A was noise or world-specific.

## D. Limits of this test, recorded in advance

- The hypothesis came from these same three training seeds (two of them directly). New worlds guard against world selection, not against these three networks being unusual. A new-seed training replication is the full test and needs approval.
- The update's form remains hand-designed, there is one level of self-modification, and the held-out families share the world structure. Passing Claim 3 would not be a demonstration of recursive self-improvement.
