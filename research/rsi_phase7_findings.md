# Phase 7 findings: a lifetime-written input metric (seed-0 pilot)

Date: 2026-12-24. Status: single seed, exploratory. No claim of recursive self-improvement.
Rules: `research/rsi_phase7_plan.md`, committed before training (`dc72ab8`) and applied unchanged.
Raw output: `results/rsi/p7/report.txt` and `report.json` (the rules); `results/rsi/p7/cells.txt` (by-cell table, no rules).
Checkpoints: `results/rsi/p7/pilot/{Q7,Q7r,N7}_0/` (step_002500, step_005000, last, done.json). Evaluations: `results/rsi/p7/cross/*.pt` and `results/rsi/p7/diag_train/*.pt`.

## 1. What ran

| Arm | What it is | CPU-h | Final val loss |
|---|---|---|---|
| Q7 | bankAI plus a lifetime-written input metric Q. At each task close it accumulates the network's own input-gradient outer products; the write rate (q_net) and the strength (ε) are meta-learned | 2.47 | 0.341 |
| Q7r | the same, but Macc holds only the last task's write (no accumulation) | 2.35 | 0.353 |
| N7 | plain bankAI on the same Phase 7 streams and objective | 2.07 | 0.362 |
| Q7init | untrained Q7 weights; evaluation only (reference added before the trained results were seen) | – | – |
| L6 | the Phase 6 bank, for comparison | – | – |

All three trainings ran 5,000 steps at lr 0.003 on 12 streams × 480 examples each. All evaluations used N = 300 streams per class. 0 jobs failed, and all 15 validity tests pass (`results/rsi/p7/tests.txt`).
Training moved log ε from +2.0 to −2.0 (ε from 7.4 to 0.135). In other words, it learned to let Q act strongly on the inputs.

## 2. Pre-registered rules (primary cell: announced, n_t = 0, early error / D, held-out classes)

| Rule | Value | Result |
|---|---|---|
| S1 positive transfer (Q7): Δ ≤ −0.02 with upper bound < 0 on ≥ 3 of 4 classes | 4-class Δ −0.027 [−0.062, +0.009]; bump −0.072 *, sine-two −0.155 *, quad −0.012, abs +0.131 | **fail (2/4)** |
| B1 vs AGOP: g − g_c ≥ 0.02 | g +0.027 against g_c +0.050; g − g_c −0.023 [−0.056, +0.013] | **fail** |
| M1(a) Macc capture same − diff ≥ 0.10 | +0.604 [+0.590, +0.619] | pass (but see section 4: true by construction) |
| M1(b) G6 > 0 and swapQ share ≥ 0.5 | G6 +0.201 [+0.132, +0.272]; swapQ share 0.77 [0.53, 1.13] | **pass** |
| M2 accumulation: Δ(Q7) − Δ(Q7r) ≤ −0.02 | −0.130 [−0.163, −0.099] | **pass** |
| M3 Q vs objective: Δ(Q7) − Δ(N7) ≤ −0.02 | −0.179 [−0.230, −0.134] | **pass** |

**Verdict under the fixed ladder: rung 4. "Not a mechanism worth building on in this form."** S1 and B1 fail in the pre-registered primary cell. M1, M2 and M3 pass, but the ladder requires S1 for every rung above 4, so their passing does not change the verdict.

## 3. What the rules show

1. **Q removes the harm from experience.** This is the Phase 6 failure. Every arm without Q is harmed by 48 earlier tasks in the same world: L6 +0.136, N7 +0.152. Q7 is at −0.027, and even untrained Q7 is at −0.008. The new-family objective alone does nothing (Δ(N7) − Δ(L6) = +0.017, slightly worse), so the difference is Q (M3).
2. **Accumulating across tasks matters.** Keeping only the last task's write leaves most of the harm in place (Q7r +0.103). M2 shows a gap of −0.130.
3. **In the trained model, Q carries the world effect.** Swapping in another world's Q costs +0.154 (77% of the world effect G6). The swapQ share is 0.77 in trained Q7 against −0.08 in untrained Q7, where Sig carries the effect. Training moved the cross-task knowledge out of the weight covariance and into the input metric.
4. **At n_t = 0 it is still not good enough.** After 48 same-world tasks, Q7's gain is half the conventional AGOP learner's (g +0.027 against +0.050). In absolute terms it is 0.157 worse than AGOP (0.846 against 0.689). Part of this is a cost to fresh learning: P0 is 0.873 for Q7 against 0.758 for N7 and 0.830 for Q7init. Training traded first-task accuracy for the metric.
5. **Training adds nothing at n_t = 0 beyond the mechanism's construction.** Δ(Q7) − Δ(Q7init) = −0.019 [−0.056, +0.015].

## 4. Limitations (read before the secondary results)

- **Correction, 2026-12-24:** this document first described n_t = 4 and 12 as "4" and "12" *examples*. n_t counts target-family **tasks**, of 5 examples each, so those cells are 20 and 60 examples. Numbers are unchanged; the labels were wrong. Addendum section A.

- **Single seed.** Every number here is exploratory.
- **M1(a) is satisfied by construction.** Untrained Q7 already writes a Macc aligned with the hidden subspace (same 0.930 against diff 0.386), because it is the AGOP of the network's own predictions. M1(a) passing therefore says nothing about learning. M1(b), M2, M3 and Q7 − Q7init are the informative comparisons.
- **The mechanism is hand-designed.** What the network learns is when to write (q_net) and how strongly Q acts (ε). It does not invent the form of the update, which is an AGOP outer product. This is "the network learns to use and tune a built-in learning rule over its lifetime." It is not "the network discovers a learning algorithm."
- **Abs gets worse** (+0.131 at n_t = 0), so the help is not uniform across classes.
- **Fresh-task cost.** P0 rose by +0.115 relative to N7.
- **The held-out classes share the world structure (a subspace U) with training.** Transfer here means transfer of a world-level regularity to new function families. It is not transfer to arbitrary new problems.
- **Throughout:** the confirmation families are untouched and no decision rule was changed.

## 5. Secondary result: not pre-registered, no rule applies, must be replicated before it counts

Once the lifetime has read several tasks of the held-out family (n_t = 4 or 12 tasks, that is 20 or 60 examples), trained Q7 helps strongly, where the conventional learner barely helps. **These cells are not transfer to an unseen family:** the probe is a new function from a family the lifetime has by then experienced. See the 2026-12-24 addendum, section A.

| Announced, early error; n_t = target-family TASKS seen (5 examples each) | AGOP gain g_c | Q7 gain | Q7 − AGOP, absolute same48 | Q7init gain | N7 gain | Q7r gain |
|---|---|---|---|---|---|---|
| n_t = 0 — 0 examples; unseen family (primary) | +0.050 | +0.027 | +0.157 (worse) | +0.008 | −0.152 | −0.103 |
| n_t = 4 — 20 examples of the family | +0.013 | **+0.142** | **−0.051 [−0.079, −0.024]** | −0.027 | −0.073 | −0.024 |
| n_t = 12 — 60 examples of the family | +0.011 | **+0.165** | **−0.154 [−0.187, −0.122]** | −0.049 | −0.058 | −0.017 |

- The same pattern appears for unannounced tasks: Q7 Δ is −0.143 at n_t = 4 and −0.158 at n_t = 12.
- Q7's world effect (different-world minus same-world prefix) grows with n_t: +0.201, +0.255, +0.281, against +0.06 or less for N7 and L6.
- At n_t = 12 Q7 (0.537) is below the oracle GP (0.605), but the oracle gets no target-family history, so it is not a ceiling at n_t > 0.
- In these cells training clearly adds to the mechanism: Δ(Q7) − Δ(Q7init) is −0.169 [−0.221, −0.126] at n_t = 4 and −0.214 [−0.271, −0.169] at n_t = 12.
- At n_t = 12, Q7's absolute error after a same-world history is the lowest of any learner measured, including the AGOP reference (0.537 against 0.691). At n_t > 0, though, the networks carry the target tasks in mu, Sig and A as well as in Q, while AGOP carries them only in its metric, so this is not purely a statement about the metric.
- On training classes the gain extends to the nonlinear families that Phase 6 could not help: relu −0.057, tree −0.073, sine −0.160. N7 gets −0.013, +0.029 and +0.095 on the same classes.

**Interpretation, offered as a hypothesis only:** a metric changes how the learner generalises from examples, not what it predicts before it has seen any. So the pre-registered n_t = 0 cell (no target-family data at all) may be the weakest place to see it, while n_t ≥ 4 shows it directly. The cost is that n_t ≥ 4 answers a weaker question than the project’s goal. I chose the primary cell before training, and it stays the primary cell for this pilot. The verdict above is not changed by this section.

## 6. Answer to "have we found a mechanism worth building on?"

Under the pre-registered ladder, no: rung 4.

Beyond the rules, Phase 7 is the first phase in which a mechanism the network writes during its lifetime:
- (a) is causally responsible for the cross-task effect (swapQ share 0.77);
- (b) turns experience from harmful to helpful on held-out families;
- (c) after a few target examples, beats the conventional online learner by a wide margin. This is secondary and single-seed.

Whether (c) is real is the question a replication should answer. That would mean seeds 1–2, with the n_t = 4 and n_t = 12 cells pre-registered in a dated addendum before the runs. **Approved 2026-12-24**; the addendum is section "Addendum (2026-12-24 ...)" of `research/rsi_phase7_plan.md`, and it keeps n_t = 0 as a separate pre-registered claim because only that cell speaks to the goal.
