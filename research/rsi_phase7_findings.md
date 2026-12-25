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

---

# Replication: seeds 1 and 2 on independent evaluation worlds (2026-12-24, late)

Rules: the 2026-12-24 addendum of `research/rsi_phase7_plan.md`, sections D and E, committed before training (`fcc4655`) and applied unchanged by `experiments/rsi/p7_rep_report.py`.
Raw output: `results/rsi/p7/rep/report.txt` and `report.json` (the rules), `cells_seed{1,2}.txt` (absolute errors and controls), `absolute_check.txt` (secondary).
Checkpoints: `results/rsi/p7/rep/{Q7,Q7r,N7}_{1,2}/`. Evaluations: `results/rsi/p7/rep/cross/`. References on the new worlds: `results/rsi/p7/rep/refs.pt`.

**Reminder on n_t:** it counts target-family *tasks* of 5 examples each. n_t = 0 / 4 / 12 means 0 / 20 / 60 examples of the held-out family read before the probe. Only n_t = 0 is first contact with an unseen family.

## R1. What ran

Six trainings (Q7, Q7r, N7 at seeds 1 and 2; 5,000 steps, lr 0.003, same code and streams as the pilot), two untrained Q7 references, and 12 evaluations at N = 300 on evaluation worlds the pilot never used (`cross-rep7`), with the fresh/oracle/AGOP references rebuilt on those worlds. 21 jobs, 0 failed. All tests pass, including test 8 (the new worlds are independent of the pilot's and paired across arms).

| Arm | Seed 1 val loss | Seed 2 val loss | CPU-h (s1 / s2) | Learned ε (s0 / s1 / s2; initialised 7.39) |
|---|---|---|---|---|
| Q7 | 0.3407 | 0.3338 | 2.51 / 2.46 | 0.135 / 0.137 / 0.131 |
| Q7r | 0.3506 | 0.3595 | 2.41 / 2.34 | 0.864 / 0.890 / 0.931 |
| N7 | 0.3589 | 0.3616 | 2.13 / 2.04 | – |

## R2. Verdict under the pre-registered ladder

**Rung 2: Claim 1 fails on both seeds; Claim 2 is replicated in full on both seeds.** In the ladder's own words: a replicated lifetime mechanism that improves learning of new functions once the family has been experienced, but not on first contact. Worth building on. **It does not meet the project's goal statement.**

### Claim 1 — immediate cross-family transfer (n_t = 0): fails, the same way, on every seed

| | Seed 1 | Seed 2 | Seed 0 on the new worlds (exploratory) |
|---|---|---|---|
| S1: classes passing (need ≥ 3 of 4) | 2 (bump, sine-two) | 2 (bump, sine-two) | 2 (bump, sine-two) |
| 4-class Δ | −0.038 [−0.068, −0.007] | −0.046 [−0.072, −0.020] | −0.054 [−0.082, −0.026] |
| abs (gets worse) | +0.113 [+0.035, +0.202] | +0.093 [+0.013, +0.193] | +0.100 [+0.025, +0.187] |
| quad (no effect) | −0.025 [−0.107, +0.043] | −0.002 [−0.066, +0.056] | −0.018 [−0.098, +0.050] |
| B1: g − g_c (need ≥ +0.02) | −0.020 [−0.047, +0.009] | −0.012 [−0.039, +0.013] | −0.004 [−0.033, +0.027] |

On first contact with an unseen family, experience helps Q7 a little on average (the 4-class interval now excludes zero on all three seeds), but not on enough classes, and by less than the conventional AGOP learner. In absolute terms it is clearly worse: Q7 after 48 same-world tasks scores 0.78, against 0.65 for AGOP and 0.70 for a plain bank with no experience at all (N7 fresh).

### Claim 2 — improvement after accumulated target-family experience (n_t = 4 and 12): every rule passes, on every seed

| Rule | Seed 1, n_t = 4 | Seed 1, n_t = 12 | Seed 2, n_t = 4 | Seed 2, n_t = 12 |
|---|---|---|---|---|
| R1 classes passing (need ≥ 3) | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| R1 4-class Δ | −0.151 [−0.193, −0.112] | −0.176 [−0.213, −0.140] | −0.165 [−0.259, −0.099] | −0.190 [−0.274, −0.125] |
| R2 g − g_c (AGOP, same cell) | +0.143 [+0.100, +0.188] | +0.167 [+0.133, +0.204] | +0.156 [+0.089, +0.257] | +0.181 [+0.122, +0.271] |
| R3 e(same48) − e_AGOP | −0.072 [−0.110, −0.035] | −0.190 [−0.233, −0.152] | −0.057 [−0.090, −0.022] | −0.162 [−0.199, −0.129] |
| R4 Q7 − untrained Q7 | −0.182 [−0.228, −0.140] | −0.305 [−0.494, −0.193] | −0.189 [−0.285, −0.125] | −0.247 [−0.322, −0.184] |
| R5 Q7 − Q7r (accumulation) | −0.174 [−0.219, −0.136] | −0.180 [−0.220, −0.143] | −0.186 [−0.291, −0.114] | −0.197 [−0.276, −0.137] |
| R6 Q7 − N7 (Q, not objective) | −0.191 [−0.246, −0.145] | −0.195 [−0.233, −0.161] | −0.206 [−0.333, −0.123] | −0.219 [−0.298, −0.159] |

R7 (mechanism, at n_t = 0): passes on both seeds. Swapping in another world's Q removes 63% (seed 1) and 74% (seed 2) of the world effect; the weight covariance Sig carries none of it (share −0.21 and −0.15).

The seed-0 pilot weights, re-evaluated on the new worlds, pass the same rules with the same sizes. So the pilot's secondary effect was not an artefact of the worlds it was first seen on, nor of the seed.

## R3. Absolute error, controls, and the cost (no rules; averages of seeds 1 and 2)

| Before the probe the lifetime has read… | AGOP, same-world history | N7 fresh / with history | Q7 fresh / same-world history / different-world history |
|---|---|---|---|
| nothing from the family (n_t = 0) | 0.650 | 0.702 / 0.818 | 0.821 / 0.779 / 0.937 |
| 20 examples of the family (n_t = 4) | 0.651 | 0.651 / 0.692 | 0.745 / 0.587 / 0.772 |
| 60 examples of the family (n_t = 12) | 0.653 | 0.591 / 0.615 | 0.659 / 0.477 / 0.717 |

- **The gain is real in absolute terms, not only against Q7's own weak baseline.** At n_t = 12, Q7 with a same-world history (0.46–0.49) beats the best alternative in any condition (Q7r fresh, 0.56–0.57) by −0.110 [−0.162, −0.072] and −0.065 [−0.088, −0.043], and beats AGOP by −0.19 and −0.16 (`absolute_check.txt`).
- **The gain is specific to the world.** A 48-task history from a *different* world makes Q7 worse than no history at every cell. So this is not "more experience helps"; it is reuse of the right world's structure.
- **The cost is a worse fresh learner.** With no experience at all, Q7 is +0.111 [+0.075, +0.148] and +0.126 [+0.095, +0.158] worse than N7. Training moved knowledge the bank used to hold in its fixed weights into state that must be written during the lifetime.
- **Unannounced tasks** show the same pattern: Δ ≈ +0.01 to +0.02 at n_t = 0 (no gain), −0.15 to −0.17 at n_t = 4 and 12.
- **Training is highly reproducible:** validation loss, the ordering Q7 < Q7r < N7, and the learned ε (0.131–0.137) agree across three seeds.

## R4. What this does and does not show

**Shows (3 seeds, independent worlds for seeds 1–2, pre-registered):**
- A network that writes part of its own learning rule's state (the input metric Q) during its lifetime, with no gradient steps and no parameter change, learns new functions from a meta-training-unseen family substantially better once it has both (a) a history in the same world and (b) some examples of that family.
- The effect is caused by the written state (swapQ), requires accumulation across tasks (Q7r), is not due to the training objective (N7), is learned rather than built in (Q7init), and beats a hand-coded conventional learner given the same history (AGOP), in both gain and absolute error.

**Does not show:**
- **The goal.** On first contact with an unseen family the mechanism does not pass: 2 of 4 classes, behind AGOP, and one class (abs) reliably harmed. Claim 2 is a weaker claim than "better at learning previously unseen problems".
- **Recursive self-improvement.** The form of the update is hand-designed (an input-gradient outer product). The network learns when to write and how strongly Q acts; it does not improve the rule that improves it. There is one level, and no evidence of compounding.
- **A purely metric advantage over AGOP at n_t > 0.** The network also carries target tasks in mu, Sig and A, while AGOP carries them only in its metric.
- **Generality.** Held-out families share the world structure (a linear subspace, D = 4) with training. Three seeds, one architecture size, one stream design.

## R5. Open question the data raise (not investigated; needs approval)

Why does Q help only after some family experience? Two readings fit the numbers and predict different things:
1. **The metric needs data to act on.** A better input metric changes how the learner generalises from examples, so it cannot show before any exist. Then n_t = 0 fails for a structural reason and the mechanism is working as designed.
2. **The first-contact prior is wrong.** Q7's fresh error is 0.11–0.13 worse than N7's, and abs is harmed at n_t = 0. Then the failure is a fixable cost of how the fresh path uses Q, and Claim 1 might be reachable.

Telling these apart is an evaluation-only question on the existing checkpoints (for example, the probe's error by number of probe examples, 0 through 10, at n_t = 0). No such analysis has been run. No redesign has been started.
