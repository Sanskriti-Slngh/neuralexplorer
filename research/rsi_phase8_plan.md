# Phase 8, Option A: is the bank needed to build Q, and does Q work without carrying it? (pre-registered 2026-12-25, before any evaluation)

**Approved scope:** evaluation only, on the existing Phase 7 checkpoints, all three seeds, fresh independent worlds. No training. No redesign. All earlier verdicts stand (Phase 7 pilot rung 4; replication rung 2; Claim 3 not confirmed).

This file is committed before any network is evaluated on the Phase 8 worlds. The harness and its validity tests (`experiments/rsi/p8_eval.py`, `test_p8.py`; `results/rsi/p8/tests.txt`, all pass) were exercised only on the already-seen `cross-rep7` worlds.

## 1. Conditions

"Bank" means the lifetime entries A, B, mu, Sig, n, age, logpi. In every condition Q, Macc and the task count N are carried as the network writes them, no parameter changes and no gradient step is taken.

| Condition | Bank during the 48-task history | Bank on entering the held-out family | Bank inside the held-out family |
|---|---|---|---|
| **normal** | active | carried | active |
| **entry** | active | reset to its lifetime-initial values, once | active |
| **off** | reset at the start of every task | reset | reset at the start of every task |

- *normal* is the Phase 7 evaluation, same code path (test 1: reproduces the stored results exactly).
- *entry* is the C6 "Q only" intervention (test 2: reproduces it exactly at n_t = 0).
- *off*: the bank never carries anything, so Q is constructed without it (test 5: bank entries equal their initial values at every task start; Q is still written).
- With no history the three conditions are identical at n_t = 0 (test 3).

## 2. Worlds, networks, statistics

- **Worlds:** a fourth independent set, `RSI_CROSS_TAG=cross-rep8`, references (fresh GP, oracle, AGOP) rebuilt on it. Test 7: reproducible; inputs differ from all three earlier sets; no stream's world coincides with an earlier one; mean subspace overlap equals that of independent draws.
- **Networks:** Q7, Q7r, N7 and untrained Q7 (Q7init) at seeds 0, 1, 2. Every arm is run under every condition.
- **Statistics, unchanged:** N = 300 streams per class, 4 held-out classes, paired per stream, 1,000 bootstrap resamples, 95% intervals. Announced is primary; unannounced is reported. Δ = e(same48) − e(P0), both terms from the same condition.
- **n_t** counts target-family tasks of 5 examples each (0 / 20 / 60 examples of the family before the probe).
- Each seed is judged separately. A claim holds in a condition only if it holds on **all three** seeds. Seeds and conditions are never pooled.

## 3. Existing success criteria, preserved and applied unchanged to each condition

| Claim | Cell and measure | Rules (as registered in `rsi_phase7_plan.md`) |
|---|---|---|
| **Claim 1** immediate cross-family transfer | n_t = 0, probe examples 1–3 | S1: Δ ≤ −0.02 with upper bound < 0 on ≥ 3 of 4 classes. B1: g − g_c ≥ 0.02, interval excluding 0. |
| **Claim 2** after family experience | n_t = 4 and 12, probe examples 1–3 | R1–R6 at both cells, R7 at n_t = 0 |
| **Claim 3** learning speed at first contact | n_t = 0, probe examples 1–10 | T1–T8 |

Within a condition, the control arms (Q7init for R4/T5, Q7r for R5/T6, N7 for R6/T7) are evaluated under that same condition. T4 compares against N7 with no history, which is the same in every condition at n_t = 0. AGOP, oracle and fresh-GP references do not depend on the condition: same streams, same 48-task history, same target tasks.

**One added rule, from the approved proposal:**
- **A1 (absolute, early):** at n_t = 0 on probe examples 1–3, e(same48, Q7) < e_AGOP(same48), interval excluding 0.

**Two things that hold by construction, stated now so they are not read as evidence:**
- In *entry* and *off*, the same-world and different-world states at the probe differ only in Q and Macc. The swapQ share in R7 and T8 is therefore 1 by construction. In those conditions only the first half of T8 (e(diff48) − e(same48) > 0) is informative.
- In *entry* and *off*, N7 carries nothing into the new family except the task count, so its Δ is near zero and R6/T7 reduce to roughly R1/T1. For information, Q7 in each condition is also compared with Q7r and N7 run normally (no rule).

## 4. The bank's contribution (the question this phase is for)

Pre-registered paired comparisons on trained Q7, each seed separately, announced, n_t = 0. **Primary measure: the whole curve, probe examples 1–10.** Examples 1–3 are reported beside it.

- **H-carry — does carrying the bank into an unseen family harm?** e(same48, normal) − e(same48, entry). The two states have the same history and the same Q and differ only in whether the bank is carried.
  - *Harms* if ≥ +0.02 with interval excluding 0 on all three seeds; *helps* if ≤ −0.02 with interval excluding 0 on all three; otherwise *no material effect*.
- **H-build — does the bank contribute to constructing Q?** e(same48, off) − e(same48, entry). At the probe both have the bank at its initial values and no experience of the family. They differ only in the Q that the history wrote, with the bank active (entry) or never active (off).
  - *The bank helps build Q* if ≥ +0.02 with interval excluding 0 on all three seeds; *the bank degrades Q* if ≤ −0.02 with interval excluding 0 on all three; otherwise *no material contribution*.
  - Reported with it: Macc subspace capture after a normal and after a bank-off history, and each condition's gap to the oracle Q.
- **Bank inside the new family (no rule):** at n_t = 4 and 12, off minus entry mixes Q construction with the bank's use on the family's own earlier tasks. The change of that difference from n_t = 0 to n_t = 4, 12 is reported as the bank's within-family value.
- **Cost on families the lifetime already knows (no rule):** Q7 at each seed on the five training classes as targets, under all three conditions, absolute errors and Δ. Resetting the bank discards same-family reuse; this measures what that costs.

## 5. Verdict ladder, per condition (fixed now)

1. **Claim 1 and A1 on all three seeds:** in this condition the network, using state it wrote during its lifetime with no gradient step, is better on first contact with an unseen family than without that experience, by more than the conventional learner gains, and with lower error than the conventional learner.
2. **Claim 1 without A1:** a larger gain from experience than the conventional learner's, but not lower error on first contact.
3. **Claim 3 without Claim 1:** better over the first ten examples, not over the first three.
4. **Otherwise:** not met in this condition.

Claim 2 and the H comparisons are reported for every condition at every rung.

**What each condition can and cannot establish, fixed now:**
- *normal* is a re-test of the known system on new worlds. Expected: Claim 1 fails, Claim 3 fails at T3, Claim 2 passes.
- *entry* resets the bank because the experimenter knows the family is new. A pass shows that the written Q is sufficient. It is not a self-contained system and cannot by itself meet the project goal.
- *off* applies one uniform rule that needs no knowledge of novelty, so it is a self-contained lifetime procedure on existing weights. It is the only condition in which rung 1 would speak to the goal statement, and then with these limits: the weights were trained with the bank active; switching the bank off is imposed by the experimenter, not learned; the form of the Q update is hand-designed; there is one level of self-modification; held-out families share the training worlds' structure. **No outcome of this phase is a demonstration of recursive self-improvement.**

**Predictions recorded before the run** (from the exploratory C6 numbers on other worlds): *entry* passes S1 on 3 of 4 classes (not quad) and B1, fails A1 by 0.03–0.05, and passes T3. *off*: no prediction.

## 6. Reporting required (no rules)

For every arm, condition and history (none, same-world, different-world): absolute error on examples 1–3 and 1–10 at n_t = 0, 4, 12, with paired intervals for every difference used; the full learning curve, examples 1–10, for every condition with AGOP, oracle, fresh GP and N7; untrained Q7; the different-world control; the unannounced cells.

## 7. After the run

Apply the rules as written, report every condition whether it passes or fails, commit and push raw results and findings, and stop. No training and no redesign without approval.
