# Phase 8, Option A findings: the bank's role (2026-12-25, evaluation only)

Status: evaluation only on the existing Phase 7 checkpoints. No training, no redesign. No claim of recursive self-improvement.
Rules: `research/rsi_phase8_plan.md`, committed before any network was evaluated on these worlds (`32aeaac`), applied unchanged by `experiments/rsi/p8_report.py`.
Raw output: `results/rsi/p8/report.txt` and `report.json` (rules, absolute errors, learning curves); `oracle_q.txt`; `absolute_check.txt`; `tests.txt`.
Evaluations: `results/rsi/p8/eval/` (12 files), `train_classes/` (3), `oracle_q/` (3); references `results/rsi/p8/refs.pt`.

## 1. What ran

Trained Q7, Q7r, N7 and untrained Q7 at seeds 0, 1, 2, each under three conditions, on a fourth independent world set (`cross-rep8`), N = 300 streams per class. 16 jobs, 0 failed. Harness validity tests all pass, including exact reproduction of the stored Phase 7 results by the normal condition and of the earlier Q-only diagnostic by the entry condition.

| Condition | Bank during the 48-task history | On entering the held-out family | Inside the held-out family |
|---|---|---|---|
| normal | active | carried | active |
| entry | active | reset once | active |
| off | reset at every task | reset | reset at every task |

n_t counts target-family tasks of 5 examples each. Each seed is judged separately; a claim holds in a condition only if it holds on all three.

## 2. Verdicts under the pre-registered ladder

| Condition | Verdict | Claim 1: S1 classes (need 3 of 4) | Claim 1: B1 | A1 (absolute, examples 1–3) | Claim 2 | Claim 3 |
|---|---|---|---|---|---|---|
| **normal** | rung 4: not met | 2 / 2 / 2 | fail ×3 | fail ×3 | fail / pass / pass | fail ×3 (T3) |
| **entry** | **rung 2** | 3 / 3 / 3 | **pass ×3** | fail ×3 | **pass ×3** | fail / pass / pass (T3 on seed 0) |
| **off** | **rung 2** | 3 / 3 / 3 | **pass ×3** | fail ×3 | fail ×3 | fail / pass / fail (T3) |

Rung 2 reads, as fixed in advance: "a larger gain from experience than the conventional learner's, but not lower error on first contact."

**Claim 1 passes for the first time in this project**, on all three seeds, on worlds never used before, in both conditions where the bank is not carried into the new family. It had failed in every earlier test (pilot, replication, Claim 3 worlds) and fails again here in the normal condition.

**A1 fails everywhere**, as predicted before the run. No condition reaches rung 1.

The predictions recorded before the run held: *entry* passed S1 on 3 of 4 classes (not quad), passed B1, failed A1 by 0.05–0.06 (predicted 0.03–0.05), and passed T3 on two of three seeds (predicted to pass).

### Claim 1 and A1 at first contact (n_t = 0, probe examples 1–3), seeds 0 / 1 / 2

| | normal | entry | off |
|---|---|---|---|
| Δ, effect of the same-world history | −0.069 / −0.064 / −0.073 | −0.120 / −0.115 / −0.127 | −0.113 / −0.111 / −0.121 |
| quad | −0.070 / −0.050 / −0.061 (n.s.) | −0.029 / −0.041 / −0.035 (n.s.) | −0.031 / −0.044 / −0.036 (n.s.) |
| bump | −0.180 / −0.149 / −0.159 * | −0.197 / −0.184 / −0.199 * | −0.186 / −0.177 / −0.192 * |
| abs | +0.046 / +0.001 / +0.011 (n.s.) | −0.086 / −0.073 / −0.098 * | −0.074 / −0.064 / −0.084 * |
| sine-two | −0.071 / −0.060 / −0.083 * | −0.168 / −0.163 / −0.177 * | −0.162 / −0.158 / −0.172 * |
| B1: gain minus AGOP's gain (need ≥ +0.02) | +0.015 / +0.010 / +0.018 | +0.065 / +0.061 / +0.073 | +0.059 / +0.056 / +0.066 |
| A1: error minus AGOP's, same history (need < 0) | +0.111 / +0.098 / +0.111 | +0.061 / +0.047 / +0.057 | +0.067 / +0.051 / +0.063 |

Every interval is in `report.txt`. "*" marks a class meeting S1's criterion; "n.s." an interval that includes zero.

## 3. The bank's contribution (the question this phase was for)

Pre-registered paired comparisons, trained Q7, first contact, primary measure the whole curve (examples 1–10).

| Comparison | Seeds 0 / 1 / 2, examples 1–10 | Examples 1–3 | Verdict (fixed threshold ±0.02) |
|---|---|---|---|
| **H-carry:** normal − entry (the cost of carrying the bank into the unseen family) | +0.021 [+0.010, +0.034] / +0.028 [+0.021, +0.037] / +0.026 [+0.016, +0.037] | +0.051 / +0.051 / +0.054 | **carrying the bank harms** |
| **H-build:** off − entry (the cost of building Q without the bank) | +0.008 [+0.005, +0.012] / +0.008 [+0.003, +0.012] / +0.006 [+0.001, +0.011] | +0.007 / +0.005 / +0.006 | **no material contribution** |

**Answer: the bank does not materially contribute to constructing Q.** A Q written over 48 tasks with the bank never active is as good as one written with it, to within 0.006–0.008. The difference is statistically detectable (the intervals exclude zero) and below the pre-registered threshold of 0.02 by a factor of three. Subspace capture of the written content is 0.989 with the bank and 0.985 without.

Both written Qs are close to an oracle Q built from the true subspace: within 0.004–0.009 on examples 1–3 and 0.027–0.029 on examples 1–10 for *entry*; 0.011–0.016 and 0.034–0.036 for *off* (`oracle_q.txt`).

**What the bank is for** (no rule; averages of the three seeds, examples 1–3):

| After this many tasks of the new family | Bank kept inside the family (entry) | Bank off | Cost of having no bank |
|---|---|---|---|
| 0 | 0.666 | 0.672 | +0.006 |
| 4 (20 examples) | 0.550 | 0.668 | +0.118 |
| 12 (60 examples) | 0.446 | 0.662 | +0.216 |

With the bank off, error barely moves as family experience accumulates. So the bank is what accumulates knowledge of a family across its tasks, and that is why Claim 2 passes in *entry* and fails in *off*. The same holds on families the lifetime already knows (training classes as targets): bank-off costs nothing at first contact (−0.02) and +0.11 to +0.14 after 4 and 12 tasks of the family.

On those known families, carrying the bank into a newly entered family helps the two linear classes and hurts or does nothing for the nonlinear ones (Δ at first contact, normal / entry, seed 1: line −0.284 / −0.209, plane −0.334 / −0.218, tree +0.010 / −0.125, sine +0.012 / −0.203). This matches Phase 6: the bank's carried weight covariance transfers linear structure and interferes elsewhere.

## 4. Absolute error at first contact (no rule; averages of the three seeds)

| Learner, at first contact with an unseen family | Examples 1–3 | Examples 1–10 |
|---|---|---|
| Oracle (true subspace given) | 0.531 | 0.330 |
| AGOP, 48 same-world tasks | 0.611 | 0.456 |
| Fresh GP, no experience | 0.666 | 0.522 |
| N7 (no Q), no experience | 0.671 | 0.553 |
| **Q7, 48 same-world tasks, entry** | **0.666** | **0.426** |
| **Q7, 48 same-world tasks, off** | **0.672** | **0.433** |
| Q7, 48 same-world tasks, normal | 0.718 | 0.451 |
| Q7, no experience | 0.787 | 0.633 |
| Q7, 48 different-world tasks, entry | 0.804 | 0.696 |
| Untrained Q7, 48 same-world tasks, entry | 0.762 | 0.619 |

Two readings of this table matter more than any single rule:

- **Over ten examples the mechanism is good in absolute terms.** Q7 with the bank not carried is 0.08–0.11 below a fresh GP and 0.11–0.14 below N7 with no experience on every seed, and below AGOP with the same history by 0.01–0.04 (the interval excludes zero on three of the six seed-by-condition cells, which is why Claim 3 passes on some seeds and not others).
- **Over the first three examples, 48 tasks of experience only bring Q7 back to where an inexperienced learner starts.** Q7 with no experience is 0.11–0.13 worse than a fresh GP. Its gain from experience (0.11–0.13) is twice AGOP's (0.054) and almost exactly repays that deficit: experienced Q7 minus fresh GP is +0.006 / −0.008 / +0.002 (*entry*), all intervals including zero (`absolute_check.txt`). That is the whole reason A1 fails.

The learning curves for every condition are in `report.txt`. Seed 1, same-world history, error after probe example 1, 2, 3, 5, 10: *entry* 0.761, 0.641, 0.572, 0.388, 0.197; *off* 0.761, 0.646, 0.580, 0.399, 0.207; *normal* 0.833, 0.706, 0.587, 0.410, 0.214; AGOP 0.701, 0.597, 0.536, 0.449, 0.304; oracle 0.648, 0.525, 0.419, 0.299, 0.171. Q7 crosses below AGOP at the fourth example.

## 5. What this establishes, and what it does not

**Established** (three seeds, fresh independent worlds, rules fixed before the run):
- When the bank is not carried into an unseen family, the same-world history written into Q makes the network better on its first three examples of that family on 3 of 4 classes, and by more than a conventional online learner gains from the same history (Claim 1).
- The harmed class (abs) is no longer harmed. One class (quad) shows no reliable effect on examples 1–3 in any condition, though it shows the largest effect over ten.
- The bank is not needed to build Q. It is needed to accumulate knowledge within a family. Carrying it into a new family harms.
- The Phase 7 results in the normal condition replicate on a fourth world set (Claim 1 fails; Claim 3 fails at T3).

**Not established:**
- **The project goal on the registered standard.** The plan required rung 1 in the *off* condition for a result to speak to the goal statement. *off* reaches rung 2. On first contact the network with experience is not better than the conventional learner in absolute error, and over three examples it is no better than a learner with no experience at all.
- **A self-contained system that passes both Claim 1 and Claim 2.** *entry* passes both, but it resets the bank because the experimenter knows the family is new. *off* needs no such knowledge and passes Claim 1, but loses Claim 2.
- **Recursive self-improvement.** The form of the Q update is hand-designed, there is one level of self-modification, the bank switch is imposed by the experimenter, and held-out families share the training worlds' structure.

**One departure from a prediction to note:** in the normal condition, Claim 2 failed on seed 0 at n_t = 4 on these worlds (2 of 4 classes; it passed on the earlier world set). Claim 2 in the normal condition is therefore replicated on seeds 1 and 2 across two world sets and on seed 0 on one of two.

## 6. Where the remaining gap is (observations only; nothing below has been run)

Two separate things stand between this result and rung 1, and the data point at each:

1. **The starting learner.** With no experience, trained Q7 is 0.11–0.13 worse than a fresh GP or N7 on the first three examples. A1 fails by 0.05–0.07. If Q7's starting learner were as good as N7's, the same gain from Q would put it below AGOP. Training produced this cost; it is not a property of Q (an oracle Q on the same weights is also 0.13 above the oracle GP on examples 1–3).
2. **Knowing when to drop the bank.** The streams mark the start of every new family. A uniform rule that resets the bank at every marked family start would need no knowledge of novelty, would keep the bank inside each family, and, given H-build, should lose nothing in building Q. It was not one of the three approved conditions and has not been run.

Either would be a change to the system or its lifetime procedure, and the first needs training. Both need approval.
