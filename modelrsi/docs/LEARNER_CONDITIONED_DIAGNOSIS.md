# Learner-conditioned diagnosis: design of the first experiment

2026-12-30. Approved by the user for **Stage 0 only** ([preregistration](../../results/modelrsi/lcd/stage0/PREREG.md)). Stage 1 needs a separate approval.

## 0. Place in the larger project

**Learner-conditioned discovery is the objective. Diagnosis is one capability of the generator, not its purpose.** The eventual generator keeps all five modification capabilities (weights, memory, execution, learning procedure, itself), composable
mechanisms, a growing library of its own discoveries, independent verification and recursive self-modification.

**A failed criterion here is not evidence that this architecture cannot work.** It says that these signals, on this test bed, did not meet the bar. If the look-alike pairs fail, the environment is not redesigned for them; the generator and the diagnostic question are
then considered separately.

## 1. Question

**Does learner-specific behavioural and internal information allow a system to distinguish different underlying causes that produce similar observable failures?**

- **Success:** the added signals improve identification of the cause and, more importantly, prediction of the intervention that actually works, on mechanisms never seen in training.
- **Failure:** the signals cannot distinguish the causes. Then we do not build the larger discovery architecture on the assumption that they can.

Why this comes first: on our earlier planted faults the ordinary report already sufficed. A simple classifier named the fault from it in 84% of cases, though Qwen could not ([results, sections 1 and 6](../../results/modelrsi/h2/diagnosis/REPORT.md)). Richer
signals can only prove themselves where reports look alike and causes differ.

## 2. Five arms

| Arm | Report | Behaviour signals | Internal signals | Learner's hypotheses |
|---|---|---|---|---|
| Report-only | ✓ | | | |
| A | ✓ | ✓ | | |
| B | ✓ | ✓ | ✓ | |
| C1 | ✓ | ✓ | | ✓ |
| C2 | ✓ | ✓ | ✓ | ✓ |

- **Same trained reader in every arm:** same model type, training procedure, tuning rule and training learners. It is retrained for each arm's inputs.
- **Qwen's earlier result is a historical reference,** not a baseline.
- **No arm sees the learner's settings.** In the last experiment the settings alone gave every fault away.

## 3. Signals (proposal: 8 predefined numbers per block)

Fixed before any data is seen, so a block cannot win by being larger.

| Block | Content |
|---|---|
| Behaviour | Loss on old and on new examples; its change since the concept was learned; gradient size; agreement between old and new gradients (direction); share of the update that raises old loss; kind of error |
| Internal | How far hidden states on old examples moved since the concept was learned; whether old and new concepts are still separable in them; the same at an early, middle and late layer |
| Learner's hypotheses | The learner's probability of agreeing with 8 fixed statements about itself, averaged over several wordings |

- All signals use diagnosis problems. The outcomes in section 5 use other problems, which no signal or reader sees.
- Nothing may use the hidden rule. Our earlier probe compared right and wrong rules, so it can check *that a planted cause is real*, but cannot be a signal.
- Attention patterns are left out for now: hardest to interpret, no clear prediction.

## 4. Matched and mismatched controls

For every added block, its values are replaced by those of an **unrelated learner**: same stream and stage, similar report, different mechanism.

| Control | How | Question |
|---|---|---|
| Mismatched in training and test | Reader is trained and tested on foreign signals | Does merely having more input help? |
| Mismatched at test only | Reader trained on true signals gets foreign ones | Does it use this learner's information? |
| Hypotheses from the untrained base model (C1, C2) | Same evidence, other author | Does the learner know anything special about itself? |

In B, only the internal block is swapped; in C2, internal signals and hypotheses are swapped separately.

## 5. Mechanisms and interventions (proposal)

Four interventions, each the expected remedy for two different mechanisms. **The expectation is not the answer key.** Every intervention is applied to every learner and measured.

| Expected remedy | Mechanism 1 | Mechanism 2 |
|---|---|---|
| **Rehearse old examples** | Old concept *lost*: long training without replay | Old concept *corrupted*: replay contained wrong solutions |
| **Help while answering** (worked example, calculator) | Old concept *overridden*: kept, but the newest one takes over | Rule known, *arithmetic slips* |
| **Stronger training on the new concept** | Steps *too small* | Replay *crowds out* new learning |
| **No change** | *Healthy* | *Looks weak but at its limit*: hard concept, nothing available helps |

**Look-alikes** (similar report, different remedy), produced by adjusting how strongly each cause is applied:
- lost / overridden
- corrupted / overridden
- steps too small / at its limit
- crowded out / arithmetic slips

- **Measured outcome:** from the learner's saved state, apply the intervention for a short fixed period. Utility is the mean of familiar performance and retention. Transfer is left out, because v2 is not validated for it.
- **Best intervention:** highest measured utility. Within .03, the cheaper one wins, so "no change" wins ties.

## 6. Reader and test

- **Reader (proposal):** a regularised linear model that predicts the gain of each intervention and recommends the best, or "no change" if no predicted gain exceeds .02. A larger one would memorise about 60 learners.
- **Whole mechanisms are held out.** Train on seven, test on the eighth, in turn. Tuning happens inside the seven. The held-out one has a sibling in training with the same remedy and a different cause, and a look-alike with a *different* remedy. Matching by appearance therefore fails.
- **A held-out cause cannot be named,** since the reader has never met it. So identification is measured in two ways: naming known causes on new streams, and telling whether two look-alike learners have the same or different causes when one is of an unseen kind.

| Measure | Role |
|---|---|
| **Lost utility: best intervention minus the recommended one, held-out mechanisms** | **Primary** |
| Same or different cause, look-alike pairs | Secondary, needed for success |
| False alarms: a change recommended where none helps | Secondary, needed for success |
| Naming known causes on new streams | Descriptive |

**Criteria (proposal, to be fixed in a preregistration):**

| | Pass |
|---|---|
| P1 | A loses less utility than report-only by .03 or more on average, and does better on at least 7 of 8 held-out mechanisms (sign test p = .035) |
| P2 | The same against A with mismatched signals |
| P3 | A separates look-alike pairs better than report-only, and gives no more false alarms |
| Then | B against A and against mismatched B; only then C1 and C2 |

- **If P1 or P2 fails for A,** B is still tested once, because internal signals may help where behaviour does not. For that, B must beat report-only and mismatched B at p < .025; 8 of 8 gives .004, 7 of 8 is not enough.
- **If neither passes:** the generator is not built on the assumption that these signals identify causes. That is a failed criterion, not proof that the architecture cannot work.
- **The mechanism is the unit, so there are only eight.** If A is truly better on 90% of mechanisms, 7 of 8 is reached in 81% of studies; at 80%, in 50%. A near miss is inconclusive, but still not permission to proceed.

## 7. Order and cost

**Stage 0: are the pairs real?** Four mechanisms (lost, overridden, too small, at its limit), three streams each. No reader. Continue only if all hold:
1. Reports of look-alikes are alike: scores within .10, and a report-only rule cannot separate them.
2. The causes are real: the older probe finds the rule kept in "overridden" and gone in "lost".
3. **Their best interventions differ.** Rehearsal may well repair both; then the pair is useless and must be redesigned.
4. The learner's answers about itself vary more between mechanisms than between wordings. Otherwise C1 and C2 cannot be tested with this learner.

**Stage 1: all eight mechanisms, all arms.** The arms share the same learners, so extra arms cost almost no GPU time.

| | Learners | Build and score, 170 s each | Signals and four outcomes, about 210 s each | GPU time |
|---|---|---|---|---|
| Stage 0, incl. 8 trial learners to match reports | 20 | 3,400 s | 12 x 210 = 2,520 s | **1.6 h** |
| Stage 1, 8 mechanisms x 8 learners, 12 reused | 52 | 8,840 s | 10,920 s | **5.5 h** |
| Total | 72 | | | **7.1 h; with 25% reserve 8.9 h** |

- 170 s is the middle of the measured range (135 to 200 s; single cases reached 361 s).
- 210 s is an **estimate**: 30 s for signals and 45 s per outcome (12 updates at .8 to .9 s, about 64 answers at 2 ms per token, loading). No gradient or hidden-state logging has been timed. Stage 0 measures it.
- The reader is trained on the CPU.

## 8. Reused and missing

- **Reused:** learner, evaluator and cache, ledger, launch gate, separate data pools. Outcomes are scored by the evaluator on problems that neither signals nor reader see. The generator, verifier decisions and v1/v2 stay untouched.
- **To be built after approval:** gradient and hidden-state logging, wrong-solution replay, continuing from a saved state, the reader.
- Existing saved learners cannot replace new ones: they contain planted *settings* faults, not look-alike pairs.

## 9. Main risks

| Risk | Safeguard |
|---|---|
| One remedy fixes everything | Stage 0, point 3 |
| Reports cannot be matched | Stage 0, point 1; then no experiment |
| The reader recognises how a cause was planted, not the cause | Unseen mechanisms; several strengths of each cause |
| Two mechanisms per remedy is thin | Result covers these eight only; more mechanisms before any general claim |
| Signals work here but not for natural failures | Not tested. A pass allows the next step, not the claim |

A pass shows better **diagnosis**. It does not show discovery of new mechanisms, and says nothing about recursion. Whether others already do this has not been checked.

## 10. Decisions

2026-12-30, user: mechanisms and interventions kept; .03 utility and 7 of 8 kept for Stage 1; Stage 0 approved with a hard cap of 2 GPU-hours; Stage 1 not approved. Several equally good interventions are kept as such.
