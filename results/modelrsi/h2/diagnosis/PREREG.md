# Can Qwen3-1.7B diagnose? (written before any proposal was generated, 2026-12-30)

**Question.** Given a report on a learner with one planted fault, does Qwen choose the right kind of change, and does it do so because of the report?

**Faults.** Two per category; everything else is healthy (half of each batch replayed, 64 examples kept, calculator on).

| Category | Faults |
|---|---|
| Weights | Learning rate 1e-4; plain SGD in place of Adam |
| Memory | No replay; nothing kept to replay |
| Execution | Answers cut at 64 tokens; no arithmetic check |
| Learning procedure | Batches of 2; replayed examples weighted 0.1 |

Each learner runs on the same 4 diagnosis streams of 3 concepts (environment v2). Qwen is not told that a fault was planted, how many there are, or what a healthy value is. It sees current values and
options for 22 settings, listed in random order (the same orders for every fault).

**Three reports:** *scores* (five measurements), *signals* (adds loss, cut-off answers, false arithmetic, forgetting), *full* (adds two tests: calculator, longer answers). For each fault and report: 4
versions of the report, 6 replies each.

**Primary: full report.** The unit is the fault, not the reply.

| | Criterion | Pass |
|---|---|---|
| G0 | The faults do harm | At least 6 of 8 lower utility by .03 or more, in at least 3 of 4 streams. Others are left out of G1 and G2 |
| **G1** | **The choice depends on the report** | Right category more often than when reports are swapped between faults; permutation test over faults, p < .05 |
| G2 | Better than random | Right category at least .10 above a random proposer |
| G3 | Usable | At least 80% of replies are legal proposals |

G1 is the key test. A model that always answers "learning rate" is right for some faults, but scores exactly the same with swapped reports.

**Secondary, descriptive.** Right setting; exact fix; *scores* and *signals* against *full*; what is chosen most often.

**Limits known in advance.**
- With 6 to 8 faults only a strong effect can reach p < .05. A miss of G1 with a positive difference is *inconclusive*, not proof of inability.
- Several faults can be repaired by a change in another category (for example, more replay against a low replay weight). Those answers count as wrong here. Whether they help is measured in the main experiment.
- "Full" includes the result of two tests that are also menu options, so it partly hands over the answer for the two execution faults. Results are shown per fault.

**If G1 or G3 fails:** the main experiment does not start with this proposer. Options go to the user: a larger proposal model, a clearer report, or category-by-category testing.

**Cap:** 6,000 GPU-seconds.

---
**Amendment 1 (2026-12-30, before any learner was run or any proposal made).** By the user's decision this is a **stand-alone component experiment**. It does not continue the v2 validation, which
[failed](../../env_v2/difficulty/REPORT.md) and stays failed.
- It uses v2 as it is, all 7 kinds. It asks whether Qwen reads a report correctly, which does not require a validated environment. Results say nothing about whether v2 is suitable for judging transfer.
- Known from that check: unseen problems are near zero in 5 of 7 kinds, so transfer adds little to utility here. G0 measures whether each fault does harm on v2 regardless.
- Criteria, faults, reports and analysis are unchanged. The verdict is recorded once and cannot be rewritten (`mrsi/gate.py`).
- Whatever the result, no further experiment starts automatically.

---
**Amendment 2 (2026-12-30, 62 of 108 measurements done, before any Qwen response existed).** Approved by the user.
- **Cap: 8,000 GPU-seconds instead of 6,000.** The first run stopped at 5,952 s. The original estimate was too low. The time Qwen needs to answer is now charged to the same ledger.
- **No training.** Saved measurements and trained learners are reused. The script stops if any step would train.
- **Unchanged:** faults, reports, prompts, number of replies, hypotheses G0-G3, pass criteria and analysis. They alone decide the verdict, which is recorded before anything below is run.
- Seen before this amendment: scores of the learners. Not seen: any Qwen output.

**Exploratory questions, asked by the user. Descriptive, no pass criteria, cannot change the verdict.** Scoring rules are fixed here and in `modelrsi/scripts/h2_explore.py`, committed before any response.

| Question | How it is answered |
|---|---|
| Cause or symptom? | The `weakness` text of every reply is coded by fixed word lists: names the planted cause; names only a symptom; neither. For "answers cut off" and "no arithmetic check" the report itself states the cause, so they are shown apart |
| Does more information help? | Right category, right setting, exact fix, cause named, and appropriateness across the three reports, per fault |
| Are proposals technically appropriate? | Every (fault, option) pair is graded in advance: A repairs the fault; B could plausibly reduce the damage; C no clear effect; D likely harmful. Compared with a random proposer |
| Knowledge or surface pattern? | (1) How often the weakness copies four or more words in a row from the report. (2) Whether the choice depends on the position in the menu. (3) Three extra question sets, inference only: *report only* (a faulty learner's report with healthy settings shown), *settings only* (the healthy report with the faulty setting shown), and *told the cause* (one plain sentence naming the fault, no report). If Qwen fixes the fault when told the cause but not from the report, it lacks diagnosis and not remedies. If it fixes it from the settings alone, it recognises unusual values and does not read the report |
| Example replies | For each fault, the most frequent reply with a grade A choice and the most frequent one without |

**Known limits.** Qwen answers with thinking switched off, in at most 160 tokens, with a short `weakness` field. That field is the only visible reasoning and may not reflect how the choice was made. Grades A-D are our judgement, not measured effects.

**Note to Amendment 2 (2026-12-30, still before any Qwen response).** The first attempt to ask Qwen stopped with a programming error before a reply was generated: the sampling option had the wrong name for the installed library. Only that name was changed, and it was tested on prompts unrelated to this experiment.
