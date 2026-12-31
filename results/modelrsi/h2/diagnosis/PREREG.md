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
