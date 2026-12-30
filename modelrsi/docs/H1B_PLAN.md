# H1b plan: which kinds of improvement are available?

Status: **for review.** Nothing is built or run. Starts only after H1 has been reported and this plan approved.

## Question
With no generator involved, how much do weight learning, harness learning and their combination improve a system that must learn a new
concept? Do the gains add up or replace each other, and does the answer differ by kind of problem?

## Systems

| System | Learns by | Answers with |
|---|---|---|
| **Base** | Nothing | Plain prompt |
| **W** | H1's learner at H1's chosen learning rate | Plain prompt |
| **H** | Storing arrived worked examples | Prompt with k retrieved examples |
| **WH** | Both | Prompt with k retrieved examples, on trained weights |

Controls and additions:
- **H placebo**: retrieved examples come from a different concept of the same kind. Separates learning from formatting help.
- **W placebo**: LoRA trained on solutions shuffled between problems.
- **Voting**: Base with several samples, matched to the compute of the most expensive system. This is the search control the paper lacked.
- **Process additions**: arithmetic checking in a step loop, added to H and to WH. Reported apart from memory, because it cannot
  supply the hidden rule.

Rules: only examples that have already arrived can be retrieved. The question being answered never appears in its own prompt. No tool may
run the hidden rule or the invented library.

## Design
- Same budget shape as H1: 64 examples in 4 chunks, 24 updates, 24 iid and 24 ood instances, scored after each chunk.
- All systems see the same concepts, example order and test instances, so comparisons are paired by concept.
- Concepts come from unused seeds of the `train` split. `selection` and `evaluation` stay sealed.
- **Tuning on separate concepts:** k in {4, 8, 16}, retrieval at random or by similarity, and for WH whether training prompts also
  contain retrieved examples. Every system gets the same number of tuning configurations or fewer, and the count is reported.
- Retention: streams of 7 concepts for W, H and WH. H should forget little, but its store grows, so prompt cost and retrieval
  errors between concepts are measured.

## Outcomes and criteria (to be frozen before the first run)
Primary measure: AULC averaged over iid and ood. Also reported: accuracy before experience (M1a), gain from experience (M1b), final
accuracy, retention, adaptation seconds, and inference seconds per answer.

| | Finding | Requirement |
|---|---|---|
| B1 | Weight learning works | W beats Base **and** W placebo |
| B2 | Harness learning works | H beats Base **and** H placebo |
| B3 | Combining helps | WH beats **both** W and H |
| B4 | Stack or substitute | Sign of (WH - W) - (H - Base), with its confidence interval |
| B5 | Choice of lever could matter | The best system differs between kinds of problem, confirmed on the second half of the concepts after being chosen on the first |

Each uses a paired 95% bootstrap interval over concepts. A result that is not significant is reported as "not demonstrated under these
conditions". B5 matters most for H2: if one system is best everywhere, choosing a lever has little value here.

Weights are paid for once and prompts on every answer, so accuracy against total compute is shown for 10, 100 and 1,000 answers per
concept.

## Size and cost
One *concept run* is one system learning and being tested on one concept.

| Part | Lean | Full |
|---|---|---|
| Tuning (8 configurations) | 7 concepts: 56 | 14 concepts: 112 |
| Main comparison (4 systems) | 28 concepts: 112 | 56 concepts: 224 |
| Placebos (2) | 14 concepts: 28 | 28 concepts: 56 |
| Process additions (2) | 14 concepts: 28 | 28 concepts: 56 |
| Voting | 28 | 56 |
| Retention streams (3 systems) | 2 seeds: 42 | 3 seeds: 63 |
| **Total concept runs** | **294** | **567** |
| Smallest gain detectable at 80% power, if the SD of differences is 0.15 | 0.07 | 0.05 |

| Seconds per concept run (scenarios, **not measured**) | Lean | Full |
|---|---|---|
| 30 | 2.5 h | 4.7 h |
| 60 | 4.9 h | 9.5 h |
| 120 | 9.8 h | 18.9 h |

H1's timing replaces these scenarios. Runs without weight updates are probably cheaper and WH is probably dearer, because
retrieved examples lengthen every prompt. **Recommendation: lean first**, extending to full only for contrasts whose interval is still
inconclusive. The extension rule is fixed in advance, and the final interval allows for the two looks.

## Milestones

| | Deliverable | GPU | Done when |
|---|---|---|---|
| B-M1 | Learner returns typed state updates; runner applies and meters them | About 1 minute | Tiny-model test and one real concept reproduce H1's losses exactly |
| B-M2 | Example store, retrieval, placebos, voting | None (tiny model) | Tests: no future examples, no self-retrieval, no cross-concept leak except in the placebo |
| B-M3 | Step loop with arithmetic checking | None (tiny model) | With checking disabled, output equals ordinary generation |
| B-M4 | Timing of each system on one concept, final budget, frozen preregistration | 4 to 8 concept runs | **Review stop** |
| B-M5 | Tuning, then main comparison | Per table | Raw records and ledger pushed |
| B-M6 | Report: B1-B5, cost curves, measured noise for H3 | None | **Review stop** |

## Risks
- A 1.7B model may use retrieved examples poorly. H1's in-context stage gives an early sign.
- Retrieval may already solve some kinds almost perfectly, leaving no room for WH. Per-kind ceilings are reported.
- 16 retrieved examples add roughly 1,000 to 3,000 prompt tokens. Memory use on this 16 GB machine is checked in B-M4.
