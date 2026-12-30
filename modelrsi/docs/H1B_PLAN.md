# H1b plan: which kinds of improvement are available?

Status: **lean version approved 2026-12-30; not started.** The binding design, criteria and interaction labels are in the
[preregistration](../../results/modelrsi/h1b/PREREG.md). This file covers engineering and cost. H1b starts after H1 is reported and the final
estimate is approved.

## Question
With no generator involved, how much do weight learning, memory and process checking improve a system that must learn a new concept? Do
they complement, replace, disturb or unlock each other? What does each cost to run and to verify?

## Size and cost
**294 runs**, of which 112 train and 182 only answer questions. An extension, if a contrast is inconclusive, adds at most 224.

Hours = (112 x training seconds + 294 x answering seconds) / 3600, using one concept's full curve for each. Neither has been measured. If a
run averaged 30, 60 or 120 seconds, the total would be 2.5, 4.9 or 9.8 hours. Memory cells have longer prompts, so their answering time is
measured separately before the estimate is final.

Adapters saved at each point of the curve take about 1.5 GB for the process cells, kept locally.

## Milestones

| | Deliverable | GPU | Done when |
|---|---|---|---|
| B-M1 | Learner returns typed state updates; runner applies and meters them | About 1 minute | Tiny-model test and one real concept reproduce H1's losses exactly |
| B-M2 | Example store, retrieval, placebos, voting | None (tiny model) | Tests: no future examples, no self-retrieval, no cross-concept leak except in the placebo |
| B-M3 | Step loop with arithmetic checking | None (tiny model) | With checking disabled, output equals ordinary generation |
| B-M4 | Timing of each system on one concept, final budget, preregistration frozen | 4 to 8 runs | Within the approved estimate; otherwise **review stop** |
| B-M5 | Tuning, then main comparison | Per table | Raw records and ledger pushed |
| B-M6 | Report: B1-B4, interaction labels, cost to run and to verify, measured noise for H3 | None | **Review stop** |

## Risks
- A 1.7B model may use retrieved examples poorly. H1's in-context stage gives an early sign.
- Retrieval may already solve some kinds almost perfectly, which would make complementary changes look like substitutes. The
  preregistration has two checks for this.
- 16 retrieved examples add roughly 1,000 to 3,000 prompt tokens. Memory use on this 16 GB machine is checked in B-M4.
