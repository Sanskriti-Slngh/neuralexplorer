# Can a generator grow its own space of model improvements?

2026-12-30. Research only: nothing here is built, and no architecture is chosen. Second report; the first is [How RSI systems acquire improvement knowledge](How%20RSI%20systems%20acquire%20improvement%20knowledge.md).
Marks: [M] measured in the source, [C] claimed by its authors, [I] our inference, † 2026 preprint with no known replication.

> **Known gap.** The literature search for question 2 was stopped by a safety filter while its note was being written, without a stated reason. Section 3 rests on earlier, broader notes. **We have not established whether a 2026 system already grows its own
> set of typed building blocks for training algorithms.** Novelty statements below exclude that point.

## 1. Short answer

1. **A menu cannot be outgrown, only searched better.** To test expansion, the generator needs a language in which new changes can be written.
2. **Our five categories can be kept.** The learner already runs through five replaceable hooks. Today's settings would become named programs in a small typed language, one part per category [I].
3. **The leading candidate for a test is a small typed language that can store and reuse its own compositions.** Its main advantage is that "could the old generator have written this?" can be answered by enumeration. With free code that question has only a budget-relative answer.
4. **"New" will mean new relative to a named library.** Never new to the world, and never "not in Qwen's training data".
5. **The research claim is narrower than a month ago.** Trained improvers that beat their earlier selves have been published. The controlled demonstration is what seems open: several generations, unseen *kinds* of problem, equal budget, and reach measured apart from search.
6. **The first decisive test costs no learner training.** Withhold known mechanisms, then measure how often each architecture can produce them.

## 2. Where foundational knowledge comes from (question 1)

| Source | Example | What it gives | What it does not |
|---|---|---|---|
| Nothing: empty programs | [AutoML-Zero](https://arxiv.org/abs/2003.03384) | Rediscovered backpropagation in a restricted setting [M] | Nothing carries over to the next problem; cost is huge |
| Records of past trials | [OptFormer](https://arxiv.org/abs/2205.13320), [FSBO](https://arxiv.org/abs/2101.07667) | A faster start on unseen problems [M] | Stays inside a fixed space |
| Pretrained language model | [FunSearch](https://www.nature.com/articles/s41586-023-06924-6), [AlphaEvolve](https://arxiv.org/abs/2506.13131), [HyperAgents](https://arxiv.org/abs/2603.19461) | Broad known techniques | Frozen: experience does not improve it |
| Training on measured outcomes | [MLExpert](https://arxiv.org/abs/2610.22344)†, [EFT](https://arxiv.org/abs/2606.29082), [LM2LM](https://arxiv.org/abs/2610.23344)† | Better proposals on held-out problems [M] | Later generations rarely compared; needs many outcomes |
| Compressing own solutions | [DreamCoder](https://arxiv.org/abs/2006.08381) | Reusable parts; more held-out tasks solved [M] | Shown on small synthetic programs, one library per domain |

**Our own result adds one point.** Qwen3-1.7B does not bring usable diagnostic skill: 27% right category against 26% by chance, with stock answers and symptoms for causes ([diagnosis report](../results/modelrsi/h2/diagnosis/REPORT.md)). Told the cause in one sentence, it finds the right setting in 56% of cases, so the gap is mainly diagnosis. In our setting, foundational knowledge
must come from outcomes, from a stored library, or from a larger model. It cannot be assumed.

## 3. How systems represent possible changes (question 2, incomplete)

| System | What a change is | Fixed by people | Does the space grow? |
|---|---|---|---|
| AutoML-Zero | An instruction inserted, removed or altered in a program with three parts: set up, predict, learn | 65 basic operations, memory layout, tasks | No |
| FunSearch | New code for one function | Program skeleton, evaluator | No; code is already open |
| AlphaEvolve | Edits to whole code files; its own prompts co-evolve | Evaluator, problem formulation | Not reported |
| HyperAgents | Any file, including its own improver | Evaluator, tasks, base model, budget | Open from the start, so growth is undefined |
| Learned optimizers | Weights of a small network that outputs updates | Inputs, architecture, training tasks | No |
| DreamCoder | A typed program; frequent parts become new building blocks | Starting operations, types | **Yes** |
| [Seed agent](https://arxiv.org/abs/2612.12330)† | Rules in a language with two part-families withheld; can invent parts | Grammar | **Yes**, in a synthetic task |
| [OPTScientist](https://arxiv.org/abs/2607.20486)† | Optimizers in one typed language, known ones included | Language | Not checked |

**Lessons for our scale [I].**
- **Very fine operations are out of reach.** AutoML-Zero evaluated 2,000 to 10,000 programs per second per core [M]. We evaluate about 30 learners per hour. Building blocks must be larger, and most candidates must be rejected without training.
- **Duplicates dominate.** In evolved reinforcement-learning losses, about 70% of proposals matched an earlier program in function ([2101.03958](https://arxiv.org/abs/2101.03958)) [M]. A behaviour check before training is essential.
- **A larger language can hurt.** In one Seed agent run, more building blocks diluted the search (20.5 to 18.6 tasks per world) [M].

## 4. Five categories with composable building blocks (question 3)

**Yes, in principle.** This is a design sketch, not a proposal to build.

| Category | Possible building blocks | Today's settings become | Something not on the menu |
|---|---|---|---|
| Weights | Scale, add, running average, divide by norm, sign, schedule | Adam, SGD, momentum, clipping, decay | Step size that depends on the loss of replayed examples |
| Memory | Keep, score (loss, age, concept, similarity), choose top or sample, mix | Uniform, by-concept and hardest replay; retrieval | Replay only concepts whose loss has risen again |
| Execution | Generate, check, repeat until, vote, add feedback | Calculator, retries, voting | Vote only when a check fails |
| Learning procedure | Order, weight, branch on a measurement, split into phases | Loss weighting, ordering | Practise first, then rehearse until old loss recovers |
| Generator | Propose, filter, rank, compare, store, name a composition | Drafts, history, exploration rule | Reject drafts that behave like earlier ones |

Rules that would keep it safe and testable:
- Programs are data in a typed language. No Python from the generator.
- **Every current setting must be reproduced exactly** by a program in the language. This gives the reference library and a strong regression test.
- Limits on program size, state and running time, all charged to the ledger.
- Memory and learning procedure share the same objects (example sets, scores, weights). A mechanism may therefore span categories, which the current "one edit, one category" rule forbids. This needs a decision.

**What people still fix:** the building blocks, types, hooks and size limits. The honest claim is growth *within* a fixed language, in what can be reached at a given budget. It is not unlimited growth.

## 5. Telling a new mechanism from a disguised old one (question 4)

No published procedure separates all four confounds for learning algorithms. The note proposes a battery [I]:

| Confound | Test | How it can be fooled |
|---|---|---|
| Different code, same function | Run both on identical states and compare behaviour step by step | Triggers that fire only late |
| Parameter change | Tune the nearest known methods with the same number of trials; can one imitate it? | Too little tuning creates false novelty |
| Memorised | Ask the same model without a report, and with a shuffled one | Memory not triggered by our prompts |
| Recombination | Remove parts one by one; build the best combination of known parts | How the parts are cut |

- **Tuning is the best-documented trap.** A different AdamW learning rate alone gave up to a 2x speedup ([2509.02046](https://arxiv.org/abs/2509.02046)) [M]. PPO did as well without its headline mechanism ([2005.12729](https://arxiv.org/abs/2005.12729)) [M].
- **With building blocks, everything is a recombination by construction.** So novelty is judged against a library of *mechanisms*.
- **Expect few truly new ideas.** One study rated none of 3,222 runs "Original" ([Heuresis](https://arxiv.org/abs/2606.25198)†) [M]. Useful recombination is a respectable result and should be reported as that.
- The full battery costs about 176 learner runs per candidate (estimate). Only one or two finalists can get it.
- Novelty should be measured, not rewarded: noise and needless complexity also look novel.

## 6. Showing that later generators discover better (question 5)

| Claim | Comparison |
|---|---|
| Transfer | Trained against untrained generator, on unseen kinds |
| **Recursion** | Learning from the *current* generator's experience against the same training on the *first* generator's experience |
| Expansion | Share of proposals that reach a mechanism the first generator could not, at 1x, 10x and 100x budget |

Further arms: memory only, shuffled outcomes, extra search with the first generator, a well-informed start, random proposals. Always restart from the same learners, or shrinking room looks like a weaker generator.

**Closest work.**
- [R3](https://arxiv.org/abs/2612.35479)†: on an unseen control problem, generation 4 scored .3892 against .0689 [M]. Only three controllers; generation 0 submitted one valid patch of nine. In a separate test of writing a successor, a random edit gave about 40% of the gain [I].
- [MedicalRSI](https://arxiv.org/abs/2611.26806)†: a trained improver of scaffolds adds 6.5 to 17.6 points over its untrained self [M].
- [ErrorBook-RSI](https://arxiv.org/abs/2612.16674)†: after a format repair at the start, HyperAgents' advantage fell from 55.8 to 5.6 points [M].

**Size [I].** The primary contrast alone needs about 480 learner runs to detect .10 utility; a full study needs a few thousand (roughly 85 GPU-hours). At least 12 unseen kinds are needed. Kinds are the sample size, not instances.

## 7. What can be reused

| Part | Where | Verdict |
|---|---|---|
| Independent verifier, own process, two ports | [verifier.py](../modelrsi/mrsi/verify/verifier.py#L373) | Reuse. Signed gains, no-harm margin and certificates do not depend on how an edit is written |
| Statistics | [stats.py](../modelrsi/mrsi/verify/stats.py) | Reuse |
| Event log and rollback | [store.py](../modelrsi/mrsi/verify/store.py) | Reuse. Versions are plain data, so programs fit |
| Compute ledger, launch gates | [ledger.py](../modelrsi/mrsi/ledger.py), [gate.py](../modelrsi/mrsi/gate.py) | Reuse |
| Operator registry | [spec.py:101](../modelrsi/mrsi/verify/spec.py#L101) | Reuse, extend. Operators can already be added at run time, with checks for repeatability and category |
| Settings schema | [spec.py:55](../modelrsi/mrsi/verify/spec.py#L55) | **Change.** The list of legal settings is fixed; programs need a type checker |
| Learner hooks | [learner.py](../modelrsi/mrsi/learner.py), [system.py](../modelrsi/mrsi/system.py) | Reuse the hooks. The `if` branches become library programs |
| Evaluator and cache | [evaluate.py](../modelrsi/mrsi/evaluate.py) | Reuse. **Two changes:** cost counts tokens only, so work inside a program would be free; and the learner shares a process with the tests, acceptable for a restricted language but **not for free code** |
| Generator, loop, imp@k | [generator.py](../modelrsi/mrsi/generator.py), [improve.py](../modelrsi/mrsi/improve.py) | Loop and imp@k: reuse. Menu, prompt and parser: replace; keep as the menu arm |
| Generator edits in the verifier | [verifier.py:126](../modelrsi/mrsi/verify/verifier.py#L126) | **Missing.** Refused until a generator-level test exists |
| Diagnosis data | [results](../results/modelrsi/h2/diagnosis) | Reuse as a noise estimate and for swapped-report tests |
| Environment v2 | [difficulty report](../results/modelrsi/env_v2/difficulty/REPORT.md) | **Not validated.** Five of seven kinds are near zero on unseen structure, so transfer claims need a repaired version |

## 8. Possible architectures

Two choices are independent: how changes are **written**, and how the generator **learns**.

| | A. Larger menu | B. Typed building blocks | C. B, plus own library | D. Free code from a pretrained model |
|---|---|---|---|---|
| Can it leave its starting space? | No | No, but the space is large | Strictly no; in practice reaches deeper programs | Cannot be defined; code expresses everything |
| Proof of expansion | None needed | By enumeration | By enumeration, plus hit rate at fixed budget | Hit rate at fixed budget only |
| Source of ideas | People | People, search | Search, own past solutions | Pretraining |
| Main risk | Nothing to discover | Useful programs too rare for our budget | Library fits past problems and dilutes search | Recall mistaken for discovery; unsafe next to tests |
| Fit with a 1.7B model | Poor so far (section 2) | Proposer need not be a language model | Same | Probably poor [I] |
| Changes to our code | None | Moderate | Moderate, plus library | Large: separate learner process |
| Overlap with prior work | High | High for optimizers (OPTScientist, AutoML-Zero) | DreamCoder, Seed agent; for model learning **unknown** | High (AlphaEvolve, HyperAgents, R3) |

How the generator learns, for any of these:

| | Evidence | Limit |
|---|---|---|
| 0. Not at all, search only | Often competitive ([Simple Baselines](https://arxiv.org/abs/2602.16805)) | The control to beat |
| 1. Stored solutions | Helps within a problem | Storage, not skill |
| 2. Library of parts | Beat stored whole solutions in DreamCoder [M] | Small programs |
| 3. Trained on outcomes | The only one with transfer in model improvement [M] | A few hundred real outcomes were *worse* than none in one setup (LM2LM) [M] |

**Reading [I].**
- A stays as the control. D is the strongest source of ideas but the weakest test of our question, and the one most crowded with prior work.
- **B against C is the informative contrast:** same language, same budget, and only the ability to build on own discoveries differs.
- Training on outcomes (3) comes later. We can afford tens of outcomes, not thousands.
- No option here solves two problems: people choose the building blocks, and we do not yet have a dozen distinct kinds of problem.

## 9. The smallest experiment that separates them

**Stage 0. Reach test. No learner training.** Withhold 6 to 8 known mechanisms (such as replay, balancing by concept, step-size decay, retry on failure) from the menu and the library. For each architecture and budget (1x, 10x, 100x), count how often it produces a program
that *behaves* like the withheld one on fixed probes.

| Result | Conclusion |
|---|---|
| B reaches almost everything at 1x | The language gives the answers away; no expansion to measure |
| B reaches nothing at 100x | Blocks too small for us; the idea fails at this scale |
| C beats B on *unseen* mechanisms, and beats stored whole solutions | Building on own discoveries expands practical reach |
| C equals B | The library adds nothing |
| D produces them without any report | Recall, not discovery |

- C may learn its library only from other mechanisms than those tested. Include a version of C whose library comes from *shuffled* solutions.
- **This shows what can be produced, not what is worth choosing.** It needs CPU search, plus a few GPU-hours at most if Qwen supplies D's samples (3,000 samples; our measured speed was about half a second per short reply).
- Stage 0 also checks the novelty battery: rewrites and retuned versions of known methods must *not* be called new.

**Stage 1. Only if C beats B, and only with approval.** Do the reached programs improve real learners on unseen kinds?

| Step | Learner runs |
|---|---|
| Qualify 8 kinds: a human fix must work, and the usual fix must not | 32 |
| Collect experience on other kinds | 40 |
| B, C and C with a shuffled library: 8 kinds x 4 proposals | 96 |
| **Total** | **168, about 5.5 hours** at the measured 116 s per run; 8.5 hours at 3 minutes |

- Power for a gain of .10 is .69 to .88; for .05 only .29 to .39. Two of its inputs are guesses, so a flat result would be inconclusive.
- It tests one step of transfer. **It cannot show recursion**, which needs the frozen-collector arm over several generations.
- Prerequisites: enough distinct kinds of problem, and an environment that passes its checks.

## 10. Decisions for you

1. Is growth *within* a fixed typed language the claim you want, or must the building blocks themselves be open?
2. May one mechanism span several categories?
3. Is "new relative to our library, known to the world" acceptable as a first demonstration? Withholding replay is the obvious case.
4. How should the question 2 gap be closed before any novelty claim?

## 11. Confidence and limits

- High: menus cannot show expansion; tuning must be controlled; a frozen-collector arm is needed.
- Moderate: B against C is the best first contrast; building blocks should be mid-sized. The second point rests on speed arithmetic and not on the blocked review.
- About 88% (judgement): no published work combines a trained generator, three or more generations, unseen kinds, equal budget and a measure of new kinds. Google Scholar and OpenReview were not searched.
- Many 2026 papers were read in targeted passages only, and no paper's code was rerun.

Notes: [functional novelty](../research_notes/Expanding%20the%20space%20of%20model%20improvements/02_functional_novelty.md), [showing generators improve](../research_notes/Expanding%20the%20space%20of%20model%20improvements/03_showing_generators_improve.md); there is no note 01.
