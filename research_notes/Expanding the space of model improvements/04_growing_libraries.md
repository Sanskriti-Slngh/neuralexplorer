# 04. Systems that grow a library of their own abstractions, and whether it helped

> **Incomplete.** The review was stopped by a safety filter. Only the DreamCoder section exists. The search for systems that already grow a library of learning improvements has no recorded result, so novelty is open.

Written 2026-12-30. Extends note 11 (Sec. 3.2) and note 03 (Secs. 4 and 5), which already cover DreamCoder's headline result, LILO's unnamed-library failure, Stitch's purpose and the Seed agent's main ablations. Those are not repeated unless needed. Literature only; nothing was run.

**Marks.** [M] measured in the source. [C] claimed by its authors. [I] my inference. [U] not verified against the primary text. † = 2026 paper with no replication I know of. "p" = PDF page. I read the sections cited, not every appendix.

## 2. Symbolic library learners

### 2.1 DreamCoder in depth ([2006.08381](https://arxiv.org/abs/2006.08381); [PLDI 2021 version](https://www.neurosymbolic.org/papers/EllisWNSMHCST21.pdf); [supplement](https://www.cs.cornell.edu/~ellisk/documents/dreamcoder_with_supplement.pdf))

**Language.** Polymorphically typed lambda calculus with conditionals, higher-order functions and new function definitions (arXiv text, p5). Types restrict which component can fill which hole during search (Alg. 2, supp. p44).

**Objective.** A joint score over library D, weights θ, and up to 5 programs per task: prior(D, θ) times, for each task, the sum over kept programs of P[task | program] P[program | D, θ] (PLDI Eq. 3). Three steps raise it in turn:

| Phase | What changes | Details |
|---|---|---|
| Wake | Programs | Search a random minibatch of tasks, most probable programs first, until a timeout |
| Abstraction sleep | Library and weights | See below |
| Dream sleep | Recognition network | Trained on a 50/50 mix of replays (solved tasks) and fantasies (programs sampled from the library) (arXiv p8). It learns to output the single *best* program, which breaks ties among equivalent ones |

**Admission rule (Eq. 4; supp. Alg. 4, p46).**
- Score = log P[D] + likelihood of the *refactored* programs − number of weights. The library prior is exp(−λ × total size of its functions), λ = 1 or 1.5 (supp. p61). So a function must save more description length than it costs to define, plus an AIC penalty of one per entry.
- Refactoring considers rewrites up to 3 inverse-beta steps away, stored compactly in version spaces. This finds shared structure that is not visible in the text of the programs.
- Greedy: add the best candidate, rewrite all programs, repeat until no candidate raises the score.
- Stitch's authors report that DreamCoder also drops abstractions useful in only one task "to avoid overfitting" ([2211.16605](https://arxiv.org/abs/2211.16605), Sec. 6, p18). **So a minimum of two distinct tasks is part of the practical rule.**

**Removal.** No explicit age- or usage-based pruning that I found. Alg. 4 starts from "every primitive in" the current programs, so an entry no kept program uses is not carried forward [I, from the pseudocode].

**Scale and cost [M].**

| Domain | Tasks | Timeout per task, CPUs (supp. p61) |
|---|---|---|
| Lists | 218, half for training; about 20 routines learned (arXiv p9) | 12 min, 64 |
| Text editing | 128 training, 108 test | 12 min, 64 |
| LOGO / towers | 160 / 107, half for training | 1 h, 96 / 64 |
| Physical laws | 60, no held-out set | 4 h, 64 |
| Recursion from 1959 Lisp | **20**, no held-out set | 4 h, 64; about five days in all |

About 10 to 20 cycles. The plain enumeration baseline tries up to 400 million programs per task (p13). **Checking a program is nearly free. This is the biggest difference from our setting [I].**

**Ablations [M].**
- No library, no recognition network, and a "Memorize" baseline that stores whole solutions, with and without the network. DreamCoder solves at least as many held-out tasks as the best alternative in each domain (PLDI Sec. 5). Curves are figures; I give no numbers for Memorize.
- Its predecessor EC2 has no such refactoring. On the 20 recursion tasks EC2 built 14 less generic functions against DreamCoder's 11 and could not solve the harder tasks (PLDI p13). On physics the gap is small: mean 84.3% against 81.1% (best runs 93.3% and 86.6%), with 5 and 3 runs.
- The recognition network was *not used* on the 20-task problem: it "is of little use" with "less than two dozen problems" (PLDI p13). **Direct precedent for our sample size.**

**Limits.** Learns one domain at a time; a cross-domain library is named as future work (arXiv p17). The authors say noise and uncertainty remain a key challenge (p16). Needs some tasks solvable at the start, a weakness ShapeCoder's authors point out ([2305.05661](https://arxiv.org/abs/2305.05661), Sec. 1).

