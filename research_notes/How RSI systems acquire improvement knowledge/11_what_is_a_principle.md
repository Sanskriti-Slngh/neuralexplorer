# What it would mean to have learned a principle, and whether diversity of solutions matters more than number of tasks

**Marks.** [M] measured in the source. [C] claimed or interpreted by its authors. [I] my inference. Quotes are verbatim from the extracted text; "p" is the PDF page. † = 2026 paper; I verified that it exists, not that it has been replicated. I read the sections cited, not every appendix. This file proposes no architecture, experiment plan or system.

## 1. Takeaways

1. **No single test shows that a system holds a principle** [I]. Papers that looked behind good scores often found something narrower: local statistics, task-specific heuristics, or a fix without a diagnosis. The claim gets stronger as different shortcuts are ruled out.
2. **"Principle" has at least four separable parts in this literature** [I]: it extends to new cases (scope), it gives the right answer when conditions are changed or reversed (condition), it predicts what an intervention will do (cause), and the system actually uses it (use). Systems pass one part and fail another.
3. **H2 as worded is not supported: no study shows that distinct solutions matter more than number of tasks in general.** A narrower statement fits the evidence better [I]: *the number of examples of one kind buys transfer within that kind; covering several kinds is needed for transfer across kinds; adding more of one kind does not replace a missing kind.*
4. **The evidence for that narrower statement is synthetic and small-scale.** The two nearest manipulations are string rewriting (Zhang et al.) and a grid world (Banyan). I found no study that varies distinct useful *model improvements* and number of tasks separately.
5. **Diversity also has costs and nulls.** In Banyan very high diversity slowed later learning; in few-shot image classification extra diversity did not help; in maths fine-tuning more distinct questions beat more solutions per question.

## 2. Working distinctions [I]

These are my labels, built from the tests below. They are for discussion.

| What the system may have | What it does well | Where it should break |
|---|---|---|
| Preference among options | Picks what usually worked | When the usual winner is wrong for this target |
| Memorised association | Picks what worked for targets that look like this one | When surface features stay the same and the cause changes, or the reverse |
| Conditional rule | Uses the relevant condition on unseen targets | When the condition's effect is reversed or must be combined in a new way |
| Causal principle | Predicts the result of an intervention, including one never tried, and tells a cause from a symptom | Outside the mechanism's true range |

The rows overlap in behaviour. A large enough set of associations can imitate a rule on any finite test, which is what the arithmetic result in 3.6 looks like.

## 3. Part A: how knowledge has been defined and tested

### 3.1 New combinations of known parts

**SCAN: Lake and Baroni, 2017/2018** ([1711.00350](https://arxiv.org/abs/1711.00350))
- Definition [C]: "the algebraic capacity to understand and produce a potentially infinite number of novel combinations from known components" (Sec. 1, p1).
- Test: train on some commands, test on held-out ones, with splits of rising difficulty.
- Result [M]: on a random split "The top-performing network for this experiment achieved 99.8% correct on the test set" (Exp. 1, p3). On longer sequences, "The best result (20.8% on average, again over 5 runs)" (Exp. 2, p4). For a verb seen only alone, "The best performance was 1.2% accuracy" (Exp. 3, p6).
- Rules out: recall of whole items and interpolation between near neighbours. Does not rule out: a data gap instead of a missing ability (see Patel in 4.1).

**Meta-learning for compositionality (MLC): Lake and Baroni, Nature 2023** ([10.1038/s41586-023-06668-3](https://www.nature.com/articles/s41586-023-06668-3))
- Test: each training episode uses a new random grammar, so word meanings cannot be memorised; weights are frozen at test.
- Result [M]: "On SCAN, MLC solves three systematic generalization splits with an error rate of 0.22% or lower" (Machine learning benchmarks). Without meta-learning, "basic seq2seq has error rates at least seven times as high across the benchmarks" (same).
- Limit [M]: it fails on longer outputs and new structures, "with error rates at 100%" (same).
- Reading [I]: an ordinary network can be trained to have the skill, but the skill covers the kind of novelty it was trained on. This is counter-evidence to "networks cannot", and also to "one trained skill generalises to every kind of novelty".

**Composition equivalence: Pruthi et al., NeurIPS 2026†** ([2611.13498](https://arxiv.org/abs/2611.13498))
- Result [C, from their experiments]: the success of models trained only on final outputs "results primarily from exploiting composition equivalences—different sequences of modules that reduce to identical end-to-end functions" (abstract, p1).
- Rules out: calling a combination "new" when its overall effect was already seen. **Direct lesson [I]: two improvements with different names may be the same intervention.**

### 3.2 Reusable abstractions and libraries

**DreamCoder: Ellis et al., 2020** ([2006.08381](https://arxiv.org/abs/2006.08381))
- Definition: a principle is a named program part, added to a library because it shortens the programs for many tasks [I, from their method].
- Test: held-out tasks, with abstraction or the neural guide removed, and with a variant that only memorises solutions.
- Result [M]: "Across domains, our model always solves the most held-out tasks" (p13), and in the two creative domains "no alternative model ever solves more than 60% of held-out tasks while DreamCoder learns to solve nearly 100% of them" (p13). "deeper libraries correlate well with solving more tasks (r = 0.79)" (p13) is a correlation, not a manipulation.
- Rules out: reuse of stored whole solutions. Does not rule out: dependence on hand-chosen primitives and on held-out tasks from the same domains.

**LILO: Grand et al., ICLR 2024** ([2310.19791](https://arxiv.org/abs/2310.19791))
- Test worth noting: "we freeze the final library" and then search "with no language guidance for a fixed time budget" (Sec. 4, p6), so any gain comes from the library and not from the model that built it.
- Counter-evidence [M]: giving an LLM a compressed but unnamed library "did not help—and in some cases, significantly hurt—downstream synthesis performance" (Sec. 4, p8), with solve-rate changes of "−30.60 (REGEX), −2.91 (CLEVR), and −11.11 (LOGO)" (p8). Adding names and descriptions brought back 9.73 and 2.27 points on the first two and none on the third (p8).
- Reading [I]: **a correct abstraction that the user of it cannot interpret is not usable knowledge.** Holding and using come apart.

**Stitch: Bowers et al., POPL 2023** ([2211.16605](https://arxiv.org/abs/2211.16605)) scores library quality "as measured by compressivity" (abstract, p1) and checks compression on held-out programs to separate useful parts from "abstractions that overfit to the existing solutions" (p21). It shows that shared structure exists, not that anyone solves more tasks with it [I].

### 3.3 Cause, and choosing experiments

**Causal reasoning from meta-RL: Dasgupta et al., 2019** ([1901.08162](https://arxiv.org/abs/1901.08162))
- Definition: predicting values after an outside intervention, not only correlations.
- Test: small causal graphs. "all graphs in the test set had never been seen (and no equivalent graphs had been seen) during training" (Sec. 3, p3). Baseline: the best possible agent that knows only correlations.
- Result [M]: the agent beat that baseline, "earns significantly more reward (p = 6×10−5" (Sec. 4.1, p5), and "only when the intervened node has parents" (p5), which is exactly where cause and correlation differ. Choosing its own observations beat random choice (p5). With hidden confounders, access to interventions helped (p = 10^-5, p6).
- Rules out: correlation-only strategies, even perfect ones, and graph memorisation. Does not rule out: a skill specific to five-node linear graphs. Graph size and form never changed.

**Deep Adaptive Design (DAD): Foster et al., ICML 2021** ([2103.02438](https://arxiv.org/abs/2103.02438))
- Definition: a policy that maps past results to the next experiment, trained to maximise information about hidden parameters.
- Result [M]: lower-bound information gain on source finding: "Random 8.303 ± 0.043", "Fixed 8.838 ± 0.039" and "DAD 10.926 ± 0.036" (Table 1, p7). The learned policy "initially explores in a spiral pattern" (p7), then samples near a detected signal.
- Does not show [I]: knowledge beyond the model it was given. The method "requires the likelihood model to be explicit" (Sec. 7, p9), so it learns how to ask, inside a known family.

**Treating the Symptom, Missing the Cause: Gogleva et al., NeurIPS 2026†** ([2611.04473](https://arxiv.org/abs/2611.04473))
- Test: simulated gene networks with one hidden fault. The agent must name the fault *before* it repairs the system. A repair can work downstream of the fault, so the two scores can separate.
- Result [M]: "Claude Opus 4.6 rescues all 20 organisms but correctly diagnoses only 55%; Sonnet 4.6 likewise achieves perfect rescue but only 35% diagnosis" (Sec. 3, p3). The intervals are wide (0.550±0.239, Table 2, p13).
- Where it breaks [M]: agents ran discriminating experiments 24.1% of the time against 19.2% by chance (Sec. 4.3, p5). 91% of sessions met decisive evidence, "yet diagnosis accuracy in those sessions is only 0.30" (Fig. 5, p5). Given each cause's predicted outcome, accuracy on the log was 0.88–1.00; when models had to derive those predictions, "accuracy falls to 0.51–0.74" (Sec. 4.5, p8).
- Correlate, not cause [C]: testing the true cause in both directions went with 0.71 accuracy against 0.04 for one direction (Table 1, p6); "The association does not establish why this pattern predicts success." (p7).
- Rules out: crediting a successful fix as understanding. **This is the closest published analogue to diagnosing a faulty learner [I].**

**Causal Discovery Bench: Liu et al., 2026 preprint†** ([2611.09934](https://arxiv.org/abs/2611.09934))
- Result [M/C]: of the errors the authors could attribute, "94.4% of attributed errors in the linear setting (84.5% in the nonlinear setting)" fell on experiment design, not later inference (abstract, p1). With good controlled data a mid-tier model found the structure "in 14 of 15 sandboxes" (p2); with the same amount of poorly controlled data, 9.
- Tension with Gogleva et al.: one paper locates the failure in design, the other in using evidence already collected. The tasks and scoring differ, so I would not pick one [I].

### 3.4 Matched controls that remove the rule or reverse it

**Structured versus null task distributions: Kumar et al., ICLR 2021** ([2010.02317](https://arxiv.org/abs/2010.02317))
- Test: boards generated by simple rules, plus a control set "with the same statistical complexity as this structured task distribution but without the explicit rule-based structure" (abstract, p1).
- Result [M]: "Humans do better at the compositional task than the null (p<0.0001), while agents do better at null (p<0.0001)" (Fig. 5, p7).
- Conclusion [C]: "simply doing well at meta-test on a tasks in a distribution of structured environments does not necessarily indicate meta-learning of that structure" (Sec. 1, p2).
- Rules out: held-out success earned through local statistics. Limits: one small recurrent agent, a match on measured statistics only, and humans arrived with prior knowledge.

**Counterfactual tasks: Wu et al., 2023/2024** ([2307.02477](https://arxiv.org/abs/2307.02477))
- Test: the same task under changed conditions, such as addition in base 9, plus a separate check that the model understood the changed condition.
- Result [M]: "above-random counterfactual performance for most tasks, indicating some degree of task generalizability", but it "consistently and substantially degrades relative to the performance on the default settings" (Sec. 1, p2).
- Rules out: ability tied to the usual setting, and (through the check) misread instructions. Does not rule out: that the changed task is simply harder. The authors chose bases to limit this (p4).

### 3.5 Rules stated in words

**Phenomenal Yet Puzzling: Qiu et al., ICLR 2024** ([2310.08559](https://arxiv.org/abs/2310.08559))
- Test: ask for the rule, then apply it once with an exact interpreter and once with the model itself.
- Result [M]: on MiniSCAN, task accuracy was 85.0 with the interpreter and 0.0 when GPT-4 applied its own rules (Fig. 3, p6). Swapping familiar words for made-up ones cut task accuracy from 85.0 to 72.0 (Fig. 4b, p7).
- Conclusion [C]: models "are proposing hypotheses without being able to actually apply the rules" (abstract, p1).
- Related: in Hypothesis Search ([2309.05660](https://arxiv.org/abs/2309.05660)), writing hypotheses and testing them as programs raised a 100-task ARC subset from 17% to 30% (abstract, p1). "GPT-4 only generates correct hypotheses for 49 tasks" (p5), so proposing was itself a bottleneck there [I].

**Performance versus competence: Beger et al., 2025, revised 2026** ([2510.02125](https://arxiv.org/abs/2510.02125))
- Test: people grade the stated rule separately from the answer: right for the intended reason, right for another reason, or wrong.
- Result [M]: with text inputs, o3 matched human accuracy, but "~27% of its correct outputs are based on correct-unintended or incorrect rules" (p7), against "~7% of humans’ correct outputs" (p7). With images the reverse held: intended rules were more frequent than correct answers, "40.0% versus 29.2% for o3" (p7).
- Rules out: right answer, wrong reason. Limits: human judgement, and "it is not guaranteed that a model’s natural-language rule for a given task is a faithful reflection of how the task was solved" (p5); they checked rule–output agreement at over 90%.

**Connecting the Dots: Treutlein et al., 2024** ([2406.14546](https://arxiv.org/abs/2406.14546))
- Positive evidence [M/C]: a model fine-tuned only on input–output pairs "can output a definition of f, compose f with other operations, and compute inverses" (Sec. 1, p2), with no definitions in the training data.
- Limit [C]: "we also show that it is unreliable, particularly for smaller LLMs learning complex structures" (abstract, p1). The functions were simple and probably familiar from pretraining [I], so this shows recognising a rule more than inventing one.

### 3.6 Looking inside: distilled equations and mechanisms

**Symbolic models from deep learning: Cranmer et al., NeurIPS 2020** ([2006.11287](https://arxiv.org/abs/2006.11287))
- Test: fit short equations to parts of a trained network, then compare equation and network outside the training range.
- Result [M]: on dark-matter data the network's error rose from 0.0634 to 0.142 outside the training range. The equation "achieves 0.0811 on the training set, but 0.0892 on the out-of-distribution data" (Sec. 4.3, p9). Known force laws were also recovered.
- Rules out: a fit that holds only where it was trained. Does not show that the *network* held the law. The simplicity comes partly from the designed network and the equation search [I]: without a size constraint, messages did not strongly match forces (p6-7).

**Learned optimizers as equations: Zheng et al., ICLR 2022** ([2203.06578](https://arxiv.org/abs/2203.06578)), **and reverse engineering: Maheswaranathan et al., 2020/2021** ([2011.02159](https://arxiv.org/abs/2011.02159))
- Result [M]: distilled equations came close to the original learned optimizers on another problem for the better variants (loss 0.08 to 0.09 for the best) and worse for others (0.23 to 0.33) (Table 3, p8). Fit quality for an optimizer family ranged from R2 of 0.25 to 0.94 (Table 7, p16).
- Maheswaranathan et al. [M/C]: optimizers trained from scratch "have learned interpretable behavior, including: momentum, gradient clipping, learning rate schedules, and learning rate adaptation" (abstract).
- Reading [I]: **the only cases here where learned knowledge about improving models was read out as rules.** The rules found were mostly already known, for one kind of change (the weight update).

**Inductive bias probe: Vafa et al., ICML 2025** ([2507.06952](https://arxiv.org/abs/2507.06952))
- Test: adapt a trained model to many tiny new datasets that all obey the true law, and see whether it extends them as the law would.
- Result [M]: a model that predicted orbits well gave a force law that differed for each data sample: "The model recovers different equations for each sample, never recovering the true law." (Table 1, p7). An oracle given the true state recovered it (p7).
- Conclusion [C]: "models behave as if they develop task-specific heuristics that fail to generalize" (abstract, p1).
- Rules out: excellent prediction as evidence of a law. Limits: needs a known true law. One model family was trained for the physics case; I did not check their LLM appendix.
- Related: Vafa et al. 2024 ([2406.03689](https://arxiv.org/abs/2406.03689)). A route-finding model trained on shortest paths gave 99% valid routes, but 0.08 when 10% of steps were detours. A model trained on random walks still gave 1.00 (Table 3 region, p9). Same city, more varied coverage, better internal map: training coverage was manipulated here, though not as "number of tasks" [I].

**Bag of heuristics: Nikankin et al., ICLR 2025** ([2410.21272](https://arxiv.org/abs/2410.21272))
- Test: find the neurons that drive arithmetic, classify what each responds to, and switch them off.
- Result [M]: 91% of the top neurons were classified as simple heuristics (p6). Removing a heuristic's neurons cut addition accuracy to 0.56 on related prompts and 0.86 on unrelated ones (Fig. 7, p7).
- Conclusion [C]: "LLMs perform arithmetic using neither robust algorithms nor memorization; rather, they rely on a “bag of heuristics”" (abstract, p1).
- Rules out: assuming that a system is either memorising or running an algorithm. Limit [C]: heuristic types were human-defined (p10).

### 3.7 Pattern across Part A [I]

- Where performance and competence were measured separately, they often came apart, in **both** directions (Beger, images; Qiu, proposing without applying).
- Positive cases exist and should not be ignored: MLC, Dasgupta, Cranmer, Treutlein, DreamCoder. Most concern a narrow, known family of rules, which is also what makes the test possible.
- Many tests need the true rule to be known. For model improvement it usually is not, except in constructed problems.

## 4. Part B: number of tasks versus diversity of required solutions

### 4.1 Studies

"Manipulated" means set by the experimenters.

| Study | What was varied | Manipulated? | Effect | What it says about H2 [I] |
|---|---|---|---|---|
| [Raventós et al., 2023](https://arxiv.org/abs/2306.15063) | Number of distinct regression tasks | Yes | Sharp change between 2^14 and 2^15 tasks: below it, more data per task pulled the model toward the training tasks; above it, toward the general solution | Count matters, within one kind of solution |
| [He et al., 2024](https://arxiv.org/abs/2406.02550) | Number of modular-arithmetic tasks | Yes | Out-of-distribution success "only emerges with a large enough number of pre-training tasks" (p6); fades in deeper models without early stopping | Same |
| [Patel et al., 2022](https://arxiv.org/abs/2203.07402) | Number of distinct verbs in SCAN, at the same or smaller data size | Yes | "reaches near-perfect score after a certain point" (p2), on the split where the original models failed | **Looks like support for H2 but is not.** The new verbs "have the same semantics and follow the same grammar rules" (p2): many cases of one rule |
| [Zhang et al., 2024](https://arxiv.org/abs/2402.10891), Sec. 4.1 | Number of rewrite rules, at 10^6 examples | Yes | Under 300 rules: never generalised. 1,000 or more: always (p2) | Count of rules beats examples per rule |
| Same paper, Sec. 4.3 | Number of *kinds* of rule | Yes | One kind, or two of them mixed: accuracy on unrestricted rules "is always zero" (p3). Three kinds mixed: it generalised (p3) | **Best direct support for the narrower statement** |
| Same paper, Table 1 | Variety of word counts, at fixed number of rules | Yes | 1,000 rules: 0.94 mixed against 0.28–0.71 for a single count; 500 rules: 0.62 against 0.00–0.07; 200 rules: 0.00 either way (p5) | Variety and number are both needed |
| [Banyan: Seth et al., 2026†](https://arxiv.org/abs/2606.00880) | Maps, objects and task structure, separately | Yes | All three raised transfer to a new set. Only structure improved later performance on the old set (Figs. 2-3, p6) | **Nearest to H2's own contrast**, see 4.2 |
| [AdA: DeepMind, 2023](https://arxiv.org/abs/2301.07608), Sec. 3.5, App. E.3 | Pool size (200M or 25B tasks); separately, simple or complex worlds at about equal task count | Yes, with a confound | Bigger pool helped. With simple worlds, raising model size past 42M parameters began to hurt (p50) | Task count did not replace complexity; the two arms had different teachers |
| [Schug et al., ICLR 2024](https://arxiv.org/abs/2312.15001) | Whether training tasks covered and linked all modules | Yes | Good transfer "only when the task support is compositional" (Fig. 3, p7). In theory a number of tasks "linear in the number of modules suffices" (p5) | Coverage first; then few tasks are enough |
| [Tripuraneni et al., 2020](https://arxiv.org/abs/2006.11650) | Theory | n/a | A diversity term ν scales the benefit of all the training data | Formal version: count helps only if tasks span the needed directions |
| [Kumar, Deleu and Bengio, 2022](https://arxiv.org/abs/2201.11775) | Diversity of few-shot image tasks | Yes | Extra diversity "does not significantly boost performance" (p2) | **Against** "more diversity is better" |
| [OpenMathInstruct-2, 2024](https://arxiv.org/abs/2410.01560) | Distinct questions, 1K to 6.5K, at 256K pairs | Yes | "drop of more than 10 points" at 1K (p7) | **Against** H2 if a question is a task and a solution an intervention |
| [Yuan et al., 2023](https://arxiv.org/abs/2308.01825) | Distinct solution paths per question | Yes | About 5 to 6 points for 7B and 13B models, none for 33B (p6). Removing duplicate paths gave similar or better results (p6) | Mild support, but paths that only reorder steps count as distinct, and test problems come from the same benchmark |
| [Reasoning Path Divergence, 2025](https://arxiv.org/abs/2510.26122) | Solutions per problem, at 300 samples | Yes | "At pass@1, the two methods perform similarly" (p8); +2.80 points at pass@16; best at 3 solutions, then falling (p9) | Mixed: a trade-off between depth and breadth |

Notes on the table:
- Raventós: the extracted text reads "between 214 and 215" because superscripts were lost; I read these as powers of two ([2306.15063](https://arxiv.org/abs/2306.15063)).
- Kumar, Deleu and Bengio: the abstract's claim is broader than the data. Repeating **one** task throughout was clearly worse on Omniglot (MAML 85.46 ± 0.59 against 98.38 ± 0.17, p24). "Diversity" there means spread of image classes, not different solutions.
- Reasoning Path Divergence: transfer to a new domain was not the question.

### 4.2 Banyan in detail

This is the closest match to H2 because the authors separate changes that keep the solution from changes that alter it.
- Changing objects "preserves the solution structure but changes which objects ground it" (Sec. 3, p4). Changing the tree of sub-goals "changes the optimal subgoal policy" (p4).
- Result [M]: raising any of the three reduced the drop when tasks changed (p5). "varying topology count|T|leads to markedly better backward transfer across both PPO and PQN" (Sec. 4.1, p6), while maps and objects had no visible effect on it.
- Explanation [C]: "every topology requires its own progression order, so spanning the family requires learning a richer set of knowledge" (p6). This was not tested separately.
- Cost [M]: over ten task sets, final success on the last set fell from 0.94 at a diversity setting of 16 to 0.81 at 256 (Sec. 4.2, p7).
- What is missing [I]: no test compares equal numbers of same-solution and new-solution tasks with statistics; results are mostly curves. The number of kinds and the number of tasks rise together on the structure axis.

### 4.3 In model improvement itself

- [Evolution Fine-Tuning†](https://arxiv.org/abs/2606.29082) varied the number of training tasks (15, 187, 355) and "improves Finch’s held-out performance by 14.1% on average" (introduction). The figure shows three evaluation tasks. I found no statement that total training data, or the variety of solution types, was held constant, so it cannot separate tasks, data and distinct interventions [I].
- For the project's own single-direction result, see the main report. It fits "one kind is not enough", but only one kind was available, so number of kinds was not manipulated [I].

### 4.4 Verdict on H2

| Statement | Status [I] |
|---|---|
| "Distinct useful interventions matter more than number of tasks", in general | **Not established.** No factorial test found; one maths study points the other way |
| Within one kind of solution, more distinct cases bring transfer, often past a threshold | Supported by four manipulated studies in synthetic tasks (Raventós, He, Patel, Zhang) |
| More cases of one kind do not replace a missing kind | Supported by Zhang Sec. 4.3 and Schug, and consistent with theory (Tripuraneni). Synthetic only |
| More diversity is always better | Contradicted (Banyan, Kumar et al., Path Divergence) |
| Any of this holds for generators that improve models | Untested, as far as I found |

**A definition problem comes first** [I]. "Distinct" meant six different things above: new instance, new surface form, new rule kind, new solution structure, new solution path, or spread of features. H2 is testable only after "distinct" is fixed by *effect*, for example two interventions that help different targets, and not by name.

## 5. Part C: menu of candidate operational tests

This is for discussion. It is not a design, and the order is not a ranking. "Shows" means "would support, if passed".

| # | Test | What it would show | What it could not rule out | Source |
|---|---|---|---|---|
| 1 | **New combinations of known parts**, checking that the combined effect was not already seen | Reuse of parts, beyond recall | Skill limited to that kind of novelty | [SCAN](https://arxiv.org/abs/1711.00350), [Pruthi](https://arxiv.org/abs/2611.13498) |
| 2 | **Matched null problems**: same statistics, underlying rule removed | The rule, not its statistical side effects, drives success | Statistics nobody thought to match | [Kumar 2021](https://arxiv.org/abs/2010.02317) |
| 3 | **Changed or reversed condition**, plus a check that the change was understood | Response to the condition, not to the usual setting | The changed case being harder in itself | [Wu](https://arxiv.org/abs/2307.02477) |
| 4 | **Cases where the best correlational choice is wrong**, compared with the best correlational baseline | More than association, however good | Causal skill confined to one small family | [Dasgupta](https://arxiv.org/abs/1901.08162) |
| 5 | **Diagnosis scored before and apart from repair** | Cause identified, not only symptom fixed | Guessing among few causes; needs known faults | [Gogleva](https://arxiv.org/abs/2611.04473) |
| 6 | **Predict the outcome under each rival explanation**, before seeing it | A usable causal model | Lookup of outcomes known from pretraining | [Gogleva](https://arxiv.org/abs/2611.04473) |
| 7 | **Choice of experiments against random and fixed designs** | Knowledge of what is worth finding out | Good questions with poor use of answers; a fixed family | [Dasgupta](https://arxiv.org/abs/1901.08162), [DAD](https://arxiv.org/abs/2103.02438) |
| 8 | **Stated rule graded apart from the outcome**, and applied by an outside interpreter | Whether the rule itself is right; splits inventing from applying | An explanation made up afterwards; grader judgement | [Beger](https://arxiv.org/abs/2510.02125), [Qiu](https://arxiv.org/abs/2310.08559) |
| 9 | **Say, invert or combine a rule learned only from outcomes** | Knowledge usable in forms never trained | Recognition of a rule known from pretraining | [Treutlein](https://arxiv.org/abs/2406.14546) |
| 10 | **Distil the behaviour to a short rule**; test it out of range and across data samples | A compact, stable description exists | That the system uses it; simplicity added by the distiller | [Cranmer](https://arxiv.org/abs/2006.11287), [Zheng](https://arxiv.org/abs/2203.06578), [Vafa 2025](https://arxiv.org/abs/2507.06952) |
| 11 | **Adapt on tiny new datasets** and see how it extends them | The system leans toward the true rule by default | Another rule with the same predictions; needs a known truth | [Vafa 2025](https://arxiv.org/abs/2507.06952) |
| 12 | **Freeze the store of knowledge and hand it to another solver**; compare with stored whole solutions | The knowledge itself carries the gain | Same-domain reuse; a good store its owner cannot use | [LILO](https://arxiv.org/abs/2310.19791), [DreamCoder](https://arxiv.org/abs/2006.08381) |
| 13 | **Remove an internal part** and compare related with unrelated cases | Whether one mechanism or many small rules is in use | Human-chosen categories; hard on large systems | [Nikankin](https://arxiv.org/abs/2410.21272) |
| 14 | **Force it off its usual path** (detours), or show the same state in two ways | A consistent picture of the problem | Robustness from wide training alone | [Vafa 2024](https://arxiv.org/abs/2406.03689) |
| 15 | **Dose curves**: vary number of cases and number of kinds, watch for thresholds | When general behaviour replaces memory | What was learned; needs 2, 3 or 10 for that | [Raventós](https://arxiv.org/abs/2306.15063), [Zhang](https://arxiv.org/abs/2402.10891), [Banyan](https://arxiv.org/abs/2606.00880) |

**What the tests jointly separate** [I]. Tests 1 and 15 concern scope. Tests 2, 3 and 4 separate rule from association. Tests 5, 6 and 7 concern cause. Tests 8 to 11 ask what the rule is. Tests 12 to 14 ask whether it is used. Passing one group says little about another.

**Applied to published trained improvers** [I, from the main report only]. LM2LM's change of behaviour by model family (one optimizer change rose to 78% of proposals where it helps and fell to 0% where it does not) rules out one fixed preference. It does not separate a conditional rule from a learned family–change association, because no test of type 2 to 6 is reported in our notes.

## 6. Limits and gaps

- **Not found:** a study that scores a *model-improving* generator with matched null problems, reversed conditions, or diagnosis scored apart from repair. Targeted searches only; absence here is weak evidence.
- **Not found:** a factorial experiment crossing number of tasks with number of distinct optimal solutions, in any domain. Banyan is nearest.
- **Counter-evidence not found** for test 5's central point, that repair and diagnosis separate; the same paper cites similar earlier findings (p3), which I did not check. The size of the gap rests on 20 organisms per model.
- Several effect sizes exist only as curves, so I give no number (Dasgupta, Patel, Banyan's first experiment, Schug, AdA).
- Three sources appeared in late 2026 and have had little time for scrutiny: Gogleva, Causal Discovery Bench, Pruthi.
- Constructed problems make principles testable because the truth is known. Whether results there carry over to real training runs is open.

## 7. Papers verified

Title, authors and dates checked against the arXiv listing, or the Nature page for MLC. Dates are first posting / latest version. Texts are in the scratchpad `papers/` folder.

Quote check: all 64 source quotations of 12 or more characters were found by script in the saved text of the cited paper (spacing, hyphens, ligatures and punctuation ignored). Page numbers and numbers outside quotation marks were read by eye from the extracted text, not script-checked.

- Generalization without systematicity: On the compositional skills of sequence-to-sequence recurrent networks. Brenden M. Lake, Marco Baroni. 2017-10-31 / 2018-06-06. [1711.00350](https://arxiv.org/abs/1711.00350)
- Causal Reasoning from Meta-reinforcement Learning. Ishita Dasgupta, Jane Wang, Silvia Chiappa et al. 2019-01-23 / 2019-01-23. [1901.08162](https://arxiv.org/abs/1901.08162)
- DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning. Kevin Ellis, Catherine Wong, Maxwell Nye et al. 2020-06-15 / 2020-06-15. [2006.08381](https://arxiv.org/abs/2006.08381)
- Discovering Symbolic Models from Deep Learning with Inductive Biases. Miles Cranmer, Alvaro Sanchez-Gonzalez, Peter Battaglia et al. 2020-06-19 / 2020-11-18. [2006.11287](https://arxiv.org/abs/2006.11287)
- On the Theory of Transfer Learning: The Importance of Task Diversity. Nilesh Tripuraneni, Michael I. Jordan, Chi Jin. 2020-06-20 / 2020-10-22. [2006.11650](https://arxiv.org/abs/2006.11650)
- Meta-Learning of Structured Task Distributions in Humans and Machines. Sreejan Kumar, Ishita Dasgupta, Jonathan D. Cohen et al. 2020-10-05 / 2021-03-18. [2010.02317](https://arxiv.org/abs/2010.02317)
- Reverse engineering learned optimizers reveals known and novel mechanisms. Niru Maheswaranathan, David Sussillo, Luke Metz et al. 2020-11-04 / 2021-12-07. [2011.02159](https://arxiv.org/abs/2011.02159)
- Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design. Adam Foster, Desi R. Ivanova, Ilyas Malik et al. 2021-03-03 / 2021-06-11. [2103.02438](https://arxiv.org/abs/2103.02438)
- The Effect of Diversity in Meta-Learning. Ramnath Kumar, Tristan Deleu, Yoshua Bengio. 2022-01-27 / 2022-11-24. [2201.11775](https://arxiv.org/abs/2201.11775)
- Symbolic Learning to Optimize: Towards Interpretability and Scalability. Wenqing Zheng, Tianlong Chen, Ting-Kuei Hu et al. 2022-03-13 / 2022-05-07. [2203.06578](https://arxiv.org/abs/2203.06578)
- Revisiting the Compositional Generalization Abilities of Neural Sequence Models. Arkil Patel, Satwik Bhattamishra, Phil Blunsom et al. 2022-03-14 / 2022-03-14. [2203.07402](https://arxiv.org/abs/2203.07402)
- Top-Down Synthesis for Library Learning. Matthew Bowers, Theo X. Olausson, Lionel Wong et al. 2022-11-29 / 2023-01-15. [2211.16605](https://arxiv.org/abs/2211.16605)
- Human-Timescale Adaptation in an Open-Ended Task Space. Adaptive Agent Team, Jakob Bauer, Kate Baumli et al. 2023-01-18 / 2023-01-18. [2301.07608](https://arxiv.org/abs/2301.07608)
- Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression. Allan Raventós, Mansheej Paul, Feng Chen et al. 2023-06-26 / 2023-11-08. [2306.15063](https://arxiv.org/abs/2306.15063)
- Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks. Zhaofeng Wu, Linlu Qiu, Alexis Ross et al. 2023-07-05 / 2024-03-28. [2307.02477](https://arxiv.org/abs/2307.02477)
- Scaling Relationship on Learning Mathematical Reasoning with Large Language Models. Zheng Yuan, Hongyi Yuan, Chengpeng Li et al. 2023-08-03 / 2023-09-13. [2308.01825](https://arxiv.org/abs/2308.01825)
- Hypothesis Search: Inductive Reasoning with Language Models. Ruocheng Wang, Eric Zelikman, Gabriel Poesia et al. 2023-09-11 / 2024-05-30. [2309.05660](https://arxiv.org/abs/2309.05660)
- Phenomenal Yet Puzzling: Testing Inductive Reasoning Capabilities of Language Models with Hypothesis Refinement. Linlu Qiu, Liwei Jiang, Ximing Lu et al. 2023-10-12 / 2024-05-22. [2310.08559](https://arxiv.org/abs/2310.08559)
- LILO: Learning Interpretable Libraries by Compressing and Documenting Code. Gabriel Grand, Lionel Wong, Maddy Bowers et al. 2023-10-30 / 2024-03-15. [2310.19791](https://arxiv.org/abs/2310.19791)
- Discovering modular solutions that generalize compositionally. Simon Schug, Seijin Kobayashi, Yassir Akram et al. 2023-12-22 / 2024-03-25. [2312.15001](https://arxiv.org/abs/2312.15001)
- Instruction Diversity Drives Generalization To Unseen Tasks. Dylan Zhang, Justin Wang, Francois Charton. 2024-02-16 / 2024-02-16. [2402.10891](https://arxiv.org/abs/2402.10891)
- Learning to grok: Emergence of in-context learning and skill composition in modular arithmetic tasks. Tianyu He, Darshil Doshi, Aritra Das et al. 2024-06-04 / 2024-11-04. [2406.02550](https://arxiv.org/abs/2406.02550)
- Evaluating the World Model Implicit in a Generative Model. Keyon Vafa, Justin Y. Chen, Ashesh Rambachan et al. 2024-06-06 / 2024-11-10. [2406.03689](https://arxiv.org/abs/2406.03689)
- Connecting the Dots: LLMs can Infer and Verbalize Latent Structure from Disparate Training Data. Johannes Treutlein, Dami Choi, Jan Betley et al. 2024-06-20 / 2024-12-23. [2406.14546](https://arxiv.org/abs/2406.14546)
- OpenMathInstruct-2: Accelerating AI for Math with Massive Open-Source Instruction Data. Shubham Toshniwal, Wei Du, Ivan Moshkov et al. 2024-10-02 / 2024-10-05. [2410.01560](https://arxiv.org/abs/2410.01560)
- Arithmetic Without Algorithms: Language Models Solve Math With a Bag of Heuristics. Yaniv Nikankin, Anja Reusch, Aaron Mueller et al. 2024-10-28 / 2025-05-20. [2410.21272](https://arxiv.org/abs/2410.21272)
- What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models. Keyon Vafa, Peter G. Chang, Ashesh Rambachan et al. 2025-07-09 / 2025-12-27. [2507.06952](https://arxiv.org/abs/2507.06952)
- Distinguishing Performance From Competence in Evaluations of Humanlike Abstract Reasoning. Claas Beger, Ryan Yi, Shuhao Fu et al. 2025-10-02 / 2026-10-16. [2510.02125](https://arxiv.org/abs/2510.02125)
- Reasoning Path Divergence: A New Metric and Curation Strategy to Unlock LLM Diverse Thinking. Feng Ju, Zeyu Qin, Rui Min et al. 2025-10-30 / 2026-01-04. [2510.26122](https://arxiv.org/abs/2510.26122)
- Task diversity produces systematic transfer but inhibits continual reinforcement learning. Purab Seth, Neil Shah, Ishaan Sinha et al. 2026-05-30 / 2026-10-06. [2606.00880](https://arxiv.org/abs/2606.00880)
- Evolution Fine-Tuning: Learning to Discover Across 371 Optimization Tasks. Young-Jun Lee, Seungone Kim, Minki Kang et al. 2026-06-27 / 2026-12-27. [2606.29082](https://arxiv.org/abs/2606.29082)
- Treating the Symptom, Missing the Cause: Anatomy of a Scientific Reasoning Failure. Anna Gogleva, Thomas Charman, Martin Balla et al. 2026-11-03 / 2026-11-05. [2611.04473](https://arxiv.org/abs/2611.04473)
- Causal Discovery Bench: Can LLMs Autonomously Conduct Effective Experiments? Zhuoyang Liu, Ning Peng, Ming Shen et al. 2026-10-13 / 2026-11-28. [2611.09934](https://arxiv.org/abs/2611.09934)
- Evaluating Compositional Generalization in Transformers: The Role of Composition Equivalence and Module Coverage. Purva Pruthi, Andrew Yuan, Alexander D'Amour et al. 2026-11-10 / 2026-11-11. [2611.13498](https://arxiv.org/abs/2611.13498)
- Human-like systematic generalization through a meta-learning neural network. Brenden M. Lake, Marco Baroni. Nature 623, 115–121. 2023-10-25. [10.1038/s41586-023-06668-3](https://www.nature.com/articles/s41586-023-06668-3)
