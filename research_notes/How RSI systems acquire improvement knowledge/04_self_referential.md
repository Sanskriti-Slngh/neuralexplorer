# Self-referential neural systems and the theory of recursive self-improvement

Conventions. **(a)** = what the source shows. **(b)** = what its authors claim. **(c)** = my inference. Everything under "Inferences" is (c). Quoted text is verbatim from saved copies in `/private/tmp/claude-501/s/618420275820/scratchpad/papers/<id>.txt`; line-break hyphens and ligatures are normalised. "pp" = percentage points. Many 2026 items are recent preprints that I have not seen replicated.

## What has been demonstrated, in one view?

### Takeaway
Networks that change the weights doing the changing exist and train. Evidence that the changing gets *better* is much thinner: suggestive learning curves from random starts (Metz 2021, LES), and a few recent improver-swap tests on LLM systems, with positive, null and inconclusive results. The clearest positive swap result (SpecRSI) trains its improver with a fixed, human-written learning rule and is measured in-search, not held-out.

### Cited Findings

| System | Modifies its own modifier? | Isolated test that the modifier improved? | Result |
|---|---|---|---|
| [Schmidhuber 1993, three papers](https://mediatum.ub.tum.de/doc/814784/file.pdf) | Yes, on paper | None | Theory only |
| [SSA / incremental self-improvement 1997](https://doi.org/10.1023/A:1007383707642) | Yes | No | Undoing bad changes helps; effect of self-modification not isolated |
| [Goedel machine 2003](https://arxiv.org/abs/cs/0309048) | Yes, in theory | Not applicable | Theorem, no experiment |
| [SRWM 2022](https://arxiv.org/abs/2202.05780) | Yes, within an episode | No | About equal to the non-self-referential DeltaNet |
| [FME 2022](https://arxiv.org/abs/2212.14392) | Yes | Indirect | Beats hill climbing on Cartpole |
| [VSML 2020](https://arxiv.org/abs/2012.14905) | No, rule frozen at test | Not applicable | Learned rule transfers to unseen datasets |
| [Metz et al. 2021](https://arxiv.org/abs/2101.07367) | Yes | No fixed-improver control | Accelerating training curve |
| [LES 2022, section 7](https://arxiv.org/abs/2211.11260) | Yes | Partial | Self-trained version generalises better than frozen one |
| [Self-referential GHN 2025](https://arxiv.org/abs/2512.16406) | Yes | No | Recovers after task switches |
| [SELFWRITE 2026](https://arxiv.org/abs/2611.29513) | Yes, LLM weights | No | Solver improves; no frozen-editor arm |
| [Self-WSP 2026](https://arxiv.org/abs/2611.28833) | Yes, LLM weights | Yes | No clear benefit from editing the editor |
| [R3 2026](https://arxiv.org/abs/2612.35479) | Yes, LLM weights | Yes, fresh seeds | +0.0053 repair score |
| [SpecRSI 2026](https://arxiv.org/abs/2610.16491) | No: fixed rule trains the improver | Yes, same start | +1.20 pp, CI [1.112, 1.288], in-search score, not held-out |
| [MetaRSI 2026](https://arxiv.org/abs/2609.06396) | Policy level | Yes, same start | +7.2 vs +4.9 points; gains then decay |
| [AIDE2 2026](https://arxiv.org/abs/2609.26457) | Code level | Yes | Inconclusive |
| [Waiting for Goedel 2026](https://arxiv.org/abs/2612.06167) | Code level | Yes | No consistent gain in edit quality |
| [Zhao and Ou 2026](https://arxiv.org/abs/2612.04773) | Code level | Yes | +0.003, 90% CI [-0.027, +0.032] |

### Inferences
- A system starting from a random improver can speed up simply by becoming competent. That is a different claim from a competent improver becoming better.

### Gaps
- I found no neural system shown to learn general principles of model improvement and then discover better over many generations on held-out tasks.

## Do self-referential weight matrices get better at modifying themselves?

### Takeaway
Not shown. SRWM shows that a self-modifying layer is trainable and roughly matches the closest fixed-modifier layer. Its improvement knowledge comes from ordinary gradient descent on the initial weights.

### Cited Findings

**SRWM.** Irie, Schlag, Csordas, Schmidhuber, "A Modern Self-Referential Weight Matrix That Learns to Modify Itself", ICML 2022, [arXiv 2202.05780v2](https://arxiv.org/abs/2202.05780), [official code](https://github.com/IDSIA/modern-srwm).
- (a) "the initial values of the SRWM W0 are the only parameters in this layer which are trained by gradient" descent (section 3). The code confirms this: the layer's initial weights are the trained parameters.
- (a) Table 1, DeltaNet vs SRWM: Omniglot 97.2 vs 97.4; Mini-ImageNet 1-shot 47.0 vs 47.0; 5-shot 62.7 vs 61.4. "DeltaNet and SRWM tend to have similar performance."
- (a) Table 2, sequential tasks: Omniglot 92.2 vs 92.3; Mini-ImageNet 50.4 vs 53.3.
- (a) Table 3, six ProcGen games, 3 runs, test: feed-forward 16.4 (1.6), LSTM 15.7 (1.6), Fake SR 15.3 (1.9), DeltaNet 18.6 (1.7), SRWM 20.0 (1.8). In training DeltaNet is slightly ahead, 35.0 vs 34.6.
- (b) "In principle, such NNs can meta-learn to learn, and meta-meta-learn to meta-learn to learn" (abstract).
- Stated limits: "it is difficult to completely dissociate self-modification from the concept of" memory; "The main tasks in our experiments are limited to those solvable by feed-forward NNs". Footnote 4 corrects an earlier FC100 result from 57.1% to 44.5% after a data-shuffling bug.

Nine questions, SRWM:
1. Source of initial knowledge: gradient descent on W0 over a human-chosen task distribution.
2. Trained to improve? Only through task loss; no term rewards better modification.
3. Observes: layer inputs, including labels or rewards when supplied.
4. Diagnosis: none explicit.
5. Modification: rank-one delta updates whose keys, queries and learning rates the matrix produces.
6. Failed modifications: no separate mechanism; only outer gradients.
7. Invention: fixed parametrised update form.
8. More capable? Not measured. State is reset between episodes.
9. Human control: architecture, update form, loss, tasks, optimiser, resets.

**Successors.**
- **ACL**, Irie, Csordas, Schmidhuber, "Metalearning Continual Learning Algorithms", TMLR 2025, [2312.00276](https://arxiv.org/abs/2312.00276). (a) Five-task class-incremental Split-MNIST: 84.3 +/- 1.2 vs GeMCL 79.0 +/- 2.1, after five-task meta-finetuning. (b) Limits: "ACL’s performance is far behind that of L2P methods on the original setting"; "we found it very hard to interpret learned weight modification algorithms for CL".
- **Bootstrapping**, Irie and Schmidhuber, "Accelerating Neural Self-Improvement via Bootstrapping", 2023, [2305.01547](https://arxiv.org/abs/2305.01547). An auxiliary loss for few-shot learners, still driven by an outer gradient.
- **Nested Learning / Hope**, Behrouz et al., 2025, [2512.24695](https://arxiv.org/abs/2512.24695). (a) Table 6 perplexity: full model 12.24; without the learned-update component (DGD) 13.41. The table tests components, not whether the modifier improves over time.

### Inferences
- DeltaNet is the right control for self-reference, because its modifier is fixed. The Fake SR baseline also removes fast-weight memory, so gains over it do not isolate self-reference.
- The RL gap over DeltaNet (1.4) is within one reported spread, with three runs.

### Gaps
- No paper here compares the self-modification rule late in an episode with the same rule early in it.

## What did the early self-referential and success-story work establish?

### Takeaway
The 1993 papers define the idea without experiments. The 1997 work shows that keeping only modifications followed by faster reward speeds learning on related tasks. It leaves open how much self-modification of the modifier contributed.

### Cited Findings

**1993 papers** (Schmidhuber): ["A 'self-referential' weight matrix"](https://mediatum.ub.tum.de/doc/814784/file.pdf); ["An 'introspective' network that can learn to run its own weight change algorithm"](https://mediatum.ub.tum.de/download/814783/814783.pdf); ["A neural network that embeds its own meta-levels"](https://mediatum.ub.tum.de/doc/814781/file.pdf).
- (a) The network can alter its weights "including those parts of the weight matrix responsible for analyzing and modifying the weight matrix".
- (a) "This paper does not focus on experimental evaluations" (814783, concluding remarks).
- Nine questions: 1 starts blank, with an exact-gradient outer algorithm; 2 trained on task error; 3 observes its errors and weights; 4 through error inputs; 5 addresses and changes individual weights; 6 no separate mechanism; 7 general in principle, untested; 8 untested; 9 humans set the outer algorithm, objective and architecture.

**Success-story algorithm (SSA).** Schmidhuber, Zhao, Wiering, Machine Learning 28:105-130, 1997, [DOI](https://doi.org/10.1023/A:1007383707642), [PDF read](https://sferics.idsia.ch/pub/juergen/mljssalevin.pdf). I read this from page images, so its quotes are hand transcriptions.
- (a) SSA "uses backtracking to undo those bias shifts that have not been empirically observed to trigger long-term reward accelerations" (abstract).
- (a) Table 3 total search steps, in thousands: Levin search 39,385; adaptive Levin search 1,670 (method 1) and 1,820 (method 2); with SSA 1,050 and 873.
- (a) "SSA keeps only about 16% respectively 6% of all modifications" (pp. 119-120).
- (a) Experiment 3 solved a function-learning sequence after about 9.4 x 10^8 instruction cycles; the authors estimate about 10^17 trials for random search.
- (b) "the policy can essentially change itself, and also the way it changes itself, etc." (p. 122).
- (b) "It is quite interesting (and also quite difficult) to find out to which extent the system uses self-modifying instructions to learn how to use self-modifying instructions." (p. 124).
- Nine questions: 1 human-designed instruction set and initial probabilities; 2 driven by reward per time, not a direct modifier objective; 3 reward and time; 4 checks whether reward rate rose after each change; 5 instructions that shift program probabilities ("Calls of IncProb represent the only way of modifying the policy"); 6 reverses them, keeping no explanation; 7 composes sequences from fixed primitives; 8 not isolated; 9 instructions, reward, task order and SSA itself.

### Inferences
- SSA has the most explicit treatment of failed changes among the older systems, but the lesson is "undo this", not "this kind of change fails because...".
- Experiment 3 needs a control with self-modification instructions fixed. I saw none.

### Gaps
- Digits are missing from the 1993 PDF extractions, so I do not quote their complexity formulas.

## Which small neural systems show self-driven improvement?

### Takeaway
Metz et al. 2021 is the strongest purely neural sign of positive feedback: learned optimizers train themselves and training speeds up. It reports training tasks only and has no fixed-improver control. VSML gives better evidence of transferable learning knowledge, but its rule does not modify itself.

### Cited Findings

**Metz, Freeman, Maheswaranathan, Sohl-Dickstein**, "Training Learned Optimizers with Randomly Initialized Learned Optimizers", 2021, [2101.07367](https://arxiv.org/abs/2101.07367).
- (a) "a population of randomly initialized learned optimizers can be used to train themselves from scratch in an online fashion, without resorting to a hand designed optimizer in any part of the process" (abstract).
- (a) Population of 10, 100 tasks, 10 days on a very large CPU cluster. The result outperforms "per problem learning rate tuned Adam on the training distribution of tasks".
- (b) "outer-training speed increases as our learned optimizers learn to optimize, and thus optimize themselves faster."
- Nine questions: 1 random weights plus population selection; 2 yes, on optimisation performance, and used on itself; 3 gradient and training features; 4 none explicit; 5 the optimizer network outputs weight updates; 6 poor members are replaced; 7 fixed network form; 8 suggested by the curve, not isolated; 9 tasks, architecture, gradient estimator, selection.
- Earlier, less favourable result: Metz et al. 2020, [2009.11243](https://arxiv.org/abs/2009.11243), section 4.6. The self-trained curve "is similar to the training curve using our hand-tuned training setup (using the Adam optimizer)", and "If outer-training is continued beyond 10k iterations, learned optimizer performance worsens".

**LES**, Lange et al., "Discovering Evolution Strategies via Meta-Black-Box Optimization", ICLR 2023, [2211.11260](https://arxiv.org/abs/2211.11260), section 7.
- (a) "While the LES discovered by a frozen pre-trained version does not generalize to Brax meta-testing, the self-referentially meta-trained one does." But "the meta-fitness is improved fastest by the pre-trained LES instance". Five runs.
- (b) "As the meta-parameters are updated, the meta-search is improved by the newly learned inductive biases."
- Nine questions: 1 random parameters and hill-climbing replacement; 2 yes, on fitness across tasks; 3 population fitness; 4 none; 5 a learned rule updates a diagonal Gaussian search distribution; 6 worse candidates get low weight or are not adopted; 7 fixed rule family; 8 partial evidence; 9 tasks, rule family, replacement rule.

**FME**, Kirsch and Schmidhuber, "Eliminating Meta Optimization Through Self-Referential Meta Learning", 2022, [2212.14392](https://arxiv.org/abs/2212.14392).
- (a) On Cartpole, "a simple hill climbing strategy (with tuned noise) fails at improving the policy at the same rate as the self-modifying architecture." On the bandit it is only "as effective as hill climbing".
- (b) "This suggests that we are not only selecting for good policies but also strategies for self-modification that lead to policy improvement in the future."
- Limits: "The empirical evaluation is still minimalistic at this time"; "from a representability perspective there is no advantage in self-referential architectures".
- Nine questions: 1 random initial weights; 2 no gradient objective, better performers run more often; 3 task inputs and reward; 4 none explicit; 5 the network writes its own weights; 6 poor variants get less run time; 7 free within a fixed architecture; 8 indirect; 9 architecture, reward, scheduling rule.

**VSML**, Kirsch and Schmidhuber, "Meta Learning Backpropagation And Improving It", NeurIPS 2021, [2012.14905](https://arxiv.org/abs/2012.14905).
- (a) About 2,400 shared meta-parameters control about 257,200 state variables. "VSML even generalizes to the unseen tasks Random and Sum Sign which have no shared structure with the other datasets".
- Limit: "this paper is only a proof of concept".
- Nine questions: 1 meta-training by evolution strategies or gradients, or cloning backpropagation; 2 trained to make another state learn, not to improve itself; 3 activations and errors; 4 error signal; 5 shared recurrent update; 6 meta-training only; 7 fixed form, learned contents; 8 no, frozen at test; 9 meta-tasks, architecture, meta-optimizer.

**Self-referential GHN**, Pedersen et al., "Hypernetworks That Evolve Themselves", 2025, [2512.16406](https://arxiv.org/abs/2512.16406).
- (a) "In all ten runs, the Self-Referential GHNs recover the performance after both switches" (CartPole-Switch); of the baselines, "None of the algorithms can consistently recover". On Ant-v5, "none of the runs achieved the highest possible score".
- Nine questions: 1 initial hypernetwork and evolution; 2 selected on task fitness; 3 its own architecture graph, with fitness used by selection; 4 none; 5 generates mutated copies and a mutation rate; 6 poor copies are not selected; 7 learned variation within a fixed generator; 8 not isolated; 9 fitness, selection, architecture, limits on mutation.

### Inferences
- Metz et al. still need three controls: a fixed outer optimizer of equal initial quality, held-out tasks, and repeated runs.
- VSML's transfer plausibly comes from heavy parameter sharing, which leaves little room to memorise a task. That is a hypothesis for our question, not a finding about recursive improvement.

### Gaps
- For the GHN I found no ablation freezing the self-generated mutation mechanism.

## Can language models improve by editing their own weights?

### Takeaway
They can sometimes raise their own benchmark scores. When the editor is tested separately, the gain is absent or small. Selection does much of the work, and random edits are a strong baseline in one study.

### Cited Findings

**Self-WSP**, Ling, Zhong, Zhang, Huang, 2026, [2611.28833](https://arxiv.org/abs/2611.28833), Qwen3.5-0.8B.
- (a) Best models: GSM8K 11.8 to 62.2; MATH500 7.0 to 32.2. Unselected "spot-check" runs with the ordered interface gain on average 24.7 and 7.7 points.
- (a) Shuffled interface, best models: random search 32.8 vs self-editing 31.9 on GSM8K. On MATH500, 17.3 for self-editing; same-budget random search "finds no improvement"; 13.6 with about 70% more budget.
- (a) Frozen-editor control: "On average it behaves much like the other two, so letting the editor itself be edited brings no clear benefit."
- (b) "Its current successes, however, come mostly from search and selection rather than from understanding".

**R3**, Wu et al., "R^3 = RSI Freedom? One Model, Three Roles, and the Ability to Improve the Improver", 2026, [2612.35479](https://arxiv.org/abs/2612.35479), mainly Qwen3.8-27B. It selects the model by how well it repairs other models.
- (a) Selection score rises 0.0628 to 0.0984 (+56.8%). On fresh seeds the final editor scores 0.0686 vs 0.0633: +0.0053, or +8.3%, with 9 wins, 1 tie, 6 losses.
- (a) One-step improver test (Table 2): evolved improver 0.1824, original 0.1763, random edit 0.1719, unedited 0.1652. This is on the selection panel, without an interval.
- (a) One winning self-edit "formed a rank-one update from two random vectors".
- (b) "whether a stronger editor can sustain compounding recursive self-improvement across many generations without saturating remains an open question".

**SELFWRITE**, Zhang and Li, "Recursive Self-Editing: LLMs Program Their Own Weight Edits for Self-Improvement", 2026, [2611.29513](https://arxiv.org/abs/2611.29513), Qwen3.8-27B.
- (a) Selection-gate accuracy: 73.95, 75.15, 75.65, 75.75, 76.45, 76.45. Test accuracy 76.30 to 77.75. Later sessions see earlier paired gains and fixed/broken counts.
- (b) "the editor improves together with the model it edits". No frozen-editor or random-edit arm tests this, and the last generation gained 0.00.

**Fan et al.**, "Language Models Can Rewrite Their Own Weights", 2026, [2611.21885](https://arxiv.org/abs/2611.21885), Qwen3.5-27B.
- (a) Session 8: 57.2% to 63.8%, +6.6 [5.0, 8.1], on 490 held-out problems. But "each session itself starts from the base weights", so the sessions are independent attempts, not recursion.

**SEAL**, Zweiger et al., "Self-Adapting Language Models", 2025, [2506.10943](https://arxiv.org/abs/2506.10943).
- (a) RL trains the model to write its own finetuning data and settings. On a small ARC subset, 72.5% vs 20% for untrained self-edits.
- Limit: "SEAL is still susceptible to catastrophic forgetting". A follow-up, [2601.14532](https://arxiv.org/abs/2601.14532), notes "there is only one round of self-improvement".

Nine questions, this group:
1. Initial knowledge: LLM pretraining; SEAL adds RL.
2. Trained to improve? SEAL yes, by RL on the updated model's score. R3 selects for repair skill. The others select for task score.
3. Observes: weight listings or tools, scores, and in some cases past attempts.
4. Diagnosis: free-text reasoning, often unreliable. Self-WSP reports "hallucinated explanations".
5. Modification: programs that scale, zero, add to or project weights; SEAL writes finetuning data.
6. Failed attempts: rejected by the gate; SELFWRITE also feeds results to later sessions; SEAL's RL reward carries the signal.
7. Invention: free-form code in the weight-programming studies, though the edits I read about are mostly familiar operations; SEAL uses a fixed edit format.
8. More capable? Self-WSP: no clear benefit. R3: small. Others: untested.
9. Human control: benchmarks, gate, budgets, tools, prompts, number of rounds.

**Adjacent studies.**
- [2611.09382](https://arxiv.org/abs/2611.09382), on the scope of weight-space programming: "six of the 16 trajectories retain the original weights".
- [2611.34612](https://arxiv.org/abs/2611.34612), Lin Yao, argues that much of this editing reduces to closed-form linear algebra without an LLM.

### Inferences
- R3's drop from +56.8% on selection to +8.3% on fresh seeds is a concrete case of selection noise.
- A better solver need not be a better editor. In R3's own words, "A model can inherit four useful edits without becoming any better at writing a fifth."

### Gaps
- Fan et al.: I saw no random-edit control in the parts I read.

## Do improver-swap tests on agent systems show a better improver?

### Takeaway
Results are mixed. SpecRSI and MetaRSI report gains with the starting agent held fixed. Three other tests are null or inconclusive.

### Cited Findings

**SpecRSI**, Xin Xu et al., "Drafting Agents, Not Just Tokens: Speculative Recursive Self-Improvement for Agentic Systems", 2026, [2610.16491](https://arxiv.org/abs/2610.16491), section 4.4.
- (a) Same starting agent, before vs after improver training: gain 5.7 to 6.9 pp, "a paired improvement of 1.20 pp (95% CI [1.112, 1.288], positive across all five seeds; Table S2)". **Caution:** Table S2 marks held-out rows with a dagger. This row has none, and the caption says "last two rows: in-search gains", so the interval is on the score being searched, not on held-out data.
- (a) Over 20 rounds, cumulative gain "reaches 42.1 pp for updated SpecRSI versus 29.6 pp for updated MetaRSI and 21.2 pp for frozen SpecRSI".
- (a) The Qwen-trained improver, frozen, also beats MetaRSI-v1 by 1.30-2.70 pp across twenty backbones.
- Nine questions: 1 pretrained Qwen plus supervised warm-up on executed edits; 2 yes, by a policy-gradient rule (GVO) on verified gain minus cost; 3 agent versions, check results, budget; 4 through selected real checks; 5 drafts edits to code, prompts and workflows, or orders checks; 6 failed searches stay in training, with cost charged and below-average searches given negative advantage; 7 free-form edits inside a fixed draft/verify menu; 8 yes on this evidence; 9 contract, menu, reward and the learning rule: "while keeping ν, Γ, and the outer update rule fixed".

**MetaRSI**, Zihan Tan et al., 2026, [2609.06396](https://arxiv.org/abs/2609.06396), section 5.4.
- (a) Same system and budget: +7.2 points with the updated improver vs +4.9 with the original. Later gains fall to +1.4 and +0.7.
- (b) "What the meta-update changed is the size of the step, not where the improver looks."; "the loop cannot bootstrap knowledge it does not contain".

**AIDE2**, Srikanth et al., 2026, [2609.26457](https://arxiv.org/abs/2609.26457), section 3.6. (a) Evolved vs human-written outer agent: 0.780 vs 0.782, three seeds each; "we find these results to be inconclusive".

**Waiting for Goedel**, Surina, Foster, Kirsch, Hughes, 2026, [2612.06167](https://arxiv.org/abs/2612.06167). (a) Five models, three benchmarks: "evolved editors do not consistently produce better edits than their initial counterparts, even with explicit selection for editor advantage. They do, however, generate fewer tokens per edit."

**Zhao and Ou**, "Self-Modification Without Self-Improvement?", 2026, [2612.04773](https://arxiv.org/abs/2612.04773). (a) Self-applying improver vs fixed driver under matched budgets: +0.003, 90% CI [-0.027, +0.032]. (b) "Self-modification need not imply self-improvement". Limits: one model, six problems, and a positive control that failed.

**Hu and Tang**, "The Winner's Curse in LLM Self-Improvement Loops", 2026, [2610.09239](https://arxiv.org/abs/2610.09239). (a) Selection scores exceeded held-out accuracy "by 13 to 20 points with 16 selection items and by 1 to 5 points with 256".

**Solver improves, improver not isolated.**
- [SIA, 2605.27276](https://arxiv.org/abs/2605.27276): the feedback agent updates a task agent and is not itself updated.
- [MASS, 2610.12176](https://arxiv.org/abs/2610.12176): claims a better optimizer after each cycle; I found no swap test, though I did not check exhaustively.
- [MMLA-RSI, 2610.20294](https://arxiv.org/abs/2610.20294): says its recursive chains "remain to be evaluated".

### Inferences
- SpecRSI is the closest match to "a generator acquires transferable improvement knowledge": learned parameters, a same-start control and transfer across backbones. It does not close the loop, because the improver never changes how it is trained.
- SpecRSI's same-start interval covers five seeds of an in-search score. Its held-out results compare whole systems, not old vs new improver from the same start in that table. It needs a held-out swap test and independent replication.

### Gaps
- SpecRSI released [code](https://github.com/SpecRSI-GPR/SpecRSI); I did not inspect it. A text search found no use of the word "limitation" in SpecRSI or MetaRSI, so I report no author-stated limitations for them.

## What limits does theory place on recursive self-improvement?

### Takeaway
Theory rules out a perfect general judge of improvements, and guarantees often require bounded capacity or bounded evaluation. None of the results I read proves that useful self-improvement is impossible, or that it will compound.

### Cited Findings
- **Goedel machine**, Schmidhuber, [cs/0309048](https://arxiv.org/abs/cs/0309048). It rewrites its code once it "has found a proof that the rewrite is useful". Limit: "even a Gödel machine with unlimited computational resources must ignore those self-improvements whose effectiveness it cannot prove". Nine questions: 1 human axioms and proof searcher; 2 utility stated by humans; 3 its own code and an environment model; 4 by proof; 5 arbitrary code; 6 unproved changes are never made; 7 unrestricted in principle; 8 theorem only; 9 axioms, utility, initial searcher.
- **Moser et al.**, "The Self-Improvement Problem", [2610.21646](https://arxiv.org/abs/2610.21646) (abstract and introduction read). In the general setting, "no terminating procedure can simultaneously guarantee reliability (never accepting a non-improvement) and non-conservatism (never missing an available improvement)". Bounded evaluation restores guarantees, but "a chain of accepted updates can raise the bounded score in every round while the true score falls".
- **Wang, Dorchen, Jin**, "On The Statistical Limits of Self-Improving Agents", TMLR 2026, [2510.04399](https://arxiv.org/abs/2510.04399). "distribution-free PAC learnability is preserved if and only if the policy-reachable family remains uniformly capacity-bounded".
- **SGM**, Wu et al., [2510.10232](https://arxiv.org/abs/2510.10232). Replaces proofs with statistical certificates, "without guaranteeing that improvements will be found".
- **Lu**, "A Relative-Computability Theory of Self-Improving Agents", [2605.27381](https://arxiv.org/abs/2605.27381). "Neither the experiments nor fixed-layer closure establish a rate limit on future self-improvement".
- **Zenil et al.**, [2601.05280v6](https://arxiv.org/abs/2601.05280). On training on one's own outputs; the authors call their thesis "narrower than a universal impossibility theorem".
- **Zhang, Yuan, Zhang**, "Self-Reference in Large Language Models", [2607.04277](https://arxiv.org/abs/2607.04277). A preprint argument from Kleene's recursion theorem.
- **Wenyi Wang 2018**, [1805.06610](https://arxiv.org/abs/1805.06610). A formulation with simulation only.
- **Survey**, Chen, Wang, Qu, [2607.07663](https://arxiv.org/abs/2607.07663): "self-improvement is only as real as its verification".
- **Do not cite as evidence:** Ando, [2505.02888](https://arxiv.org/abs/2505.02888), withdrawn by its author "due to a crucial error in the main proof" (arXiv comment).

### Inferences
- The practical message is to keep evaluation outside the improver, use fresh held-out data, and expect valid improvements to be missed.

### Gaps
- An alphaXiv item titled "Recursive Self-Improvement: The Foundations of Self-Transforming Intelligence" could not be confirmed on arXiv and is not used.
- I did not independently check any proof.

## Which papers show "can modify its own modifier", and which show "gets better at modifying"?

### Takeaway
The first is common. The second has limited support, and no paper I read shows both together, sustained and on held-out tasks, for a neural system.

### Cited Findings

**A. Can modify its own modifier**
- Design or theory only: [1993 papers](https://mediatum.ub.tum.de/doc/814784/file.pdf), [Goedel machine](https://arxiv.org/abs/cs/0309048).
- Run in experiments, neural: [SRWM](https://arxiv.org/abs/2202.05780) and [ACL](https://arxiv.org/abs/2312.00276), within an episode; [Hope](https://arxiv.org/abs/2512.24695); [FME](https://arxiv.org/abs/2212.14392); [Metz 2021](https://arxiv.org/abs/2101.07367); [LES](https://arxiv.org/abs/2211.11260); [GHN](https://arxiv.org/abs/2512.16406); [SELFWRITE](https://arxiv.org/abs/2611.29513); [Self-WSP](https://arxiv.org/abs/2611.28833); [R3](https://arxiv.org/abs/2612.35479).
- Run in experiments, programs or agent code: [SSA](https://doi.org/10.1023/A:1007383707642), [AIDE2](https://arxiv.org/abs/2609.26457), [MetaRSI](https://arxiv.org/abs/2609.06396), [Zhao and Ou](https://arxiv.org/abs/2612.04773), [Waiting for Goedel](https://arxiv.org/abs/2612.06167).

**B. Gets better at modifying**
- Direct, same-start support: [SpecRSI](https://arxiv.org/abs/2610.16491), +1.20 pp on an in-search score, but through a fixed training rule, so it is not in list A; [MetaRSI](https://arxiv.org/abs/2609.06396), +7.2 vs +4.9, with later gains decaying.
- Weak direct support: [R3](https://arxiv.org/abs/2612.35479), +0.0053 on fresh seeds.
- Suggestive, not isolated: [Metz 2021](https://arxiv.org/abs/2101.07367), [LES](https://arxiv.org/abs/2211.11260), [FME](https://arxiv.org/abs/2212.14392).
- Tested, no clear gain: [Self-WSP](https://arxiv.org/abs/2611.28833), [Waiting for Goedel](https://arxiv.org/abs/2612.06167), [Zhao and Ou](https://arxiv.org/abs/2612.04773); inconclusive: [AIDE2](https://arxiv.org/abs/2609.26457).
- Claimed or implied, not tested: [SELFWRITE](https://arxiv.org/abs/2611.29513).

**C. Knowledge about improvement that transfers**
- [VSML](https://arxiv.org/abs/2012.14905): a learned rule works on unseen datasets, then stays fixed.
- [SpecRSI](https://arxiv.org/abs/2610.16491): a frozen trained improver helps across backbones.
- [R3](https://arxiv.org/abs/2612.35479): the control-trained editor scores 0.3892 vs 0.0689 on Acrobot, but the authors say "we cannot separate repair quality from the ability to submit on time".

### Inferences
- The gap for this project is the combination: improvement knowledge that is learned, transfers to unseen model-improvement problems, and measurably raises the rate or quality of later discoveries.
- A convincing test needs the same targets for old and new improvers, a frozen-improver arm, random edits from the same edit space, matched total budgets (including the cost of training the improver), fresh seeds and held-out task families.
- In every experimental system above, humans supplied the objective or the acceptance test. None shows an improver learning what counts as improvement.

### Gaps
- Several 2026 papers report few seeds or no intervals on the key comparison, so small effects in either direction remain possible.
