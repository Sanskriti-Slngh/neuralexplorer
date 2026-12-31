# Improvement skill can be learned; learning to discover new principles remains unshown

**Marks used throughout.** [M] = measured in the cited source. [C] = claimed or interpreted by its authors. [I] = our inference. "pp" = percentage points. A dagger (†) marks a 2026 preprint or report for which our notes record no peer review or independent replication. Our own experiments are cited by file path, relative to the `exp2` folder.

## 1. Short answer

Existing systems get their improvement knowledge from three places: a pretrained language model, records of past experiments, or training on the measured outcomes of changes. Most systems called "recursive self-improvement" use only the first. A frozen language model edits prompts and code, and nothing in it learns to improve models.

**Established, with moderate confidence.** A generator can learn transferable improvement skill instead of only searching. Training on outcomes from many problems raised proposal quality on held-out problems in program optimisation ([EFT](https://arxiv.org/abs/2606.29082)) and in language-model training recipes ([LM2LM](https://arxiv.org/abs/2610.23344)). Three conditions recur in most of the positive results [I]: varied tasks, a view of the target's current state, and failures used as contrast. How outcomes are used matters. In LM2LM, fine-tuning directly on real outcomes was worse than no training (-22.95 against -7.94) [M].

**Not established.** We found no system that learns general principles of model improvement, then uses them to become better at finding new principles, on held-out problems and over several generations. The nearest is [MetaRSI](https://arxiv.org/abs/2609.06396). It revises its own improvement policy, and on sealed benchmarks the revised version gained more than the original from the same start, with a lead that grew over five rounds [M]. But its rounds stay on the same four benchmarks, people designed its operators, and its authors say that the revision changed the size of the step, not where the improver looks [C]. Other positive results are small, measured on the score being searched, or lack public code, and several controlled tests found no reliable gain.

**Our own projects do not answer the question.** The linear project froze its learning rule, so recursion could not appear. The speculative project did let a generator edit itself, in three toy experiments. It became a better learner but not a better improver. The best-supported reason is that there was one easy direction of improvement, which the starting generator already proposed. ModelRSI has not yet tested an autonomous generator.

**How sure we are.** High confidence that useful improvement knowledge is conditional on the target's state. Medium-low confidence that trained proposers transfer broadly. Medium confidence that the second half of the question is still open: nothing we read shows it, but MetaRSI comes close and our search was targeted, not exhaustive. The strongest positive case rests on recent preprints, two of which share authors.

## 2. What the literature shows

### 2.1 Side by side: where the knowledge comes from and how changes are made

The first table answers the first five of your nine questions, the second the other four. Each row's facts come from the source linked in its first cell. The entries are short; section 2.2 onward gives the evidence.

| System | Initial improvement intelligence | Explicitly trained to improve models? | What it observes | How it diagnoses failures | How it constructs modifications |
|---|---|---|---|---|---|
| [HyperAgents](https://arxiv.org/abs/2603.19461) | Frozen pretrained LLM, short prompt | No | Its code; files with past results (the first improver was not told where) | LLM reads text; evolved improvers wrote their own log analysis | Free edits to any file, including its own improver |
| [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) | Frozen LLM, plus three hand-written improvement requests in the code | No | Code, log, task, predicted patch, private tests | A separate LLM (o1) proposes one improvement | Free code edits by the agent |
| [RSI-Opt](https://arxiv.org/abs/2610.32026) | Opus 5.5 plus baseline prompt | No; weights fixed | Loss history, diagnostics, errors; run digests and scores | LLM reads digests | Edits a prompt, playbook and code library |
| [RSI-Harness](https://zenodo.org/records/24686629) | LLM plus a deliberately naive improver | No gradient training | Full trajectories, history of accepted and rejected edits | Groups failures, names a target failure | Edits the task harness; every third step edits an improver |
| Learned optimizers ([VeLO](https://arxiv.org/abs/2211.09760) and relatives) | Gradient-like features and structure chosen by people; weights from meta-training | Yes, on the trained model's loss | Gradients and moments; VeLO adds loss and progress | None explicit | Weight updates from a learned rule |
| [SRWM](https://arxiv.org/abs/2202.05780) | Gradient descent on initial weights | Only through task loss | Layer inputs, labels or rewards | None explicit | Rank-one updates to its own weights |
| Meta-learned rules ([DiscoRL](https://www.nature.com/articles/s41586-025-09761-x), [LPG](https://arxiv.org/abs/2007.08794)) | Meta-gradient on returns over environments | Yes, for RL agents | Rewards, terminations, agent outputs | None explicit | A learned update rule |
| [NAS-RL](https://arxiv.org/abs/1611.01578) | None: random weights | Yes, on child accuracy | Its choices and one score | None | Picks from short menus |
| [T-NAML](https://arxiv.org/abs/1803.02780) | Training on 8 earlier tasks | Yes, multi-task RL | Its choices, a task vector, a score | None | 12 fixed design choices |
| [AutoML-Zero](https://arxiv.org/abs/2003.03384) | None: empty programs, 65 operations | No | One score | None | Random program edits |
| [OptFormer](https://arxiv.org/abs/2205.13320) | About 750K tuning studies | Trained to imitate and predict | Text metadata, full trial history | None | Hyperparameters in a given space |
| [LM2LM](https://arxiv.org/abs/2610.23344) | Pretrained 27B LLM, a human mechanism library, a frontier model as reward predictor | **Yes, by RL** | Current recipe, task, past results | No separate step | Writes a recipe change; another model implements it |
| [EFT](https://arxiv.org/abs/2606.29082) | Pretrained 2B-27B LLMs plus a 397B teacher's search steps | **Trained to improve programs**, not models | Task, parent, history, scores, logs, errors | No separate step | Open code edits |
| [ThetaEvolve](https://arxiv.org/abs/2511.23473) | Pretrained small LLM | **RL on its own proposals**, one maths problem at a time; programs, not models | Parent program and its score; earlier programs optional | No separate step; the system labels the type of error | Search-and-replace edits to a program |
| [SpecRSI](https://arxiv.org/abs/2610.16491) | Pretrained Qwen plus supervised warm-up | **Yes, for agents**, by policy gradient | Agent versions, check results, budget | Through selected real checks | Edits code, prompts and workflows |
| [MetaRSI](https://arxiv.org/abs/2609.06396) | The target model itself (Qwen3.5-35B), plus operators designed by people | No separate training signal; its instructions are rewritten, and the target model it runs on may be fine-tuned | Execution traces and failures, compiled into a signal; the trace of each full round | The model names the mechanism behind a failure; fixed code checks it against recorded facts | Chooses among and orders three operators: training data, scaffold (prompt, memory, tools), model weights; rewrites their proposal policies |
| [Execution-grounded RL](https://arxiv.org/abs/2601.14525) | Pretrained Qwen3-30B | **Yes, by RL on real results** | Earlier ideas and rewards, in its search variant | None described | Open research ideas |
| [SEAL](https://arxiv.org/abs/2506.10943) | Pretrained 7B or 1B LLM | Yes, on the updated model's score | The passage or examples, not its weights | None | Writes its own fine-tuning data; picks settings from switches |

| System | How it learns from unsuccessful experiments | Invents, or searches predefined options? | Does the improvement mechanism become more capable? (number and control) | What people still control |
|---|---|---|---|---|
| [HyperAgents](https://arxiv.org/abs/2603.19461) | Archived; no measured effect | Open edits, mostly known techniques | 0.0 to 0.63 on unseen maths grading; improver alone 0.62. Mostly one early edit | Evaluator, tasks, base model, budget, parent selection |
| [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) | Agents that fail to compile or edit are discarded | Open edits; some ideas hinted by people | Assumed, not measured | Outer search loop, tasks, model |
| [RSI-Opt](https://arxiv.org/abs/2610.32026) | Kept in the archive; no isolated effect | Open code | Mixed: held-out +5.22 to +4.87 for its own model, up for two others. No matched-budget control | Meta-agent instructions, evaluator, tasks |
| [RSI-Harness](https://zenodo.org/records/24686629) | Rejected attempts stay in the history | Mostly procedural habits | Yes: +1.3, +2.6, +4.1, +6.2 from the same start; hand-written improver +4.2 as printed | Gate, splits, scoring, budget |
| Learned optimizers ([VeLO](https://arxiv.org/abs/2211.09760) and relatives) | A scalar in the gradient estimate | Continuous search in a fixed network form | Self-training "currently out of reach" for VeLO; two narrow earlier demonstrations | Tasks, features, architecture, meta-objective |
| [SRWM](https://arxiv.org/abs/2202.05780) | No separate mechanism | Fixed update form | Not measured; about equal to its fixed-modifier control | Architecture, loss, tasks, resets |
| Meta-learned rules ([DiscoRL](https://www.nature.com/articles/s41586-025-09761-x), [LPG](https://arxiv.org/abs/2007.08794)) | Low return enters the meta-gradient | New prediction content in a fixed interface | The rule improves; the outer learner is fixed | Environments, outer objective, value function |
| [NAS-RL](https://arxiv.org/abs/1611.01578) | Lowers the probability of those choices | Menu | Within one task only | Space, repairs, final tuning |
| [T-NAML](https://arxiv.org/abs/1803.02780) | As above | Menu | One round of transfer: fastest on 12 of 13 new tasks against random search | Space, task set |
| [AutoML-Zero](https://arxiv.org/abs/2003.03384) | Discarded | Invents, inside its language | No: mutation stays random | Operations, tasks, clean-up |
| [OptFormer](https://arxiv.org/abs/2205.13320) | All trials are training data | Given space | Not tested over rounds | Space, acquisition rule |
| [LM2LM](https://arxiv.org/abs/2610.23344) | Executed failures lower the predicted reward | Human action space, some new variants | Better proposals once: 17.06 against -7.94 untrained; not applied to itself | Library, sizes, budgets, data, evaluation |
| [EFT](https://arxiv.org/abs/2606.29082) | Dropped in the main model; used as negatives in a variant | Open code; no strategy shown that the teacher lacks | +10.7 to +20.8 pp over the untrained model; one pass | Tasks, evaluators, search scaffold |
| [ThetaEvolve](https://arxiv.org/abs/2511.23473) | Failures get negative reward (-0.4 to -0.1 by type of error); repeats are penalised | Open programs | Trained checkpoint better on two unseen problems; no second generation | Problems, evaluators, reward bounds, search system |
| [SpecRSI](https://arxiv.org/abs/2610.16491) | Kept in training; cost charged | Open edits in a fixed draft-and-verify menu | +1.20 pp [1.112, 1.288], same start, on the searched score | Contract, menu, reward, learning rule |
| [MetaRSI](https://arxiv.org/abs/2609.06396) | The round-level reviser sees unselected candidates and what they cost; no isolated effect found | Open content inside three given operators | Yes: +7.2 against +4.9 from the same start, sealed test sets; +26.2 against +20.7 after five rounds, with gains per round shrinking | Operators, permitted orders, acceptance rules, evaluator, budgets |
| [Execution-grounded RL](https://arxiv.org/abs/2601.14525) | Reward; earlier trajectories in the prompt gave no clear gain | Open, but collapsed to two ideas | Average reward rose, best did not | Tasks, reward, evaluation |
| [SEAL](https://arxiv.org/abs/2506.10943) | Dropped (zero reward) | Fixed edit format | Two rounds, diminishing returns | Tasks, answers, tools, inner training |

Two patterns stand out [I]. Systems with well-measured transfer mostly work inside closed menus. Systems that work in open code mostly keep the proposer frozen. EFT is the clearest exception, but it improves programs, not models.

### 2.2 Systems that rewrite agent code around a frozen model

**HyperAgents.** This is the most cited evidence that an improver improves, and it needs the most care. Improvers evolved on paper review and robotics were frozen and moved to maths grading. They reached 0.630 against 0.0 for the starting improver, and Table 4 shows that the improver, not the task agent, carries the gain (0.620 against 0.100) [M] ([HyperAgents, Sec. 5.2, Table 4](https://arxiv.org/abs/2603.19461)). The transfer is real.

What transferred seems modest. The paper says the improver receives the location of past results. In the released code the argument exists but never enters the instruction [M] ([meta_agent.py](https://github.com/facebookresearch/HyperAgents/blob/main/meta_agent.py)). In the released logs, all five transferred improvers begin with an edit that restores it, and four of five never edited that file again on that lineage [M, our count] ([logs](https://drive.google.com/drive/folders/164fKQWgLM18foOzSnpv0F_I3TNpX8u8-)). The authors instead credit memory and performance tracking [C] ([HyperAgents, p. 11](https://arxiv.org/abs/2603.19461)). An independent study reran the main ablation. It reproduced the gap, then found that one added sentence naming the results path "substantially narrows the gap" [M] ([Waiting for Gödel, Sec. 4.4](https://arxiv.org/abs/2612.06167)). **So much of the measured gain is probably restored feedback. That is strongly suggested, not proven** [I]: nobody has rerun the maths transfer test with an informed starting improver. After 200 steps, transferred and from-scratch runs did not differ significantly (0.640 against 0.610) [M], and the authors say they "do not yet establish unbounded or self-accelerating improvement" [C] ([HyperAgents](https://arxiv.org/abs/2603.19461)).

**Darwin Gödel Machine.** Coding scores rose from 20.0% to 50.0% on SWE-bench, and removing self-improvement or the archive hurt (39.0% and 23.0%) [M] ([Darwin Gödel Machine](https://arxiv.org/abs/2505.22954)). The paper assumes that better coding means better self-modification [C]. A later study tested related assumptions: DGM's selection rule correlated only 0.285 and 0.383 with how good an agent's descendants became, against 0.778 and 0.626 for a descendant-based rule [M] ([Huxley-Gödel Machine, Table 1](https://arxiv.org/abs/2510.21614)). The released code also contains three hand-written improvement requests that we did not find in the paper. In the released run, four of the six steps on the winning lineage came from them, although the largest jump did not [M, our reading] ([code](https://github.com/jennyzzt/dgm/blob/main/DGM_outer.py), [logs](https://drive.google.com/drive/folders/1Kcu9TbIa9Z50pJ7S6hH9omzzD1pxIYZC)).

**RSI-Opt.**† An archive search evolves a policy that an LLM uses to edit optimizers during training. For the model it evolved with, training-suite scores rose at every checkpoint (+10.48, +11.49, +13.91, +14.33). Held-out machine-learning scores peaked after one generation (+8.71, +9.75, +7.51, +8.23), and the all-held-out score fell from +5.22 to +4.87. **With two other models the same policy raised held-out scores**: GPT-5.5 from -0.36 to +3.11, GPT-6.1 from +0.80 to +4.30 [M] ([RSI-Opt, Table 3](https://arxiv.org/abs/2610.32026)). A fair reading is that written policy moved knowledge from a stronger model to others, while showing no lasting held-out gain for its own [I]. The authors state that it works "without modification of the meta-agent's own improvement procedure" and that a matched-budget control is missing [C]. There was one evolution run.

**RSI-Harness.**† This is the most direct positive claim for a text-and-code improver. Frozen checkpoints of the improver, restarted from the same point, gained +1.3, +2.6, +4.1 and +6.2, and the last one beat the first in all six transfer settings [M] ([RSI-Harness, Table 12, Fig. 5](https://zenodo.org/records/24686629)). What it learned was procedural: near-duplicate edits fell from 31.0% to 9.8%, and naming a target failure rose from 8.2% to 86.2% [M]. Three cautions apply. The code is not public. The interval against the strongest baseline includes zero on every backbone. And one figure does not reconcile: the hand-written improver's own row implies a gain of 5.3 points, but the table prints 4.2 [I, our arithmetic]. If 5.3 is right, the learned improver's lead over a hand-written one is about 0.9 points, not 2.0. We cannot tell which figure is wrong.

**Independent tests of "improving at improving".** "Waiting for Gödel"† let initial and evolved editors edit the same targets, across five models and three benchmarks. Evolved editors "are not reliably better than the initial one when it comes to improving at improving", though they used fewer tokens [M] ([Waiting for Gödel](https://arxiv.org/abs/2612.06167)). A study of web-search agents† found that some evolved creators beat the first one, but the gains "do not accumulate across generations" [M] ([Improving the Improver](https://arxiv.org/abs/2612.14010)). A matched-budget study† of a self-applying improver found +0.003 (90% CI [-0.027, +0.032]) [M] ([Zhao and Ou](https://arxiv.org/abs/2612.04773)). AIDE2† called its own comparison inconclusive (0.780 against 0.782) [M] ([AIDE2](https://arxiv.org/abs/2609.26457)). These do not flatly contradict RSI-Harness. That work starts from a deliberately naive improver and measures 50-step runs, while "Waiting for Gödel" measures single edits from an informed start [I]. **The common reading is that a weak starting prompt leaves room for gains that amount to rediscovering a competent prompt** [I].

**MetaRSI.**† This is the closest published system to the project's five categories, and it was under-described in our first notes, so we read its key sections again. One model plays every role. It can write training data, edit its scaffold (prompt, memory, tools) and fine-tune its own weights, and a further level rewrites how these changes are proposed and scheduled. Its declared options for weights include optimizer, learning-rate schedule and curriculum, but the experiments used only LoRA fine-tuning [M] ([MetaRSI, Table 1, Sec. 5.1](https://arxiv.org/abs/2609.06396)).

It gained +10.9 points on sealed test sets. A fixed human order and a static router each gained +7.3, and a random order +4.5, over five seeds [M] ([MetaRSI, Table 3](https://arxiv.org/abs/2609.06396)). It also ran the right test for an improver: the same system, improved by the original and by the revised improver under the same budget. The revised one gained +7.2 against +4.9. Over five rounds its lead grew to 5.5 points (+26.2 against +20.7), although gains per round fell in both arms, to +1.4 and +0.7 [M] ([MetaRSI, Sec. 5.4, Fig. 11](https://arxiv.org/abs/2609.06396)).

**This is the strongest reported evidence against saying that improving the improver never pays.** Its limits: no interval is printed for this test; every round uses the same four benchmarks, so nothing shows that the revised improver helps on new kinds of problem; and there is no arm in which the improver is revised at random [I]. The authors say that the update changed "the size of the step, not where the improver looks", and that "the loop cannot bootstrap knowledge it does not contain" [C]. In SpecRSI's comparison, MetaRSI also beat a frozen improver over 20 rounds (29.6 against 21.2 points) [M] ([SpecRSI](https://arxiv.org/abs/2610.16491)). That frozen improver was SpecRSI's own, so it is not a clean test of MetaRSI's revision [I].

### 2.3 Learned optimizers

Learned optimizers are the oldest answer to your question: train a rule by the outcome of the training it produces. VeLO used about 4,000 TPU-months and beat a 1,000-trial tuned baseline on more than 85% of its benchmark tasks, which resemble its training tasks [M] ([VeLO](https://arxiv.org/abs/2211.09760)). An independent test on four workloads found that it needs problem-specific tuning and is not faster at reducing training loss [M] ([Rezk et al.](https://arxiv.org/abs/2310.18191)). The same test's validation time-to-target scores favour VeLO (0.71 against 0.49 for NAdamW). A later library paper puts it level with or ahead of Adam on a 355M language model (loss 2.89 against 2.91) [M] ([PyLO](https://arxiv.org/abs/2506.10315)). Its value far from its training tasks remains disputed.

Two lessons carry over. First, breadth has limits: VeLO's failures "all occur when VeLO is asked to optimize tasks which are very unlike tasks in its meta-training distribution" [C] ([VeLO, p. 14](https://arxiv.org/abs/2211.09760)). Second, structure can replace breadth. Celo2 meta-trained on four tiny tasks in 4.5 GPU-hours and was evaluated on models up to 1.3B parameters, but a person must tune its step size [M] ([Celo2](https://arxiv.org/abs/2602.19142)). The content learned was largely familiar: momentum, clipping, schedules and learning-rate adaptation [M] ([Reverse engineering](https://arxiv.org/abs/2011.02159)).

On self-improvement the record is thin. One 2020 system trained a new optimizer about as well as a hand-tuned Adam setup did, which is parity, not acceleration [M] ([Metz et al. 2020](https://arxiv.org/abs/2009.11243)). A 2021 system trained a population on itself, and its authors claim accelerating learning, but we found no fixed-optimizer control and it was evaluated on training tasks [C] ([Metz et al. 2021](https://arxiv.org/abs/2101.07367)). VeLO's authors conclude that self-improving optimizers are "currently out of reach" because training an optimizer "is too far out of distribution" [C] ([VeLO, App. H](https://arxiv.org/abs/2211.09760)).

### 2.4 Self-referential weight matrices

These networks change the weights that do the changing. The modern version is trainable, but the right control is DeltaNet, whose modifier is fixed, and results are about equal. DeltaNet scored 97.2 and SRWM 97.4 on Omniglot, 62.7 and 61.4 on five-shot Mini-ImageNet, and 18.6 and 20.0 on unseen levels of six games (standard deviations 1.7 and 1.8) [M] ([SRWM](https://arxiv.org/abs/2202.05780)). No paper we read compares the self-modification rule late in an episode with the same rule early on. **"Can modify its own modifier" is well shown. "Gets better at modifying" is not** [I].

Two relatives matter. VSML trains a small shared rule that works on datasets with no shared structure, then freezes it [M] ([VSML](https://arxiv.org/abs/2012.14905)). The 1997 success-story algorithm undoes changes that are not followed by faster reward, and kept only about 16% and 6% of its modifications [M] ([Success-story algorithm](https://doi.org/10.1023/A:1007383707642)). Its authors note that it is hard to find out how far the system uses self-modification to learn self-modification [C].

Recent work lets LLMs edit their own weights. Self-WSP† raised GSM8K accuracy from 11.8 to 62.2 in its best model. In a second setup random search did as well on GSM8K (32.8 against 31.9), though not on MATH500. A frozen-editor control showed "no clear benefit" from editing the editor [M] ([Self-WSP](https://arxiv.org/abs/2611.28833)). R3† selected models by their skill at repairing other models. Its score rose 56.8% on the selection set and 8.3% on fresh seeds (+0.0053) [M] ([R3](https://arxiv.org/abs/2612.35479)). That drop shows why selection scores cannot be trusted.

### 2.5 Meta-learning

DiscoRL is the strongest evidence that a genuinely useful learning rule can be found by experience. A rule discovered on 57 Atari games transferred to unseen ProcGen games. Using 57 toy grid worlds instead gave "significantly worse performance" on Atari [M] ([DiscoRL](https://www.nature.com/articles/s41586-025-09761-x)). So it is variety and richness, not the number of tasks alone, that matters. The outer learner that found the rule did not improve.

Meta-learners also take shortcuts. A meta-learner can memorise its training tasks and look better in training than one that adapts [M] ([Yin et al.](https://arxiv.org/abs/1912.03820)). Controlled studies find thresholds at which general learning appears: about 2^13 tasks in one classification setting [M] ([GPICL](https://arxiv.org/abs/2212.04458)) and 2^14 to 2^15 in 8-dimensional regression [M] ([Raventós et al.](https://arxiv.org/abs/2306.15063)). Those numbers should not be carried over to editing models [I].

What the learner may see also matters. MetaGenRL keeps the rule separate from the agent and scored 2363 on an unseen environment. RL^2, which mixes them, scored 5 [M] ([MetaGenRL](https://arxiv.org/abs/1910.04098)). SEAL trains a language model to write its own fine-tuning data. It reached 72.5% on a tiny ARC subset against 20% untrained, but a fixed human configuration scores 100% there [M] ([SEAL, Table 1](https://arxiv.org/abs/2506.10943)).

### 2.6 AutoML and architecture search

The original search controller starts from random weights and learns afresh for each task ([NAS-RL](https://arxiv.org/abs/1611.01578)). In narrow human-designed spaces, well-run random search roughly matches specialised methods [M] ([Li and Talwalkar](https://arxiv.org/abs/1902.07638)). One cause is the space itself, which is "sufficiently constrained so that even a random architecture in this space provides good results" [C] ([Yu et al.](https://arxiv.org/abs/1902.08142)). The other is noisy feedback. Shared-weight scores were uncorrelated with true ranking in one space (τ = -0.004). With true scores, the chance of beating random rose from 0.07 to 0.90 for one method [M] ([Yu et al.](https://arxiv.org/abs/1902.08142)). **A cheap evaluation that does not rank changes correctly trains the improver on noise** [I].

Transfer has been shown. T-NAML's pretrained controller was fastest on 12 of 13 new tasks, and at least ten times faster on 9 [M] ([T-NAML](https://arxiv.org/abs/1803.02780)). OptFormer learned from about 750K studies and predicts unseen functions better than a Gaussian process, but it beat all baselines only when a hand-written acquisition rule used its predictions [M] ([OptFormer](https://arxiv.org/abs/2205.13320)). This knowledge says which options tend to work, not why, and cannot name an option outside the menu [I].

AutoML-Zero is the opposite case. It evolved backpropagation from simple operations in a restricted setting, and beat random search by up to 23,000 times in sparse spaces [M] ([AutoML-Zero](https://arxiv.org/abs/2003.03384)). Its mutation operator never learns. It invents without accumulating [I].

LLM-driven search adds a warning. Independent samples from a strong model matched or beat an evolutionary system on 4 of 9 maths problems at equal cost, and samples that see earlier programs did so on 6 of 9 [M] ([Simple Baselines](https://arxiv.org/abs/2602.16805)). An older study with weaker models found the reverse [M] ([Zhang et al. 2024](https://arxiv.org/abs/2407.10873)).

### 2.7 The works closest to the question

**LM2LM**† is the nearest published answer for *model* improvement. A 27B proposer is trained by RL on 40 language-model training tasks. The reward is a prediction by a frontier model, corrected with 200 real runs. On held-out tasks its average real gain was 17.06, against -7.94 untrained and 6.51 for GPT-6-sol [M] ([LM2LM, Table 1](https://arxiv.org/abs/2610.23344)). On a model family removed from training it scored 53.72 against 21.63 for GPT-6-sol given the records [M]. It learned conditional behaviour: one optimizer change rose from 7% to 78% of proposals on a family where it helps and fell to 0% on a family where it does not [M].

Four limits belong next to those numbers. **Fine-tuning on the same real outcomes without this scheme was worse than no training** (-22.95, and -12.19 for supervised training) [M]. The action space is a library that people curated. The lead is uneven: it won on 62.5% of unseen-family states, and on NanoChat it scored -1.89 against 0.74 [M]. And the frontier model that supplies the reward contributes part of the knowledge [I]. The trained proposer was not applied to its own training.

**Evolution Fine-Tuning** (EFT, whose models are called Finch) trains 2B to 27B models on 30,445 search steps from 355 program-optimisation tasks. On 22 evaluation tasks they beat their untrained versions by 10.7 to 20.8 points. Going from 15 to 355 training tasks added 14.1% on average [M] ([EFT](https://arxiv.org/abs/2606.29082)). This is the best evidence that task number matters in open code. The steps came from a 397B teacher, though, and we found no control that separates "learned to improve" from "learned to code like the teacher" [I]. Some evaluation tasks are close relatives of training tasks. The paper says that training excludes 16 tasks but evaluates 22. On the one group with no listed counterpart, five of six model sizes gained (+13.9 to +32.5) and one lost 0.5 [M].

**ThetaEvolve** trains the proposer on its *own* outcomes. A 1.5B model trained by RL on one circle-packing problem also improved average performance on unseen problems, and neither a format reward nor RL in a static environment produced this [M] ([ThetaEvolve, Sec. 4.3](https://arxiv.org/abs/2511.23473)). The authors call it "a positive signal" [C]. The transfer figure covers one small model and two unseen problems, in mathematics. No second generation is tested [I].

**SpecRSI**† trains the improver of an agent system. From the same starting agent, the trained improver gained 1.20 pp more than before training ([1.112, 1.288], five seeds). Over 20 rounds the updated version reached 42.1 pp against 21.2 for the frozen one [M] ([SpecRSI](https://arxiv.org/abs/2610.16491)). This is the best same-start evidence that an improver with learned weights gets better. The 1.20 pp interval is on the score being searched, not held-out data, and a fixed human-written rule does the training.

**Execution-grounded RL** shows a failure mode. Rewarding a 30B model with real experiment results raised the average, but the best result showed no clear trend, and the ideas collapsed: 51 of 128 were one of two common ideas at the start, 119 of 128 at epoch 68 [M] ([Execution-grounded RL](https://arxiv.org/abs/2601.14525)). LM2LM trained on 40 tasks, this work on one per run. That diversity prevents collapse is plausible but tested by neither [I].

**Other trained proposers** support the first half of the question. MetaEvolve found that corrupting the history of past attempts hurts (16.92% to 8.86%), which suggests that using past attempts is a learnable skill [M] ([MetaEvolve](https://arxiv.org/abs/2607.21971)). Harness-R1† trained a harness editor that raised average success from 44.3 to 53.6, against 48.8 for the best frontier editor [M] ([Harness-R1](https://arxiv.org/abs/2608.02276)). AutoLLMResearch† cut regret from 0.247 to 0.035, choosing settings from fixed menus on the same four task types [M] ([AutoLLMResearch](https://arxiv.org/abs/2605.11518)). PESTO† learned from research papers through judged answers (41.02 to 54.02), while plain pretraining on those papers did not help (40.30) [M] ([PESTO](https://arxiv.org/abs/2612.15445)).

## 3. What a generator needs to know

All five modification categories stay core requirements of the project. One finding runs across them: **useful knowledge is mostly a rule plus the condition under which it holds** [I]. A generator that stores only "change X gave gain g" will apply it where it hurts. It therefore has to observe the target's current state, not only its score.

### 3.1 The five categories

| Category | Knowledge required [I] | General or conditional? | Does any model have it? |
|---|---|---|---|
| Weights and optimisation | What the current recipe already does; how scale changes step size, regularisation and initialisation | One general rule exists, with stated limits; most are conditional | Best supported: LM2LM, within a human library |
| Memory and representation | What to keep, at what level of abstraction; when plasticity is being lost | Conditional on content and setting | Partial: narrow learned continual-learning rules; frozen LLMs design text memories |
| Execution and inference | Task difficulty; whether the checker can be trusted; when more search hurts | Conditional on difficulty and checker | Partial: self-correction and harness editing can be trained |
| Learning procedures | When order, data choice or loss matters; budget and noise | Conditional; ordering by difficulty is not a general gain | Weak: small or uneven results |
| Its own improvement mechanism | Which experiment to run next; how to use feedback; when to act on a diagnosis | Little evidence either way | Weakest: small, in-search or null results |

**Weights and optimisation.** A scaling theory keeps many optimal hyperparameters stable as models grow, but its authors say that regularisation should not be expected to transfer [M/C] ([Tensor Programs V](https://arxiv.org/abs/2203.03466)). That rule was derived, not learned. Conditional cases are more common. One optimizer change was predicted to gain 0.018 on NanoChat from other families' records, but it lost 0.036, because that model already used it [M] ([Research world models, Sec. 3.2.2](https://arxiv.org/abs/2610.12235)). A learning-rate change helped all 15 runs on one family and 1 of 8 on another [M] ([LM2LM, Table 6](https://arxiv.org/abs/2610.23344)). Agents rarely go deeper: 8.7% of 263 classified submissions touched the update rule, while 74.1% touched hyperparameters [M] ([AI4AI-Bench](https://arxiv.org/abs/2608.20318)).

**Memory and representation.** Standard training can lose the ability to learn at all. One network fell from 89% on an early task to 77% on the 2,000th, and regularisation or resetting idle units helped [M] ([Dohare et al.](https://arxiv.org/abs/2306.13812)). A continual-learning rule can be meta-learned, but its generalisation depends on the diversity of its training data [M/C] ([Irie et al.](https://arxiv.org/abs/2312.00276)). For text memory, abstract insights transfer and raw traces often hurt; the average gain is 3.7% [M] ([Memory Transfer Learning](https://arxiv.org/abs/2604.14004)). The next table shows the evidence on both sides, because "add a memory" is often assumed to help.

| Study | Memory helped | Memory hurt or did nothing |
|---|---|---|
| [Role of memory in ML agents](https://aclanthology.org/2026.findings-acl.525/) | Valid submissions 91.27 to 94.80; bug rate 46.72% to 24.02% | Medal rate 34.40 to 22.95 for the tree-search agent |
| [ML-Master 2.0](https://arxiv.org/abs/2601.10402) | Medals 72.7% with cross-task memory, 54.5% without (one run each, 22 tasks) | None reported |
| [DejaVuBench](https://arxiv.org/abs/2612.10884) | Detailed feedback raised pass rates, for example 46.7% to 80.0% | With pass/fail feedback, about equal to best of 10 fresh tries |
| [Little Scientist](https://arxiv.org/abs/2608.16951) | None | A kept causal notebook lowered the mean top score (0.8027 with it, 0.8606 without) |

**Execution and inference.** The best strategy depends on how hard the question is, and choosing per question was over four times more efficient than best-of-N [M] ([Snell et al.](https://arxiv.org/abs/2408.03314)). More search can hurt when the checker is exploitable [M]. Self-checking without an outside signal lowered GPT-4 on GSM8K from 95.5 to 89.0 [M] ([Huang et al.](https://arxiv.org/abs/2310.01798)). RL can train the skill: the change from first to second attempt went from -11.2% to +4.4% [M] ([SCoRe](https://arxiv.org/abs/2409.12917)).

**Learning procedures.** On standard benchmarks random order does as well as a curriculum; order helps under short budgets or noisy labels [M] ([When Do Curricula Work?](https://arxiv.org/abs/2012.03107)). Left free, agents do not explore learning procedures: every agent in one benchmark used supervised fine-tuning as its main approach [M] ([PostTrainBench](https://arxiv.org/abs/2603.08640)).

**Its own improvement mechanism.** Untrained LLMs explore badly: GPT-4 stopped trying the best option in over 60% of simple bandit runs [M] ([Krishnamurthy et al.](https://arxiv.org/abs/2403.15371)). Relevant records helped more than extra reasoning: rank correlation rose from 0.609 to 0.892 with records, but only to 0.648 with maximum effort, in one environment [M] ([Research world models](https://arxiv.org/abs/2610.12235)). Agents also fail to act on what they see. In 82.5% of 800 analyses, the agent found a critical problem and still reported the unrevised conclusion [M] ([AutoResearchEval](https://arxiv.org/abs/2608.14905)).

**Diagnosis** cuts across all five. Detecting a failure, naming its cause and acting on it can each fail alone [I]. The best causal evidence says that diagnosis pays off mainly once a model is *trained* to use it. Hiding the content of diagnostic results cost an outcome-only RL agent 1.6 points and an agent trained with turn-level credit 14.8. Merely giving untrained frontier models the tools reduced their success [M] ([MLToolBench](https://arxiv.org/abs/2609.36679)). We found no benchmark that asks for the cause of an underperforming training run from its curves and logs.

### 3.2 Four ways to acquire it

| Route | Evidence for | Evidence against or limits | Our reading [I] |
|---|---|---|---|
| Meta-training on many improvement problems | [LM2LM](https://arxiv.org/abs/2610.23344), [EFT](https://arxiv.org/abs/2606.29082); [ML-Agent](https://arxiv.org/abs/2505.23723) (3, 6, 9 tasks gave about 3%, 6%, 16% held-out gain) | Can overfit: +13% on training tasks, -12% held out for one starting model ([ML-Agent](https://arxiv.org/abs/2505.23723)); collapse ([Execution-grounded RL](https://arxiv.org/abs/2601.14525)); reward predictors drift below chance ([LM2LM](https://arxiv.org/abs/2610.23344)) | Works when tasks vary and reward stays calibrated |
| Pretraining | Best model gets the direction right for 82% of 288 ideas ([Bansal et al.](https://arxiv.org/abs/2610.22599)); mean rank correlation 0.63 with no records ([Research world models](https://arxiv.org/abs/2610.12235)) | Explains half the variance at best ([Bansal et al.](https://arxiv.org/abs/2610.22599)); chance level on post-cutoff research ideas under strict scoring, 77% after fine-tuning ([Wen et al.](https://arxiv.org/abs/2506.00794)) | Real but partial; prediction is not invention |
| Structured curricula | Automatic curricula beat uniform sampling in a very large task space ([AdA](https://arxiv.org/abs/2301.07608)) | Popular curriculum scores track success rate, not regret ([No Regrets](https://arxiv.org/abs/2408.15099)); marginal in supervised learning ([When Do Curricula Work?](https://arxiv.org/abs/2012.03107)) | No direct test for improvement knowledge |
| Experimental experience | Records from other environments raised rank correlation from 0.628 to 0.729 ([Research world models](https://arxiv.org/abs/2610.12235)); in gene-perturbation work, real feedback gave 29.3 discoveries, shuffled 18.4 ([Wainrib et al.](https://arxiv.org/abs/2603.26177)) | Shuffled outcomes made no difference for earlier models ([Gupta et al.](https://arxiv.org/abs/2509.21403)); out-of-family records did not improve proposals (2.97 against 3.53, [LM2LM](https://arxiv.org/abs/2610.23344)) | Helps prediction more readily than proposal |

**Meta-training** has the most direct support, and the result depends on the method. **Pretraining** supplies most of the content in every LLM system here. Learned optimizers and rules show that content can also be learned from random weights, but only for one kind of change [I]. **Curricula** remain untested for this purpose: we found no study that applies one to model-improvement tasks and tests for transferable principles. **Experience** works best when it says more than a score, and when it includes failures.

On failures, the trained systems agree. EvoTune uses failed programs as the losing side of preference pairs [M] ([EvoTune](https://arxiv.org/abs/2504.05108)). AutoLLMResearch penalises every bad trial through regret [M] ([AutoLLMResearch](https://arxiv.org/abs/2605.11518)). EFT shows both sides. Adding no-change and worsening steps to imitation training damaged one result (0.381236 to 0.492126, lower is better), while using worse steps as negatives raised another score from 24.56 to 37.30 [M] ([EFT, Tables 2-3](https://arxiv.org/abs/2606.29082)). **Failures help as contrast and hurt when imitated** [I].

No study compares the four routes on the same improvement tasks with equal compute. No study trains a generator from scratch to hold general improvement knowledge as rules.

## 4. What our own projects show

### 4.1 What was actually tested

**The linear project** (`research/rsi_*.md`) meta-trained networks to learn small regression problems from a stream, then froze their learning rule. Only their memories changed during use. No experiment let the rule itself change during use, or let the system propose, test and keep a change (`research/rsi_phases7_12_assessment.md:59-67`; `research/rsi_retrospective_2026-12-28.md:116-119`). The missing recursion is a consequence of that design, not a finding about neural networks.

**The speculative project** (`draftonrsi/reports/`) trained small generators that write weight edits for another network, the "solver". Only three experiments let a generator edit itself and then use the edited version. All three used a noise-free linear toy problem and changed 70 to 198 generator numbers. The key measure is the gain from using the changed generator as the updater, minus the gain when the original updater stays frozen:

| Experiment | What was tried | Self-changed minus frozen updater | Other result | File |
|---|---|---|---|---|
| First recursion test | 6 generations, 3 seeds | +0.0000 [0.0000, 0.0001] | Outside training gained 3 times more (+0.0166 against +0.0054) | `draftonrsi/reports/TASK9D_REPORT.md:13-22` |
| Larger editable part | 198 numbers instead of 70 | 0.0000 for both | Self-change +0.0044, outside +0.0172 | `draftonrsi/reports/TASK9F_REPORT.md:12-30` |
| Richer tasks, 40 accumulated steps | No check at each step, 3 seeds | -0.0014 | Self-change +0.052, or 93% of outside training; frozen updater 96% | `draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:23-30,92-104` |

In the last experiment, a direct test asked whether self-improved generators improve better. They did not: -0.0006 against the frozen route, with 3 of 9 pairs positive (`draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:31-35,152-163`). None of its 30 checkpoints was accepted, because all of them cost long-run accuracy, as outside training did.

**ModelRSI** (`results/modelrsi/`) has not run a generator on a model it could improve. Its finished experiments test hand-made learners and changes. **It is not a failure of an autonomous generator, because none has been tested.** One experiment, in `results/modelrsi/h2/diagnosis`, is unfinished. It asks whether Qwen3-1.7B names the right kind of change for a learner with one planted fault, and whether it does so because of the report it is given (`results/modelrsi/h2/diagnosis/PREREG.md:3-48`).

### 4.2 The six explanations

"Supported" below refers to narrower failures that we measured. **For the missing recursion, no explanation is established by the linear project, and two are contradicted within the tested range by the speculative one.**

| Explanation | Was it changed on purpose? | Supported by our experiments | Still a hypothesis |
|---|---|---|---|
| Insufficient prior knowledge | Task structure: yes. Knowledge of improvement: never | Hand-supplied task structure gave the largest gains in the linear project | That lack of improvement knowledge blocked recursion |
| Insufficient learning feedback | Yes, for solving and for choosing among known options | Richer or correct feedback helped in several places | That rewarding "better improver" would have produced one |
| Restricted expressiveness | Yes, at small scale | Early generators could not express a known good edit. As the cause of missing recursion: contradicted within the tested range | That edits outside a menu are needed |
| Limited task diversity | Only within one linear family | Richer tasks gave about 3 times more room to improve | That diversity would give recursion or transfer |
| Excessive verification cost | The checking rule: yes. Cost: no | Cost limits certification (mostly calculated). As the cause of missing recursion: contradicted | That cheaper checks would matter elsewhere |
| Inadequate accumulation | Weight changes and task memory: yes. A store of discoveries: never | Accumulating changes raised gains from 10% to 93% of outside training | That a reusable store speeds up discovery |

**Prior knowledge: hypothesis only for our question.** In the linear project, a hand-designed strategy memory took one gain from -2% to 77% (`research/rsi_phase3_findings.md:84-90`). A pretrained backbone was no better than a random one (`research/rsi_phase10_findings.md:93`). In the speculative project, the generator's proposals were level with the best of 8 random directions (`draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:155`). No run compared generators with more and less knowledge of improvement. The literature makes this explanation plausible, since every strong LLM proposer starts from pretraining, but no study we read isolates that factor for improvement.

**Feedback: partly supported.** A solver's encoder reached 0.964 after direct supervision, against 0.213 before (`draftonrsi/reports/TASK5E_REPORT.md:7-25`, `draftonrsi/reports/TASK5F_REPORT.md:7-22`). When choosing repairs for known faults, a full report beat scores alone by 0.057 and shuffled reports by 0.113 (`draftonrsi_t10/draftonrsi/reports/TASK10_DISCOVERY_REPORT.md:30-51`). On the other side, supervision with true gradients added nothing to a learned writer, on one seed (`research/rsi_phase13_r0_findings.md:12-30`). No generator was ever rewarded for becoming a better improver. The literature agrees that informative feedback helps ([DejaVuBench](https://arxiv.org/abs/2612.10884)) and shows that improver-specific training can work ([SpecRSI](https://arxiv.org/abs/2610.16491)).

**Expressiveness: necessary at times, never sufficient.** The first generator's form could not express a known good edit (alignment at most 0.245, against 0.951 for a free table) (`draftonrsi/reports/TASK7POCD_REPORT.md:16-23,67-87`). But nearly tripling the self-editable part added nothing, and edits that reached 93% of outside gains still showed no recursion. Inventing a change outside a menu was never tested.

**Task diversity: the largest gap between our tests and the literature.** Our training used about 3 to 5 synthetic kinds in the linear project (`research/rsi_phase4_log.md:15-16`) and one linear family for self-editing. EFT saw gains from 15 to 355 tasks ([EFT](https://arxiv.org/abs/2606.29082)), ML-Agent from 3 to 9 ([ML-Agent](https://arxiv.org/abs/2505.23723)), and learned optimizers up to thousands ([Metz et al. 2020](https://arxiv.org/abs/2009.11243)). Yet more variety is not automatically better. Adding shared worlds to our training made held-out transfer worse, on one seed (`research/rsi_phase6_findings.md:23-47`), and richer linear tasks still held one direction of improvement (`draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:45-80`). What probably matters is the number of *distinct useful changes*, not the number of tasks [I].

**Verification cost: a limit on proof, not the cause here.** Showing "no harm" within 2% needs about 239 paired units (`draftonrsi/reports/TASK7V_REPORT.md:144-148`). ModelRSI's planned certificates need 544 to 1,050 concept runs each; these are calculations, not measurements (`modelrsi/docs/H3_PLAN.md:93-107`). But removing per-step checks did not bring recursion. In real model training the cost is severe: LM2LM's authors estimate about 1.15 million GPU-hours for direct execution ([LM2LM, Sec. 1](https://arxiv.org/abs/2610.23344)).

**Accumulation: partly supported for task knowledge.** Carrying a learned input metric across tasks beat keeping only the last task's by 0.174 to 0.197 (`research/rsi_phase7_findings.md:120-132`). *What* is carried matters: the wrong family prior hurt (`research/rsi_phase6_findings.md:80-92`). No store of discovered improvement rules was ever built. The memory studies in section 3 show the same split.

### 4.3 Explanations the data support better

**There was almost nothing left to learn about improving.** This is the strongest explanation for the speculative project. The starting generator already proposed a step 83% as good as the outside direction, and there was one direction to find (`draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:45-80,152-163`). The architecture-search literature describes the same trap: in a space dense with good answers, random choice does nearly as well ([Yu et al.](https://arxiv.org/abs/1902.08142)). AutoML-Zero found the reverse in sparse spaces, where search skill matters ([AutoML-Zero](https://arxiv.org/abs/2003.03384)). So our null is what this literature would predict, and it says little about recursion where several distinct improvements exist [I].

**Solving and improving were unrelated skills.** Across 38 updaters, skill at teaching solvers did not predict skill at improving generators (-0.09 [-0.33, 0.20]) (`draftonrsi/reports/TASK9E_REPORT.md:115-119`). This is a correlation. HGM reports only weak links between an agent's score and its descendants' ([Huxley-Gödel Machine](https://arxiv.org/abs/2510.21614)), and "Waiting for Gödel" finds that evolution mainly made editors cheaper, not better ([Waiting for Gödel](https://arxiv.org/abs/2612.06167)).

**What was learned was generic.** One fixed edit beat task-specific generators in three experiments (`draftonrsi/reports/TASK7POC_REPORT.md:57-68`; `draftonrsi/reports/TASK7HB_REPORT.md:13-45`; `draftonrsi/reports/TASK7SF_REPORT.md:106-148`). Swapping in another task's examples changed nothing. This resembles the collapse onto two ideas in execution-grounded RL ([Execution-grounded RL](https://arxiv.org/abs/2601.14525)) [I].

**The proposer stopped working once the model moved.** Usable proposals fell from 100% to 0.5% after a drift of 0.05 (`draftonrsi/reports/TASK8_REPORT.md:282-288`). The cause was not tested, but VeLO also struggles from a non-random starting state ([VeLO, p. 16](https://arxiv.org/abs/2211.09760)).

**Conventional rules were already close to the best possible.** In the linear project, trained geometry beat untrained by only 0.006, with about 0.03 of room (`research/rsi_phase10_findings.md:47-62`). A hand-coded version with nothing learned beat the trained one on two of four family types (`research/rsi_phase3_findings.md:59-64,76-78`), and a learned write rate was matched by a tuned conventional rule (`research/rsi_phase11_findings.md:13-24`).

### 4.4 Positive results worth keeping

- **A learned update rule transferred** to unseen tasks of the same linear type and beat ordinary optimizers at equal steps (error 0.037 against 0.156), though not at equal time, on one seed (`draftonrsi/reports/TASK6CT_REPORT.md:7-24,109-118`).
- **A learned write correction transferred** to unseen worlds and function classes, on three seeds (-0.0083, -0.0083, -0.0068). It fell short of its registered size of 0.010 (`research/rsi_phase12_lw_findings.md:8-20`; `research/rsi_phase12_lwx_findings.md:70-83`). It is the closest thing we have to transferable improvement knowledge, and it is one narrow skill.
- **Memory carried across tasks causes faster later learning.** Swapping in another world's memory removed 63% and 74% of the effect (`research/rsi_phase7_findings.md:120-132`).
- **Self-editing can match outside training** (93%), but so can a frozen updater (`draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:92-104`).
- **A diagnosis report helps** choose among known repairs for known faults, but not for unseen fault families (0.155, equal to always choosing one option) (`draftonrsi_t10/draftonrsi/reports/TASK10_GATE2_REPORT.md:17-41`).
- **Rehearsing old examples largely fixed forgetting** in ModelRSI (retention .470 against .009). This was a hand-made change (`results/modelrsi/replay/REPORT.md:6-20`).

### 4.5 Where our documents claim more than the data

- The linear retrospective says one pilot "confirmed" that the remaining gap is mostly missing information. That pilot had one seed and says that it is *not* an information limit (`research/rsi_retrospective_2026-12-28.md:130-131`; `research/rsi_phase13_r0_findings.md:28-30`).
- Two linear documents blame a vanishing gradient for a failed reset gate. No gate was retrained with it repaired (`research/rsi_phase9_findings.md:82-88`).
- One linear document calls a gain "compounding over tasks". A follow-up found that it plateaus, then shrinks (`research/rsi_phase12_lwx_findings.md:149-155`).
- A component table in the nonlinear-families study was withdrawn by its own correction and should not be quoted (`research/rsi_phase4_findings.md:21-24,44-52`).
- The final toy-system summary says that it "found and installed line search autonomously". It switched on a hand-written option, random choice did as well, and it lost at equal compute (`draftonrsi_t10/draftonrsi/reports/TASK10_FINAL_SUMMARY.md:27`; `draftonrsi_t10/draftonrsi/reports/TASK10_DISCOVERY_REPORT.md:67-93`).
- The audit of that system calls weight edits the only confirmed route (+0.016). Three of its five seeds break the long-run accuracy limit used to reject other options (`draftonrsi_t10/draftonrsi/reports/TASK10_AUDIT.md:46-50`; `draftonrsi_t10/draftonrsi/runs10/audit_confirm.json`).
- The 93% and 96% figures compare three seeds with one outside run, and step size changed together with the acceptance rule (`draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:104`).
- The ModelRSI README says its second benchmark passes its checks. The later difficulty check did not validate it (`modelrsi/README.md:11`; `results/modelrsi/env_v2/difficulty/REPORT.md:5-31`).

## 5. The research gap

### 5.1 Solved, partly solved, unsolved

| Status | Statement | Qualifying evidence |
|---|---|---|
| **Solved** | A proposer can learn from other problems which *known* options to try first | [T-NAML](https://arxiv.org/abs/1803.02780), [OptFormer](https://arxiv.org/abs/2205.13320), [FSBO](https://arxiv.org/abs/2101.07667): held-out tasks with controls |
| **Solved** | A useful learning rule can be found by meta-training and used on unseen tasks | [DiscoRL](https://www.nature.com/articles/s41586-025-09761-x), [VSML](https://arxiv.org/abs/2012.14905), [VeLO](https://arxiv.org/abs/2211.09760), within limits of distance |
| **Solved** | A system can alter the part of itself that does the altering | [SRWM](https://arxiv.org/abs/2202.05780), [Self-WSP](https://arxiv.org/abs/2611.28833), [HyperAgents](https://arxiv.org/abs/2603.19461) |
| **Partly solved** | A neural proposer trained on outcomes improves on held-out problems in open code | [EFT](https://arxiv.org/abs/2606.29082) (teacher's outcomes; programs); [ThetaEvolve](https://arxiv.org/abs/2511.23473) (own outcomes; one training problem) |
| **Partly solved** | A trained proposer transfers for *model* improvement | [LM2LM](https://arxiv.org/abs/2610.23344): one unseen family, a human library, uneven |
| **Partly solved** | An improver becomes measurably better | [MetaRSI](https://arxiv.org/abs/2609.06396) (sealed tests, five rounds, same benchmarks), [SpecRSI](https://arxiv.org/abs/2610.16491) (in-search), [RSI-Harness](https://zenodo.org/records/24686629) (no code, one inconsistency), [R3](https://arxiv.org/abs/2612.35479) (+0.0053), against nulls in [Waiting for Gödel](https://arxiv.org/abs/2612.06167), [Improving the Improver](https://arxiv.org/abs/2612.14010), [Zhao and Ou](https://arxiv.org/abs/2612.04773) |
| **Unsolved** | A generator discovers *new kinds* of model improvement, beyond its library, teacher or pretraining | Not shown in any work we read |
| **Unsolved** | Learned improvement knowledge raises the generator's own later ability to discover, over generations, on held-out problems | Not shown; several nulls. [MetaRSI](https://arxiv.org/abs/2609.06396) shows a growing lead over rounds, but on the same benchmarks |
| **Partly solved** | One generator covers all five modification categories | [MetaRSI](https://arxiv.org/abs/2609.06396) declares options in all five; only LoRA fine-tuning was run for weights, and no result is reported per category |
| **Unsolved** | How much prior knowledge, diversity and feedback trade off | No study varies them together |

### 5.2 Can a neural generator learn general principles, then get better at finding new ones?

**The first half: partly yes.** Generators have learned transferable improvement skill. What they learned looks like conditional preferences ("this helps here, not there") and working habits. Nobody has shown that they hold explicit general principles, or anything absent from their teacher, library or pretraining [I]. AutoLLMResearch's authors do claim "transferable principles", on the strength of two case studies [C] ([AutoLLMResearch, Sec. 5.2.1](https://arxiv.org/abs/2605.11518)).

**The second half: not shown, though MetaRSI comes close.** The evidence splits into two groups that rarely meet. Proposers with trained weights (LM2LM, EFT, ThetaEvolve) were trained and then stopped. Systems that revise their own improver (HyperAgents, RSI-Harness) keep model weights frozen. A few works sit between, and each lacks something. [MetaRSI](https://arxiv.org/abs/2609.06396) revises its improver and may fine-tune the model behind it, but it tests on the benchmarks it improves on, and what improved was how much each step gained, not the kinds of change it finds. SpecRSI keeps training its improver, by a fixed rule and on an in-search score. Learned optimizers have trained themselves, on training tasks or at parity. R3 lets a model edit its own weights, with a very small gain on fresh seeds.

**This narrows what could be claimed as new.** "A neural proposer can acquire transferable improvement skill from outcomes" already has direct support from EFT, and ThetaEvolve gives a positive signal for learning from a proposer's own outcomes. Neither can be presented as our discovery. Nor can "a system that changes data, scaffold and weights and also revises its own improver", which is [MetaRSI](https://arxiv.org/abs/2609.06396). What we did not find is the combination: improvement knowledge learned from outcomes, tested on held-out *model-improvement* problems, with a measured rise in the ability to find new kinds of change. Our search was a handful of targeted queries plus citation following. That is grounds for a hypothesis, not for a novelty claim.

Theory does not settle it. One analysis shows that no terminating test can accept only true improvements and also never miss one [C] ([The Self-Improvement Problem](https://arxiv.org/abs/2610.21646)). Nothing we read proves that useful self-improvement is impossible, or that it will compound.

## 6. Open questions and hypotheses for discussion

**This section proposes no architecture, design or implementation plan, on purpose.** It also does not assume that a pretrained LLM rewriting code is the direction. That choice stays open until you have reviewed the findings and formed your own hypotheses.

### 6.1 Candidate hypotheses

| Hypothesis (all unproven) | Evidence that bears on it | What would count against it |
|---|---|---|
| **H1. Improvement knowledge is conditional.** A generator must see the target's state to transfer. | For: [Research world models](https://arxiv.org/abs/2610.12235), [LM2LM](https://arxiv.org/abs/2610.23344). Mixed: [MetaGenRL](https://arxiv.org/abs/1910.04098) suggests that hiding task *content* helps | A generator that sees only scores transfers equally well |
| **H2. The number of distinct useful changes matters more than the number of tasks.** | For: our single-direction result; [DiscoRL](https://www.nature.com/articles/s41586-025-09761-x). Neither isolates it | Transfer rises equally with added tasks that all need the same change |
| **H3. Failures teach as contrast, not as examples.** | For: [EFT](https://arxiv.org/abs/2606.29082), [EvoTune](https://arxiv.org/abs/2504.05108) | Removing or shuffling failures makes no difference at equal data |
| **H4. Solving and improving are separate skills,** so improving needs its own training signal. | For: our correlation of -0.09; [Huxley-Gödel Machine](https://arxiv.org/abs/2510.21614); [SpecRSI](https://arxiv.org/abs/2610.16491) | Training only on solving reliably makes better improvers in a swap test |
| **H5. Recursion can appear only where the improver itself has room to improve.** | For: our nulls with a near-best starter; [RSI-Harness](https://zenodo.org/records/24686629) from a naive start; [MetaRSI](https://arxiv.org/abs/2609.06396), whose gains grow with the room a benchmark leaves. Against: [Waiting for Gödel](https://arxiv.org/abs/2612.06167) sees little beyond an informed prompt | Several known improvements, a clearly weak starter, enough budget, and still no gain over a frozen improver |
| **H6. Pretraining supplies content; experience mostly calibrates it.** | For: [MetaRSI](https://arxiv.org/abs/2609.06396)'s authors; our lack of any from-scratch example in language. Against: [AutoML-Zero](https://arxiv.org/abs/2003.03384) and [DiscoRL](https://www.nature.com/articles/s41586-025-09761-x) found useful content from outcomes | A generator without pretraining acquires equally transferable rules, or experience yields changes absent from pretraining |
| **H7. Diagnosis helps only if the generator is trained to act on it.** | For: [MLToolBench](https://arxiv.org/abs/2609.36679), [AutoResearchEval](https://arxiv.org/abs/2608.14905). Against: [AgentDebug](https://arxiv.org/abs/2509.25370) gained from diagnosis-guided retries | Accurate diagnosis helps untrained and trained generators equally |
| **H8. A tested, reusable store of discoveries speeds later discovery.** | Mixed: [ML-Master 2.0](https://arxiv.org/abs/2601.10402), [Memory Transfer Learning](https://arxiv.org/abs/2604.14004) for; [Role of memory in ML agents](https://aclanthology.org/2026.findings-acl.525/), [Little Scientist](https://arxiv.org/abs/2608.16951) against | An emptied or shuffled store does as well |

### 6.2 Open questions

- What counts as a *principle*, as opposed to a preference among options? Without a test for this, the central claim cannot be checked.
- What is the smallest prior knowledge with which learning to improve is possible at all?
- Does improvement knowledge learned in one modification category help in another?
- Can a cheap evaluation stay calibrated as the generator changes? LM2LM's fixed reward model fell from 0.72 to 0.37 pairwise accuracy [M] ([LM2LM, Sec. 4.5](https://arxiv.org/abs/2610.23344)).
- Can faster early learning and long-run accuracy be improved together? In our toy system they conflicted.

### 6.3 Controls a credible claim needs

| Control | Why | Source of the lesson |
|---|---|---|
| Swap improvers: same frozen improver versions, same targets, same budget | Rising task scores do not show a better improver | [Waiting for Gödel](https://arxiv.org/abs/2612.06167), [SpecRSI](https://arxiv.org/abs/2610.16491), our self-editing tests |
| A frozen-improver arm over several generations | Separates recursion from ordinary progress | [Self-WSP](https://arxiv.org/abs/2611.28833), [Improving the Improver](https://arxiv.org/abs/2612.14010) |
| An informed start: goal, result location and output format given | Restored feedback can look like self-improvement | [HyperAgents](https://arxiv.org/abs/2603.19461), [Waiting for Gödel](https://arxiv.org/abs/2612.06167) |
| A strong hand-written improver | A naive baseline inflates gains | [RSI-Harness](https://zenodo.org/records/24686629) |
| Random edits, and best-of-N from the untrained generator at equal compute | Prior plus selection explains much | [Li and Talwalkar](https://arxiv.org/abs/1902.07638), [Simple Baselines](https://arxiv.org/abs/2602.16805), [Little Scientist](https://arxiv.org/abs/2608.16951) |
| Nearest-task warm start and one fixed best edit | Simple transfer is strong | [FSBO](https://arxiv.org/abs/2101.07667), our fixed-edit result |
| Shuffled feedback, and shuffled or removed experience | Tests whether outcomes are used | [Gupta et al.](https://arxiv.org/abs/2509.21403), [Wainrib et al.](https://arxiv.org/abs/2603.26177), [MetaEvolve](https://arxiv.org/abs/2607.21971) |
| Teacher-imitation control | Separates improving from copying a stronger model | Missing in [EFT](https://arxiv.org/abs/2606.29082) |
| Held-out *families*, named in advance, and fresh seeds | Near relatives and selection inflate results | [EFT](https://arxiv.org/abs/2606.29082), [R3](https://arxiv.org/abs/2612.35479), [Winner's Curse](https://arxiv.org/abs/2610.09239) |
| Matched total budget, including training the improver | Gains can be bought with compute | [EvoTune](https://arxiv.org/abs/2504.05108), our equal-compute results |
| Rank agreement between cheap and full evaluation | A noisy proxy trains on noise | [Yu et al.](https://arxiv.org/abs/1902.08142), [LM2LM](https://arxiv.org/abs/2610.23344) |
| Measured headroom before training | Little room predicts a null | Our two projects |

## 7. Confidence and limits

**Overall confidence.** High: improvement knowledge is mostly conditional; pretrained LLMs have partial predictive ability. Medium: diagnosis content improves modifications after training; plain outcome reward narrows ideas (one direct study). Medium-low: meta-training gives transferable proposal ability. No support found: a generator that improves its own ability to discover principles.

**Read only in part.** ThetaEvolve and MetaRSI were read in their method and key results sections, not in full. So were MAML, RL^2, VSML and the PyLO paper, among others. DiscoRL was read without its supplement, and "Waiting for Gödel" without all of its appendix. For the survey behind section 3, cited sections were read, not every appendix. Code was inspected for HyperAgents, DGM and a few related systems, but SpecRSI's released code was not. We downloaded code but never ran it.

**Unreplicated preprints and shared authors.** Most 2026 results have no independent replication that we found. LM2LM and the research world-model paper ([Research world models](https://arxiv.org/abs/2610.12235)) share several authors and one organisation, and together they carry much of the positive case for *model* improvement. Celo2 and its relatives come from overlapping author groups. Some null results are thin too: the matched-budget study ([Zhao and Ou](https://arxiv.org/abs/2612.04773)) used one model and six problems, and its positive control failed.

**Unresolved inconsistencies in sources.**
- RSI-Harness: the hand-written improver's gain is printed as 4.2, but its own row implies 5.3.
- EFT: training excludes 16 tasks, but 22 are evaluated. Its gains are given as "%" in one place and as percentage points in another; we use points.
- AgentDebug: its summary cites 50.0% step accuracy, but its main table shows 45.0% ([AgentDebug](https://arxiv.org/abs/2509.25370)).
- HyperAgents: the paper and the released code disagree on what the first improver is told. An outside user also reports that test labels were reachable ([issue #39](https://github.com/facebookresearch/HyperAgents/issues/39)); we saw test-file names in some logs, which does not show that labels were used.

**Our notes differ in one place.** One note says that trained improvers do not recurse and recursive improvers are not trained. That holds for the systems that note covers. The note on self-referential systems adds partial exceptions (SpecRSI, R3, self-trained optimizers), so we use the weaker wording in section 5.2.

**Withdrawn or unverifiable.** arXiv 2505.02888 was withdrawn by its author because of an error in its main proof and must not be cited as evidence ([listing](https://arxiv.org/abs/2505.02888)). An item titled "Recursive Self-Improvement: The Foundations of Self-Transforming Intelligence" could not be confirmed on arXiv and is not used.

**Numbers not checked by machine.** Our counts from the HyperAgents and DGM logs were made by one reader and not recounted. Key figures for LM2LM, EFT, RSI-Opt, RSI-Harness, MetaRSI, SpecRSI and several others were rechecked against the saved papers; most other literature figures were read once. For our own work, the main numbers of the linear project's late phases were recomputed from raw data, and the headline numbers of the speculative project's later experiments were matched to raw files. The speculative project's early solver experiments and several generator experiments were not checked, nor were the correlations across 38 updaters. Most of that project's generator experiments used one training seed.

**Search limits.** This is a selection of papers, not a survey. "Not shown" means not shown in what we read.

## 8. Sources

Dates are first posting unless stated. "Et al." appears where our notes do not list all authors.

| Source | Authors | Identifier | Date |
|---|---|---|---|
| [Evolution Fine-Tuning: Learning to Discover Across 371 Optimization Tasks](https://arxiv.org/abs/2606.29082) ("EFT") | Lee, Kim, Kang, Cheong, Chen, Han, Jung, Kang | arXiv 2606.29082 | 2026-06-27; v2 2026-12-27 |
| [Language Models Learn to Improve Language Models](https://arxiv.org/abs/2610.23344) ("LM2LM") | Lin et al. (10 authors) | arXiv 2610.23344 | 2026-10-16; v2 2026-11-02 |
| [Hyperagents (v2)](https://arxiv.org/abs/2603.19461) | Zhang, Zhao, Yang, Foerster, Clune, Jiang, Devlin, Shavrina | arXiv 2603.19461 | 2026-03-19; v2 2026-11-01 |
| [Waiting for Gödel: Do Self-Improving Agents Improve at Improving?](https://arxiv.org/abs/2612.06167) | Surina, Foster, Kirsch, Hughes | arXiv 2612.06167 | 2026-12-03 |
| [Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954) ("Darwin Gödel Machine") | Zhang, Hu, Lu, Lange, Clune | arXiv 2505.22954 | 2025-05-29 |
| [Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine](https://arxiv.org/abs/2510.21614) | Wang, Piękos, Nanbo, Laakom, Chen, Ostaszewski, Zhuge, Schmidhuber | arXiv 2510.21614 | 2025-10-24 |
| [Recursive Self-Improvement Optimizer Agents For Model Training](https://arxiv.org/abs/2610.32026) ("RSI-Opt") | Lu, Sun, Lin | arXiv 2610.32026 | 2026-10-23 |
| [Optimizing the Harness Optimizer via Recursive Self-Improvement](https://zenodo.org/records/24686629) ("RSI-Harness") | Yang, Jiang, Wang, Albert, Han, Hovy, Monteil | Zenodo 10.5281/zenodo.24686629 | 2026-12-01 |
| [Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?](https://arxiv.org/abs/2612.14010) | Lu, Yang, Ao | arXiv 2612.14010 | v2 2026-12-08 |
| [Self-Modification Without Self-Improvement? Self-Applying Improvers under Matched Budgets in LLM-Driven Algorithm Design](https://arxiv.org/abs/2612.04773) ("Zhao and Ou") | Zhao, Ou | arXiv 2612.04773 | 2026 |
| [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457) ("AIDE2") | Srikanth, Zhao, Xu, Wu, Jiang | arXiv 2609.26457 | 2026-09-23 (on PDF) |
| [A Meta-Recursive Self-Improving System for Recursive Self-Improving Systems Themselves (title as extracted from the PDF)](https://arxiv.org/abs/2609.06396) ("MetaRSI") | Tan et al. | arXiv 2609.06396 | 2026 |
| [VeLO: Training Versatile Learned Optimizers by Scaling Up](https://arxiv.org/abs/2211.09760) | Metz, Harrison, Freeman, Merchant, Beyer, Bradbury, et al. | arXiv 2211.09760 | 2022-11-17 |
| [Is Scaling Learned Optimizers Worth It? Evaluating The Value of VeLO's 4000 TPU Months](https://arxiv.org/abs/2310.18191) ("Rezk et al.") | Rezk, Antoniou, Gouk, Hospedales | arXiv 2310.18191 | 2023-10-27 |
| [PyLO: Towards Accessible Learned Optimizers in PyTorch](https://arxiv.org/abs/2506.10315) | Janson, Therien, Anthony, Huang, Moudgil, Belilovsky | arXiv 2506.10315 | 2025-06-12 |
| [Celo2: Towards Learned Optimization Free Lunch](https://arxiv.org/abs/2602.19142) | Moudgil, Knyazev, Belilovsky | arXiv 2602.19142 | 2026-02-22 |
| [Reverse engineering learned optimizers reveals known and novel mechanisms](https://arxiv.org/abs/2011.02159) | Maheswaranathan, Sussillo, Metz, Sun, Sohl-Dickstein | arXiv 2011.02159 | 2020-11-04 |
| [Tasks, stability, architecture, and compute: Training more effective learned optimizers, and using them to train themselves](https://arxiv.org/abs/2009.11243) ("Metz et al. 2020") | Metz, Maheswaranathan, Freeman, Poole, Sohl-Dickstein | arXiv 2009.11243 | 2020-09-23 |
| [Training Learned Optimizers with Randomly Initialized Learned Optimizers](https://arxiv.org/abs/2101.07367) ("Metz et al. 2021") | Metz, Freeman, Maheswaranathan, Sohl-Dickstein | arXiv 2101.07367 | 2021-01-14 |
| [A Modern Self-Referential Weight Matrix That Learns to Modify Itself](https://arxiv.org/abs/2202.05780) ("SRWM") | Irie, Schlag, Csordás, Schmidhuber | arXiv 2202.05780 | ICML 2022 |
| [Meta Learning Backpropagation And Improving It](https://arxiv.org/abs/2012.14905) ("VSML") | Kirsch, Schmidhuber | arXiv 2012.14905 | 2020-12-29 |
| [Success-story algorithm / incremental self-improvement, Machine Learning 28:105-130](https://doi.org/10.1023/A:1007383707642) | Schmidhuber, Zhao, Wiering | doi 10.1023/A:1007383707642 | 1997 |
| [Self-WSP: Can Language Models Improve Themselves Through Weight-Space Programming?](https://arxiv.org/abs/2611.28833) | Ling, Zhong, Zhang, Huang | arXiv 2611.28833 | 2026 |
| [R^3 = RSI Freedom? One Model, Three Roles, and the Ability to Improve the Improver](https://arxiv.org/abs/2612.35479) ("R3") | Wu et al. | arXiv 2612.35479 | 2026-12-23 (on PDF) |
| [Discovering state-of-the-art reinforcement learning algorithms, Nature 648](https://www.nature.com/articles/s41586-025-09761-x) ("DiscoRL") | Oh, Farquhar, Kemaev, Calian, Hessel, Zintgraf, Singh, van Hasselt, Silver | doi 10.1038/s41586-025-09761-x | online 2025-10-22 |
| [Meta-Learning without Memorization](https://arxiv.org/abs/1912.03820) ("Yin et al.") | Yin, Tucker, Zhou, Levine, Finn | arXiv 1912.03820 | 2019-12-09 |
| [General-Purpose In-Context Learning by Meta-Learning Transformers](https://arxiv.org/abs/2212.04458) ("GPICL") | Kirsch, Harrison, Sohl-Dickstein, Metz | arXiv 2212.04458 | 2022-12-08 |
| [Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression](https://arxiv.org/abs/2306.15063) ("Raventós et al.") | Raventós, Paul, Chen, Ganguli | arXiv 2306.15063 | 2023-06-26 |
| [Improving Generalization in Meta Reinforcement Learning using Learned Objectives](https://arxiv.org/abs/1910.04098) ("MetaGenRL") | Kirsch, van Steenkiste, Schmidhuber | arXiv 1910.04098 | 2019-10-09 |
| [Self-Adapting Language Models](https://arxiv.org/abs/2506.10943) ("SEAL") | Zweiger, Pari, Guo, Akyürek, Kim, Agrawal | arXiv 2506.10943 | 2025-06-12 |
| [Neural Architecture Search with Reinforcement Learning](https://arxiv.org/abs/1611.01578) ("NAS-RL") | Zoph, Le | arXiv 1611.01578 | 2016-11-05 |
| [Random Search and Reproducibility for Neural Architecture Search](https://arxiv.org/abs/1902.07638) ("Li and Talwalkar") | Li, Talwalkar | arXiv 1902.07638 | 2019-02-20 |
| [Evaluating the Search Phase of Neural Architecture Search](https://arxiv.org/abs/1902.08142) ("Yu et al.") | Yu, Sciuto, Jaggi, Musat, Salzmann | arXiv 1902.08142 | 2019-02-21 |
| [Transfer Learning with Neural AutoML](https://arxiv.org/abs/1803.02780) ("T-NAML") | Wong, Houlsby, Lu, Gesmundo | arXiv 1803.02780 | 2018-03-07 |
| [Towards Learning Universal Hyperparameter Optimizers with Transformers](https://arxiv.org/abs/2205.13320) ("OptFormer") | Chen, Song, Lee, Wang, Zhang, Dohan et al. | arXiv 2205.13320 | 2022-05-26 |
| [AutoML-Zero: Evolving Machine Learning Algorithms From Scratch](https://arxiv.org/abs/2003.03384) | Real, Liang, So, Le | arXiv 2003.03384 | 2020-03-06 |
| [Simple Baselines are Competitive with Code Evolution](https://arxiv.org/abs/2602.16805) | Gideoni, Risi, Gal | arXiv 2602.16805 | 2026-02-18; v2 2026-10-12 |
| [Understanding the Importance of Evolutionary Search in Automated Heuristic Design with Large Language Models](https://arxiv.org/abs/2407.10873) ("Zhang et al. 2024") | Zhang, Liu, Lin, Wang, Lu, Zhang | arXiv 2407.10873 | 2024-07-15 |
| [ThetaEvolve: Test-time Learning on Open Problems](https://arxiv.org/abs/2511.23473) | Wang et al. | arXiv 2511.23473 | 2025-11-28 |
| [Drafting Agents, Not Just Tokens: Speculative Recursive Self-Improvement for Agentic Systems](https://arxiv.org/abs/2610.16491) ("SpecRSI") | Xu et al. | arXiv 2610.16491 | 2026 |
| [Towards Execution-Grounded Automated AI Research](https://arxiv.org/abs/2601.14525) ("Execution-grounded RL") | Si, Yang, Choi, Candès, Yang, Hashimoto | arXiv 2601.14525 | 2026-01-20 |
| [Teaching LLMs to Self-Evolve: Cultivating Core Meta-Skills with Reinforcement Learning](https://arxiv.org/abs/2607.21971) ("MetaEvolve") | Wu, Qian, Chen, Ji | arXiv 2607.21971 | v2 2026-07-24 |
| [Harness-R1: Learning to Edit Executable Runtime Harnesses from Agent Failure Trajectories](https://arxiv.org/abs/2608.02276) | Shao et al. (10 authors) | arXiv 2608.02276 | 2026-08-03 |
| [AutoLLMResearch: Training Research Agents for Automating LLM Experiment Configuration - Learning from Cheap, Optimizing Expensive](https://arxiv.org/abs/2605.11518) | Guo, Chawla, Wiest, Zhang | arXiv 2605.11518 | 2026-05-12 |
| [Training LLMs to Guide Research by Studying AI Research Papers](https://arxiv.org/abs/2612.15445) ("PESTO") | Qu, Acuna, Kautz, Salakhutdinov, Kumar | arXiv 2612.15445 | 2026-12-09 |
| [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466) | Yang et al. (10 authors) | arXiv 2203.03466 | 2022-03-07 |
| [Language Models as AI Research World Models](https://arxiv.org/abs/2610.12235) | Wang et al. (13 authors) | arXiv 2610.12235 | 2026-10-08 |
| [AI4AI-Bench: Benchmarking LLM Agents in Algorithmic Design for Recursive Self-Improvement](https://arxiv.org/abs/2608.20318) | Chi et al. (10 authors) | arXiv 2608.20318 | 2026-08-20 |
| [Maintaining Plasticity in Deep Continual Learning](https://arxiv.org/abs/2306.13812) ("Dohare et al.") | Dohare et al. (5 authors) | arXiv 2306.13812 | 2023-06-23 |
| [Metalearning Continual Learning Algorithms](https://arxiv.org/abs/2312.00276) ("Irie et al.") | Irie, Csordás, Schmidhuber | arXiv 2312.00276 | 2023-12-01 |
| [Memory Transfer Learning: How Memories are Transferred Across Domains in Coding Agents](https://arxiv.org/abs/2604.14004) | Kim, Kang, Kim, Yang, Ren, Hwang | arXiv 2604.14004 | 2026-04-15 |
| [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) ("Snell et al.") | Snell et al. (4 authors) | arXiv 2408.03314 | 2024-08-06 |
| [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798) ("Huang et al.") | Huang et al. (7 authors) | arXiv 2310.01798 | 2023-10-03 |
| [Training Language Models to Self-Correct via Reinforcement Learning](https://arxiv.org/abs/2409.12917) ("SCoRe") | Kumar et al. (18 authors) | arXiv 2409.12917 | 2024-09-19 |
| [When Do Curricula Work?](https://arxiv.org/abs/2012.03107) | Wu et al. (3 authors) | arXiv 2012.03107 | 2020-12-05 |
| [PostTrainBench: Can LLM Agents Automate LLM Post-Training?](https://arxiv.org/abs/2603.08640) | Rank et al. (7 authors) | arXiv 2603.08640 | 2026-03-09 |
| [Can large language models explore in-context?](https://arxiv.org/abs/2403.15371) ("Krishnamurthy et al.") | Krishnamurthy et al. (5 authors) | arXiv 2403.15371 | 2024-03-22 |
| [How Do Agents Fail on AutoResearch: End-to-End Diagnostic Evaluation on 100 Real-World Frontier Research Tasks](https://arxiv.org/abs/2608.14905) ("AutoResearchEval") | Fei et al. (10 authors) | arXiv 2608.14905 | 2026-08-14 |
| [MLToolBench: Learning Tool-Augmented Agents for Machine Learning Development](https://arxiv.org/abs/2609.36679) | Yu et al. (10 authors) | arXiv 2609.36679 | 2026-09-29 |
| [Algorithm Discovery With LLMs: Evolutionary Search Meets Reinforcement Learning](https://arxiv.org/abs/2504.05108) ("EvoTune") | Surina, Mansouri, Quaedvlieg, Seddas, Viazovska, Abbe, Gulcehre | arXiv 2504.05108 | 2025-04-07 |
| [DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?](https://arxiv.org/abs/2612.10884) | Fan, Gronskiy, Vasseur, Nushi | arXiv 2612.10884 | 2026-12-07 |
| [ML-Agent: Reinforcing LLM Agents for Autonomous Machine Learning Engineering](https://arxiv.org/abs/2505.23723) | Liu et al. (8 authors) | arXiv 2505.23723 | 2025-05-29 |
| [The Self-Improvement Problem (abstract and introduction read)](https://arxiv.org/abs/2610.21646) | Moser, Frolov, Nauen, Raue, Dengel | arXiv 2610.21646 | 2026 |
| [Where LLM Agents Fail and How They can Learn From Failures](https://arxiv.org/abs/2509.25370) ("AgentDebug") | Zhu et al. (18 authors) | arXiv 2509.25370 | 2025-09-29 |
| [Discovering Reinforcement Learning Algorithms](https://arxiv.org/abs/2007.08794) ("LPG") | Oh, Hessel, Czarnecki, Xu, van Hasselt, Singh, Silver | arXiv 2007.08794 | 2020-07-17 |
| [Demystify the Role of Memory in Machine Learning Engineering Agents](https://aclanthology.org/2026.findings-acl.525/) ("Role of memory in ML agents") | Zhao, Wang, Chen et al. | ACL Anthology 2026.findings-acl.525 | 2026 |
| [Toward Ultra-Long-Horizon Agentic Science: Cognitive Accumulation for Machine Learning Engineering](https://arxiv.org/abs/2601.10402) ("ML-Master 2.0") | Zhu, Cai, Liu et al. | arXiv 2601.10402 | 2026-01-15 |
| [The Little Scientist: What Does the Scientific Method Buy an LLM Agent?](https://arxiv.org/abs/2608.16951) | Smith | arXiv 2608.16951 | 2026-08-16 |
| [Can LLMs predict the outcomes of machine learning experiments?](https://arxiv.org/abs/2610.22599) ("Bansal et al.") | Bansal et al. (5 authors) | arXiv 2610.22599 | 2026-10-15 |
| [Predicting Empirical AI Research Outcomes with Language Models](https://arxiv.org/abs/2506.00794) ("Wen et al.") | Wen et al. (5 authors) | arXiv 2506.00794 | 2025-06-01 |
| [Human-Timescale Adaptation in an Open-Ended Task Space](https://arxiv.org/abs/2301.07608) | Adaptive Agent Team (28 authors) | arXiv 2301.07608 | 2023-01-18 |
| [No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery](https://arxiv.org/abs/2408.15099) | Rutherford et al. (6 authors) | arXiv 2408.15099 | 2024-08-27 |
| [Can AI Scientist Agents Learn from Lab-in-the-Loop Feedback? Evidence from Iterative Perturbation Discovery](https://arxiv.org/abs/2603.26177) ("Wainrib et al.") | Wainrib et al. (8 authors) | arXiv 2603.26177 | 2026-03-27 |
| [LLMs for Bayesian Optimization in Scientific Domains: Are We There Yet?](https://arxiv.org/abs/2509.21403) ("Gupta et al.") | Gupta et al. (3 authors) | arXiv 2509.21403 | 2025-09-24 |
| [Few-Shot Bayesian Optimization with Deep Kernel Surrogates](https://arxiv.org/abs/2101.07667) ("FSBO") | Wistuba, Grabocka | arXiv 2101.07667 | 2021-01-19 |
| [The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules](https://arxiv.org/abs/2610.09239) | Hu, Tang | arXiv 2610.09239 | 2026 |

**Code and logs consulted:** [facebookresearch/HyperAgents](https://github.com/facebookresearch/HyperAgents), [HyperAgents logs](https://drive.google.com/drive/folders/164fKQWgLM18foOzSnpv0F_I3TNpX8u8-), [jennyzzt/dgm](https://github.com/jennyzzt/dgm), [DGM logs](https://drive.google.com/drive/folders/1Kcu9TbIa9Z50pJ7S6hH9omzzD1pxIYZC), [RSI-Harness repository](https://github.com/SYang2000/RSI-Harness) (no implementation yet).

**Withdrawn, listed only as a warning:** [arXiv 2505.02888](https://arxiv.org/abs/2505.02888), Ando.
