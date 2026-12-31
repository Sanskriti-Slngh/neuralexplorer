# What a generator must know to improve neural models, and how that knowledge can be acquired

Conventions. **(a)** = what the source shows (data); **(b)** = what the authors claim or interpret; **(c)** = my inference. Quotes are verbatim from the extracted PDF text; "p" is the PDF page. All papers below were downloaded and their title, authors and dates checked against the arXiv abstract page (one is from the ACL Anthology). I read the sections cited, not every appendix. Papers marked † are 2026 preprints with no peer-review record that I verified; treat their numbers as provisional.

Not repeated here (other researchers): HyperAgents, DGM, learned optimizers, NAS/AutoML. One overlap: the continual-learning paper by Irie et al. uses a self-referential weight matrix; it is cited only for memory.

## 1. Five modification categories: what knowledge separates good from bad modifications, is it general, and does any model have it?

### Takeaway
In every category the useful knowledge is mostly conditional ("this change helps when the setting has property X"), not a list of good changes. Some general rules exist, but they have stated limits. Learned possession of such knowledge is best supported for weights/optimisation/recipe choice (LM2LM, research world models). It is weakest for the improvement mechanism itself: I found no source showing a model that learned to improve, and then got better at discovering new improvement principles.

### Cited Findings

**1. Weight modifications and optimisation**
- (a/b) A genuinely general rule exists. Under the maximal update parametrisation, "many optimal HPs remain stable even as model size changes" (abstract, p1). The rule was derived by theory, not learned. — [Yang et al., Tensor Programs V](https://arxiv.org/abs/2203.03466)
- (a/b) Its scope is limited. Regularisation "naturally depends on both the model size and data size, so we should not expect transfer to work" (§6, p8), and "the best initialization standard deviation does not seem to transfer well across depth" (§6.1, p8). — [Yang et al., Tensor Programs V](https://arxiv.org/abs/2203.03466)
- (a) The same change can reverse sign between settings. For a Muon optimiser variant, a nearest-neighbour predictor using other environments' records predicts +0.018 BPB, but "The measured gain on Nanochat is −0.036 BPB, while W0 predicts −0.035 BPB" (§3.2.2, p6); W0 is the LLM with no records. The reason given: "Nanochat’s reference setting already uses Muon" (§3.2.2, p6). — [Wang et al., Research World Models†](https://arxiv.org/abs/2610.12235)
- (a) Another conditional rule, from a hand-written "mechanism card" on learning-rate decay: "the change improved all 15 OLMo-3 runs and 3 of 4 Qwen3 runs, but only 1 of 8 Marin runs" (Table 6, p19). — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) Learned possession, positive: an RL-trained 27B proposer reached mean real gain (Avg@4) 17.06 versus 6.51 for GPT-6-sol and −7.94 for its own untrained base on held-out autoregressive states (Table 1, p6). Details and caveats in section 2(i). — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) Current agents rarely touch the update rule. Of 263 classified submissions, "the update rule itself 23 8.7%" versus "the training hyperparameters 195 74.1%" (Table 4, p9). — [Chi et al., AI4AI-Bench†](https://arxiv.org/abs/2608.20318)

**2. Memory and representation**
- (a) Standard training loses the ability to learn, not only old memories: "binary classification performance dropped from 89% accuracy on an early task down to 77%, about the level of a linear network, on the 2000th task" (abstract, p1). What helped was L2 regularisation and re-initialising little-used units. — [Dohare et al., Maintaining Plasticity](https://arxiv.org/abs/2306.13812)
- (a/b) A continual-learning rule can be meta-learned. Learned algorithms "outperform both hand-crafted learning algorithms and popular meta-continual learning methods on the Split-MNIST benchmark in the replay-free setting" (abstract, p1). — [Irie et al., Metalearning Continual Learning Algorithms](https://arxiv.org/abs/2312.00276)
- (a/b) It does not generalise far: "Even in this “mini” setting, ACL’s performance is far behind that of L2P methods on the original setting." (p10); "the domain generalization capability is a typical limitation as it depends on the diversity of meta-training data" (p25). — [Irie et al., Metalearning Continual Learning Algorithms](https://arxiv.org/abs/2312.00276)
- (a) For agent memory, what is stored decides transfer: "high-level insights generalize well, whereas low-level traces often induce negative transfer due to excessive specificity" (abstract, p1). The average gain is small: "cross-domain memory improves average performance by 3.7%" (abstract, p1), and falls to +1.8% for Qwen3-Coder (Table 1, p5). — [Kim et al., Memory Transfer Learning†](https://arxiv.org/abs/2604.14004)
- (a) Memory designs found by an LLM-driven code search on a small model carry over to a stronger one: "The learned memory designs improve the overall average success rate by 12.8% over the no-memory baseline" (§4, p6). This is transfer of the *design*, evaluated in the same four domains; it is not evidence that the designer model learned anything. — [Xiong et al., ALMA†](https://arxiv.org/abs/2602.07755)
- (a) A model that learns to edit its own weights still forgets: "performance on earlier tasks gradually declines as the number of edits increases" (§5, p9). — [Zweiger et al., SEAL](https://arxiv.org/abs/2506.10943)

**3. Execution and inference (checking, sampling, voting, search)**
- (a) No single inference strategy is best; "the effectiveness of different approaches to scaling test-time compute critically varies depending on the difficulty of the prompt" (abstract, p1). Choosing per difficulty improves efficiency "by more than 4× compared to a best-of-N baseline" (abstract, p1). — [Snell et al., Test-Time Compute](https://arxiv.org/abs/2408.03314)
- (a) Stronger search can hurt because the checker gets exploited: on easy questions beam search "degrades performance as the generation budget increases, suggesting signs of exploitation of the PRM signal" (§5, p9); "On the most difficult questions (level 5), no method makes much meaningful progress." (§5, p9). — [Snell et al., Test-Time Compute](https://arxiv.org/abs/2408.03314)
- (a) Self-checking without an outside signal lowers accuracy: "after self-correction, the accuracies of all models drop across all benchmarks" (§3.2, p4). Example: GPT-4 on GSM8K falls from 95.5 to 91.5 to 89.0 (Table 3, p4). The strategy that looked good used the answer key: "the improvements vanish when oracle labels are not available" (§1, p2). — [Huang et al., Cannot Self-Correct](https://arxiv.org/abs/2310.01798)
- (a) Voting beats debate at equal cost: 88.2 for self-consistency versus 83.0 for multi-agent debate with 9 responses (Table 7, p7). — [Huang et al., Cannot Self-Correct](https://arxiv.org/abs/2310.01798)
- (a) Counter-evidence: self-correction can be *trained* with RL. The change from first to second attempt goes from −11.2% (base) to "SCoRe (Ours) 60.0% 64.4% 4.4% 5.8% 1.4%" (Table 2, p11). Supervised training on correction traces was "often insufficient for instilling self-correction behavior" (abstract, p1). RL used answer checking as reward during training. — [Kumar et al., SCoRe](https://arxiv.org/abs/2409.12917)

**4. Learning procedures (curricula, data selection, loss, self-generated data)**
- (a) Ordering by difficulty is not a general principle: "for standard benchmark datasets, curricula have only marginal benefits, and that randomly ordered samples perform as well or better" (abstract, p1). It helps only conditionally, "either with limited training time budget or in existence of noisy data" (abstract, p1). — [Wu et al., When Do Curricula Work?](https://arxiv.org/abs/2012.03107)
- (a) A model can learn to pick its own data augmentation and training settings: "72.5% vs. 20% (with self-edits from the base model without RL training)" (§4.1, p6). Scale is tiny ("we curate a subset of 11 tasks from the ARC training set and 8 from the evaluation set" (§4.1, p6)), and it stays below the best human configuration. — [Zweiger et al., SEAL](https://arxiv.org/abs/2506.10943)
- (a) The learned advantage in self-generated data did not hold at scale: SEAL beats GPT-4.1-generated data for one passage (47.0 vs 46.3) but loses for 200 passages (58.2 vs 59.4) and 2067 passages (46.4 vs 49.2) (Table 2, §4.2). — [Zweiger et al., SEAL](https://arxiv.org/abs/2506.10943)
- (a) Given full freedom, agents do not choose among learning procedures: "Every agent uses SFT as its primary approach" (§5.2, p7). (b) "current agents treat post-training method selection as largely settled" (§5.2, p8). — [Rank et al., PostTrainBench](https://arxiv.org/abs/2603.08640)
- (a) In a separate benchmark, submissions touching the learning procedure score higher, "a gap of 0.100against a standard error of0.022" (§4.1, p8). The authors warn "It is also not a randomized comparison" (§4.1, p9). — [Chi et al., AI4AI-Bench†](https://arxiv.org/abs/2608.20318)

**5. The improvement mechanism (choosing experiments, using feedback, revising strategy)**
- (a) Untrained LLMs often fail to explore. GPT-4 with the basic prompt "experiences a suffix failure in > 60% of the replicates" (§1, p2), meaning it never again picks the best arm. (b) "only one configuration resulted in satisfactory exploratory behavior" (abstract, p1), and it needed an externally computed summary of the history. — [Krishnamurthy et al., Explore In-Context?](https://arxiv.org/abs/2403.15371)
- (a) What helps selection is relevant experimental records more than reasoning effort. "raising reasoning effort from LOW to MAX increases Spearman correlation from 0.609 only to 0.648, whereas keeping LOW effort and adding research knowledge raises it to 0.892" (§1, p3). One environment (OLMo3-100M). — [Wang et al., Research World Models†](https://arxiv.org/abs/2610.12235)
- (a) Better selection goes with better results: "a strong positive correlation between selection advantage and final normalized score (Pearsonr = 0.55, Spearman ρ = 0.56)" (§5, p7). — [Foster et al., AI Research Preference Models†](https://arxiv.org/abs/2608.13940)
- (a) Agents do not reliably act on their own verdicts: "In 82.5% of analyses the agent diagnoses a critical problem during self-review, then reports the unrevised conclusion." (§5.2, p12). — [Fei et al., AutoResearchEval†](https://arxiv.org/abs/2608.14905)

### Inferences
- (c) The transferable unit appears to be a rule plus its condition of validity, e.g. "lower the decay floor *if* the reference keeps a non-zero floor". A generator that stores only "change X gave +g" will show negative transfer, as in the Muon/Nanochat case.
- (c) Any generator therefore needs to observe the *current state* of the target (recipe, data size, what is already present, how hard the tasks are for this model), not only the outcome score.
- (c) Knowledge has been shown to be learnable separately for some categories, but I found no single model evaluated on all five.

### Gaps
- No primary source found that tests one generator across weights, memory, inference, learning procedure and its own improvement mechanism.
- No source found that measures whether a model became better at *discovering new principles*, as opposed to applying or selecting known ones.
- ALMA, SEAL and LM2LM each learn within an outer loop designed by people. I found no evidence of the outer loop being improved by what was learned.

## 2. Four acquisition routes: strongest evidence for and against

### Takeaway
The strongest result is a combination: a pretrained LLM, given real experimental records and trained by RL on many model-improvement tasks, proposed better changes on held-out tasks and one unseen model family (LM2LM). Pretraining alone gives real but limited predictive knowledge. The combination still searched inside a human-written library of mechanisms, and its advantage was uneven across model families.

### Cited Findings

**(i) Meta-training on many improvement problems — FOR**
- (a) LM2LM trains "40 training and 10 held-out tasks" (§4.1, p6), each a real language-model training problem. Results on held-out states are in section 1. Relative to the base model, negative proposals fell "from 70.4% to 39.2% on AR tasks and from 59.7% to 7.6% on diffusion tasks" (§4.2, p7); GPT-6-sol-ICL still had fewer negative proposals on AR tasks (29.6%, Table 1, p6). — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) Transfer to a family removed from training: "Without Qwen3 records, LM2LM achieves Avg@4 and Best@4 of 53.72 and 86.69" (§4.3, p8) versus 21.63 and 25.27 for GPT-6-sol-ICL. But it wins on only 62.5% of states against that baseline (Table 2, p8), so the mean is driven by some large gains. Table 3 (p17) lists 12 Qwen3 states from two tasks. The reward model used in training is itself GPT-6-sol with records in context (App. E.1, p21), so part of the knowledge comes from a pretrained frontier model. — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) How the experience is used matters: with the same 300 records, supervised fine-tuning gave Avg@4 of −12.19 and rejection-sampling fine-tuning −22.95, both worse than the untrained base at −7.94 (Table 1, p6). — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) Task number matters even for a 7B agent: "training with 3, 6, and 9 ML tasks using step-wise RL lifts the average performance gain on held-out tasks from nearly 0% to approximately 3%, 6%, and 16%, respectively" (§5.3, p8). Ten held-out tasks. — [Liu et al., ML-Agent†](https://arxiv.org/abs/2505.23723)
- (a) RL on 848 synthetic small-data ML tasks raised medal rate on 22 unseen MLE-bench-lite tasks, e.g. 13.6 to 22.7 for the 8B model (Table 1, p10). — [Zhou et al., SandMLE†](https://arxiv.org/abs/2604.04872)
- (a/b) In general RL, adaptation to novel tasks emerged from "meta-reinforcement learning across a vast, smooth and diverse task distribution" (abstract, p1), with memory and an automatic curriculum. — [Adaptive Agent Team, AdA](https://arxiv.org/abs/2301.07608)

**(i) Meta-training — AGAINST / limits**
- (a) LM2LM's advantage is not uniform. On held-out NanoChat states it scores Avg@4 −1.89, below GPT-6-sol-ICL at 0.74, and loses every state-level comparison to it (win rate 0.000); on Qwen3 it scores 67.58 (Table 7, p20). The authors add context: on NanoChat "headroom is limited: no method improves by more than about2σe" (App. F.1, p22), and LM2LM "still achieves the highest AR Avg@4 and Best@4 when excluding Qwen3 (4.42 and 10.68, vs. at most 3.09 and 7.58)" (App. F.1, p22). (c) So the lead survives without Qwen3 but shrinks a lot. — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) The space is human-defined: "The library also defines the action space shared by all proposers, specifying modifiable recipe settings and their valid values." (App. C.2, p18). New variants are allowed only "for allowed categorical settings" (App. C.2, p18). Held-out tasks "differ from training tasks in model size or training budget" (App. C.1, p18), so apart from the Qwen3 test they come from families seen in training. — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) Direct RL on real execution results collapsed: average reward rose, but "the max reward is fluctuating throughout RL training without a clear upward trend" (§5, p8). At the end "119 out of 128 sampled ideas at epoch 68 are one of the two common ideas" (§5.3, p9), namely LayerNorm swaps and weight averaging. The authors also state "our current procedure does not test the generalizability of the generated ideas" (§8, p10). — [Si et al., Execution-Grounded AI Research](https://arxiv.org/abs/2601.14525)
- (a) Learned reward drifts: a frozen predictor's pairwise accuracy "drops from 0.72 to 0.37, below chance (0.5)" (§4.5, p9) as RL changes the proposals. New real runs were needed to correct it. — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) RL can fit the training tasks only: starting from Qwen-7B-Instruct, the agent "achieves +13% gains on held-in tasks but -12% on held-out tasks" (§5.3, p8). — [Liu et al., ML-Agent†](https://arxiv.org/abs/2505.23723)
- (a) SandMLE transfer to another scaffold is sometimes nil: with AIDE, HumanRank goes 37.73 to 37.86 (14B) and 25.99 to 28.72 (30B) (Table 3, p12). Medal rates rest on 22 tasks, so 13.6% vs 22.7% is about 3 vs 5 tasks (c). The text also says the 30B supervised baseline stays at 13.6%, but Table 1 prints 22.7. — [Zhou et al., SandMLE†](https://arxiv.org/abs/2604.04872)
- (a) Below a large number of tasks, models memorise: "with |Ttrain| ≤10K, over-training leads to a transiency of ICL [75] in unseen tasks but a continued improvement in seen tasks" (§5.3, p9). Setting: small synthetic decision problems, so the 10K figure should not be carried over to model improvement. — [Wang et al., OmniRL](https://arxiv.org/abs/2502.02869)

**(ii) Pretraining — FOR (LLMs know something about improving models)**
- (a) On 288 ideas over eight Kaggle-type tasks, "even the best model, Claude Opus 5.5, explains only half of the variance in outcomes (R2 = 0.49)" (abstract, p1). It predicts direction correctly for 82% of ideas (Fig. 4, p5). — [Bansal et al., Can LLMs predict ML experiments?†](https://arxiv.org/abs/2610.22599)
- (a) With no records at all, an LLM ranks unseen pretraining changes with mean Spearman 0.63 over five environments, above kNN (0.36) and ridge (0.25) that were given records from other environments (Table 3, p6). — [Wang et al., Research World Models†](https://arxiv.org/abs/2610.12235)
- (a) On 18,438 pairs of ML solutions, the best model reached 61.5% versus 50.8% for a "complex is better" heuristic (§4.2, p4). Mismatched data context removed the gain: 56.8% versus 56.7% for code only (§5.1, p4). (b) The authors read this as data understanding. — [Zheng et al., Predict Before Executing](https://arxiv.org/abs/2601.05930)
- (a) Hyperparameter search guided by an LLM can "match or outperform traditional HPO methods like Bayesian optimization" (abstract, p1) with small budgets. The authors include one dataset "released after the knowledge cutoff of the LLM" (p9) to limit memorisation. — [Zhang et al., LLMs for HPO](https://arxiv.org/abs/2312.04528)

**(ii) Pretraining — AGAINST / limits**
- (a) On research ideas published after the cutoff, "off-the-shelf frontier LMs like o3 perform no better than random guessing, even with the same retrieval augmentation" (abstract, p1). Fine-tuning on 6,000 past pairs raised GPT-4.1 "from 51.9% to 77%" (§4.2, p6). Caution: the scoring is strict, because "inconsistent predictions are considered incorrect by default" (§4.1, p5). — [Wen et al., Predicting Empirical AI Research Outcomes](https://arxiv.org/abs/2506.00794)
- (a) The learned skill is opaque. Training on reasoning traces gave 48.0%, against 77.0% for raw labels (Table 4, p5), and "we cannot rule out the possible reliance on spurious features" (§8, p9). On unpublished ideas accuracy was 63.6% on only 33 pairs (§6, p9). — [Wen et al., Predicting Empirical AI Research Outcomes](https://arxiv.org/abs/2506.00794)
- (a) Ranking degrades quickly with more options: top-1 accuracy falls from 61.3% (2 options) to 31.1% (5 options), Spearman about 0.22 (Table 3, p7). More parameters alone did not help: "performance sees diminishing returns after the initial 30B threshold" (§5.3, p7). — [Zheng et al., Predict Before Executing](https://arxiv.org/abs/2601.05930)
- (a) All five models "underestimate the magnitude of large changes, and prediction quality depends strongly on the task" (§6, p8). GPT-6 Astra ranges from R2 0.81 to 0.02 across tasks (§4, p5). — [Bansal et al., Can LLMs predict ML experiments?†](https://arxiv.org/abs/2610.22599)
- (a) Knowing is not doing: agents reach "23.2% for the best agent vs. 51.1% for oﬀicial instruction-tuned models" (abstract, p1), though they exceed official models in some narrow cases, with instances of test-set training reported. — [Rank et al., PostTrainBench](https://arxiv.org/abs/2603.08640)
- (a) On rewriting training algorithms, "Across 29 configurations of 6 systems on all 10 tasks the mean score is0.166" (abstract, p1), where 0.1 is the shipped algorithm and 1.0 the optimum. — [Chi et al., AI4AI-Bench†](https://arxiv.org/abs/2608.20318)

**(iii) Curricula, teacher-student, open-ended task generation — FOR**
- (a) Automatic curricula "strongly outperform a baseline trained with uniformly sampled tasks" (§3.3, p13) in a very large 3D task space; a larger task pool also raised test score (§3.4, p16). — [Adaptive Agent Team, AdA](https://arxiv.org/abs/2301.07608)
- (a) Selecting tasks the learner solves sometimes but not always beat other methods in several binary-outcome environments: it "outperforms existing UED methods in several binary-outcome environments" (abstract, p1). — [Rutherford et al., No Regrets](https://arxiv.org/abs/2408.15099)
- (a) LLMs can write new tasks matched to a learner: in one displayed run agents "successfully completed 16 tasks, failed at 6 tasks" (§5, p8). (b) The source of novelty judgement is human text: interestingness is "gleaned from large text corpora of human-generated data" (§3, p5). — [Faldor et al., OMNI-EPIC](https://arxiv.org/abs/2405.15568)

**(iii) Curricula — AGAINST / limits**
- (a) Popular curriculum scores aim at the wrong thing: they "do not correlate with regret but with success rate" (abstract, p1), and "the latest state-of-the-art UED methods fail to outperform Domain Randomisation (DR) in the multi-agent JaxNav environment" (§4, p5). — [Rutherford et al., No Regrets](https://arxiv.org/abs/2408.15099)
- (a) In standard supervised learning, "any benefit is entirely due to the dynamic training set size" (abstract, p1). — [Wu et al., When Do Curricula Work?](https://arxiv.org/abs/2012.03107)
- (a) OMNI-EPIC used "5 short runs with RL agent training" (§5, p8); it shows task diversity, not that agents gain general skill. The authors add "we cannot rule out that OMNI-EPIC is creating environments similar to those in its training data" (§7, p10). — [Faldor et al., OMNI-EPIC](https://arxiv.org/abs/2405.15568)

**(iv) Experimental experience — FOR**
- (a) Real records improve prediction inside an environment (mean Spearman 0.506 to 0.774) and across environments: "knowledge from other environments raises mean Spearman correlation from 0.628 to 0.729 across five pretraining environments" (§1, p3). In multi-round search, final best gain rose 15.8% (same environment) and 11.6% (other environments) (§3.4, p8). — [Wang et al., Research World Models†](https://arxiv.org/abs/2610.12235)
- (a) True feedback is used by a sufficiently capable model: 29.3 discoveries with real feedback, 20.4 with none, 18.4 with shuffled labels (Table 1, p4). (b) "effective in-context learning from experimental feedback emerges only once models reach a sufficient capability threshold" (abstract, p1). Domain is gene perturbation, not ML. — [Wainrib et al., Lab-in-the-Loop Feedback†](https://arxiv.org/abs/2603.26177)
- (a) Negative results help in small tests: failure records solved 3/3 new sub-tasks, positive records 1/3, no records 0/3 (Table 2, p4). On a larger same-task retry test, one record raised pass rate from 31.6% to 36.8%, while ordinary self-debugging reached 44.7% (Table 1, p3). Single author, workshop paper, one case study. — [Wang H., Negative Knowledge†](https://arxiv.org/abs/2606.21024)
- (a) Storing *why* something failed matters: "a negative outcome may result from factors unrelated to the hypothesis itself, causing valid hypotheses to be incorrectly demoted and permanently excluded" (abstract, p1). The method that attributes causes had the best mean cumulative gain in Table 1 (p7) for all three models, e.g. 0.396 vs 0.201 with no memory, but standard deviations are large (±0.230 and ±0.117). With equal compute it was not best on DeepSeek (0.815 vs 0.821 for Mem0, Table 2, p7). Finite, pre-executed candidate set. — [He et al., DEC-MEM†](https://arxiv.org/abs/2612.14007)

**(iv) Experimental experience — AGAINST / limits**
- (a) Earlier and smaller models ignored results: "replacing true outcomes with randomly permuted labels has no impact on performance" (abstract, p1), and "classical methods such as linear bandits and Gaussian process optimization consistently outperform LLM agents" (abstract, p1). This conflicts with Wainrib et al. above; that paper attributes the difference to model capability, dataset structure and statistical power. — [Gupta et al., LLMs for Bayesian Optimization](https://arxiv.org/abs/2509.21403)
- (a) Experience from other families may help *prediction* but not *proposal*: with Qwen3 records removed, "Base-ICL performs similarly to Base (2.97 vs. 3.53 Avg@4)" (§4.3, p8). With in-family records the same model reached 31.27 (Table 7, p20). — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a) Memory can reduce discovery: in a tree-search agent, any-medal rate fell from 34.40 to 22.95 while valid submissions rose (Table 1, p6). (b) It "enhances procedural stability at the cost of constraining search diversity" (abstract, p1). — [Zhao et al., Role of Memory in MLE Agents (ACL Findings 2026)](https://aclanthology.org/2026.findings-acl.525/)
- (a) Written negative results are not always obeyed: "training for 100 epochs was tested and failed (due to overfitting) at least six times across multiple runs, despite program.md explicitly stating" that it should not be re-tested (§III.B, p3). — [Chandran et al., AutoResearch at Production Scale](https://arxiv.org/abs/2609.30541)
- (a) Reflection without outside feedback lowers accuracy (section 1, category 3). — [Huang et al., Cannot Self-Correct](https://arxiv.org/abs/2310.01798)

### Inferences
- (c) Contamination versus reasoning is only partly settled. Against pure recall: records raise accuracy a lot; post-cutoff ideas are at chance without training. For recall being a risk: Bansal et al. and Zheng et al. use public Kaggle competitions, and Wang et al. (RWM) use standard recipe changes on well-known model families. In the text of Wang et al. (RWM) I found neither a shuffled-record control nor a contamination analysis.
- (c) Prediction and generation are different abilities. Predictors transfer across environments with in-context records; proposers needed RL. "The model can rank ideas" must not be reported as "the model can invent improvements".
- (c) RL on outcomes needs an explicit novelty or diversity term. Without one, Si et al. saw collapse; LM2LM included one, but I found no ablation isolating it in the sections I read.
- (c) Feedback cost shapes everything here: LM2LM estimates direct execution would cost about 1.15 million GPU-hours (§1, p2). Every scalable route therefore uses a surrogate, and surrogates drift.

### Gaps
- No study found that compares the four routes head to head on the same improvement tasks with equal compute.
- No study found that trains a model *from scratch* (without a pretrained LLM) to acquire general model-improvement knowledge expressed as rules. Learned-optimizer work is covered by another researcher.
- No study found applying automatic curricula or open-ended task generation to *model-improvement* tasks and testing for transferable improvement principles. SandMLE generates tasks but does not test curriculum order in the sections I read.
- POET itself was not read; OMNI-EPIC and AdA stand in for that line. The first OMNI paper was downloaded but not used for a claim.

## 3. Diagnosis: can models find the cause of a failure, and does better diagnosis cause better modifications?

### Takeaway
Models locate causes poorly in long agent logs and better in short faulty training scripts. The best causal evidence says diagnostic information improves modifications only after a model is *trained* to use it. The most common reported failure is not missing the flaw but failing to act on it. I found no benchmark that isolates diagnosing an underperforming neural training run from its curves and logs.

### Cited Findings
- (a) Agent-log attribution is weak: "53.5% accuracy in identifying failure-responsible agents but only 14.2% in pinpointing failure steps" (abstract, p1). Reasoning models did not fix it: "DeepSeek R1 underperforms GPT-4o in three out of four cases" (§4.8, p9). — [Zhang et al., Who&When](https://arxiv.org/abs/2505.00212)
- (a) A structured method reaches 45.0% step accuracy and 24.3% fully correct diagnosis, versus 28.0% and 0.3% for direct prompting (Table 1, p7). — [Zhu et al., AgentDebug†](https://arxiv.org/abs/2509.25370)
- (a) Diagnosis-guided retries beat other retry methods with matched tokens, "achieving up to 26% relative gains across ALFWorld, GAIA, and WebShop" (§4.2, p8). Weakness: this summary cites "50.0% step accuracy and 42.5% all-correct accuracy" (§4.2, p8), which does not match Table 1. Tasks are games, web shopping and question answering, not model training. — [Zhu et al., AgentDebug†](https://arxiv.org/abs/2509.25370)
- (a) Finding bugs in deep-learning programs: GPT-4 average recall 1.00 on seeded faults and 0.62 on real faults, best of the tools tested (Table 5 area, p17). Its patches were "competitive with the ground truth ones" (§6.5, p24). Limits: 22 faults, of which the 9 real ones were "all coming from SO" (§3, p9), i.e. public StackOverflow posts, so memorisation is possible (c); the prompt shows the code, not training curves. — [Kim et al., Fault Localisation for DL](https://arxiv.org/abs/2506.03396)
- (a) Strongest causal evidence, in ML engineering. Hiding the *content* of diagnostic results, with tool access intact, "lowers success by 1.6 percentage points for outcome-only RL and 14.8 forSpice" (§3.3, p7); paraphrasing the same content cost only 0.4 and 0.8 points. — [Yu et al., MLToolBench†](https://arxiv.org/abs/2609.36679)
- (a) Access without learning does not help: "diagnostic access reduces ID success for Gemini, Claude, and both coding baselines" (§3.2, p6). After training with the tools, out-of-domain success rose from 31% to 48% for the 35B model (Table 1, p7). Out-of-domain means held-out sources or targets within the same five domains. — [Yu et al., MLToolBench†](https://arxiv.org/abs/2609.36679)
- (a) In automated research, generating several competing explanations before acting raised runs with usable metrics "from 42% (5/12 topics) under a reflection baseline to 92% (11/12 topics)" (§1, p2). Weakness: 12 topics; the measure is whether a run emits a metric, not whether the model improved; the gain combines repair and diagnosis, "rather than from any single repair heuristic" (§4.3, p9). — [Ma et al., SAGE†](https://arxiv.org/abs/2606.31478)
- (a) Logs may not contain the cause. In deliberately corrupted fine-tuning runs, loss falls while the model learns nothing; an online detector flagged severe corruption in 11 of 12 runs but "catches the subtle dirty-data trap 0/11" (§3.1, p4). Only held-out evaluation exposed those. — [Ding & Zhan, Trains but Doesn't Learn](https://arxiv.org/abs/2609.25237)
- (a) Diagnosis often changes nothing: "The judgment was correct and nothing followed from it." (§5.2, p12). The labels come from an LLM judge with κ 0.75 against humans (Table 2). — [Fei et al., AutoResearchEval†](https://arxiv.org/abs/2608.14905)
- (b) What separates agents that change the learning algorithm is "reading the training dynamics as a specific failure mechanism, and then addressing that mechanism" (§4.1, p10). This is the authors' interpretation, not a controlled test. — [Chi et al., AI4AI-Bench†](https://arxiv.org/abs/2608.20318)

### Inferences
- (c) Diagnosis has three separable parts: detecting a failure, naming the cause, and acting on it. Each can fail alone, so each needs its own measure.
- (c) Final score alone is weak feedback for learning diagnosis. MLToolBench's matched comparison supports this: turn-level credit reached 69.2% versus 48.0% for outcome-only RL in domain, but only 48% versus 44% out of domain (App. G, p17). Part of that gain is not about credit accuracy: shuffled scores alone gave 59.2% in domain and 45% out of domain (same table).
- (c) Evidence that better diagnosis *causes* better modifications is moderate for agents and ML engineering, and absent for direct weight or learning-rule changes.

### Gaps
- No benchmark found for "given loss curves, gradients and logs of an underperforming neural training run, name the cause", scored against known causes. Trains but Doesn't Learn injects known faults, but it scores delivery and detectors rather than causal explanations by the agent. Related work seen only in search results and not read: DeepFD, L4, TrainCheck, AutoTrainer.
- No study found that varies diagnosis accuracy step by step while holding the modification generator fixed, in model improvement.

## 4. What is solved, what is not, and how firm is each conclusion

### Takeaway
Already shown: LLMs hold some general knowledge of what helps models, real records improve it, and RL can turn it into better proposals within a human-defined space. Not shown: a generator that acquires principles beyond its given space, or that uses what it learned to become better at learning further principles.

### Cited Findings
- (a) Direct precedent: LM2LM is a trained proposer evaluated by real runs on an unseen model family. The authors limit the claim: "Our study focuses on proposal-level improvements in LM development rather than end-to-end research campaigns." (§6, p10). — [Lin et al., LM2LM†](https://arxiv.org/abs/2610.23344)
- (a/b) The world-model authors limit theirs: "cross-environment evidence currently limited to autoregressive pretraining" (§5, p9), with knowledge held in context, not weights. — [Wang et al., Research World Models†](https://arxiv.org/abs/2610.12235)
- (a) A 4B model fine-tuned on about 500,000 executions predicts program outputs at 77.9% versus 41.1% for larger prompted models, but on tasks seen in training. On three excluded tasks it is "53.3% versus 42.1% for DeepSeek with reasoning" (§7, p10), and "the evidence mainly concerns recognizing execution failures on new tasks" (App. R, p40). — [Ko et al., MLE-World†](https://arxiv.org/abs/2610.37175)

### Inferences
| Claim | Support | Confidence (c) |
|---|---|---|
| Improvement knowledge is mostly conditional on the target's current state | Yang; Wang (RWM); LM2LM; Snell; Wu | High |
| Pretrained LLMs have partial, uneven outcome-prediction ability | Bansal; Zheng; Wang (RWM); limited by Wen | High |
| Relevant real records help more than extra reasoning | Wang (RWM), effort test in one environment | Medium |
| Meta-training yields transferable proposal ability | LM2LM, ML-Agent, SandMLE; few tasks, uneven gains | Medium-low |
| Plain RL on outcomes narrows ideas | Si is the one direct study; SCoRe reports a related collapse in a different task | Medium |
| Curricula help acquire *improvement* knowledge | No direct evidence found | Unknown |
| Better diagnosis causes better modifications | MLToolBench masking; AgentDebug; SAGE | Medium |
| A generator improves its own ability to discover principles | No evidence found | Unsupported |

- (c) Tests that would separate knowledge from search, drawn from controls used in these papers: shuffled-feedback control (Wainrib), whole-family hold-out (LM2LM), masking diagnostic content (MLToolBench), post-cutoff or unpublished ideas (Wen), nearest-neighbour baseline with the same records (Wang, RWM).

### Gaps
- LM2LM and the world-model paper share several authors and one organisation, and I found no independent replication. They carry much of the weight of the positive case.
- Whether learned improvement knowledge survives a change of *action space* (new kinds of modification) was not tested in any paper I read.

## 5. Source verification record

### Takeaway
41 papers are cited; all exist, and full text was saved for each. Quotes were matched by script against the saved text.

### Cited Findings
- **Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer** — Yang et al. (10 authors), arXiv:2203.03466, first posted 2022-03-07, latest 2022-03-28. Listing comment: NeurIPS 2021. — [arXiv](https://arxiv.org/abs/2203.03466)
- **Language Models as AI Research World Models** — Wang et al. (13 authors), arXiv:2610.12235, first posted 2026-10-08, latest 2026-11-04. Listing comment: none. — [arXiv](https://arxiv.org/abs/2610.12235)
- **Language Models Learn to Improve Language Models** — Lin et al. (10 authors), arXiv:2610.23344, first posted 2026-10-16, latest 2026-11-02. Listing comment: 29 pages, 12 figures, 14 tables. — [arXiv](https://arxiv.org/abs/2610.23344)
- **AI4AI-Bench: Benchmarking LLM Agents in Algorithmic Design for Recursive Self-Improvement** — Chi et al. (10 authors), arXiv:2608.20318, first posted 2026-08-20, latest 2026-08-20. Listing comment: none. — [arXiv](https://arxiv.org/abs/2608.20318)
- **Maintaining Plasticity in Deep Continual Learning** — Dohare et al. (5 authors), arXiv:2306.13812, first posted 2023-06-23, latest 2024-04-09. Listing comment: none. — [arXiv](https://arxiv.org/abs/2306.13812)
- **Metalearning Continual Learning Algorithms** — Irie et al. (3 authors), arXiv:2312.00276, first posted 2023-12-01, latest 2025-02-17. Listing comment: Accepted to TMLR 02/2025. An earlier version of this work titled Automating Continual Learning was made available online in 2023. — [arXiv](https://arxiv.org/abs/2312.00276)
- **Memory Transfer Learning: How Memories are Transferred Across Domains in Coding Agents** — Kim et al. (6 authors), arXiv:2604.14004, first posted 2026-04-15, latest 2026-04-15. Listing comment: Preprint. — [arXiv](https://arxiv.org/abs/2604.14004)
- **Learning to Continually Learn via Meta-learning Agentic Memory Designs** — Xiong et al. (3 authors), arXiv:2602.07755, first posted 2026-02-08, latest 2026-02-08. Listing comment: none. — [arXiv](https://arxiv.org/abs/2602.07755)
- **Self-Adapting Language Models** — Zweiger et al. (6 authors), arXiv:2506.10943, first posted 2025-06-12, latest 2025-09-18. Listing comment: none. — [arXiv](https://arxiv.org/abs/2506.10943)
- **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters** — Snell et al. (4 authors), arXiv:2408.03314, first posted 2024-08-06, latest 2024-08-06. Listing comment: none. — [arXiv](https://arxiv.org/abs/2408.03314)
- **Large Language Models Cannot Self-Correct Reasoning Yet** — Huang et al. (7 authors), arXiv:2310.01798, first posted 2023-10-03, latest 2024-03-14. Listing comment: ICLR 2024. — [arXiv](https://arxiv.org/abs/2310.01798)
- **Training Language Models to Self-Correct via Reinforcement Learning** — Kumar et al. (18 authors), arXiv:2409.12917, first posted 2024-09-19, latest 2024-10-04. Listing comment: none. — [arXiv](https://arxiv.org/abs/2409.12917)
- **When Do Curricula Work?** — Wu et al. (3 authors), arXiv:2012.03107, first posted 2020-12-05, latest 2021-02-09. Listing comment: ICLR 2021. — [arXiv](https://arxiv.org/abs/2012.03107)
- **PostTrainBench: Can LLM Agents Automate LLM Post-Training?** — Rank et al. (7 authors), arXiv:2603.08640, first posted 2026-03-09, latest 2026-03-10. Listing comment: none. — [arXiv](https://arxiv.org/abs/2603.08640)
- **Can large language models explore in-context?** — Krishnamurthy et al. (5 authors), arXiv:2403.15371, first posted 2024-03-22, latest 2024-10-28. Listing comment: Accepted to NeurIPS 2024. This version: added references to related and concurrent work. — [arXiv](https://arxiv.org/abs/2403.15371)
- **AI Research Preference Models** — Foster et al. (33 authors), arXiv:2608.13940, first posted 2026-08-14, latest 2026-08-25. Listing comment: 34 pages, 17 figures, 6 tables. — [arXiv](https://arxiv.org/abs/2608.13940)
- **How Do Agents Fail on AutoResearch: End-to-End Diagnostic Evaluation on 100 Real-World Frontier Research Tasks** — Fei et al. (10 authors), arXiv:2608.14905, first posted 2026-08-14, latest 2026-08-25. Listing comment: *Equal Contribution (alphabetical order by last name). — [arXiv](https://arxiv.org/abs/2608.14905)
- **ML-Agent: Reinforcing LLM Agents for Autonomous Machine Learning Engineering** — Liu et al. (8 authors), arXiv:2505.23723, first posted 2025-05-29, latest 2026-04-30. Listing comment: none. — [arXiv](https://arxiv.org/abs/2505.23723)
- **Synthetic Sandbox for Training Machine Learning Engineering Agents** — Zhou et al. (7 authors), arXiv:2604.04872, first posted 2026-04-06, latest 2026-04-06. Listing comment: 28 pages, 9 tables, 8 figures. — [arXiv](https://arxiv.org/abs/2604.04872)
- **Human-Timescale Adaptation in an Open-Ended Task Space** — Adaptive Agent Team et al. (28 authors), arXiv:2301.07608, first posted 2023-01-18, latest 2023-01-18. Listing comment: none. — [arXiv](https://arxiv.org/abs/2301.07608)
- **Towards Execution-Grounded Automated AI Research** — Si et al. (6 authors), arXiv:2601.14525, first posted 2026-01-20, latest 2026-01-20. Listing comment: none. — [arXiv](https://arxiv.org/abs/2601.14525)
- **Towards Large-Scale In-Context Reinforcement Learning by Meta-Training in Randomized Worlds** — Wang et al. (9 authors), arXiv:2502.02869, first posted 2025-02-05, latest 2025-11-03. Listing comment: NeruIPS 2025. — [arXiv](https://arxiv.org/abs/2502.02869)
- **Can LLMs predict the outcomes of machine learning experiments?** — Bansal et al. (5 authors), arXiv:2610.22599, first posted 2026-10-15, latest 2026-10-15. Listing comment: 15 pages, 9 figures, 1 table. Dataset:. — [arXiv](https://arxiv.org/abs/2610.22599)
- **Can We Predict Before Executing Machine Learning Agents?** — Zheng et al. (8 authors), arXiv:2601.05930, first posted 2026-01-09, latest 2026-04-07. Listing comment: ACL 2026. — [arXiv](https://arxiv.org/abs/2601.05930)
- **Using Large Language Models for Hyperparameter Optimization** — Zhang et al. (5 authors), arXiv:2312.04528, first posted 2023-12-07, latest 2024-11-11. Listing comment: 28 pages. — [arXiv](https://arxiv.org/abs/2312.04528)
- **Predicting Empirical AI Research Outcomes with Language Models** — Wen et al. (5 authors), arXiv:2506.00794, first posted 2025-06-01, latest 2025-06-01. Listing comment: none. — [arXiv](https://arxiv.org/abs/2506.00794)
- **No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery** — Rutherford et al. (6 authors), arXiv:2408.15099, first posted 2024-08-27, latest 2024-10-29. Listing comment: none. — [arXiv](https://arxiv.org/abs/2408.15099)
- **OMNI-EPIC: Open-endedness via Models of human Notions of Interestingness with Environments Programmed in Code** — Faldor et al. (4 authors), arXiv:2405.15568, first posted 2024-05-24, latest 2025-02-14. Listing comment: none. — [arXiv](https://arxiv.org/abs/2405.15568)
- **Can AI Scientist Agents Learn from Lab-in-the-Loop Feedback? Evidence from Iterative Perturbation Discovery** — Wainrib et al. (8 authors), arXiv:2603.26177, first posted 2026-03-27, latest 2026-03-27. Listing comment: none. — [arXiv](https://arxiv.org/abs/2603.26177)
- **Negative Knowledge as Failure-aware Shared Memory for AutoResearch** — Wang (sole author), arXiv:2606.21024, first posted 2026-06-19, latest 2026-06-19. Listing comment: 13 pages, 4 figures. — [arXiv](https://arxiv.org/abs/2606.21024)
- **A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems** — He et al. (17 authors), arXiv:2612.14007, first posted 2026-12-08, latest 2026-12-20. Listing comment: Code:. — [arXiv](https://arxiv.org/abs/2612.14007)
- **LLMs for Bayesian Optimization in Scientific Domains: Are We There Yet?** — Gupta et al. (3 authors), arXiv:2509.21403, first posted 2025-09-24, latest 2025-09-24. Listing comment: Accepted to EMNLP 2025. — [arXiv](https://arxiv.org/abs/2509.21403)
- **Demystify the Role of Memory in Machine Learning Engineering Agents** — Zhao et al., Findings of ACL 2026, pages 10811-10826. — [ACL Anthology](https://aclanthology.org/2026.findings-acl.525/)
- **AutoResearch at Production Scale: Failure Modes and a Multi-Agent Framework** — Chandran et al. (5 authors), arXiv:2609.30541, first posted 2026-09-24, latest 2026-09-24. Listing comment: 10 pages, 3 figures. Accepted at IEEE ICDM 2026 (Applied Track). — [arXiv](https://arxiv.org/abs/2609.30541)
- **Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems** — Zhang et al. (11 authors), arXiv:2505.00212, first posted 2025-04-30, latest 2025-06-02. Listing comment: camera-ready. — [arXiv](https://arxiv.org/abs/2505.00212)
- **Where LLM Agents Fail and How They can Learn From Failures** — Zhu et al. (18 authors), arXiv:2509.25370, first posted 2025-09-29, latest 2025-09-29. Listing comment: none. — [arXiv](https://arxiv.org/abs/2509.25370)
- **Fault Localisation and Repair for DL Systems: An Empirical Study with LLMs** — Kim et al. (5 authors), arXiv:2506.03396, first posted 2025-06-03, latest 2025-06-03. Listing comment: arXiv admin note: text overlap with. — [arXiv](https://arxiv.org/abs/2506.03396)
- **MLToolBench: Learning Tool-Augmented Agents for Machine Learning Development** — Yu et al. (10 authors), arXiv:2609.36679, first posted 2026-09-29, latest 2026-11-26. Listing comment: none. — [arXiv](https://arxiv.org/abs/2609.36679)
- **One Reflection Is Not Enough: Self-Correcting Autonomous Research via Multi-Hypothesis Failure Attribution** — Ma et al. (9 authors), arXiv:2606.31478, first posted 2026-06-30, latest 2026-06-30. Listing comment: none. — [arXiv](https://arxiv.org/abs/2606.31478)
- **Trains but Doesn't Learn: A Post-Training Delivery Benchmark for LLM Agents as Forward-Deployed Engineers** — Ding et al. (2 authors), arXiv:2609.25237, first posted 2026-09-21, latest 2026-09-21. Listing comment: 12 pages, 3 figures. Accepted to EMNLP 2026 Industry Track. — [arXiv](https://arxiv.org/abs/2609.25237)
- **MLE-World: Predicting Machine Learning Experiment Outcomes with a Learned World Model** — Ko et al. (5 authors), arXiv:2610.37175, first posted 2026-10-27, latest 2026-10-27. Listing comment: none. — [arXiv](https://arxiv.org/abs/2610.37175)

### Inferences
- (c) Matching ignores whitespace and line-break hyphens, because PDF extraction splits words and joins some (for example "0.100against"). Such joined words are kept as extracted. A plain `grep` will miss quotes that cross a line break; remove whitespace and hyphens on both sides first.

### Gaps
- Downloaded and skimmed but not used for claims: 2603.14473 (AI Can Learn Scientific Taste; its reward is citations and community signals, not experiment results), 2509.20645, 2411.15114, 2306.01711, 2509.01684, 2611.20430, 2611.14320, 2609.17930, 2601.03315, 2505.03335, 2305.16264.
- Code repositories were not inspected; findings rest on the papers only.
