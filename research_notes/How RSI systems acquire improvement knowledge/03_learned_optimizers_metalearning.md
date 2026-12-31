# Learned optimizers and meta-learning as ways to acquire knowledge of model improvement

Conventions. Text in double quotes is verbatim from the source, with its PDF page or table. "Source shows" = measured result; "Authors claim" = their interpretation; anything under Inferences is this researcher's reading. Paper texts are in `/private/tmp/claude-501/s/618420275820/scratchpad/papers/<arxiv-id>.txt`; quotes were checked after joining line breaks, removing line-end hyphens and expanding ligatures (normalised copies are `<arxiv-id>.norm.txt` in the same folder). Abbreviations: LO = learned optimizer; OOD = outside the meta-training distribution; ES/PES = (persistent) evolution strategies.

## Which sources were verified, and how completely were they read?

### Takeaway
All 31 papers below exist, with title, authors and dates checked on arXiv or Crossref. Six are marked as read in part and one as abstract only; VeLO, ELO and DiscoRL were read without some or all of their supplementary material.

### Cited Findings
Dates are first arXiv submission unless stated.

Learned optimizers
- Learning to learn by gradient descent by gradient descent. Andrychowicz, Denil, Gomez, Hoffman, Pfau, Schaul, Shillingford, de Freitas. 2016-06-14, NIPS 2016. [1606.04474](https://arxiv.org/abs/1606.04474)
- Learned Optimizers that Scale and Generalize. Wichrowska, Maheswaranathan, Hoffman, Colmenarejo, Denil, de Freitas, Sohl-Dickstein. 2017-03-14, ICML 2017. [1703.04813](https://arxiv.org/abs/1703.04813)
- Understanding Short-Horizon Bias in Stochastic Meta-Optimization. Wu, Ren, Liao, Grosse. 2018-03-06, ICLR 2018. [1803.02021](https://arxiv.org/abs/1803.02021)
- Understanding and correcting pathologies in the training of learned optimizers. Metz, Maheswaranathan, Nixon, Freeman, Sohl-Dickstein. 2018-10-24, ICML 2019. [1810.10180](https://arxiv.org/abs/1810.10180)
- Using a thousand optimization tasks to learn hyperparameter search strategies (TaskSet). Metz, Maheswaranathan, Sun, Freeman, Poole, Sohl-Dickstein. 2020-02-27. [2002.11887](https://arxiv.org/abs/2002.11887)
- Tasks, stability, architecture, and compute: Training more effective learned optimizers, and using them to train themselves. Metz, Maheswaranathan, Freeman, Poole, Sohl-Dickstein. 2020-09-23. [2009.11243](https://arxiv.org/abs/2009.11243)
- Reverse engineering learned optimizers reveals known and novel mechanisms. Maheswaranathan, Sussillo, Metz, Sun, Sohl-Dickstein. 2020-11-04, NeurIPS 2021. Read in part. [2011.02159](https://arxiv.org/abs/2011.02159)
- Training Learned Optimizers with Randomly Initialized Learned Optimizers. Metz, Freeman, Maheswaranathan, Sohl-Dickstein. 2021-01-14, short preprint. [2101.07367](https://arxiv.org/abs/2101.07367)
- A Closer Look at Learned Optimization: Stability, Robustness, and Inductive Biases (STAR). Harrison, Metz, Sohl-Dickstein. 2022-09-22, NeurIPS 2022. [2209.11208](https://arxiv.org/abs/2209.11208)
- VeLO: Training Versatile Learned Optimizers by Scaling Up. Metz, Harrison, Freeman, Merchant, Beyer, Bradbury, et al. 2022-11-17. Main text and appendices C.5, E, H, I, J. [2211.09760](https://arxiv.org/abs/2211.09760)
- Symbolic Discovery of Optimization Algorithms (Lion). Chen, Liang, Huang, Real, Wang, et al. 2023-02-13. [2302.06675](https://arxiv.org/abs/2302.06675)
- Is Scaling Learned Optimizers Worth It? Evaluating The Value of VeLO's 4000 TPU Months. Rezk, Antoniou, Gouk, Hospedales. 2023-10-27, NeurIPS 2023 workshop (ICBINB). [2310.18191](https://arxiv.org/abs/2310.18191)
- muLO: Compute-Efficient Meta-Generalization of Learned Optimizers. Therien, Joseph, Knyazev, Oyallon, Rish, Belilovsky. 2024-05-31, ICLR 2026. [2406.00153](https://arxiv.org/abs/2406.00153)
- Celo: Training Versatile Learned Optimizers on a Compute Diet. Moudgil, Knyazev, Lajoie, Belilovsky. 2025-01-22. [2501.12670](https://arxiv.org/abs/2501.12670)
- PyLO: Towards Accessible Learned Optimizers in PyTorch. Janson, Therien, Anthony, Huang, Moudgil, Belilovsky. 2025-06-12, MLSys 2026. Read in part. [2506.10315](https://arxiv.org/abs/2506.10315)
- Celo2: Towards Learned Optimization Free Lunch. Moudgil, Knyazev, Belilovsky. 2026-02-22, ICLR 2026. [2602.19142](https://arxiv.org/abs/2602.19142)
- Efficient Long-Horizon Learning for Learned Optimization (ELO). Huang, Therien, Harrison, Belilovsky. 2026-07-07 (v5 2026-10-10), preprint. Main text. [2607.06772](https://arxiv.org/abs/2607.06772)

Meta-learning and learned learning rules
- Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (MAML). Finn, Abbeel, Levine. 2017-03-09, ICML 2017. Read in part. [1703.03400](https://arxiv.org/abs/1703.03400)
- RL^2: Fast Reinforcement Learning via Slow Reinforcement Learning. Duan, Schulman, Chen, Bartlett, Sutskever, Abbeel. 2016-11-09. Read in part. [1611.02779](https://arxiv.org/abs/1611.02779)
- Improving Generalization in Meta Reinforcement Learning using Learned Objectives (MetaGenRL). Kirsch, van Steenkiste, Schmidhuber. 2019-10-09, ICLR 2020. [1910.04098](https://arxiv.org/abs/1910.04098)
- Rapid Learning or Feature Reuse? Towards Understanding the Effectiveness of MAML. A. Raghu, M. Raghu, Bengio, Vinyals. 2019-09-19, ICLR 2020. [1909.09157](https://arxiv.org/abs/1909.09157)
- Meta-Learning without Memorization. Yin, Tucker, Zhou, Levine, Finn. 2019-12-09, ICLR 2020. Read in part. [1912.03820](https://arxiv.org/abs/1912.03820)
- Discovering Reinforcement Learning Algorithms (LPG). Oh, Hessel, Czarnecki, Xu, van Hasselt, Singh, Silver. 2020-07-17, NeurIPS 2020. [2007.08794](https://arxiv.org/abs/2007.08794)
- Meta Learning Backpropagation And Improving It (VSML). Kirsch, Schmidhuber. 2020-12-29, NeurIPS 2021. Read in part. [2012.14905](https://arxiv.org/abs/2012.14905)
- General-Purpose In-Context Learning by Meta-Learning Transformers (GPICL). Kirsch, Harrison, Sohl-Dickstein, Metz. 2022-12-08. [2212.04458](https://arxiv.org/abs/2212.04458)
- Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression. Raventos, Paul, Chen, Ganguli. 2023-06-26, NeurIPS 2023. [2306.15063](https://arxiv.org/abs/2306.15063)
- Discovering General Reinforcement Learning Algorithms with Adversarial Environment Design (GROOVE). Jackson, Jiang, Parker-Holder, Vuorio, Lu, Farquhar, Whiteson, Foerster. 2023-10-04, NeurIPS 2023. [2310.02782](https://arxiv.org/abs/2310.02782)
- How Should We Meta-Learn Reinforcement Learning Algorithms? Goldie, Wang, Cohen, Foerster, Whiteson. 2025-07-23, RLC 2025. [2507.17668](https://arxiv.org/abs/2507.17668)
- Discovering state-of-the-art reinforcement learning algorithms (DiscoRL). Oh, Farquhar, Kemaev, Calian, Hessel, Zintgraf, Singh, van Hasselt, Silver. Nature 648, 312-319, online 2025-10-22, doi 10.1038/s41586-025-09761-x. Read without the supplementary file. [Nature](https://www.nature.com/articles/s41586-025-09761-x)
- GREMLIN: Generating Random Environments for Meta-Learning with Interacting Networks. Gaspard (single independent author). 2026-11-24, preprint. [2611.33101](https://arxiv.org/abs/2611.33101)

Additional
- In-Context Learning Strategies Emerge Rationally. Wurgaft, Lubana, Park, Tanaka, Reddy, Goodman. 2025-06-21. Abstract only. [2506.17859](https://arxiv.org/abs/2506.17859)

### Inferences
- Peer review is uneven. VeLO, Metz 2020, the self-training paper, ELO and GREMLIN were found only as preprints. Rezk is a workshop paper. Weight their claims accordingly.

### Gaps
- "Practical tradeoffs between memory, compute, and performance in learned optimizers" (2203.11860) exists but was not read. Self-referential meta-learning (Kirsch and Schmidhuber) was left to another researcher.

## What do learned optimizers learn, and how does each system answer the nine questions?

### Takeaway
Learned optimizers get their "improvement intelligence" from outcome gradients over human-chosen training tasks plus human-designed inputs and structure. They learn an implicit update rule, mostly recognisable mechanisms such as momentum and schedules, and none of them diagnoses failures explicitly.

### Cited Findings

**Nine-question matrix** (evidence is in the bullets below; "none" means no mechanism was found in the text read)

| Question | Neural LOs (Andrychowicz to VeLO) | muLO / Celo / Celo2 / ELO | Lion |
|---|---|---|---|
| 1. Source of intelligence | Meta-loss signal over training tasks; Adam-like input features | Same, with much stronger human structure (muP, orthogonalisation, normalisation, expert optimizers) | Human function library, AdamW warm start, evolution |
| 2. Trained to improve models? | Yes: summed, mean or final loss of the trained model | Yes | Search fitness is proxy-task validation; the searcher is not trained |
| 3. Observes | Per-parameter gradients and moments; VeLO adds tensor statistics, loss and training progress | Per-parameter features | Score of each program |
| 4. Diagnoses failures | None explicit; VeLO sees the loss curve | ELO locates the lowest-loss point before divergence | None |
| 5. Modifies | Weights only, through a learned learning procedure | Same | Learning procedure, as a program |
| 6. Learns from failure | Only as a scalar inside the gradient estimate | Same; ELO also restarts training near failure points | Discards; hash cache avoids re-evaluation |
| 7. Invents or searches | Continuous search inside a fixed network form | Same, narrower form | Discrete search in a fixed language; found a simple new rule |
| 8. Improver improves? | Two narrow demonstrations; VeLO reports failure | Not attempted as a loop | No |
| 9. Human control | Tasks, features, architecture, meta-objective, horizon, stopping | Also step size and schedule | Language, proxies, funnel, final simplification |

*Original LO (Andrychowicz 2016)*
- Trained on 100-step problems: "Each function was optimized for 100 steps and the trained optimizers were unrolled for 20 steps" (p5). [1606.04474](https://arxiv.org/abs/1606.04474)
- Source shows a transfer limit: "changing the activation function to ReLU makes the dynamics of the learning procedure sufficiently different that the learned optimizer is no longer able to generalize" (p6). [1606.04474](https://arxiv.org/abs/1606.04474)
- Authors claim specialisation is the point: "specialization to a subclass of problems is in fact the only way that improved performance can be achieved in general" (p2). [1606.04474](https://arxiv.org/abs/1606.04474)

*Scaling and generalising (Wichrowska 2017)*
- Trained on small synthetic problems and applied to networks "despite seeing no neural networks in its meta-training set" (p1). [1703.04813](https://arxiv.org/abs/1703.04813)
- It stalled on ImageNet models: "later in training the learned optimizer stops making effective progress, and the loss approaches a constant (approximately 6.5 for Inception V3)" (p7). [1703.04813](https://arxiv.org/abs/1703.04813)

*Task scaling (Metz 2020)*
- "outer-training task set consisting of around 6,000 tasks" (p3); "increasing the number of tasks leads to large improvements" (p5). [2009.11243](https://arxiv.org/abs/2009.11243)
- OOD limit: "as we move further away from the outer-training task distribution, the learned optimizer diverges" (p7). [2009.11243](https://arxiv.org/abs/2009.11243)

*VeLO (2022)*
- Observes training loss, "which can enable complex behaviors such as detecting divergence of the loss" (p6). This is a capability the authors suggest, not a demonstrated diagnosis step. [2211.09760](https://arxiv.org/abs/2211.09760)
- Meta-objective is "training loss at the end of training" (p7). [2211.09760](https://arxiv.org/abs/2211.09760)
- It learned warm-up and decay-like behaviour; authors claim these "result entirely from the meta-training process" (p18). [2211.09760](https://arxiv.org/abs/2211.09760)
- Its main benchmark is near-distribution: the tasks "are similar to tasks used for meta-training" (p8). On it, VeLO beat a 1000-trial NAdamW search on more than 85% of tasks (p9). [2211.09760](https://arxiv.org/abs/2211.09760)
- OOD failures: "The failures below all occur when VeLO is asked to optimize tasks which are very unlike tasks in its meta-training distribution" (p14). They cover models above about 500M parameters, runs beyond 200K steps, and reinforcement learning (pp14-17). "VeLO has limited ability to generalize from a non-random initial state" (p16). [2211.09760](https://arxiv.org/abs/2211.09760)
- Human steering was heavy: "The exact meta-training was relatively ad-hoc and not easily replicated" (p50); "the data distribution on which we meta-trained is largely heuristic with minimal comparisons performed" (p79). [2211.09760](https://arxiv.org/abs/2211.09760)

*Independent evaluation of VeLO (Rezk 2023), and disagreement*
- On four MLCommons workloads: "(1) VeLO has a critical hyperparameter that needs problem-specific tuning, (2) VeLO does not necessarily outperform competitors in quality of solution found, and (3) VeLO is not faster than competing optimizers at reducing the training loss" (p1). [2310.18191](https://arxiv.org/abs/2310.18191)
- The same paper's validation scores are kinder: time-to-target VeLO 0.71, NAdamW 0.49, Adam 0.24 (Table 3, p6), while training scores favour Adam (1.00 against 0.19). [2310.18191](https://arxiv.org/abs/2310.18191)
- PyLO reports VeLO level with or ahead of Adam plus cosine on GPT-2 355M (loss 2.89 against 2.91) and on ViT accuracy (78.39 against 77.22) (Table 4, p10). [2506.10315](https://arxiv.org/abs/2506.10315)

*Inductive bias instead of scale (STAR, muLO, Celo, Celo2, ELO)*
- STAR: "even when meta-trained across thousands of tasks at huge computational expense, blackbox learned optimizers often struggle with stability and generalization when applied to tasks unlike those in their meta-training set" (p1). Meta-trained on one MLP task, STAR "generalizes well to a transformer task with 175" times more parameters (p2). Its transfer needed the right weight decay: results hold "for the correct choice of weight decay" (p10). [2209.11208](https://arxiv.org/abs/2209.11208)
- muLO: "Even changes as small as increasing the hidden dimension of the architecture (width), the number of layers (depth), or the number of training steps (unroll length) can cause meaningful distribution shifts" (p2). With a scaling-theory parameterisation, MLP-only meta-training reached average rank 1.60 on the largest models at 5K steps, against 3.80 for tuned AdamW (Table 1, p7). [2406.00153](https://arxiv.org/abs/2406.00153)
- Conflict: PyLO, which shares authors with muLO, finds muLO weak at larger practical scale (GPT-2 355M loss 3.18; ViT 62.14, Table 4, p10). [2506.10315](https://arxiv.org/abs/2506.10315)
- Celo: four image-MLP tasks, 24 GPU hours, 17 OOD tasks; final-loss score 1.20 against 1.00 for the small VeLO architecture (Table 1, p9). Separating the update rule from the scheduler mattered: two-stage 1.20 against one-stage 0.89 (Table 3, p11), because "single-stage training quickly overfits on the meta-training tasks" (p11). [2501.12670](https://arxiv.org/abs/2501.12670)
- Celo2: four 8x8 image tasks and 4.5 GPU hours, evaluated up to a 1.3B-parameter language model (pp1, 6). The cost is that a human tunes the step size: "This does result in an extra tunable knob in the form of step size" (p3), and "generalization performance is sensitive to architecture and meta-training hyperparameters" (p7). [2602.19142](https://arxiv.org/abs/2602.19142)
- ELO (2026): keeps the inner state at the lowest loss, "after which the loss diverges or saturates" (p5), and restarts later training from it. This moves compute from "already wellcovered early stages to later regimes where long-horizon failures emerge" (p5). [2607.06772](https://arxiv.org/abs/2607.06772)
- ELO results: against tuned AdamW, ELO-Celo2 reached ResNet-50 76.11 against 75.81 and ViT 76.42 against 74.03 on ImageNet-1K over 3 seeds (Table 1, p9). On GPT-3 1.3B, "Muon achieves the lowest validation loss" (p7). [2607.06772](https://arxiv.org/abs/2607.06772)
- ELO caveats: failure exposure alone hurt. "Using only the resume buffer with an aggressive schedule (ELO-small fc-B) destabilizes meta-training and leads to poor generalization to downstream task" (p8). It needed imitation of a human optimizer (Adam or Muon). The buffer setting was selected on the GPT-2 124M validation loss (p9), which is also an evaluation task. [2607.06772](https://arxiv.org/abs/2607.06772)

*What the networks learned*
- Reverse engineering found "momentum, gradient clipping, learning rate schedules, and learning rate adaptation" (p1). "While the coarse behaviors are qualitatively similar across different tasks, the mechanisms are tuned for particular tasks" (p10). [2011.02159](https://arxiv.org/abs/2011.02159)

*Lion as contrast: searching programs, with a searcher that does not learn*
- Random search over 2M programs was "still significantly inferior to AdamW" (p4), so the search was warm-started from AdamW. [2302.06675](https://arxiv.org/abs/2302.06675)
- Meta-overfitting: "Half of the runs meta-overfit early" (p6). Human finishing: "the algorithm simplification requires manual intervention" (p14). Bias: "it remains inspired by the popular first-order optimization algorithms, leading to a bias towards similar algorithms" (p14). [2302.06675](https://arxiv.org/abs/2302.06675)

### Inferences
- The learned content is a procedure held implicitly in weights. No system here outputs a stated principle or a reason for an update.
- Of the project's five modification types, learned optimizers change weights and embody a learning procedure. They do not touch memory design, inference or execution. Self-modification appears only in the narrow cases described in the self-improvement section.
- Recent low-compute gains (muLO, Celo2, ELO) come largely from human knowledge built into the structure. They are evidence that a good prior can replace task volume, not that a general improver was learned from less experience.

### Gaps
- VeLO's true OOD value is contested: Rezk used default-hyperparameter baselines on four workloads, VeLO's own benchmark is near-distribution. No single evaluation settles it.
- No independent replication of Celo2 or ELO was found; both come from overlapping author groups.

## What do learned reinforcement-learning rules and in-context learners learn, and how do they answer the nine questions?

### Takeaway
DiscoRL is the strongest evidence that an update rule with new, transferable content can be learned from experience. That took varied, complex environments, very large compute and several human-designed parts, and the outer learner that found the rule did not itself improve.

### Cited Findings

**Nine-question matrix**

| Question | MetaGenRL / LPG / GROOVE / DiscoRL | RL^2 / GPICL / VSML | MAML |
|---|---|---|---|
| 1. Source | Meta-gradient on returns across environments | Outcome signal across tasks, stored in network weights | Gradient across tasks into an initialisation |
| 2. Trained to improve models? | Yes: train an agent so that its return rises | Yes, implicitly: do better later in the episode or sequence | Yes: loss after a few gradient steps |
| 3. Observes | Rewards, terminations and agent outputs, not raw observations (LPG) | Full interaction or example history | Task gradients |
| 4. Diagnoses failures | None explicit; GROOVE's regret picks levels where the rule lags a reference agent | None | None |
| 5. Modifies | Weights, through a learned learning procedure | Memory (activations); weights fixed at test time | Weights, through ordinary gradient descent |
| 6. Learns from failure | Low return enters the meta-gradient; GROOVE resamples high-regret levels | Errors are in the context | Through the meta-gradient |
| 7. Invents or searches | DiscoRL and LPG create own prediction semantics inside a fixed interface | Learns an algorithm in weights | Neither; learns a starting point |
| 8. Improver improves? | Rule improves; outer learner fixed | Not self-applied | No |
| 9. Human control | Environments, outer objective, value function, regularisers, learning rates | Tasks, architecture | Tasks, inner rule |

*RL^2 and MetaGenRL: separation of learner and rule matters*
- RL^2: "the algorithm is encoded in the weights of the RNN" (p1). [1611.02779](https://arxiv.org/abs/1611.02779)
- Source shows (Table 1, p7): trained on Lunar and Cheetah, tested on unseen Hopper, MetaGenRL scored 2363, RL^2 5, PPO 1894, TD3 2718. On an environment seen in training (Cheetah) RL^2 scored 5180 against 2185. [1910.04098](https://arxiv.org/abs/1910.04098)
- Authors attribute generality to the "explicit separation of the policy and learning rule" (p10). [1910.04098](https://arxiv.org/abs/1910.04098)

*LPG*
- Trained on toy environments only; super-human on 14 Atari games (p8). "Although LPG is still behind the advanced RL algorithms such as A2C" (p8). [2007.08794](https://arxiv.org/abs/2007.08794)
- "generalisation performance improves quickly as" (p8) "the number of training environments grows" (p9; one sentence across a page break). [2007.08794](https://arxiv.org/abs/2007.08794)

*GROOVE*
- "training on five handcrafted levels exceeds the performance of" 64 random levels (p7); number of random levels correlates with held-out return at r=0.86 (Fig 3, p7). [2310.02782](https://arxiv.org/abs/2310.02782)
- Choosing levels by regret against an A2C agent beat LPG on 39 Atari games and lost on 17 (p8). Both have "inferior performance to state-of-the-art, manually-designed RL algorithms" (p8). [2310.02782](https://arxiv.org/abs/2310.02782)

*DiscoRL*
- Source shows: a rule discovered on 57 Atari games scored IQM 13.86 on them (p3) and beat published methods on unseen ProcGen (p5). Using 57 toy grid worlds instead gave "significantly worse performance" (p5). [Nature](https://www.nature.com/articles/s41586-025-09761-x)
- Authors claim "performance of the discovered rule is a function of data (that is, environments) and compute" (p5). [Nature](https://www.nature.com/articles/s41586-025-09761-x)
- Human part that mattered: "use of a value function markedly improves the discovery process" (p5). [Nature](https://www.nature.com/articles/s41586-025-09761-x)

*GREMLIN: a small outside use of the DiscoRL procedure*
- With 16 random neural environments and 224.8M steps, the rule beat its untrained start on all 26 games, but "DQN outscored GREMLIN on most games, both generated and human-designed" (p1). One discovery run. [2611.33101](https://arxiv.org/abs/2611.33101)
- It also ran DeepMind's released Disco103 rule on six human tasks with small state-vector agents and 4M steps: "Disco103 itself exceeds DQN on Qbert and Seaquest" (p5) and trails DQN on the other four (Table 2, p5). This setting is far from Disco103's, so it is weak evidence about the original claims. [2611.33101](https://arxiv.org/abs/2611.33101)

*Comparison of ways to acquire a rule (Goldie 2025)*
- LLM proposals against black-box evolution and distillation: "in-distribution performance of the algorithm will likely be worse than learning a black-box function" (p11). On one optimizer problem the LLM found "a simple but more general optimiser, although it does not change much from its initialisation" (p10). Single meta-training seed (p7). [2507.17668](https://arxiv.org/abs/2507.17668)

*VSML*
- Learned rules "generalize to datasets outside of the meta training distribution" (p1). [2012.14905](https://arxiv.org/abs/2012.14905)

### Inferences
- Rules that see only learner outputs, rewards or gradients transfer further than learners that also see task content (MetaGenRL against RL^2). Restricting what the improver sees may force general knowledge.
- GROOVE and ELO are the nearest things here to using failure deliberately. Both change which experience is sampled next; neither builds an explanation of the failure.

### Gaps
- No independent replication of DiscoRL at its reported scale was found (one targeted search plus GREMLIN).
- The DiscoRL supplementary file was not read.

## Do meta-learners learn an algorithm or reuse features, and how does task diversity control this?

### Takeaway
Both happen. Few or non-exclusive tasks give memorisation or feature reuse, and sufficiently many varied tasks can push the same architecture into a general algorithm, but the threshold depends on the setting.

### Cited Findings
- Feature reuse: for MAML, "feature reuse is the dominant factor" (p1). Freezing all four convolutional layers at adaptation time changed MiniImageNet 5-way 1-shot accuracy only from 46.9 to 46.3 (Table 1, p4). [1909.09157](https://arxiv.org/abs/1909.09157)
- Memorisation: "the meta-learner can ignore the task training data and learn a single model that performs all of the meta-training tasks zero-shot, but does not adapt effectively" (p1). "models that converge to a memorization solution have lower training error than solutions which use the task training data" (p8), so training error does not reveal the problem. [1912.03820](https://arxiv.org/abs/1912.03820)
- Threshold in in-context classification: learning-to-learn needed at least 2^13 = 8192 tasks (p5; the PDF text prints the exponent flat, "213 = 8192"). Tasks were random projections and label permutations of one dataset. [2212.04458](https://arxiv.org/abs/2212.04458)
- The learned algorithm transferred across datasets but weakened with distance: trained on MNIST, 73.70 on MNIST, 62.24 FashionMNIST, 53.39 KMNIST, 19.40 CIFAR10, 14.58 SVHN (Table 2, p6). [2212.04458](https://arxiv.org/abs/2212.04458)
- More tasks is not always better at fixed training length: "Generalization only occurs with large enough batch sizes and sufficient, but not too many, tasks" (p8). Capacity: "Large state is more crucial than parameter count" (p7). [2212.04458](https://arxiv.org/abs/2212.04458)
- Threshold in linear regression: between 2^14 and 2^15 tasks (Fig 2, p4). It rises about linearly with task dimension: "roughly 214, 215, and 216 at D = 8, 16, and 32 respectively" (p8; exponents printed flat). Higher weight decay lowers it and larger capacity can raise it (p9). [2306.15063](https://arxiv.org/abs/2306.15063)
- Beyond the threshold the general solution wins "even though solutions with lower training loss exist" (p10). [2306.15063](https://arxiv.org/abs/2306.15063)
- An abstract reports "a superlinear trend in the timescale for transitioning from generalization to memorization as task diversity increases" (p1). [2506.17859](https://arxiv.org/abs/2506.17859)

### Inferences
- Held-out task families are the only reliable test of whether improvement knowledge was acquired; Yin and Raventos both show training loss can point the wrong way.
- A generator that scores well on seen tasks can be a memorised lookup of good edits, the analogue of the memorisation solution.

### Gaps
- Thresholds come from toy classification and linear regression. None has been measured for a generator that edits models.

## Does the improver itself become more capable?

### Takeaway
Only narrowly. Two early papers show learned optimizers helping to train learned optimizers, without out-of-distribution tests or matched-compute controls, and the largest later system reports that this goal is "currently out of reach".

### Cited Findings
- Metz 2020 used a finished LO to train a new one: the curve "is similar to the training curve using our hand-tuned training setup (using the Adam optimizer)" (p8). That is parity, not acceleration, and "If outer-training is continued beyond 10k iterations, learned optimizer performance worsens" (p8). [2009.11243](https://arxiv.org/abs/2009.11243)
- Metz 2021 trained a population of 10 randomly initialised LOs with each other, plus population-based selection, for 10 days on a 500K-core cluster (pp1-2). It "ultimately produces learned optimizers that outperform per problem learning rate tuned Adam on the training distribution of tasks" (p2). Authors claim "one of the first machine learning systems which accelerates its own learning by training itself" (p2). [2101.07367](https://arxiv.org/abs/2101.07367)
- VeLO: "our results show that the goal of self-improving optimizers is currently out of reach. The task to train an optimizer is too far out of distribution and the resulting learned optimizers have the tendency to go unstable" (App. H, pp76-77). Asked to train its own architecture: "We found VeLO was not capable of this task, and quickly diverged" (H.3). It could train the simpler 2020 optimizer. [2211.09760](https://arxiv.org/abs/2211.09760)
- VeLO's meta-training tasks already included "even other learned optimizers" (p6), so including the self-task was not sufficient at that scale. [2211.09760](https://arxiv.org/abs/2211.09760)

### Inferences
- The 2021 result does not separate self-training from selection and compute: no arm with a fixed Adam outer-optimizer and equal compute was found in the paper, and the evaluation is on the training distribution.
- In every other system the outer learner (ES, meta-gradient, evolution) is fixed. The product improves; the process that finds products does not.
- No paper read here shows an improver that gets measurably better at finding improvements on held-out problems, with a matched-compute control. That is the open gap most relevant to this project.

### Gaps
- One search for 2025-2026 work found no newer learned optimizer that trains itself. One search is not proof of absence.

## What did meta-training cost, how many tasks were used, and how did it fail?

### Takeaway
Costs range from a few GPU-hours with strong human structure to thousands of accelerator-months without it. Short-horizon bias, instability and failure outside the training distribution recur throughout.

### Cited Findings

| System | Tasks | Meta-training compute | Main failure or limit | Source |
|---|---|---|---|---|
| TaskSet | 1162 tasks | about 29 million models trained | Falls off with task dissimilarity | [2002.11887](https://arxiv.org/abs/2002.11887) pp2-3, 7 |
| Metz 2020 | about 6,000 | about 5k CPU years (p36) | Diverges far from training tasks | [2009.11243](https://arxiv.org/abs/2009.11243) |
| VeLO | Generated families with augmentation, three orders of magnitude more than 2020 (p3) | about 4,000 TPU-months (p1) | Scale, horizon, RL, self-training | [2211.09760](https://arxiv.org/abs/2211.09760) |
| muLO | MLPs at 3 widths | 100 GPU hours (p7) | Image MLPs only; weak in PyLO | [2406.00153](https://arxiv.org/abs/2406.00153) |
| Celo | 4 plus augmentation | 24 GPU hours | Evaluated to 2K steps | [2501.12670](https://arxiv.org/abs/2501.12670) |
| Celo2 | 4 plus augmentation | 4.5 GPU hours | Human-tuned step size | [2602.19142](https://arxiv.org/abs/2602.19142) |
| ELO | 4 plus augmentation | under 7 H100 GPU-hours (p1) | Needs a human expert optimizer | [2607.06772](https://arxiv.org/abs/2607.06772) |
| Lion | Proxy tasks | about 3K TPU V2 days (p6) | Meta-overfitting | [2302.06675](https://arxiv.org/abs/2302.06675) |
| LPG | 15 environments in 3 domains (p5) | 16-core TPU-v2 for 24 h (p18) | Behind A2C | [2007.08794](https://arxiv.org/abs/2007.08794) |
| DiscoRL | 57 or 103 environments | 1,024 TPUv3 cores for 64 h; 2,048 for 60 h (p9) | Toy environments much worse | [Nature](https://www.nature.com/articles/s41586-025-09761-x) |
| GREMLIN | 16 random environments | about 616 A5000 GPU-hours (p4) | Below DQN | [2611.33101](https://arxiv.org/abs/2611.33101) |

- Short-horizon bias: "meta-optimization chooses too small a learning rate by multiple orders of magnitude, even when run with a moderately long time horizon (100 steps)" (p1). [1803.02021](https://arxiv.org/abs/1803.02021)
- Gradient estimation: truncated backpropagation gives "gradients that are either strongly biased (for short truncations) or have exploding norm (for long truncations)" (p1). [1810.10180](https://arxiv.org/abs/1810.10180)
- Generalisation target: outer-training against training loss gave "poor performance on test loss" (p7), so the improver learns what it is scored on. [1810.10180](https://arxiv.org/abs/1810.10180)

### Inferences
- Compute units differ across rows, so they support only order-of-magnitude comparison.

### Gaps
- VeLO's effective number of distinct task families, as opposed to sampled configurations, was not established.

## What does this literature say about the amount of task diversity and feedback needed for transferable improvement knowledge?

### Takeaway
Evidence: more, and more informative, task variety improves transfer, and feedback must cover the horizon on which the improver will be used. No paper gives a number that carries over to a generator of model edits; anything of that kind is a hypothesis.

### Cited Findings
**EVIDENCE on diversity**
- D1. Even a very simple improver needs many tasks: "a large number of tasks (more than 100) are required to achieve near-optimal test performance" for a learned list of hyperparameters (p6). [2002.11887](https://arxiv.org/abs/2002.11887)
- D2. Thousands for learned optimizers: "We find poor outer-generalization for smaller numbers of tasks" (p4), with gains up to thousands of tasks (Fig 2). [2009.11243](https://arxiv.org/abs/2009.11243)
- D3. Sharp thresholds in controlled settings: about 2^13 tasks for in-context classification (p5) [2212.04458](https://arxiv.org/abs/2212.04458) and 2^14 to 2^15 for 8-dimensional regression (p4) [2306.15063](https://arxiv.org/abs/2306.15063).
- D4. Quality counts as well as quantity: task distributions need tasks "that are both informative and diverse" (p7). [2310.02782](https://arxiv.org/abs/2310.02782)
- D5. Complex environments beat the same number of toy ones: 57 grid worlds gave "significantly worse performance" than 57 Atari games (p5). [Nature](https://www.nature.com/articles/s41586-025-09761-x)
- D6. Augmentation is cheap diversity: Celo2's validation loss was 3.812 with task augmentation and 4.417 without (Table 1c, p7). [2602.19142](https://arxiv.org/abs/2602.19142)
- D7. Scale alone does not remove the boundary: VeLO still fails on tasks "very unlike tasks in its meta-training distribution" (p14). [2211.09760](https://arxiv.org/abs/2211.09760)
- D8. Strong structure can replace much diversity: Celo2 and ELO use four tiny tasks. ELO still finds its optimizers "generalize less well across model scales than strong hand-designed optimizers" (p9). [2607.06772](https://arxiv.org/abs/2607.06772)

**EVIDENCE on feedback**
- F1. Short feedback teaches the wrong lesson: "any meta-objective which does not correct for short-horizon bias will probably fail when run for a much longer time horizon than it was trained on" (p2). [1803.02021](https://arxiv.org/abs/1803.02021)
- F2. Steering feedback to late, failure-prone states helped only once training was stabilised by expert imitation (p8). [2607.06772](https://arxiv.org/abs/2607.06772)
- F3. Outcome feedback is expensive: Lion evaluated 20-30K programs per run (p6) [2302.06675](https://arxiv.org/abs/2302.06675), and DiscoRL needed "approximately 600 million steps per Atari game" (p5) [Nature](https://www.nature.com/articles/s41586-025-09761-x).
- F4. Low meta-training loss is not evidence of transfer (p8). [1912.03820](https://arxiv.org/abs/1912.03820)

### Inferences
**HYPOTHESES (not established by any source here)**
- H-a. A generator over a rich edit space needs at least hundreds, plausibly thousands, of distinct learner-and-weakness situations before general rules beat memorised edits. Basis: D1 to D3. Risk: those settings differ greatly from model editing.
- H-b. The threshold grows with the dimension of the "what is wrong with this learner" space, not with the raw number of possible edits. Basis: the roughly linear growth in Raventos Fig 6, extrapolated far outside its setting.
- H-c. Showing the generator learner behaviour (losses, gradients, errors) instead of task content helps transfer. Basis: MetaGenRL against RL^2, one paper, few environments.
- H-d. Richer feedback than one score per edit (where and why it failed) would lower the number of trials needed. No paper here tests this directly; ELO and GROOVE only show benefit from choosing better experience.
- H-e. Self-improvement needs the "improve the improver" task to be inside the training distribution in useful amount and at realistic scale. VeLO is consistent with this but does not test it, and including some such tasks did not suffice.
- H-f. Prior knowledge and task diversity trade off. The low-compute optimizers suggest it, but their prior is specific to gradient updates, and no equivalent prior is known for memory, execution or self-modification edits.

### Gaps
- No study varies task diversity, feedback richness and prior knowledge together, so their exchange rate is unknown.
- No study measures diversity requirements for edits to memory, execution or the improver itself.
- No system read here keeps an explicit, reusable record of failed experiments, so its value is untested in this literature.
