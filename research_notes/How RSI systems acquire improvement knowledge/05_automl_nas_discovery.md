# AutoML, neural architecture search and LLM-driven algorithm discovery as improvement mechanisms

**Labels.** (a) = what the source shows (data, table, or a statement of method). (b) = what the authors claim or interpret. (c) = my inference; these appear only under "Inferences".

**Quotes.** Text in “curly quotes” is verbatim from the PDF text in `/private/tmp/claude-501/s/618420275820/scratchpad/papers/<id>.txt`. The PDFs contain line breaks, end-of-line hyphens and ligatures (ﬁ), so match after NFKC normalisation and after removing whitespace and hyphens. Page numbers are PDF pages (`=== PAGE n ===` markers in the text files), except FunSearch and the memory paper, where they are also PDF pages, not journal pages. Table values are not in curly quotes; the table number is given.

**Reading depth.** Main body read in full: all sources in the first table below except the three marked "partial". For FSBO, only the introduction, method, experiments and conclusion were read. For FunSearch, the main text and most of the Methods were read, not the Supplementary Information. Appendices were read only where cited. Section 11 was added later and lists its own reading depth; **it supersedes the "gap" statement in the first version of sections 9 and 10.**

## 1. Which sources were used, and do they exist?

### Takeaway
All cited papers were found and downloaded from arXiv, the publisher, or the proceedings site. Two of the most relevant negative results (2602.16805, 2608.16951) are recent; the second is a single-author preprint by an independent researcher.

### Cited Findings

| Short name | Title; authors | ID, dates (v1 / version read) | Text file |
|---|---|---|---|
| NAS-RL | Neural Architecture Search with Reinforcement Learning; Zoph, Le | [arXiv 1611.01578](https://arxiv.org/abs/1611.01578), 2016-11-05 / v2 2017-02-15 | 1611.01578.txt |
| T-NAML | Transfer Learning with Neural AutoML; Wong, Houlsby, Lu, Gesmundo (NeurIPS 2018) | [arXiv 1803.02780](https://arxiv.org/abs/1803.02780), 2018-03-07 / v5 2019-01-28 | 1803.02780.txt |
| Li & Talwalkar | Random Search and Reproducibility for Neural Architecture Search | [arXiv 1902.07638](https://arxiv.org/abs/1902.07638), 2019-02-20 / v3 2019-07-30 | 1902.07638.txt |
| Yu et al. | Evaluating the Search Phase of Neural Architecture Search; Yu, Sciuto, Jaggi, Musat, Salzmann | [arXiv 1902.08142](https://arxiv.org/abs/1902.08142), 2019-02-21 / v3 2019-11-22 | 1902.08142.txt |
| AutoML-Zero | AutoML-Zero: Evolving Machine Learning Algorithms From Scratch; Real, Liang, So, Le (ICML 2020) | [arXiv 2003.03384](https://arxiv.org/abs/2003.03384), 2020-03-06 / v2 2020-06-30 | 2003.03384.txt |
| Auto-sklearn | Efficient and Robust Automated Machine Learning; Feurer, Klein, Eggensperger, Springenberg, Blum, Hutter (NIPS 2015) | [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf); no arXiv id used | autosklearn-neurips2015.txt |
| FSBO (partial) | Few-Shot Bayesian Optimization with Deep Kernel Surrogates; Wistuba, Grabocka (ICLR 2021) | [arXiv 2101.07667](https://arxiv.org/abs/2101.07667), 2021-01-19 / v1 | 2101.07667.txt |
| OptFormer | Towards Learning Universal Hyperparameter Optimizers with Transformers; Chen, Song, Lee, Wang, Zhang, Dohan et al. (NeurIPS 2022) | [arXiv 2205.13320](https://arxiv.org/abs/2205.13320), 2022-05-26 / v2 2022-10-14 | 2205.13320.txt |
| EvoPrompting | EvoPrompting: Language Models for Code-Level Neural Architecture Search; Chen, Dohan, So (NeurIPS 2023) | [arXiv 2302.14838](https://arxiv.org/abs/2302.14838), 2023-02-28 / v3 2023-11-16 | 2302.14838.txt |
| FunSearch | Mathematical discoveries from program search with large language models; Romera-Paredes et al., Nature 625, 468 | [doi 10.1038/s41586-023-06924-6](https://www.nature.com/articles/s41586-023-06924-6), 2023-12-14 | funsearch-s41586-023-06924-6.txt |
| AlphaEvolve | AlphaEvolve: A coding agent for scientific and algorithmic discovery; Novikov et al. (Google DeepMind white paper) | [arXiv 2506.13131](https://arxiv.org/abs/2506.13131), 2025-06-16 / v1 | 2506.13131.txt |
| Simple Baselines | Simple Baselines are Competitive with Code Evolution; Gideoni, Risi, Gal (PDF header says NeurIPS 2026) | [arXiv 2602.16805](https://arxiv.org/abs/2602.16805), 2026-02-18 / v2 2026-10-12 | 2602.16805.txt |
| Little Scientist | The Little Scientist: What Does the Scientific Method Buy an LLM Agent?; Travis Smith (independent researcher) | [arXiv 2608.16951](https://arxiv.org/abs/2608.16951), 2026-08-16 / v2 2026-11-03 | 2608.16951.txt |
| MLE memory | Demystify the Role of Memory in Machine Learning Engineering Agents; Zhao, Wang, Chen et al. (Findings of ACL 2026) | [ACL Anthology 2026.findings-acl.525](https://aclanthology.org/2026.findings-acl.525/) | acl2026-findings-525.txt |
| ML-Master 2.0 | Toward Ultra-Long-Horizon Agentic Science: Cognitive Accumulation for Machine Learning Engineering; Zhu, Cai, Liu et al. | [arXiv 2601.10402](https://arxiv.org/abs/2601.10402), 2026-01-15 / v5 2026-03-25 | 2601.10402.txt |
| EPS benchmark | Understanding the Importance of Evolutionary Search in Automated Heuristic Design with Large Language Models; Zhang, Liu, Lin, Wang, Lu, Zhang | [arXiv 2407.10873](https://arxiv.org/abs/2407.10873), 2024-07-15 / v1 | 2407.10873.txt |
| Regularized evolution (partial) | Regularized Evolution for Image Classifier Architecture Search; Real, Aggarwal, Huang, Le (AAAI 2019) | [arXiv 1802.01548](https://arxiv.org/abs/1802.01548), 2018-02-05 / v7 2019-02-16 | 1802.01548.txt |
| AI Scientist (partial) | The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery; Lu, Lu, Lange, Foerster, Clune, Ha | [arXiv 2408.06292](https://arxiv.org/abs/2408.06292), 2024-08-12 / v3 2024-09-01 | 2408.06292.txt |

### Inferences
- None.

### Gaps
- DARTS (1806.09055), HyperBO (2109.08215), "Using LLMs for hyperparameter optimization" (2312.04528), AIDE (2502.13138), MLE-bench (2410.07095), Lion (2302.06675), Auto-sklearn 2.0 (2007.04074) and ASI-ARCH (2507.18074) were downloaded but **not read**. No claim here rests on them, except where another cited paper reports their numbers.
- FunSearch's ablations are in a Supplementary Information file that was not obtained.

## 2. Neural architecture search: does the learned searcher know anything? (NAS-RL, T-NAML, regularized evolution)

### Takeaway
The original RL controller starts with random weights, sees only accuracy, and is trained afresh for each task. T-NAML is the clearest NAS evidence that a searcher's *weights* can carry reusable knowledge: after pretraining on 8 tasks it reached random search's 5,000-trial level in tens to hundreds of trials on most of 13 new tasks. It chose among 12 fixed design decisions.

### Cited Findings

**NAS-RL (1611.01578)**
- Q1 initial knowledge (a): none beyond the space. “The weights of the controller are initialized uniformly between -0.08 and 0.08.” (§4.1, p.7). It “learns directly from the reward signal without any supervised bootstrapping” (§2, p.2) — [source](https://arxiv.org/abs/1611.01578)
- Q2 training signal (a): REINFORCE on child validation accuracy: “The reward used for updating the controller is the maximum validation accuracy of the last 5 epochs cubed.” (§4.1, p.7) — [source](https://arxiv.org/abs/1611.01578)
- Q3/Q4 (a): it sees its own previous choices and one scalar. “we can use the controller to generate their hyperparameters as a sequence of tokens” (§3.1, p.3). No diagnosis step is described — [source](https://arxiv.org/abs/1611.01578)
- Q5 what it can touch (a): architecture only, from short menus: “a ﬁlter height in [1, 3, 5, 7], a ﬁlter width in [1, 3, 5, 7]”, and a number of filters in [24, 36, 48, 64] (§4.1, pp.6-7; quote cut before a page break). For recurrent cells: “a combination method in [add, elem mult] and an activation method in [identity, tanh, sigmoid, relu]” (§4.2, p.8) — [source](https://arxiv.org/abs/1611.01578)
- Q6 failures (a): a low reward lowers the probability of those choices, relative to a baseline that “is an exponential moving average of the previous architecture accuracies” (§3.2, p.4). Architectures that would not compile are repaired by hand-written rules: “To circumvent these issues, we employ three simple techniques.” (§3.3, p.5) — [source](https://arxiv.org/abs/1611.01578)
- Q7 human part of the result (a): the 3.65% headline used human additions: “Our result can be improved to 3.65% by adding 40 more ﬁlters to each layer of our archi- tecture.” Before that, 4.47% with “2 pooling layers at layer 13 and layer 24” (§4.1, p.8). A grid search over learning rate, weight decay, batchnorm epsilon and decay epoch followed the search (p.7) — [source](https://arxiv.org/abs/1611.01578)
- Q7 on memory design (a, with an authors' remark): the search template already contained LSTM-style memory variables (“Inspired by the construction of the LSTM cell”, §3.4, p.5) and “the new cell has many similarities to the LSTM cell in the ﬁrst few steps” (§4.2, p.9) — [source](https://arxiv.org/abs/1611.01578)
- Q8 improvement within a task (b): “the controller will learn to improve its search over time.” (§1, p.2). Random-search control (a), on the Penn Treebank search only: “not only the best model using policy gradient is better than the best model using random search, but also the average of top models is also much better.” (§4.2, p.10, Fig. 6). The figure reports validation-perplexity differences; no table or repeat count is given — [source](https://arxiv.org/abs/1611.01578)
- Transfer of the *product*, not the searcher (a): the cell found on word-level PTB reached 1.228 bits/char against 1.243 for an LSTM of equal size (6.57M) on character-level PTB (Table 3, p.10), and gave “an improvement of 0.5 test set BLEU” in translation (p.10) — [source](https://arxiv.org/abs/1611.01578)
- Cost (a): “800 networks being trained on 800 GPUs concurrently at any time” and “After the controller trains 12,800 architectures” (§4.1, p.7) — [source](https://arxiv.org/abs/1611.01578)

**Regularized evolution (1802.01548), read in part**
- (a) Controlled comparison on one task, 5 repeats each, 20k models, 450 GPUs for about 7 days: “evolution produced models with similar accuracy. Both evolution and RL compared favorably against RS.” (Results, p.4; Fig. 3, p.5) — [source](https://arxiv.org/abs/1802.01548)
- (b) The authors describe the method as “random search plus selection” (Discussion). They also allow that “It is also possible that random search would pro- duce equally good models if run for a very long time” — [source](https://arxiv.org/abs/1802.01548)

**T-NAML (1803.02780)**
- Q1/Q2 (a): the controller is RL-trained on several tasks at once, then reused: transfer is “1) reloading the parameters of the pretrained multitask controller, 2) adding a new randomly initialized task embedding for the new task.” (§2.3, p.3) — [source](https://arxiv.org/abs/1803.02780)
- Q3 (a): it does not see the data. It is conditioned on a learned vector per task: “The task embeddings are the only task-speciﬁc parameters.” (§2.2, p.2) — [source](https://arxiv.org/abs/1803.02780)
- Q5/Q7 (a): 12 fixed choices (embedding module, layers, activation, dropout, learning rates and so on), “containing 1.1B conﬁgurations” (§4, p.4). “Constructing the search space needs human input” (§4, p.4) — [source](https://arxiv.org/abs/1803.02780)
- Q8 speed across problems (a), Table 1 left (p.5): trials needed to match random search's best result after 5,000 trials (fewer for two datasets). Random search / single-task controller / transferred controller: Disasters 4970 / 2730 / 25; Customer Reviews 4895 / 925 / 15; MPQA 4965 / 1510 / 15; Sentiment IMDB 4760 / 630 / 690; Sentiment Cine (Spanish) 4520 / 3225 / 535. “In 12 of the 13 datasets T-AutoML achieves the desired reward fastest, and in 9 cases achieves an order of magnitude speed-up.” (§4.1, p.5) — [source](https://arxiv.org/abs/1803.02780)
- Q8 quality (a), Table 1 right (p.5), test accuracy of the top 10 at 500 trials, random / single-task / transfer: Brown Corpus 37.0 / 38.2 / 53.4±3.3; Customer Reviews 77.8 / 79.0 / 81.4±0.5; Prog Opinion 68.9 / 66.3 / 70.3±0.9; MPQA 87.9 / 87.9 / 88.6±0.3; Sentiment Cine 73.2 / 76.3 / 75.4±0.4 — [source](https://arxiv.org/abs/1803.02780)
- What transferred (a): not just one good model. Compared with re-training a single transferred architecture, “T-NAML wins 8 cases, loses 2, and draws 3, with a mean performance increase of 4.8%.” (§4.3, p.8). Without task embeddings the mean drop is 1.8% (p.8) — [source](https://arxiv.org/abs/1803.02780)
- Limits (a): “in others the initial conﬁgurations learned from the multitask model are not improved.” (§4.1, p.5). Distant transfer is weak: “In the ﬁrst 1500 iterations, the transferred controller chooses English embeddings, limiting the performance.” (§4.3, p.7). Also “because our Transfer Neural AutoML model observes many trials in total, meta-overﬁtting becomes a bigger issue.” (§4.3, p.7) — [source](https://arxiv.org/abs/1803.02780)
- Cost (a): median saving “30CPU-h per task”; pretraining the controller took 15h on 100 CPUs (§4.1, pp.6-7; the sentence is split by a figure) — [source](https://arxiv.org/abs/1803.02780)

### Inferences
- (c) From Table 1 right, the single-task controller beats random search on 7 of 13 datasets, ties 1 and loses 5 at 500 trials. So at this budget most of the measurable advantage came from *experience on other tasks*, not from learning inside the task.
- (c) What T-NAML's weights hold is a distribution over good settings of 12 fixed knobs. It is transferable knowledge, but it is about *which options tend to work*, not *why*, and it cannot name an option outside the menu.
- (c) T-NAML was pretrained once and evaluated once per target task. The paper does not test whether the searcher keeps getting better as it meets more tasks.

### Gaps
- No source here compares T-NAML's gain with a simple non-neural transfer baseline (for example, reusing the 25 best configurations).
- The NAS-RL random-search comparison has no reported seeds or variance.

## 3. How NAS compares with random search, and what the proxies get wrong (Li & Talwalkar; Yu et al.)

### Takeaway
On the two standard 2018-era benchmarks, well-run random search roughly matched specialised NAS. Two causes were measured: the human-designed space is already dense with good answers, and weight sharing (the cost-saving proxy) scrambles the ranking the searcher learns from. When the proxy was removed, the same searchers clearly beat random.

### Cited Findings

**Li & Talwalkar (1902.07638)**
- (a) CIFAR-10 test error, average over 10 seeds (Table 5, p.13): random search with weight sharing 2.85 ± 0.08; DARTS second order, authors' rerun, 2.78 ± 0.12; random search with early stopping (ASHA) 3.03 ± 0.13; the earlier published random baseline 3.29 ± 0.15 — [source](https://arxiv.org/abs/1902.07638)
- (a) PTB test perplexity (Table 2, p.10): random search with weight sharing 55.5; DARTS 55.7 published, 55.9 rerun; ASHA 56.4; ENAS 56.3 published, 58.6 as reproduced by the DARTS authors. A second random-search run with other seeds gave 56.5 (§4.1.1, p.10) — [source](https://arxiv.org/abs/1902.07638)
- (a) Earlier random baselines were weak: “In contrast to the one random architecture evaluated by Pham et al. [41] and the 8 evaluated by Liu et al. [34] for their random search baselines, ASHA evaluated over 300 architectures with the allotted computation time.” (§4.1.1, p.9) — [source](https://arxiv.org/abs/1902.07638)
- (a) Partial training is an unreliable judge: “even partial training for 300 epochs does not recover the correct ranking; training using shared weights further obscures the signal.” (§4.1.3, p.12). DARTS trial rankings changed between 100 and 600 epochs (Table 7, p.15) — [source](https://arxiv.org/abs/1902.07638)
- (a) Cost per architecture (§4.3, p.16): full training 0.5 GPU days (PTB) or 4 GPU hours (CIFAR-10); early stopping 9 or 19 minutes; weight sharing 0.2 or 0.8 minutes — [source](https://arxiv.org/abs/1902.07638)
- (a) “of the 12 papers published since 2018 at NeurIPS, ICML, and ICLR that introduce novel NAS methods (see Table 1), none are exactly reproducible.” (§1, p.2) — [source](https://arxiv.org/abs/1902.07638)
- (b) The result “calls into question the necessity of the auxiliary network used by GHN and the complicated algorithmic components employed by ENAS, SNAS, and DARTS.” (§5, p.17) — [source](https://arxiv.org/abs/1902.07638)

**Yu et al. (1902.08142)**
- (a) 10 runs per method against *single* random architectures (Table 1, p.1). PTB perplexity: ENAS 59.88 ± 1.92, DARTS 60.61 ± 2.54, NAO 61.99 ± 1.95, random 60.13 ± 0.65. CIFAR-10 accuracy: ENAS 96.79 ± 0.11, DARTS 96.62 ± 0.23, NAO 96.86 ± 0.17, random 96.44 ± 0.19 — [source](https://arxiv.org/abs/1902.08142)
- (a/b) “the NAS algorithms only marginally outperform random search, by less than 0.5% in top-1 accuracy.” (§4.1, p.6). Authors' reason: “the search space has been sufﬁciently constrained so that even a random architecture in this space provides good results.” (§1, p.2) — [source](https://arxiv.org/abs/1902.08142)
- (a) Weight-sharing rank error, measured against ground truth: rankings “are entirely uncorrelated in RNN space (τ = -0.004 over 10 runs); and have little correlation in the CNN space (τ = 0.195 over 10 runs)” (§1, p.2). Correlation falls as the space grows: 0.441, 0.314, 0.214, 0.195 for 3 to 7 nodes (§4.3, p.8) — [source](https://arxiv.org/abs/1902.08142)
- (a) Removing the proxy fixes the searcher: “the probability to surpass random search increases from 0.62 to 0.92 for NAO and from 0.07 to 0.90 for ENAS.” (§4.3, p.8; Tables 3 and 4) — [source](https://arxiv.org/abs/1902.08142)

### Inferences
- (c) "NAS is no better than random" is too strong as a general statement. The evidence supports: no better *in a narrow, human-curated space with a noisy proxy*. With clean feedback the learned searchers won (Yu et al., Table 4).
- (c) For any learned improver this is a direct warning: a cheap evaluation that is rank-uncorrelated with the truth trains the improver on noise. Rank correlation between proxy and full evaluation should be measured before training on the proxy.
- (c) Neither paper tests transfer between problems, so they say nothing about whether knowledge accumulates.

### Gaps
- Results cover PTB, CIFAR-10 and NASBench-101 only. Yu et al.'s tables give slightly different CNN means for the same methods (Table 1 against Table 2) and the best-rank figure differs between text (19522) and Table 3 (19552); neither changes the conclusion.

## 4. AutoML-Zero: search with almost no prior knowledge

### Takeaway
In a sparse, generic program space, selection beats random sampling by up to 23,000 times, and evolution rediscovered backpropagation from simple maths operations. But all progress is stored in the population of programs. The mutation operator is random and never learns, and moving to a new task needs human analysis.

### Cited Findings
- Q1 (a): starts from nothing: “It keeps a population of P algorithms, all initially empty” (§3.2, p.4). Human prior is in the operation list: “those that are typically learned by high-school level. We purposefully exclude machine learning concepts, matrix decompositions, and derivatives.” (§3.1, p.3) — [source](https://arxiv.org/abs/2003.03384)
- Q2-Q4 (a): not trained; selection uses one number, the median accuracy over tasks: “The median across D tasks is used as a mea- sure of the algorithm’s quality by the search method.” (§3.1, p.4) — [source](https://arxiv.org/abs/2003.03384)
- Q5 (a): random edits: “(i) insert a random instruction or remove an instruction at a random location in a component function, (ii) randomize all the instructions in a component function, or (iii) modify one of the argu- ments of an instruction” (§3.2, p.4). The evolved program has three parts, “Setup, Predict, and Learn” (§1, p.2), so initial weights, inference and the learning rule can all change — [source](https://arxiv.org/abs/2003.03384)
- Q6 (a): failed programs are dropped. The only use of past evaluations is to avoid repeats: equivalence checking is used “to detect duplicates in the population and reuse previous evaluation scores.” (§3.2, p.5) — [source](https://arxiv.org/abs/2003.03384)
- Q7 invention (a): with many tasks, evolution “not only discovers the forward pass, but also “invents” back- propagation code to learn the weights” (§4.1, p.6), in a restricted setting: “allowing ops used in 2-layer fully connected neural nets” (§4.1, p.6). In the wider space the best algorithm had noisy inputs, bilinear interactions, normalised gradients and accumulated weights (§4.2, pp.7-8) — [source](https://arxiv.org/abs/2003.03384)
- (a) Best evolved algorithm on binary CIFAR-10: 84.06 ± 0.10% against 82.22 ± 0.17% for a 2-layer network. It also won on SVHN (88.12 against 85.14), downsampled ImageNet (80.78 against 78.44) and Fashion MNIST (98.60 against 98.21) (§4.2, p.7) — [source](https://arxiv.org/abs/2003.03384)
- (a) Adaptations fit the problem: noisy ReLU appeared in 8/30 runs with little data against 0/30 controls; learning-rate decay in 30/30 fast-training runs against 3/30 (§4.3, p.8) — [source](https://arxiv.org/abs/2003.03384)
- Q8 random search control (a): evolution/random success ratio 2.9, 5.6, 150 and 23000 as difficulty rises from 10^6 to 10^12 (Fig. 4, p.6). “good algorithms to learn even a trivial task can be as rare as 1 in 1012” (§1, p.2; the PDF means 10^12). On nonlinear data “we can no longer ﬁnd solutions with RS.” (§4.1, p.6) — [source](https://arxiv.org/abs/2003.03384)
- (b) Authors explain why ordinary AutoML is close to random: “Existing AutoML search spaces have been constructed to be dense with good solutions, thus deemphasizing the search method itself.” (§1, p.2) — [source](https://arxiv.org/abs/2003.03384)
- Transfer needed humans (a): constants coincided with task-specific values; “We address this through manual decoupling” and “This required time-consuming analysis that could be automated by future work.” (§5, p.9) — [source](https://arxiv.org/abs/2003.03384)
- Q9 (a): humans fix the operation list, memory layout, tasks and proxy design. “to keep our search space simple, we process one example at a time, so discovering techniques that work on batches of examples (like batch-norm) would require adding loops” (§5, p.9) — [source](https://arxiv.org/abs/2003.03384)
- Cost (a): small projected proxy tasks give “2k–10k algorithms/sec- ond/cpu core” (§3.2, p.4), with a 4x gain from equivalence checks and 5x from early rejection (pp.4-5). The from-scratch experiment used W=10k processes (§4.2, p.6) and generally 5 days (§3.2, p.5) — [source](https://arxiv.org/abs/2003.03384)

### Inferences
- (c) AutoML-Zero is the best case here for *invention* and the worst for *accumulation*. It touches weights, memory variables, inference and the learning procedure, but not its own search mechanism.
- (c) The 150 to 23,000 times advantage needs intermediate stepping stones that score better than their parents. The restricted §4.1 setup (needed operations only, known program lengths) was set up so random search could succeed at all, so the ratios should not be carried over to other spaces.

### Gaps
- No test of whether a second search, on a new problem, is faster because of the first.

## 5. Learning from other problems by data: Auto-sklearn, FSBO, OptFormer

### Takeaway
These three systems accumulate knowledge across problems most directly, as a lookup table (Auto-sklearn), a learned surrogate's weights (FSBO), and a 250M-parameter transformer (OptFormer). All three beat same-problem-only search in held-out tests, and random search is well behind. They only tune within spaces that humans defined, and OptFormer's best result still needs a hand-written acquisition rule.

### Cited Findings

**Auto-sklearn (NIPS 2015)**
- Q1/Q3 (a): knowledge is the best configuration found on each of 140 OpenML datasets, looked up by 38 dataset statistics: “rank all datasets by their L1 distance to D in meta-feature space and select the stored ML framework instantiations for the k = 25 nearest datasets for evaluation before starting Bayesian optimization with their results.” (§3.1, p.3) — [source](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf)
- Q5/Q7 (a): chooses among “15 classiﬁers, 14 feature preprocessing methods, and 4 data preprocessing methods, giving rise to a structured hypothesis space with 110 hyperparameters” (Abstract, p.1) — [source](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf)
- Q8 (a): leave-one-dataset-out: “when evaluating on dataset D, we only used meta-information from the 139 other datasets.” (§6, p.6). Result (Fig. 3; average rank over 140 datasets, 1 CPU-hour, 10 runs): “meta-learning yielded drastic improvements starting with the ﬁrst” configuration selected and lasting until the end of the experiment (§6, pp.6-7; sentence split by a page break) — [source](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf)
- (a) The gain shrinks with time: “the improvement was most pronounced in the beginning and that over time, vanilla AUTO-SKLEARN also found good solutions without meta-learning, letting it catch up on some datasets” (§6, p.7) — [source](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf)
- Q6 (a): losing models are not wasted: “Rather than discarding these models, we propose to store them” and build an ensemble (§3.2, p.4). Across tasks only the winner is stored: “stored the resulting ML framework instantiation which exhibited best performance on the remaining third” (§3.1, p.3) — [source](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf)

**FSBO (2101.07667)**
- Q1/Q2 (a): a neural-network kernel is trained on response data from earlier tasks: “A deep kernel ϕ is used to learn parameters across tasks such that all its parameters θ and w are task-independent.” (§4, p.3), by maximising marginal likelihood over all tasks (Eq. 8, p.4) — [source](https://arxiv.org/abs/2101.07667)
- Q6 (a): it learns from every evaluated setting, good or bad, because the training data are all pairs of setting and score, “where x(t) i is a hyperparameter setting and y(t) i is the noisy observations” (§4, p.3) — [source](https://arxiv.org/abs/2101.07667)
- Q8 (a): leave-one-task-out (a fixed split for AdaBoost), 10 repeats, mean normalised regret (Table 1, p.8; lower is better), random / GP without transfer / GP with warm start / FSBO: AdaBoost at 50 trials 2.16 / 2.23 / 1.02 / 0.80; GLMNet at 100 trials 0.29 / 0.73 / 0.24 / 0.16; SVM at 100 trials 0.83 / 1.14 / 0.65 / 0.36 — [source](https://arxiv.org/abs/2101.07667)
- (a) A plain warm start is strong: “which is the second best method. This simple baseline of knowledge transfer is often not taken into account when comparing transfer surrogates” (§7.1, p.8) — [source](https://arxiv.org/abs/2101.07667)
- (a) Prior knowledge can trap the search: the learned neural “network provides a strong prior that leads to strong exploitation behavior. Fine-tuning prevents this and thus ensures that the method does not get stuck in local optima.” (§7.2, pp.8-9) — [source](https://arxiv.org/abs/2101.07667)
- (a) An RL-learned transfer method did badly at this horizon: MetaBO scored 10.96 (GLMNet) and 11.93 (SVM) at 100 trials, against 0.29 and 0.83 for random search (Table 1, p.8). The authors say “the Re- inforcement Learning method does not work well for larger number of trials.” (§7.1, p.8) — [source](https://arxiv.org/abs/2101.07667)

**OptFormer (2205.13320)**
- Q1 (a): records of past tuning: “There are around 750K studies, each with on average 300 trials, covering a vast class of production and machine learning applications at Google” (§5, p.6), plus two generated sets — [source](https://arxiv.org/abs/2205.13320)
- Q2 (a): trained by supervised prediction of the next setting and its score, not by reward for improving: “trained the Transformer to clone the behavior policy ofﬂine” (§7, p.10). “At best, the learned policy πprior can only perform as well as the original policy πb when using behavioral cloning.” (§4.3, p.5) — [source](https://arxiv.org/abs/2205.13320)
- Q3 (a): sees text metadata (names, types, ranges, algorithm) and the full trial history (§2.1, p.2; Table 1, p.3). Removing most of the text left the prior policy about as good but made the augmented version “signiﬁcantly worse than the full model, suggesting that the missing metadata impacts the model’s predictions on function values.” (§6.4, p.10) — [source](https://arxiv.org/abs/2205.13320)
- Q8 (a): “While the prior policy returned by the OPTFORMER does not perform as well as Vizier, it is comparable or slightly better than our GP-UCB baseline and ABLR.” (§6.3, p.8). Adding a hand-written rule changes this: “The resulting OPTFORMER (EI) outperforms all baselines across the board on both benchmarks.” (§6.3, p.9). Baselines include random search; results are curves (Fig. 4: 16 real-world and 86 HPO-B test functions, 5 runs), not a table — [source](https://arxiv.org/abs/2205.13320)
- (a) Prediction of unseen functions, OptFormer against a GP (Table 4, p.8): log-likelihood 2.12 against 0.83 (real-world) and 6.16 against 4.03 (HPO-B); calibration error 1.11% against 5.34% and 1.89% against 2.39% — [source](https://arxiv.org/abs/2205.13320)
- (a) Nearer training data transfers better: “training with in-domain data ("H") gives better performance than training over the more diverse across-domain RealWorldData HPO dataset ("R"), which is better than training over the synthetic BBOB data ("B").” (§6.4, p.9). Training on all three was best (p.9) — [source](https://arxiv.org/abs/2205.13320)
- Q9 (a): fixed-dimension parameter spaces only: “We did not consider parameters that do not always apply or are subject to dynamic constraints depending on other parameter values. Such parameters are common in AutoML [59] and NAS applications [60].” (§7, p.10) — [source](https://arxiv.org/abs/2205.13320)

### Inferences
- (c) OptFormer shows the most promising *form* for this project's question: failures and successes from hundreds of thousands of experiments, stored in weights, usable on spaces never seen before. Its content is response surfaces ("how scores vary with settings"), learned as prediction. It is not a theory of model improvement and proposes no new kinds of change.
- (c) In OptFormer, prediction of outcomes was more valuable than imitation of an expert optimiser: the gain appeared only when predicted scores were used to pick among suggestions.
- (c) Any new learned improver should be compared with a nearest-task warm start as well as random search. FSBO's own data show that this simple baseline beat several learned transfer methods.
- (c) None of the three improves its own learning mechanism. More data gives a better prior; the learning rule stays fixed.

### Gaps
- Auto-sklearn's gain is shown as ranks in a figure; the paper gives no single error-reduction number for meta-learning alone, and this experiment has no random-search arm.
- OptFormer's real-world data are private, so that part cannot be reproduced.

## 6. Pretrained LLMs as the source of proposals: EvoPrompting, FunSearch, AlphaEvolve

### Takeaway
Here the initial improvement knowledge comes from pretraining on human code. FunSearch and AlphaEvolve keep the model frozen, so discoveries live in a per-problem program archive. EvoPrompting is the exception: it tunes a small soft prompt on lower-ranked candidates and their scores, and this helped, but only within one search.

### Cited Findings

**EvoPrompting (2302.14838)**
- Q1 (a): “a 62B parameter PALM model” further trained on Python code (§4, p.6), plus human seeds: “a few seed architectures that are known to be well-designed” (§3.3, p.4). (b) Pretraining “encodes useful knowledge about code structure and functionality that is not otherwise available in evolutionary algorithms.” (§3.2, p.4) — [source](https://arxiv.org/abs/2302.14838)
- Q3-Q5 (a): the model sees two parent programs with their parameter count and accuracy, and a target score (Listing 1, p.6), and writes new model code. No failure analysis is described; “All child models are trained for the same number of steps, with the same optimizer hyperparameters.” (§3.3, p.6), so only the architecture changes — [source](https://arxiv.org/abs/2302.14838)
- Q6 (a): this system does train on the non-winners: “all child models generated in the current round that were not previously selected for crossover (i.e. CEVALED \ P) are used to prompt-tune πθ for the next round” (§3.3, p.6). Models that fail to train or exceed the error threshold are filtered out first (Algorithm 3, p.5) — [source](https://arxiv.org/abs/2302.14838)
- Q8 (a): “selecting more fit models as in-context examples without prompt-tuning also does not perform nearly as well as our full method.” and “prompting with randomly selected parents combined with prompt-tuning is no more effective than naive prompting alone.” (§4.1, p.8, Fig. 2) — [source](https://arxiv.org/abs/2302.14838)
- (a) Against standard methods on a fixed space (NATS-Bench size space, Table 4, Appendix A.7, p.29), test accuracy EvoPrompting / random / regularized evolution: CIFAR-10 93.11± 0.90 / 93.03± 0.25 / 93.22± 0.16; CIFAR-100 70.39± 0.58 / 69.72± 0.61 / 70.11± 0.61; ImageNet-16-120 45.15± 0.51 / 45.42± 0.86 / 45.94± 0.92. The authors say the comparison “handicaps EVOPROMPTING in multiple ways” (A.7, p.29) — [source](https://arxiv.org/abs/2302.14838)
- (a) Products transferred between related tasks: searches on 3 CLRS tasks gave designs reported to beat the reference model on 21 of 30 tasks (Abstract, p.1; §4.2, p.10) — [source](https://arxiv.org/abs/2302.14838)
- Cost (a): “a total of 160 models generated per round and 1600 models generated during the entire search” (§4, p.7). CLRS children were trained for only 2000 steps, justified “Anecdotally” (§4.2, p.9) — [source](https://arxiv.org/abs/2302.14838)

**FunSearch (Nature 2023)**
- Q1/Q2 (a): “a pretrained (frozen) LLM” (p.1) used “without any fine-tuning on our problems” (p.2) — [source](https://www.nature.com/articles/s41586-023-06924-6)
- (b) How the authors see the LLM: it “does not use much context about the problem; the LLM should instead be seen as a source of diverse (syntactically correct) programs with occasionally interesting ideas.” (Discussion, p.6) — [source](https://www.nature.com/articles/s41586-023-06924-6)
- Q3/Q6 (a): the prompt holds two earlier programs sorted by score (Prompt section, p.3). Broken programs vanish: programs that “did not execute within the imposed time and memory limits, or produced invalid outputs) are discarded” (p.3) — [source](https://www.nature.com/articles/s41586-023-06924-6)
- Q5/Q7 human part (a): only one function evolves inside a human skeleton: “Whereas a fixed skeleton may constrain the space of programs that can be discovered, we find it improves over- all results” (p.2). The best cap-set bound needed a human to read the program, notice a symmetry and restrict the search: “We now use FunSearch to directly search for symmetric admissible sets.” (p.4) — [source](https://www.nature.com/articles/s41586-023-06924-6)
- Reliability (a): “only four out of 140 experiments discovering a cap set of size 512” (Methods, p.9), using “a total number of samples on the order of 106” (p.2; the PDF means 10^6) — [source](https://www.nature.com/articles/s41586-023-06924-6)
- Q8 (a): discovered bin-packing rules held on larger instances than the training ones (Table 1, p.6: OR4 excess bins 2.47% against 4.94% for best fit). The main paper gives no random-sampling control and no transfer of the searcher between problems — [source](https://www.nature.com/articles/s41586-023-06924-6)
- Q9 (b): works best with “(1) availability of an efficient evaluator; (2) a ‘rich’ scoring feedback quantifying the improvements (as opposed to a binary signal) and (3) ability to provide a skeleton with an isolated part to be evolved.” (Discussion, p.7) — [source](https://www.nature.com/articles/s41586-023-06924-6)

**AlphaEvolve (2506.13131)**
- Q1/Q3 (a): Gemini 2.0 Flash and Pro (§2.3, p.7). Prompts can include earlier programs, scores, execution results, papers and human instructions (§2.2, p.5) — [source](https://arxiv.org/abs/2506.13131)
- Q5 (a): edits whole code files, including optimisers, initialisation, losses and hyperparameter sweeps (Fig. 4, p.11). The 4×4 matrix result involved changes “requiring 15 mutations during the evolutionary process.” (Fig. 4 caption, p.11) — [source](https://arxiv.org/abs/2506.13131)
- Q8 touching itself (a): instructions are “co-evolved in a separate database analogous to the solution programs” (§2.2, p.5). Without this meta-prompt evolution, performance on tensor decomposition was worse (Fig. 8 left, p.18; curves over 3 runs, no table) — [source](https://arxiv.org/abs/2506.13131)
- (a) Ablation: “No evolution” means it “repeatedly feeds the same initial program to the language model.” (§4, p.17). (b) “each of the components is responsible for a significant improvement in the results.” (§4, p.18). Two problems were tested — [source](https://arxiv.org/abs/2506.13131)
- (a) It improved its own model's training: “an average 23% kernel speedup” and “a corresponding 1% reduction in Gemini’s overall training time.” (§3.3.2, p.16) — [source](https://arxiv.org/abs/2506.13131)
- (b) The authors limit this claim: “Currently, the gains are moderate and the feedback loops for improving the next version of AlphaEvolve are on the order of months.” Putting search gains into model weights is future work: “a natural next step will be to consider distilling the AlphaEvolve-augmented performance of the base LLMs into the next generation of the base models.” (§6, p.21) — [source](https://arxiv.org/abs/2506.13131)
- Q9 (a): “The main limitation of AlphaEvolve is that it handles problems for which it is possible to devise an automated evaluator.” (§6, p.21). Most open problems were suggested by external mathematicians “who also advised on how to best formulate them as inputs to AlphaEvolve.” (§3.2, p.13) — [source](https://arxiv.org/abs/2506.13131)
- Cost (a): staged tests of rising difficulty (“Evaluation cascade”), and up to “100 compute-hours to evaluate any new solution” (§2.4, pp.7-8) — [source](https://arxiv.org/abs/2506.13131)

### Inferences
- (c) EvoPrompting is the only LLM system here that updates *parameters* from its own experiment results, including weaker ones. The update is a 16-token soft prompt, and the paper does not test carrying it to another search.
- (c) AlphaEvolve's kernel speedup makes training cheaper. It is not evidence that the model became a better *improver*.
- (c) In FunSearch and AlphaEvolve nothing described carries knowledge from one problem's archive to the next problem. A new problem starts from the same frozen model and a new human specification.

### Gaps
- AlphaEvolve is closed source and reports ablations only as curves, with no compute totals per problem.
- EvoPrompting's own fixed-space comparison shows no clear advantage over random search on 2 of 3 datasets; there is no equal-budget comparison in its open space against non-LLM search.

## 7. Does LLM-driven search beat simply sampling the LLM? (Simple Baselines; Little Scientist; EPS benchmark)

### Takeaway
The evidence is mixed. Two 2026 studies find that independent samples from a strong LLM match elaborate evolutionary or "scientific method" loops at equal budgets. A 2024 study with older models finds that sampling alone is clearly worse than even the simplest search. The shared message is that the model's prior, the problem formulation and the evaluator matter more than the loop's complexity.

### Cited Findings

**Simple Baselines (2602.16805 v2)**
- Setup (a): two controls. IID random sampling (“IID RS”) draws programs and keeps the best. Sequential conditioned sampling (“SCS”) also shows some earlier programs that ran; “both baselines have no explicit fitness-based selection.” (§3, p.3) — [source](https://arxiv.org/abs/2602.16805)
- (a) Nine AlphaEvolve maths problems at $20 each: IID RS matches or beats ShinkaEvolve on 4/9 and SCS on 6/9; against AlphaEvolve's published results, 2/9 and 4/9 (Table 1, p.5). Only one ShinkaEvolve run per problem (§4, p.4) — [source](https://arxiv.org/abs/2602.16805)
- (a) Heuristic design (ALE-Bench LITE): “Both IID RS and SCS beat Shinka on 8/10 problems” (§7, p.9). Kaggle-type ML tasks: SCS ≥ AIDE on 6/10, but IID RS on only 2/10 (Table 2, p.8) — [source](https://arxiv.org/abs/2602.16805)
- Human formulation (a): a better human formulation of one problem moved *every* method from 0.3521 to 0.3482, while search under the old one had moved the bound from 0.3523 to 0.3521: “Changing the formulation yields a larger improvement than search alone over a given setup, regardless of the search pipeline.” (§4.3, p.6) — [source](https://arxiv.org/abs/2602.16805)
- Human hints (a): with the default expert prompt ShinkaEvolve found the known circle-packing bound “3/3 times, whereas given the minimal domain-knowledge prompt this bound is found in only 1/3 runs.” (§4.1, p.4) — [source](https://arxiv.org/abs/2602.16805)
- Selection noise (a): when evolving agent scaffolds, “All code evolution methods, including the IID RS baseline, exhibit >10% drops in accuracy between their validation and test sets.” (§5, p.7). All did worse on test than a hand-made majority vote (Fig. 3, p.6) — [source](https://arxiv.org/abs/2602.16805)
- (b) “current systems exhibit a confined form of open-endedness, whereas what matters for achieving better performance is altering parts of the setup which are currently kept fixed.” (§4.3, p.6) — [source](https://arxiv.org/abs/2602.16805)

**The Little Scientist (2608.16951 v2; one domain, DNA motif discovery; one model, GLM-4.7)**
- Setup (a): an agent forced through hypothesis, prediction, code, test and reconciliation, with a kept “causal model” notebook and per-case diagnostics, was compared with versions lacking each part, and with fresh one-shot samples. Preregistered; 10 runs per arm (§5.1, pp.19-20) — [source](https://arxiv.org/abs/2608.16951)
- (a) “7 of 10 arms (B, C, D, E, G, I, K) fail to beat a one-shot bandit drawing from the same package.” The full scaffold is “below it, decisively, in both pools, while consuming roughly 7−8× the tokens” (§5.3, p.24) — [source](https://arxiv.org/abs/2608.16951)
- (a) Mean top score on the search metric (Table 10, p.23): full scaffold 0.8027; without the causal model 0.8606; without reconciliation 0.8569; no scaffold 0.8612; minimal prompt with only the last attempt 0.8906; expected best of 15 fresh samples 0.8463 — [source](https://arxiv.org/abs/2608.16951)
- (a) On held-out data the difference vanished: best full-scaffold artifact 0.8774, best one-shot draw 0.8757, best minimal-loop artifact 0.8740 (§5.5, p.26) — [source](https://arxiv.org/abs/2608.16951)
- Diagnosis did not become learning (a): results fell inside the agent's own predicted range “only 32–61% of the time” and “Calibration never improved over the life of each run.” (§5.3, p.24) — [source](https://arxiv.org/abs/2608.16951)
- Detailed feedback did help (a): with the scaffold removed, replacing per-case diagnostics by a scalar lowered the mean top score by 0.038 (0.8612 against 0.8231; bootstrap 95% CI −0.081 to −0.006) (§6.3, p.29) — [source](https://arxiv.org/abs/2608.16951)
- Proxy over-optimisation (a): in one run the held-out score went “0.816 (baseline-era artifact) →0.844 (mid-run) →0.699 (the late, eval-optimized artifact)” while the search score rose (§5.5, p.26). “selection alone reproduces the failure with no iteration at all” (p.26) — [source](https://arxiv.org/abs/2608.16951)
- (b) “LLM agents do not reason their way past what training placed in the weights. Auto-research, on this evidence, is sampling, selection, and remixing” (Abstract, p.1) — [source](https://arxiv.org/abs/2608.16951)
- Caveats stated by the author (a): “at n=10 per arm, pairwise contrasts on the Ablation Metric detect only differences ≥0.063” (§5.3, p.21). The registered direction (the scaffold helps) was wrong, so the reversal is reported as “a post-hoc disclosed family” (§5.1, p.20) — [source](https://arxiv.org/abs/2608.16951)

**EPS benchmark (2407.10873; 2024-era models, up to 10,000 evaluations, 5 runs)** — evidence on the other side
- (a) “a simple EPS baseline achieves better mean performance with much lower variances than standalone LLMs with an order of magnitude more query budget” (§4.1, p.9, footnote 4; GPT-3.5, up to 100,000 samples, Fig. 2) — [source](https://arxiv.org/abs/2407.10873)
- (a) Bigger models did not help sampling: “LLMs with more capacity (i.e., more # of model parameters, better Hu- manEval and MMLU scores) do not necessarily lead to better performance on AHD problems.” (§4.1, p.11) — [source](https://arxiv.org/abs/2407.10873)
- (a) Among search methods there was “no single method demonstrating consistent superiority.” The simple one-parent hill-climber “shows competitive performance, except in the OBP (Weibull) problem.” (§4.2, p.12) — [source](https://arxiv.org/abs/2407.10873)

### Inferences
- (c) The two sides can both be right. The studies differ in model strength (GPT-3.5 to GPT-4 era against Gemini 2.5 and GLM-4.7), in number of evaluations, and in statistic (mean of the top 0.5% or 1% against best found). All three agree that *extra loop machinery* adds little over a very simple loop.
- (c) For the project's question this is the strongest warning in this set: an LLM loop can look like accumulating insight while the score is explained by prior plus selection. The control is a best-of-N draw from the same model, prompt and evaluation budget.
- (c) Writing hypotheses and lessons as text did not, in the one controlled test here, act as learning. Informative feedback did help. "Diagnose failures" may therefore need to change parameters, not just add notes. This is a hypothesis, not a finding.

### Gaps
- Little Scientist is one domain, one model and one author, not peer reviewed as far as the PDF shows. It also uses a 15-iteration horizon, too short to rule out benefits of accumulation over long horizons.
- The abstract of the earlier workshop version of Simple Baselines, seen only in a search result, reports 7/9 for the sequential baseline against ShinkaEvolve; v2 reports 6/9. The v2 number is used here.

## 8. Do ML-engineering agents learn from failed experiments, and across tasks? (MLE memory; ML-Master 2.0; AI Scientist)

### Takeaway
Text memory reliably cuts repeated bugs, but fewer bugs did not mean better models: in the best-replicated study it lowered the medal rate of a tree-search agent from 34.4% to 22.95%. One system reports a gain from cross-task text memory (54.5% to 72.7% medals), but from one run per setting on 22 tasks.

### Cited Findings

**MLE memory (Findings of ACL 2026; 22 MLE-bench-lite tasks; 16 seeds for AIDE, 3 for OpenHands)**
- Q6 mechanism (a): each crash is stored as task, package, error, fix and an embedding (§3.3, Eq. 3, p.5). It is about execution errors, not about why a model scored badly — [source](https://aclanthology.org/2026.findings-acl.525/)
- (a) AIDE (o3), baseline to memory (Table 1, p.6): valid submissions 91.27±0.83 to 94.80±0.95; above median 55.47±1.94 to 44.77±1.61; any medal 34.40±1.83 to 22.95±1.77. OpenHands (GPT-4o): any medal 15.15±4.01 to 18.18±0.00 — [source](https://aclanthology.org/2026.findings-acl.525/)
- (a) AIDE's bug rate fell from 46.72% to 24.02% (Table 2, p.8), with “a weak Pearson correlation coefficient (r = 0.21) between bug reduction and final validation performance.” (§4.3, p.7) — [source](https://aclanthology.org/2026.findings-acl.525/)
- How wrong lessons spread (a): in one image task 40.7% of stored entries were timeouts, and the agent drifted to light models; the best score fell from 0.622 to 0.294. “Timeout memories act as an implicit regularizer that penal- izes compute-intensive but task-appropriate strate- gies” (§4.6, p.9) — [source](https://aclanthology.org/2026.findings-acl.525/)
- Not cross-task (a): “Our current memory design uses task-indexed re- trieval, which does not transfer knowledge across different tasks.” (Limitations, p.10) — [source](https://aclanthology.org/2026.findings-acl.525/)

**ML-Master 2.0 (2601.10402)**
- Q1/Q6 (a): keeps raw traces, phase summaries and cross-task “Prior Wisdom”, defined as “task-agnostic, transferable strategies distilled from previously solved ma- chine learning tasks” (§3.3.3, p.7). Filled by “407 kaggle competitions(with those in MLE-Bench excluded) as a warm up dataset.” (§4.1, p.9) — [source](https://arxiv.org/abs/2601.10402)
- Q8 (a): ablation on MLE-Bench-Lite (Table 2, p.11), any-medal rate: full 72.7; without cross-task memory 54.5; without phase summaries 59.1; without raw traces 22.7. Limits: “with a single representative run for each conﬁguration.” (§4.3, p.11) — [source](https://arxiv.org/abs/2601.10402)
- (b) “Prior Wisdom pro- vides a strong initialization that substantially reduces ineffective exploration” (§4.3, p.11) — [source](https://arxiv.org/abs/2601.10402)
- (a) Overall medal rate 56.4 ± 2.5 on 75 tasks, 3 seeds, with baselines taken from published results that use other LLMs (Table 1, p.10; §4.1, p.9) — [source](https://arxiv.org/abs/2601.10402)

**AI Scientist (2408.06292), read in part**
- (a) New ideas are generated “conditional on the existing archive, which can include the numerical review scores from completed previous ideas.” (Idea Generation, §3) — [source](https://arxiv.org/abs/2408.06292)
- (a) Failure reporting is unreliable: “The paper tends to take a positive spin even on its negative results”. It “may incorrectly implement an idea, which can be difficult to catch.” The system “struggles to compare the magnitude of two numbers” (§8 and case study) — [source](https://arxiv.org/abs/2408.06292)

### Inferences
- (c) 54.5% against 72.7% on 22 tasks is 12 against 16 medals. With one run per setting this is suggestive, not established. AIDE's baseline in the ACL paper has a standard error near 2 points over 16 seeds.
- (c) The two memory results do not contradict each other: one stores error fixes within a task, the other stores distilled strategy across tasks. The type of content stored probably matters more than having a memory.
- (c) No random or irrelevant-memory control was reported for ML-Master 2.0, so extra prompt content or extra solution templates could explain part of the gain. Its 407 warm-up tasks also give it more task-specific preparation than the baselines.

### Gaps
- No source in this section measures whether cross-task memory gives *growing* benefit as tasks accumulate (2604.14004, section 11, does for coding tasks), or whether it helps discover new strategy types.
- For the AI Scientist, no ablation of the archive was found in the parts read; the whole 186-page document was not read.

## 9. Side-by-side answers to the nine questions

### Takeaway
Knowledge comes from one of three places: nothing (random initial weights or empty programs), records of past experiments, or LLM pretraining. No system in this table both works in open code and gets measurably better across problems. Section 11 adds one that does (EFT).

### Cited Findings
Evidence is in sections 2 to 8; this table only summarises it.

| System | 1 Initial knowledge | 2 Trained to improve models? | 3 Observes | 4 Diagnoses failure? | 5 Can change | 6 Use of failures | 7 Invents? | 8 Searcher improves across problems? | 9 Human control |
|---|---|---|---|---|---|---|---|---|---|
| [NAS-RL](https://arxiv.org/abs/1611.01578) | None (random weights) | Yes, RL on accuracy | Own choices, score | No | Architecture | Lowers their probability | No, menu | Not tested | Space, repairs, final tuning |
| [T-NAML](https://arxiv.org/abs/1803.02780) | 8 earlier tasks | Yes, multi-task RL | Own choices, task vector, score | No | Architecture and hyperparameters | As above | No, 12 choices | Yes, once (8 to 13 tasks) | Space, task set |
| [AutoML-Zero](https://arxiv.org/abs/2003.03384) | None (empty programs) | No | Score | No | Initial weights, inference, learning rule | Discarded | Yes, in a 65-op language | No | Operations, tasks, clean-up |
| [Auto-sklearn](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf) | Best settings on 140 datasets | No (stored results) | 38 dataset statistics, scores | No | Algorithm choice, hyperparameters | Surrogate fit; ensembling | No | Yes, a fixed library | Library, features |
| [FSBO](https://arxiv.org/abs/2101.07667) | Scores on earlier tasks | Trained to predict scores | Settings, scores | No | Hyperparameters | All trials train the surrogate | No | Yes, from a fixed set | Space, acquisition rule |
| [OptFormer](https://arxiv.org/abs/2205.13320) | ~750K studies plus generated data | Trained to imitate and predict | Text metadata, full history | No | Hyperparameters | All trials are training data | No | Yes, from a fixed set, across spaces | Space, acquisition rule |
| [EvoPrompting](https://arxiv.org/abs/2302.14838) | Code pretraining, seeds | Soft prompt tuned within a search | Two parents, metrics | No | Architecture code | Non-winners tune the prompt | Recombines; some new designs | Not tested | Seeds, fitness formula |
| [FunSearch](https://www.nature.com/articles/s41586-023-06924-6) | Code pretraining | No (frozen) | Two programs, score order | No | One function | Broken ones discarded | Yes, inside a skeleton | No | Skeleton, evaluator, insight |
| [AlphaEvolve](https://arxiv.org/abs/2506.13131) | LLM pretraining | No | Programs, scores, outputs, papers | Not as a separate step | Code files, own prompts | Archive | Yes | Not reported | Evaluator, formulation |
| [ML-Master 2.0](https://arxiv.org/abs/2601.10402) | LLM plus 407 warm-up tasks | No | Logs, summaries, past strategies | Text summaries | ML pipeline code | Text summaries | Mostly known methods (c) | Suggestive, 1 run | Tasks, memory design |

### Inferences
- (c) Coverage of the five modification capabilities: weights are changed only through training recipes (nobody edits weights directly); memory only as architecture (NAS-RL cells) or program variables (AutoML-Zero); execution in AutoML-Zero and AlphaEvolve; learning procedure in AutoML-Zero and AlphaEvolve; own improvement mechanism only as prompts (AlphaEvolve meta-prompts, EvoPrompting soft prompt).
- (c) There is a clear trade-off. Systems with measured cross-problem learning work in closed menus. Systems that can invent work in open code but keep their searcher frozen or random. In the table above the intersection is empty; EFT (section 11) now occupies part of it.

### Gaps
- "Not tested" means not found in the text read, not that the authors showed it fails.

## 10. Which systems accumulate knowledge ACROSS problems, in what form, and with what measured benefit?

### Takeaway
Four systems show it with held-out problems and controls (T-NAML, Auto-sklearn, FSBO, OptFormer), and one suggests it (ML-Master 2.0). The benefit is mainly a faster start within a known space. Section 11 adds EFT, where an LLM proposer trained on outcomes from hundreds of tasks improves on held-out ones in open code. No paper read here shows an improver getting better over repeated rounds of learning from its own cross-problem experience.

### Cited Findings

| System | Form of knowledge | Measured benefit on unseen problems | Control | Strength |
|---|---|---|---|---|
| [T-NAML](https://arxiv.org/abs/1803.02780) | Controller weights | Fastest on 12 of 13 tasks; at least 10x fewer trials in 9 (Table 1) | Random search; same controller without transfer | Good; one space, one round of transfer |
| [Auto-sklearn](https://papers.neurips.cc/paper_files/paper/2015/file/11d0e6287202fced83f79975ec59a3a6-Paper.pdf) | Table of best settings | Better average rank over 140 datasets, largest early (Fig. 3) | Same system without meta-learning | Good; ranks only |
| [FSBO](https://arxiv.org/abs/2101.07667) | Surrogate weights plus warm-start list | SVM regret at 100 trials 0.36, against 0.83 random and 1.14 GP without transfer (Table 1) | Random search, GP, GP with warm start | Good; three small spaces |
| [OptFormer](https://arxiv.org/abs/2205.13320) | Transformer weights (250M) | Best curves on both benchmarks with EI added (Fig. 4); better calibrated than a GP (Table 4) | Random search, GP-UCB, Vizier; three transfer methods on HPO-B only (they cannot run on the real-world set) | Good; partly private data |
| [ML-Master 2.0](https://arxiv.org/abs/2601.10402) | Text strategies from 407 tasks | Medals 72.7% against 54.5% without it (Table 2) | Same agent without that memory | Weak; one run, 22 tasks |

Systems that accumulate only *within* one problem, or for which cross-problem reuse was not reported: [NAS-RL](https://arxiv.org/abs/1611.01578) (weights), [AutoML-Zero](https://arxiv.org/abs/2003.03384) (population), [EvoPrompting](https://arxiv.org/abs/2302.14838) (soft prompt and population), [FunSearch](https://www.nature.com/articles/s41586-023-06924-6) and [AlphaEvolve](https://arxiv.org/abs/2506.13131) (archive), [MLE memory](https://aclanthology.org/2026.findings-acl.525/) (error-fix text).

### Inferences
- (c) **What transfers so far is a prior over known options and a predictor of outcomes.** That answers "where to look first". It does not answer "what kind of change does this failure call for".
- (c) **No diagnosis was learned.** Every system with cross-problem learning receives scores only. The systems that receive rich feedback use a frozen LLM.
- (c) **Conditions under which cross-problem learning worked:** many tasks (8 to about 750K studies), a shared description of the options or a text encoding, feedback from good *and* bad trials (FSBO, OptFormer), and adaptation on the new task (fine-tuning in FSBO, continued RL in T-NAML).
- (c) **Known failure modes:** negative transfer to distant tasks (T-NAML on Spanish), over-exploitation of the prior (FSBO without fine-tuning), overfitting the validation set (T-NAML), proxy exploitation (Little Scientist), memory that teaches the wrong lesson (MLE memory).
- (c) **Minimum controls these papers imply for any claim that a generator learned to improve models:** random search in the same space; best-of-N samples from the same untrained generator at equal evaluation and compute budget; a nearest-task warm start; the same generator with experience removed or shuffled; held-out *problem families*; several seeds; and a check that the cheap evaluation ranks candidates like the full one.
- (c) **The gap (first version, now revised in section 11).** Not found in sections 2 to 8: a generator that (i) is trained on experiment outcomes across many problems, (ii) works in an open modification language, (iii) uses informative failure feedback, and (iv) is shown to propose better *new types* of change on held-out problem families, with the gain growing over rounds. This is a statement about the papers read here, not about all literature.

### Gaps
- Newer work that fine-tunes the LLM during evolution (AlphaEvolve cites Surina et al. as doing this with reinforcement learning, §5, p.19) has now been read; see section 11.
- Search results also listed recent papers on cross-task memory in agents (for example 2604.14004 and 2612.10884). Both have now been read; see section 11.

## 11. Follow-up: is there already a proposer whose weights are trained on proposal outcomes across problems?

### Takeaway
**Yes, in part. This changes the earlier statement that no such generator was found.** Evolution Fine-Tuning (EFT, 2606.29082) trains LLM proposers on scored search steps from hundreds of tasks, in open code, and they beat the untrained proposer on 22 evaluation tasks at the same number of search iterations. Three things remain unshown in the papers read: learning from the proposer's *own* outcomes across many problems with tests on new problem families, repeated rounds with growing gains, and doing this for *model improvement* in an open language.

### Cited Findings

**Sources.** All exist on arXiv. Main bodies read in full; appendices only where cited.

| Short name | Title; authors | ID, dates (v1 / version read) |
|---|---|---|
| EvoTune | Algorithm Discovery With LLMs: Evolutionary Search Meets Reinforcement Learning; Surina, Mansouri, Quaedvlieg, Seddas, Viazovska, Abbe, Gulcehre | [arXiv 2504.05108](https://arxiv.org/abs/2504.05108), 2025-04-07 / v4 2025-08-04 |
| EFT (Finch) | Evolution Fine-Tuning: Learning to Discover Across 371 Optimization Tasks; Lee, Kim, Kang, Cheong, Chen, Han, Jung, Kang (PDF says NeurIPS 2026) | [arXiv 2606.29082](https://arxiv.org/abs/2606.29082), 2026-06-27 / v2 2026-12-27 |
| AutoLLMResearch | AutoLLMResearch: Training Research Agents for Automating LLM Experiment Configuration - Learning from Cheap, Optimizing Expensive; Guo, Chawla, Wiest, Zhang | [arXiv 2605.11518](https://arxiv.org/abs/2605.11518), 2026-05-12 / v2 2026-05-17 |
| ESI | Beyond the Sampling Frontier: From Evolutionary Discoveries to Generalizable Capability; Wu, Singh, Yang, Keutzer, Kumar, Min | [arXiv 2612.46850](https://arxiv.org/abs/2612.46850), 2026-12-29 / v1 |
| MTL | Memory Transfer Learning: How Memories are Transferred Across Domains in Coding Agents; Kim, Kang, Kim, Yang, Ren, Hwang | [arXiv 2604.14004](https://arxiv.org/abs/2604.14004), 2026-04-15 / v1 |
| DejaVuBench | DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?; Fan, Gronskiy, Vasseur, Nushi | [arXiv 2612.10884](https://arxiv.org/abs/2612.10884), 2026-12-07 / v1 |

**Direct answers to the five questions**

| Paper | Proposer's weights trained on outcomes? | Across how many problems? | Held-out families or only new instances? | Failed proposals used as signal? | Untrained proposer at equal budget? |
|---|---|---|---|---|---|
| [EvoTune](https://arxiv.org/abs/2504.05108) | Yes, its own, by DPO | One at a time (7 problems, separate runs) | New instances of the same problem only | Yes, as the losing side of preference pairs | Yes, equal sample count; training compute is extra |
| [EFT](https://arxiv.org/abs/2606.29082) | Yes, but a larger teacher's outcomes, not its own | 355 training tasks | Held-out tasks, mostly from benchmark families also used in training; one group (4 systems tasks) has no counterpart in the listed training groups (c) | Main model: no, dropped. KTO variant: yes, as negatives | Yes, same scaffold and T = 100; 3 seeds |
| [AutoLLMResearch](https://arxiv.org/abs/2605.11518) | Yes, its own, by distillation then GRPO | 4 configuration tasks | No: same 4 tasks at larger scale | Yes, through a regret reward; not in the distillation step | Yes, base model at the same trial budget |
| [ESI](https://arxiv.org/abs/2612.46850) | Yes, its own verified successes, by SFT | Training problems solved by search, drawn from 6,469 | New problems, same domain (competitive programming) | Guide the search; not used in training | Yes, base model and a model trained on sampled solutions |
| [MTL](https://arxiv.org/abs/2604.14004) | No, text memory only | 6 benchmarks | Yes: memories exclude the tested benchmark | Yes, summarised with a separate prompt | Same agent without memory; no matched token budget found |
| [DejaVuBench](https://arxiv.org/abs/2612.10884) | No, text memory or context only | 6 suites | No: streams of related tasks, or repeats of one task | Yes, in the repeated-attempt setting | Yes: fresh sessions, and Best-of-10 |

**EvoTune (2504.05108)**
- Q1/Q2 (a): starts from small pretrained LLMs (1B to 3.8B) and trains on program scores: “we propose to train the LLM in-weight using the evaluation scores of the gener- ated programs as the reward signal” (§1, p.2) — [source](https://arxiv.org/abs/2504.05108)
- Q3/Q5 (a): prompt holds two scored programs; it writes one heuristic function. The programs are solver heuristics, not model-training code (§3.1, p.4; §4.1, pp.5-6) — [source](https://arxiv.org/abs/2504.05108)
- Q6 (a): failures are training data: “we create extra preference pairs by matching failed outputs – those that contain an invalid program – with outputs containing a valid program.” (§3.2, p.5) — [source](https://arxiv.org/abs/2504.05108)
- Q8 (a): against the same search with an untrained LLM, 10 seeds, 22.4k programs each, test-set optimality gap (Table 1, p.7; lower is better): bin packing with Llama 3.77 ± 0.18 to 3.21 ± 0.14, Phi 3.19 ± 0.09 to 2.80 ± 0.10; travelling salesman with Granite 2.548 ± 0.005 to 2.534 ± 0.003 — [source](https://arxiv.org/abs/2504.05108)
- (a) New instances only: the test set consists “of new problem instances drawn from the same distribution as the validation set” (§4.1, p.6). No experiment moves a trained model to another problem — [source](https://arxiv.org/abs/2504.05108)
- (a) Budget caveat: “it incurs additional compute costs due to the RL training phase.” (§6, p.10) — [source](https://arxiv.org/abs/2504.05108)

**EFT / Finch (2606.29082)** — the most important addition
- Q1/Q2 (a): trained on search steps: “converting evolutionary search trajectories into supervision” (Abstract, p.1). The steps come from a stronger model: “use Qwen3.5-397B-A17B [16] as the teacher mutation operator” (§3.1, p.5). Students are 2B to 27B — [source](https://arxiv.org/abs/2606.29082)
- Scale (a): “trained on Finch Collection across 355 tasks, excluding 16 held-out tasks” (§3.3, p.6), using “a total of 30,445 training trajectories” (§3.3, p.7) — [source](https://arxiv.org/abs/2606.29082)
- Q3/Q4 (a): input includes “the task instruction, parent solution, selected history, previous scores, and evaluator artifacts.” (§3.1, p.5); the stored feedback “includes execution logs, error traces, and evaluator feedback.” (§3.1, p.5). No separate diagnosis step is trained — [source](https://arxiv.org/abs/2606.29082)
- Q5 (a): open code edits: diff or full rewrite, in Python and C++ (§3.1-3.2, pp.5-6) — [source](https://arxiv.org/abs/2606.29082)
- Q8 (a): on 22 evaluation tasks “the overall NDG improves by +10.7 to +20.8 percentage points (pp) at every scale” (§4.2, p.7). NDG is the share of the gap to the best-known solution that is closed. Per size, base to trained: 2B 8.5% to 24.1%; 9B 23.9% to 44.7%; 27B 43.3% to 54.0% (Table 18, p.25). “at every size, Finch improves on 17–21 of the 22 tasks” (§4.2, p.7) — [source](https://arxiv.org/abs/2606.29082)
- Q8, more tasks help (a): “scaling the number of training tasks in Finch Collection from 15 to 355 improves Finch’s held-out performance by 14.1% on average across held-out tasks.” (§1, p.3; Fig. 8a shows three tasks) — [source](https://arxiv.org/abs/2606.29082)
- Not tied to one search tool (a): the 9B model also beat its base under three search scaffolds not used in data collection (Fig. 8b, p.9: +7.2, +5.8, +12.0 points) — [source](https://arxiv.org/abs/2606.29082)
- What changed (a): the share of attempts that improve on the parent rose “from 32.0% to 44.5%” (Appendix G, p.23, 9B model) — [source](https://arxiv.org/abs/2606.29082)
- Q6 (a): imitating failures hurt, contrasting them helped. Adding non-improving and worse steps to supervised training moved the Erdős bound from 0.381236 to 0.492126 (lower is better; Table 2, p.5). Preference training with worse steps as negatives raised the 8B model's average competitive-programming score from 24.56 to 37.30 (Table 3, p.8) — [source](https://arxiv.org/abs/2606.29082)
- How far the held-out tasks are (a): the authors say they are disjoint only “to the extent possible” (§4.1, p.7) and that “some tasks are drawn from the same benchmark suite” (§4.1, p.7). The training collection's list includes close relatives of evaluation tasks, for example a third autocorrelation inequality (evaluated: the first and second) and circle packing in a rectangle (evaluated: 26 circles in a square) (Tables 20-22, pp.27-30) — [source](https://arxiv.org/abs/2606.29082)
- The furthest test (a): four systems tasks (expert load balancing, GPU placement, SQL column ordering, transaction scheduling), a group absent from the ten training groups in Fig. 6a (p.6). Gain by model size, smallest to largest: +24.5, −0.5, +32.5, +22.0, +13.9, +16.5 points (Table 18, p.25) — [source](https://arxiv.org/abs/2606.29082)
- Q9 (a): humans supply tasks, evaluators and the search scaffold. Tasks must “provide a deterministic evaluator that assigns a continuous or comparable score” (§3.1, p.4) — [source](https://arxiv.org/abs/2606.29082)

**AutoLLMResearch (2605.11518)** — closest to model improvement
- Q1/Q2 (a): Qwen3-1.7B and 4B, distilled on their own successful runs, then multi-turn RL with a regret reward (§4.2, p.8; §5, p.9) — [source](https://arxiv.org/abs/2605.11518)
- Q5/Q7 (a): fixed menus for four tasks: architecture, pretraining learning rate and batch size, RL-tuning settings, data mixture (Table 2, p.5). Outcomes come from “an offlineLookup Tablebuilt from massive offline runs” (§3, p.5) — [source](https://arxiv.org/abs/2605.11518)
- Q6 (a): distillation keeps runs that reach the best setting, and failed runs are completed by prompting with the known answer (§4.2.2, p.8). RL scores all turns: “scores behavior across all𝑇 turns rather than only the best- found configuration” (§4.2.3, p.8) — [source](https://arxiv.org/abs/2605.11518)
- Q8 (a): average regret (Table 3, p.11): untrained Qwen3-4B 0.247; distillation only 0.144; RL only 0.190; both 0.035. Baselines also include random search, top-K warm start, FSBO, MetaBO, NAP and GPT-5 prompting (§5, p.9; Fig. 5) — [source](https://arxiv.org/abs/2605.11518)
- Held-out what? (a) Same four tasks, larger scale: “the agent is trained on low-/medium-fidelity experiments and tested on high-fidelity ones” (§5, p.9). For pretraining, 9 training settings and 5 test settings (Table 9, p.29) — [source](https://arxiv.org/abs/2605.11518)
- (b) Authors claim the agent learns “transferable principles rather than memorizing fixed configurations” (§5.2.1, p.12); the support is two case studies — [source](https://arxiv.org/abs/2605.11518)

**ESI (2612.46850)**
- (a) “no teacher model, reference solution, or search trajectory is used as a supervised target” (§2, p.2). GPT-OSS-120B is trained on programs its own search found — [source](https://arxiv.org/abs/2612.46850)
- Q8 (a): on 357 held-out hard problems, 16 direct attempts each: base solves 20, trained on sampled solutions 21, trained on evolved solutions 29 (Table 2, p.5). This tests direct answering, not proposing improvements: “All three models generate programs directly, without test-time search or execution feedback.” (Abstract, p.1) — [source](https://arxiv.org/abs/2612.46850)
- (a) Search against sampling with a matched token budget: 164.5 against 103 of 400 hard problems (Table 1, p.4; Appendix C, p.8) — [source](https://arxiv.org/abs/2612.46850)
- Q6 (a): “Training excludes verifier feedback, parent candidates, and intermediate search trajectories.” (§2, p.2) — [source](https://arxiv.org/abs/2612.46850)

**MTL (2604.14004)**
- Q1/Q2 (a): frozen LLM; knowledge is text. For each test benchmark, “We gather memories from all benchmarks except the testing benchmark” (§3.1.2, p.4) — [source](https://arxiv.org/abs/2604.14004)
- Q8 (a): average Pass@3 without and with “Insight” memories (Table 1, p.5): GPT-5-mini 0.523 to 0.560; DeepSeek V3.2 0.542 to 0.568; Qwen3-Coder 0.483 to 0.501. On MLGym-Bench (machine learning tasks) GPT-5-mini went from 0.667 to 0.750. The table has no error bars — [source](https://arxiv.org/abs/2604.14004)
- What transfers (a, judged by an LLM): mainly working habits; “accounts for only 5.5% of the total gains” is the figure for algorithmic strategies (§4.2.1, p.6) — [source](https://arxiv.org/abs/2604.14004)
- Form matters (a): raw traces lowered MLGym-Bench from 0.667 to 0.583 and TerminalBench2 from 0.315 to 0.270, while abstract insights raised both (Table 1, p.5) — [source](https://arxiv.org/abs/2604.14004)
- Growth (a): “the average performance consistently improves as the number of memories increases” (§4.4.3, p.9; Fig. 6, three benchmarks) — [source](https://arxiv.org/abs/2604.14004)

**DejaVuBench (2612.10884)**
- (a) Six suites, nine models, frozen weights. “Pass rates vary across seeds with standard deviations of up to 41 points, versus at most 5 without memory.” (§1, p.3) — [source](https://arxiv.org/abs/2612.10884)
- Against sampling (a): “with binary feedback, file store matches Best-of-10 for GPT-6-Astra and solves only one additional task for Claude-Opus-5.5.” (§4.2.1, p.10, 15 tasks) — [source](https://arxiv.org/abs/2612.10884)
- Feedback matters (a): with file memory, detailed instead of pass/fail feedback raised pass rates from 46.7% to 80.0% (GPT-6-Astra) and 60.0% to 93.3% (Opus-5.5) (§4.2.2, p.11) — [source](https://arxiv.org/abs/2612.10884)
- Q4/Q6 (a): “Memory often preserves progress rather than diagnoses failure.” (§4.2.2, p.11). “More than 80% helpful memory reads are concentrated around restoring work progress between the attempts” (p.11) — [source](https://arxiv.org/abs/2612.10884)

### Inferences
- (c) **Revised gap statement.** Of the four conditions in section 10, EFT meets (i) training on outcomes across many problems, (ii) open modification language, and, as input, (iii) informative feedback. It partly meets (iv): better proposals on held-out tasks, including one task group with no listed counterpart in training. So "a neural proposer can acquire transferable improvement skill from outcomes" now has direct support and must not be claimed as new.
- (c) **What the papers read here still do not show:**
  - Self-generated experience at scale. EFT learns from a 397B teacher. EvoTune and AutoLLMResearch learn from their own outcomes, but on one problem at a time or on four closed menus.
  - Recursion. EFT, AutoLLMResearch and ESI each run one training pass and then stop. None tests whether the improved proposer generates better training experience, whose next generation is better again. EvoTune does alternate, but restarts from the base model at each update and stays on one problem.
  - Model improvement in an open language. EFT's tasks are mathematics, contest heuristics, equation fitting and code speed. AutoLLMResearch is about models, but only picks settings from menus.
  - New principles. EFT shows a higher success rate and a shift of strategy. It does not show strategy types that the teacher lacks.
- (c) EFT's result could be partly imitation of a stronger model. A control with the same number of teacher solutions but no search context or outcome filter was not found in the parts read. Without it, "learned to improve" and "learned to code more like the teacher" cannot be separated.
- (c) On failures, the evidence across EvoTune, EFT and AutoLLMResearch agrees: failed proposals help as *contrast* (preference pairs, negatives, regret) and hurt when *imitated*. This is the best-supported design lesson in the section.
- (c) AutoLLMResearch monitored regret on the held-out test set during training (§5.3, p.13), and its RL settings list the test file as the validation file (Appendix B.3, p.35). If checkpoints were chosen that way, 0.035 is optimistic. The paper does not say how checkpoints were chosen in the parts read.
- (c) ESI's 29 against 20 of 357 problems is a small absolute gain from one training run, with no confidence interval.
- (c) MTL and DejaVuBench differ in direction but not in substance: abstract, checked lessons help a little on average, and unverified notes make results unstable. MTL's MLGym-Bench gain looks like about one task (0.667 to 0.750 fits 8 and 9 of 12).
- (c) Any new experiment here needs EFT-style training as a baseline, plus: the same generator with shuffled outcomes, a teacher-imitation control, held-out *families* named in advance, and at least two learning rounds.

### Gaps
- **ThetaEvolve (Wang et al., [arXiv 2511.23473](https://arxiv.org/abs/2511.23473), 2025-11-28) was found but not read, because of the three-paper limit.** Its abstract says RL-trained checkpoints show better final performance “on both trained target task and other unseen tasks”. If the body supports this, it is a proposer trained on its *own* outcomes that transfers to other problems. It should be read before any novelty claim.
- ML-AutoResearch (Cai, Saeidi, Behl, [arXiv 2603.17216](https://arxiv.org/abs/2603.17216)) was seen only at abstract level. It trains on a teacher's trajectories over generated machine learning tasks and reports gains on other benchmarks.
- EFT does not say, in the text read, which 16 tasks were excluded, or why 22 are evaluated. Six evaluated tasks (Erdős overlap, first and second autocorrelation, ahc039, 2D affine transform, 2D convolution) appear in the collection's own list, so they are presumably among the 16. This was not confirmed.
- AutoLLMResearch does not state clearly whether one agent serves all four tasks or each task has its own.
- One targeted search was run. This is not an exhaustive review, and "not shown" refers only to the papers read.
