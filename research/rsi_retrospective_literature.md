# Literature review for the 2026-12-28 retrospective

This review supports `research/rsi_retrospective_2026-12-28.md`. Three independent searches each verified their citations against
arXiv, proceedings, Crossref or publisher pages. The summaries come from abstracts; no full texts were read. Repeat the search before
committing to a question.

**Marks:**
- **[U]**: the venue could not be confirmed;
- **[S]**: the detail rests on a search snippet or a secondary page.

Items new relative to the earlier reviews (`rsi_papers.md`, `closest_papers.md`, the `rsi_phase10/12/12_stagec/13_literature.md`
files) are marked ★.

## A. Learned optimisers and meta-meta-learning

### A1. Learned optimisers (L2O)

**Training pathologies and horizon bias**
- ★ Metz, Maheswaranathan, Nixon, Freeman, Sohl-Dickstein. Understanding and correcting pathologies in the training of learned
  optimizers. ICML 2019. https://proceedings.mlr.press/v97/metz19a.html
  - Unroll truncation trades biased meta-gradients against exploding ones.
- ★ Wu, Ren, Liao, Grosse. Understanding short-horizon bias in stochastic meta-optimization. ICLR 2018.
  https://arxiv.org/abs/1803.02021
  - Short horizons choose step sizes that are too small under noisy, ill-conditioned problems.
- ★ Vicol, Metz, Sohl-Dickstein. Persistent Evolution Strategies. ICML 2021. https://proceedings.mlr.press/v139/vicol21a.html
- ★ Metz, Freeman, Schoenholz, Kachman. Gradients are not all you need. arXiv 2111.05803. https://arxiv.org/abs/2111.05803

**What learned optimisers actually learn**
- ★ Maheswaranathan, Sussillo, Metz, Sun, Sohl-Dickstein. Reverse engineering learned optimizers reveals known and novel
  mechanisms. NeurIPS 2021. https://arxiv.org/abs/2011.02159
  - They rediscover momentum, clipping, schedules and adaptive learning rates.
- ★ Agarwal, Anil, Hazan, Koren, Zhang. Disentangling adaptive gradient methods from learning rates. arXiv 2002.11803 (no
  peer-reviewed venue). https://arxiv.org/abs/2002.11803
  - Grafting: many apparent direction effects are step-size schedules.

**Scale and generalisation**
- ★ Metz et al. Tasks, stability, architecture, and compute… using them to train themselves. arXiv 2009.11243.
  https://arxiv.org/abs/2009.11243
- ★ Harrison, Metz, Sohl-Dickstein. A closer look at learned optimization: stability, robustness, and inductive biases. NeurIPS
  2022. https://arxiv.org/abs/2209.11208
- ★ Moudgil, Knyazev, Lajoie, Belilovsky. Celo. TMLR 2025 / ICLR 2026. https://arxiv.org/abs/2501.12670
- ★ Celo2. ICLR 2026. https://arxiv.org/abs/2602.19142
  - Learned optimizers "often fail to meta-generalize"; VeLO fails beyond about 600M parameters.
- ★ Thérien et al. μLO. arXiv 2406.00153. https://arxiv.org/abs/2406.00153
- ★ Huang, Thérien, Harrison, Belilovsky. Efficient long-horizon learning for learned optimization (ELO). arXiv 2607.06772.
  https://arxiv.org/abs/2607.06772
- ★ Chen et al. Learning to optimize: a primer and a benchmark. JMLR 23 (2022). https://www.jmlr.org/papers/v23/21-0308.html

**Hand-designed rules and program search**
- ★ Chen, Liang, Huang, et al. Symbolic discovery of optimization algorithms (Lion). NeurIPS 2023. https://arxiv.org/abs/2302.06675
- ★ Kasimbeg et al. Accelerating neural network training: an analysis of the AlgoPerf competition. ICLR 2025.
  https://arxiv.org/abs/2502.15015
  - The winners are hand-designed.

### A2. Discovered learning algorithms and meta-meta-learning

**Discovered RL algorithms**
- ★ Kirsch, van Steenkiste, Schmidhuber. MetaGenRL. ICLR 2020. https://arxiv.org/abs/1910.04098
- ★ Oh, Hessel, Czarnecki, Xu, van Hasselt, Singh, Silver. Discovering reinforcement learning algorithms (LPG). NeurIPS 2020.
  https://arxiv.org/abs/2007.08794
- ★ Oh, Farquhar, Kemaev, Calian, Hessel, Zintgraf, Singh, van Hasselt, Silver. Discovering state-of-the-art reinforcement learning
  algorithms (DiscoRL). *Nature* 648:312–319 (2025). https://doi.org/10.1038/s41586-025-09761-x
  - Scales with the number and diversity of environments [S for the specific numbers].
- ★ Lu, Kuba, Letcher, Metz, Schroeder de Witt, Foerster. Discovered policy optimisation. NeurIPS 2022.
  https://arxiv.org/abs/2210.05639
- ★ Jackson, Lu, Kirsch, Lange, Whiteson, Foerster. Discovering temporally-aware RL algorithms (TA-LPG). ICLR 2024.
  https://arxiv.org/abs/2402.05828
  - Meta-gradients fail to learn lifetime-dependent rules; ES succeeds.
- ★ Goldie, Lu, Jackson, Whiteson, Foerster. Can learned optimization make RL less difficult? (OPEN). NeurIPS 2024.
  https://arxiv.org/abs/2407.07082
- ★ Goldie, Wang, Cohen, Foerster, Whiteson. How should we meta-learn RL algorithms? RLC 2025. https://arxiv.org/abs/2507.17668

**Meta-objectives and black-box learners**
- ★ Flennerhag et al. Bootstrapped meta-learning (BMG). ICLR 2022. https://arxiv.org/abs/2109.04504
- Kirsch & Schmidhuber. Eliminating meta optimization through self-referential meta learning (FME). arXiv 2212.14392, ICML 2022
  workshop. https://arxiv.org/abs/2212.14392
- Kirsch, Harrison, Sohl-Dickstein, Metz. General-purpose in-context learning by meta-learning transformers (GPICL). arXiv
  2212.04458, NeurIPS 2022 workshop. https://arxiv.org/abs/2212.04458
  - General-purpose ICL is limited by state size; the model moves from memorisation to task identification to general learning.
- ★ Kirsch et al. Introducing symmetries to black box meta RL. AAAI 2022. https://arxiv.org/abs/2109.10781
- ★ Irie & Schmidhuber. Accelerating neural self-improvement via bootstrapping. ICLR 2023 workshop.
  https://arxiv.org/abs/2305.01547
- ★ Laskin et al. In-context RL with algorithm distillation. ICLR 2023. https://arxiv.org/abs/2210.14215

**Meta-overfitting**
- ★ Yin et al. Meta-learning without memorization. ICLR 2020. https://arxiv.org/abs/1912.03820
- ★ Rajendran, Irpan, Jang. Meta-learning requires meta-augmentation. NeurIPS 2020. https://arxiv.org/abs/2007.05549

### A3. Learned plasticity rules
- ★ Najarro & Risi. Meta-learning through Hebbian plasticity in random networks. NeurIPS 2020. https://arxiv.org/abs/2007.02686
- ★ Palm, Najarro, Risi. Testing the genomic bottleneck hypothesis in Hebbian meta-learning. PMLR 148 (2020).
  https://arxiv.org/abs/2011.06811
- ★ Confavreux, Zenke, Agnes, Lillicrap, Vogels. A meta-learning approach to (re)discover plasticity rules. NeurIPS 2020.
  https://proceedings.neurips.cc/paper/2020/file/bdbd5ebfde4934142c8a88e7a3796cd5-Paper.pdf

## B. Self-modifying networks, plasticity, latent and test-time adaptation, benchmark design

### B1. Self-referential and fast-weight networks
- Schmidhuber. A self-referential weight matrix. ICANN 1993. https://mediatum.ub.tum.de/doc/814784/file.pdf
- Irie, Schlag, Csordás, Schmidhuber. A modern self-referential weight matrix that learns to modify itself. ICML 2022.
  https://arxiv.org/abs/2202.05780
- Schlag, Irie, Schmidhuber. Linear transformers are secretly fast weight programmers. arXiv 2102.11174 (ICML 2021 [U]).
  https://arxiv.org/abs/2102.11174
- ★ Ba, Hinton et al. Using fast weights to attend to the recent past. arXiv 1610.06258. https://arxiv.org/abs/1610.06258
- Kirsch & Schmidhuber. Meta learning backpropagation and improving it (VSML). NeurIPS 2021. https://arxiv.org/abs/2012.14905
- Irie, Csordás, Schmidhuber. Metalearning continual learning algorithms (ACL). TMLR 2025. https://arxiv.org/abs/2312.00276
- ★ Irie & Gershman. Fast weight programming and linear transformers: from ML to neurobiology. TMLR 2025.
  https://arxiv.org/abs/2508.08435
- ★ Liu, Elflein, Litany, Gojcic, Li. Test-time training with KV binding is secretly linear attention. ICML 2026.
  https://arxiv.org/abs/2602.21204
  - A caution for any "learned update rule" claim.

### B2. Plasticity

**Learned plasticity**
- Miconi, Clune, Stanley. Differentiable plasticity. ICML 2018. https://arxiv.org/abs/1804.02464
- Miconi, Rawal, Clune, Stanley. Backpropamine. ICLR 2019. https://arxiv.org/abs/2002.10585
- ★ Duan et al. ICLR 2023. https://arxiv.org/abs/2302.03235
  - Gradient-based plasticity beats Hebbian plasticity on few-shot regression.
- ★ Chaudhary. arXiv 2510.21908 [U]. https://arxiv.org/abs/2510.21908

**Loss of plasticity**
- ★ Dohare et al. Loss of plasticity in deep continual learning. *Nature* 632:768–774 (2024).
  https://doi.org/10.1038/s41586-024-07711-7
- ★ Lyle et al. Understanding plasticity in neural networks. ICML 2023. https://arxiv.org/abs/2303.01486
- ★ Lyle et al. Disentangling the causes of plasticity loss. CoLLAs 2024. https://proceedings.mlr.press/v274/lyle25a.html

**Remedies**
- ★ Nikishin et al. ICML 2022. https://arxiv.org/abs/2205.07802
- ★ Sokar et al. (ReDo). ICML 2023. https://arxiv.org/abs/2302.12902
- ★ Kumar, Marklund, Van Roy [U]. https://arxiv.org/abs/2308.11958
- ★ Rosseau, Müller, Nowé (dynamical isometry). ICML 2026. https://arxiv.org/abs/2606.09762

### B3. Test-time training, ICL theory, latent adaptation, AGOP

**Test-time training and learned memory**
- Sun et al. Test-time training with self-supervision. ICML 2020. https://arxiv.org/abs/1909.13231
- Sun et al. Learning to (learn at test time): RNNs with expressive hidden states. ICML 2025. https://arxiv.org/abs/2407.04620
- ★ Zhang et al. Test-time training done right (LaCT) [U]. https://arxiv.org/abs/2505.23884
- Behrouz, Zhong, Mirrokni. Titans. NeurIPS 2025. https://arxiv.org/abs/2501.00663
- ★ Gozeten et al. Test-time training provably improves transformers as in-context learners. ICML 2025.
  https://arxiv.org/abs/2503.11842

**ICL as gradient descent, and what it implements**
- Garg, Tsipras, Liang, Valiant. arXiv 2208.01066 (NeurIPS 2022 [U]). https://arxiv.org/abs/2208.01066
- ★ Akyürek et al. ICLR 2023. https://arxiv.org/abs/2211.15661
- von Oswald et al. arXiv 2212.07677 (ICML 2023 [U]). https://arxiv.org/abs/2212.07677
- ★ Ahn, Cheng, Daneshmand, Sra. NeurIPS 2023. https://arxiv.org/abs/2306.00297
  - Transformers implement in-context *preconditioned* GD that adapts to the input covariance.
- ★ Zhang, Frei, Bartlett. https://arxiv.org/abs/2306.09927
- ★ Bai et al. Transformers as statisticians. https://arxiv.org/abs/2306.04637
- ★ Fu et al. NeurIPS 2024. https://arxiv.org/abs/2310.17086
- ★ Shen, Mishra, Khashabi. Position paper. ICML 2024. https://proceedings.mlr.press/v235/shen24d.html

**Latent-space adaptation**
- ★ Rusu et al. LEO [U]. https://arxiv.org/abs/1807.05960
- ★ Zintgraf et al. CAVIA. ICML 2019. https://arxiv.org/abs/1810.03642
- ★ Hendel, Geva, Globerson. EMNLP Findings 2023. https://arxiv.org/abs/2310.15916
- ★ Todd et al. ICLR 2024. https://arxiv.org/abs/2310.15213
- ★ Mittal et al. Does learning the right latent variables necessarily improve ICL? [U]. https://arxiv.org/abs/2405.19162

**AGOP and in-context feature learning**
- Radhakrishnan, Beaglehole, Pandit, Belkin. *Science* 383:1461–1467 (2024). https://doi.org/10.1126/science.adi5639
- ★ Oh, Huang, Suzuki. Mamba can learn low-dimensional targets in-context via test-time feature learning (NeurIPS 2026 per
  comment). https://arxiv.org/abs/2510.12026
- Oko, Song, Suzuki, Wu (NeurIPS 2024) and Nishikawa et al. (ICML 2025) are in `rsi_phase13_literature.md`.

### B4. Benchmark design: representation reuse vs adaptation algorithms

**Feature reuse in few-shot meta-learning**
- ★ Raghu et al. Rapid learning or feature reuse? (ANIL). ICLR 2020. https://arxiv.org/abs/1909.09157
- ★ Tian et al. Rethinking few-shot… a good embedding is all you need? [U]. https://arxiv.org/abs/2003.11539
- ★ Chen et al. A closer look at few-shot classification. ICLR 2019. https://arxiv.org/abs/1904.04232
- ★ Oh et al. BOIL. ICLR 2021. https://arxiv.org/abs/2008.08882
- ★ Miranda, Wang, Koyejo. https://arxiv.org/abs/2112.13137
- ★ Meta Omnium. CVPR 2023. https://arxiv.org/abs/2305.07625

**Data properties and the emergence of ICL**
- ★ Chan et al. NeurIPS 2022. https://arxiv.org/abs/2205.05055
- ★ Singh et al. The transient nature of emergent ICL [U]. https://arxiv.org/abs/2311.08360
- Raventós, Paul, Chen, Ganguli [U]. https://arxiv.org/abs/2306.15063
  - Above a task-diversity threshold the model departs from the Bayes prior over seen tasks.

**Generalisation transitions and out-of-distribution ICL**
- ★ Nguyen & Reddy. ICLR 2025. https://arxiv.org/abs/2412.00104
- ★ Lu, Letey, Zavatone-Veth, Maiti, Pehlevan. PNAS 2025. https://arxiv.org/abs/2405.11751
- ★ Park et al. ICLR 2025. https://arxiv.org/abs/2412.01003
- ★ Wurgaft et al. NeurIPS 2025 (preprint per one search). https://arxiv.org/abs/2506.17859
- ★ Goddard et al. ICML 2025. https://arxiv.org/abs/2506.05574
- ★ Woerner, Oh, Baumgartner. Universal algorithm-implicit learning. ICML 2026. https://arxiv.org/abs/2602.14761
- ★ Naim, Bolte, Asher. NeurIPS 2026. https://arxiv.org/abs/2502.03503

**Theory**
- Tripuraneni, Jin, Jordan. https://arxiv.org/abs/2002.11684

## C. Recursive self-improvement, open-endedness, algorithm discovery

### C1. RSI systems

**Self-rewriting systems and agents**
- Schmidhuber. Gödel machines. https://arxiv.org/abs/cs/0309048
- ★ Zelikman, Lorch, Mackey, Kalai. STOP. COLM 2024. https://arxiv.org/abs/2310.02304
  - The authors say it is not full RSI, because the weights are fixed.
- ★ Yin et al. Gödel Agent. https://arxiv.org/abs/2410.04444
- ★ Robeyns, Szummer, Aitchison. SICA. ICLR 2025 workshop. https://arxiv.org/abs/2504.15228
- Zhang, Hu, Lu, Lange, Clune. Darwin Gödel Machine. ICLR 2026. https://arxiv.org/abs/2505.22954
  - Archive ablation: 50% vs 23%.
- ★ Wang, Piękos, …, Schmidhuber. Huxley-Gödel Machine. ICLR 2026 oral. https://arxiv.org/abs/2510.21614
  - Clade metaproductivity; the mismatch between metaproductivity and performance.

**Hyperagents and its critiques**
- ★ Zhang, Zhao, Yang, Foerster, Clune, Jiang, Devlin, Shavrina. Hyperagents. NeurIPS 2026 poster.
  https://arxiv.org/abs/2603.19461
  - Metacognitive self-modification. (Unrelated: HyperAgent, https://arxiv.org/abs/2409.16299, a software-engineering multi-agent
    system.)
- Surina, Foster, Kirsch, Hughes. Waiting for Gödel. https://arxiv.org/abs/2612.06167
- ★ Li et al. A DGM-H audit (net-negative held-out change). https://arxiv.org/abs/2612.16674
- ★ Yan et al. ASGM. https://arxiv.org/abs/2612.12732

**Automated research and LLM self-training**
- ★ Lu, Lu, Lange, Yamada, Hu, Foerster, Ha, Clune. Towards end-to-end automation of AI research. *Nature* 651 (2026).
  https://doi.org/10.1038/s41586-026-10265-5
- ★ STaR: https://arxiv.org/abs/2203.14465
- ★ SPIN, ICML 2024: https://proceedings.mlr.press/v235/chen24j.html
- ★ Self-rewarding LMs, ICML 2024: https://proceedings.mlr.press/v235/yuan24d.html
- ★ Absolute Zero, NeurIPS 2025: https://arxiv.org/abs/2505.03335

### C2. Limits of self-improvement
- ★ Huang, Block et al. The sharpening mechanism. ICLR 2025. https://arxiv.org/abs/2412.01951
- ★ Song et al. Mind the gap. ICLR 2025 oral. https://arxiv.org/abs/2412.02674
- ★ Shumailov et al. Model collapse. *Nature* 631 (2024). https://www.nature.com/articles/s41586-024-07566-y
- ★ Gerstgrasser et al. Accumulating data avoids collapse. https://arxiv.org/abs/2404.01413
- ★ Yi et al. ICLR 2026. https://arxiv.org/abs/2510.16657
- ★ Moser et al. The self-improvement problem (preprint, Oct 2026). https://arxiv.org/abs/2610.21646
  - No gate is both reliable and non-conservative; guarantees exist only with bounded evaluation.
- ★ Chen, Wang, Qu. A survey of 1,250 self-improvement papers (preprint). https://arxiv.org/abs/2607.07663

### C3. Open-endedness and algorithm discovery

**Open-ended task generation**
- ★ POET: https://arxiv.org/abs/1901.01753
- ★ PAIRED, NeurIPS 2020: https://arxiv.org/abs/2012.02096
- ★ OMNI-EPIC, ICLR 2025: https://arxiv.org/abs/2405.15568
- ★ Hughes, Dennis et al. Open-endedness is essential for ASI. ICML 2024. https://proceedings.mlr.press/v235/hughes24a.html

**Program search with an evaluator**
- ★ FunSearch, *Nature* 625 (2024): https://www.nature.com/articles/s41586-023-06924-6
- ★ AlphaEvolve: https://arxiv.org/abs/2506.13131
- ★ ShinkaEvolve, ICLR 2026: https://arxiv.org/abs/2509.19349
- ★ DiscoPOP, NeurIPS 2024: https://arxiv.org/abs/2406.08414
- ★ LES, ICLR 2023: https://arxiv.org/abs/2211.11260

### C4. Other routes to learning to improve learning
- ★ Ellis et al. DreamCoder. PLDI 2021. https://dspace.mit.edu/handle/1721.1/145949
- ★ Hu, Lu, Clune. ADAS. ICLR 2025. https://arxiv.org/abs/2408.08435
- ★ Xiong, Hu, Clune. ALMA. ICLR 2026 RSI-workshop oral. https://arxiv.org/abs/2602.07755
- ★ Fernando et al. Promptbreeder. ICML 2024. https://arxiv.org/abs/2309.16797
- ★ Metz, Freeman, Maheswaranathan, Sohl-Dickstein. Training learned optimizers with randomly initialized learned optimizers.
  https://arxiv.org/abs/2101.07367
  - The clearest positive self-improvement result at the neural level.
- ★ Calian et al. DataRater. NeurIPS 2025. https://arxiv.org/abs/2505.17895
- ★ ICLR 2026 RSI workshop papers: https://recursive-workshop.github.io/papers.html
  - 110 papers; none on self-modifying neural networks, judging by title.

## Unverified leads (not cited in the assessment)
- arXiv 2609.26457: RSI of AI research agents.
- arXiv 2607.13104: a self-improvement survey.
- arXiv 2604.00830 and 2603.03524: test-time meta-adaptation.
- Two ICLR 2026 RSI-workshop titles, known by title only:
  - "Adaptive meta-curriculum for test-time self-improvement";
  - "A task-centric theory for iterative self-improvement with easy-to-hard curricula".
