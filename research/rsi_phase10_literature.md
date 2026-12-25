# Phase 10 literature review: methods that compete with the Q7-written geometry (2026-12-25)

Scope: the strongest existing methods for:
- learning an input metric or shared subspace across a stream of tasks;
- recursive feature machines;
- online subspace learning;
- meta-learned representations.

For each line of work: what the strongest methods are, how they relate to our setting, and whether Phase 10 includes them as a baseline.

**Our setting**, which decides what is applicable:
- inputs x ~ N(0, I_D) with D = 4; a hidden subspace of rank r = 1 or 2 per lifetime;
- 48 history tasks of 5 examples each (240 labelled examples), with a different function family every 4 tasks;
- task boundaries are known, family boundaries are known only when announced;
- the geometry must be built online, during the lifetime, without gradient steps for the network;
- the downstream learner is a GP.

This review was done in one session with targeted web searches plus prior knowledge of the field. It is not exhaustive. Items marked *(not verified in full text)* were seen only as abstracts or listings.

## 1. Recursive feature machines (RFM) and the average gradient outer product (AGOP)

**The mechanism closest to Q7's write.**
- **RFM.** Radhakrishnan, Beaglehole, Pandit & Belkin, *Mechanism for feature learning in neural networks and backpropagation-free machine learning models*, Science 2024; arXiv 2212.13881. RFM alternates between fitting a kernel predictor in the current metric and replacing the metric by the AGOP of that predictor. Common variants use M ← AGOP^s with s = 1/2, and a fixed number of iterations on one dataset.
  - Q7's write is the same operator, applied once per task to the network's own posterior prediction, accumulated across tasks with a learned rate, and mapped by Q = (M + εI)/(‖M‖ + ε).
  - The obvious conventional analogue is therefore **online RFM**: one RFM step per task with running-mean accumulation. That is the key "matched implementation" control in Phase 10.
- **Linear RFM.** Radhakrishnan, Belkin & Drusvyatskiy, *Linear Recursive Feature Machines provably recover low-rank matrices*, arXiv 2401.04553 (2024). Linear RFM generalises iteratively reweighted least squares and gives guarantees for sparse and low-rank recovery. It is the theory most relevant to whether AGOP recursion alone finds a low-rank subspace.
- **Deep RFM.** Beaglehole, Súkeník, Mondelli & Belkin, *Average gradient outer product as a mechanism for deep neural collapse*, arXiv 2402.13728 (revised 2025). AGOP projection per layer with random features.
- **FACT.** Boix-Adsera, Mallinar, Simon & Belkin, arXiv 2507.05644 (2025), *(not verified in full text)*. It proposes a different weight identity than AGOP and an RFM variant built on it, reported strong on tabular data. It is a candidate alternative operator to AGOP; listed, not included.
- **Later work.** A 2026 paper, arXiv 2604.00316 *(not verified)*, on symmetry-breaking requirements for feature-learning kernels.
- **EGOP estimation without a fitted predictor:**
  - Trivedi, Wang, Kpotufe & Shakhnarovich, *A consistent estimator of the expected gradient outerproduct*, UAI 2014: finite differences of a regression estimate.
  - Fukumizu & Leng, *Gradient-based kernel dimension reduction*, arXiv 1109.0455 (NeurIPS 2012): RKHS covariance operators, an eigenproblem with no optimisation.
  - Both estimate the same quantity as AGOP, but need many samples per function. With 5 examples per task they reduce to per-task AGOP of a smoother, so they are covered by the AGOP baselines rather than run separately.

**Gap.** No paper found applies RFM/AGOP across a *stream* of tasks with different functions in a shared subspace, or meta-learns its accumulation. This is the novelty Phase 10 has to defend, or concede to online RFM.

**Included:**
- AGOP-sum (the existing reference);
- AGOP with matched per-task normalisation, rate and map;
- recursive online RFM with the same input transformation as Q7, with s = 1 and s = 1/2;
- recursive AGOP with its few hyperparameters fitted on training worlds.

## 2. Sufficient dimension reduction and online subspace learning

- **Classical sufficient dimension reduction:**
  - SIR (Li 1991), SAVE (Cook & Weisberg 1991), principal Hessian directions (Li 1992);
  - average derivative estimation (Stoker 1986; Hristache et al. 2001);
  - MAVE and OPG (Xia, Tong, Li & Zhu 2002).
- **For Gaussian inputs**, Stein's lemma makes E[y x] and E[y (x xᵀ − I)] unbiased for directions in the central subspace. That holds exactly here.
- **Online sufficient dimension reduction:**
  - Cai, Li & Zhu, *Online sufficient dimension reduction through sliced inverse regression*, JMLR 21 (2020): online kernel matrix plus online SVD.
  - Cheng, Cui & Xu, *Online sparse SIR*, arXiv 2009.14615.
  - Online directional regression for streaming sufficient dimension reduction, NeurIPS 2026 poster *(not verified)*.
  - These assume one regression function and many samples. Here the function changes every family and each task has only 5 examples, so slicing-based methods (SIR, SAVE, directional regression) are not estimable per task and are not included. Per-task moment methods that need no slicing are included (section 3).
- **Online subspace tracking:**
  - Oja's rule; GROUSE (Balzano, Nowak & Recht 2010); PETRELS (Chi, Eldar & Calderbank 2013);
  - streaming PCA (e.g. Jain et al. 2016); Frequent Directions (Liberty 2013).
  - Applied to per-task gradient or moment matrices, they track the top-r eigenspace of a running mean. That is AGOP with running-mean accumulation followed by rank-r truncation.
  - **Included** as hard-subspace truncation variants of every geometry (secondary analysis), not as separate estimators.

## 3. Shared-subspace multi-task and meta-learning (linear and nonlinear)

**Linear shared representations** (provable, method of moments or alternating minimisation):
- Tripuraneni, Jin & Jordan, *Provable meta-learning of linear representations*, ICML 2021;
- Du, Hu, Kakade, Lee & Lei, *Few-shot learning via learning the representation, provably*, ICLR 2021;
- Kong, Somani, Song, Kakade & Oh, *Meta-learning for mixed linear regression*, ICML 2020;
- Thekumparampil et al., *Sample efficient linear meta-learning by alternating minimization*, 2021;
- Collins et al., FedRep (2021), and *MAML and ANIL provably learn representations* (2022);
- *First-order ANIL provably learns representations despite overparametrization*, ICLR 2024;
- Even & Massoulié, arXiv 2501.18975 (2025). Beyond well-specified linear regression, recovering the shared subspace from very few samples per task can need a number of tasks that grows exponentially with the subspace dimension. That is a warning for r = 3 and larger D.

**Nonlinear tasks, our structure exactly:**
- Gulluk, Sun, Oymak & Fazel, *Sample efficient subspace-based representations for nonlinear meta-learning*, arXiv 2102.07206 (ICASSP 2021). This is the closest statistical competitor: labels depend on a low-dimensional subspace, task nonlinearities are arbitrary, and inputs are Gaussian. A method-of-moments estimator consistently recovers the subspace.
- Meunier et al., *Nonlinear meta-learning can guarantee faster rates*, arXiv 2307.10870: RKHS representations.
- Bruna & Hsu, *Survey on algorithms for multi-index models*, arXiv 2504.05426 (2025). It notes that much "multi-task / meta-learning" work fits per-source multi-index models with a shared feature map.

**Strongest practical estimator here:**
- **Stein-moment aggregation,** Σ_t (β_t β_tᵀ + c S_t S_tᵀ) with β_t = mean(y x) and S_t = mean(y (x xᵀ − I)). It is single-pass, online and cheap.
- **Type-II maximum-likelihood learning of a shared metric** (next section).

**Included:**
- Stein first- and second-order moment aggregation, with and without per-task normalisation;
- alternating minimisation with per-task GP heads, i.e. the shared-metric GP below.

## 4. Continual and lifelong metric and kernel learning; meta-learned GP priors

- **Online and multi-task metric learning:**
  - POLA (Shalev-Shwartz et al. 2004), ITML (Davis et al. 2007), LEGO (Jain et al. 2008), OASIS (Chechik et al. 2010);
  - multi-task LMNN (Parameswaran & Weinberger 2010);
  - *Lifelong metric learning* (Sun et al., arXiv 1705.01209), which keeps a shared low-rank metric dictionary across sequential tasks.
  - These need pairwise similarity labels or classes. Our tasks are regressions with 5 points, so the applicable member of this family is a metric fitted to regression evidence (below).
- **Kernel learning across tasks:**
  - *Multi-task and lifelong learning of kernels* (Pentina & Ben-David, arXiv 1602.06531);
  - LIBO (Schur et al., PMLR 216, 2023): a kernel shared across kernelised-bandit tasks, re-learned after each task, with lifelong regret guarantees;
  - lifelong GP learning with a shared basis over covariance parameters (Ruvolo & Eaton line);
  - continual multi-task GPs (Moreno-Muñoz et al., arXiv 1911.00002).
- **Meta-learned GP priors:**
  - PACOH (Rothfuss et al., arXiv 2002.05551, ICML 2021);
  - F-PACOH (NeurIPS 2021), reported to keep improving over a sequence of tasks in lifelong Bayesian optimisation;
  - deep kernel transfer (Patacchiola et al. 2020); adaptive deep kernel learning (Tossou et al. 2019);
  - few-shot Bayesian optimisation with deep kernel surrogates (Wistuba & Grabocka 2021).
  - These meta-learn a *fixed* prior or feature map from training tasks. In our streams each lifetime has its own subspace, so a fixed learned map cannot carry the lifetime's geometry. The lifetime analogue is to re-fit the kernel's metric to the lifetime's own tasks, which is LIBO-style.

**Included:** a **shared-metric GP**, a Mahalanobis metric (full D × D, and low-rank D × k) maximising the summed per-task GP marginal likelihood over the history tasks.
- An *online* version: a fixed number of warm-started gradient steps after each task. It is conventional, but uses gradient steps, which the network does not; this is stated as such.
- A *batch* version: all 48 tasks, restarts. It is a multi-pass upper reference on the same data.
- We expect this to be the strongest conventional competitor.

## 5. Meta-learned representations and in-context learners

- **Meta-learned representations with fast heads:**
  - MAML (Finn et al. 2017), ANIL (Raghu et al. 2020), MetaOptNet (Lee et al. 2019), R2-D2 (Bertinetto et al. 2019);
  - prototypical networks; neural processes (Garnelo et al. 2018).
  - The representation is fixed after meta-training, so on its own it cannot adapt to a lifetime-specific subspace.
- **Continual meta-learning:** OML (Javed & White 2019), ANML (Beaulieu et al. 2020), online meta-learning FTML (Finn et al. 2019), La-MAML (Gupta et al. 2020).
- **Learned update rules:**
  - Meta-SGD (Li et al. 2017), with learned per-parameter rates: analogous to Q7's learned accumulation rate;
  - learned optimisers (Andrychowicz et al. 2016; VeLO 2022);
  - fast weights and self-referential weight matrices (Schmidhuber; Irie et al. 2022), already compared in Phases 1–2.
- **In-context learning of low-dimensional targets, the closest "meta-learned representation" result:**
  - Oko, Song, Suzuki & Wu, *Pretrained transformer efficiently learns low-dimensional target functions in-context*, NeurIPS 2024, arXiv 2411.02544. A nonlinear transformer pretrained on single-index tasks with directions in an r-dimensional subspace learns new tasks in context with prompt length depending on r, not the ambient dimension. Its MLP neurons align with the shared subspace.
  - The same effect for Mamba: arXiv 2510.12026 (2025).
  - Related: in-context linear regression (Garg et al. 2022); task diversity (Raventós et al. 2023); transformers implementing gradient-descent-like learners (von Oswald et al. 2023).
  - The subspace is fixed across pretraining in Oko et al. In ours it changes per lifetime and must be inferred during the lifetime, which is harder and closer to "in-context subspace inference".

**Optional (Tier 3, needs training):** a small transformer trained on the same streams to predict in context, with its geometry read out by the AGOP of its in-context predictions and fed to the same GP. It tests whether *any* meta-trained in-context learner writes as good a geometry as Q7's dedicated mechanism.

## 6. What this means for Phase 10

The three strongest conventional competitors are expected to be:
1. **Online RFM with Q7's own recursion and normalisation.** If it matches Q7, the advantage is implementation, not learning.
2. **Stein-moment shared-subspace estimators,** exact for Gaussian inputs.
3. **Type-II ML shared-metric GP,** online and batch.

The literature suggests that (2) and (3) may *beat* AGOP-sum by a wide margin in this setting. The section X comparison was against the weakest member of the conventional family.

## 7. Additions for Phase 11 (2026-12-25): adaptive recursion strength and drift

- **IRLS with a decreasing ε.** Daubechies, DeVore, Fornasier & Güntürk, *Iteratively reweighted least squares minimization for sparse recovery*, Comm. Pure Appl. Math. 63 (2010). The smoothing parameter ε decreases with the iterate's spectrum. Linear RFM generalises IRLS (Radhakrishnan, Belkin & Drusvyatskiy 2024), so this is the canonical conventional schedule for the recursion strength (Phase 11 R-anneal).
- **Online step-size adaptation:**
  - Baydin, Cornish, Martínez Rubio, Schmidt & Wood, *Online learning rate adaptation with hypergradient descent*, ICLR 2018;
  - Schraudolph, stochastic meta-descent (ICANN 1999);
  - Li et al., Meta-SGD (2017).
  These are the conventional and meta-learned analogues of a learned update strength. Phase 11 includes the simplest conventional member, online validation (R-online-cv).
- **Empirical Bayes metric regularisation** (MacKay 1992; Tipping, *Sparse Bayesian learning and the relevance vector machine*, JMLR 2001): choosing regularisation by marginal likelihood (Phase 11 R-evidence).
- **Subspace tracking under drift:** PAST (Yang, IEEE TSP 1995); GROUSE (Balzano, Nowak & Recht 2010), with forgetting; Bayesian online changepoint detection (Adams & MacKay 2007). These are the conventional baselines for changing subspaces (Phase 11 R-forget).
