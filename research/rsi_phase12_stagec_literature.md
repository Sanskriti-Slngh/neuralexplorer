# Stage C literature review: learned geometry updates and related work (2026-12-27)

This review updates and focuses research/rsi_phase10_literature.md (RFM and AGOP, sufficient dimension reduction, shared-subspace
multi-task learning, meta-learned GP priors, in-context learners) and research/rsi_phase12_literature.md (adaptive rates, learned
optimisers, change-point detection). It adds work from 2024–2026 found by web search on 2026-12-27. Entries marked *(abstract only)*
were checked only at abstract or listing level.

Each area asks: what is the strongest existing method, and what does our system (a frozen network that writes an input metric Q from
its own gradient estimates at every task, plus a meta-trained residual writer) add beyond it?

## 1. Learned geometry and preconditioner updates

- **Meta-SGD** (Li et al. 2017) learns a fixed diagonal preconditioner (per-parameter learning rates).
- **Meta-Curvature** (Park & Oliva, NeurIPS 2019) learns a block-diagonal (Kronecker-factored) curvature matrix that transforms the
  inner-loop gradients.
- **WarpGrad** (Flennerhag et al., ICLR 2020; arXiv 1909.00025) interleaves meta-learned "warp" layers that act as a preconditioner,
  and defines the geometry in which every task is learned. Its meta-objective avoids backpropagating through the whole inner loop.
- **GAP** (Kang et al., CVPR 2023; arXiv 2304.01552) makes the preconditioner depend on task-specific parameters (adapting along
  the inner trajectory) and proves it is a Riemannian metric. It beats MAML-family and PGD-MAML baselines on few-shot benchmarks.

**Relation to us:** these methods meta-learn a geometry for gradient descent in parameter space. The geometry is fixed after
meta-training (Meta-SGD, Meta-Curvature, WarpGrad) or a fixed function of the current task's parameters (GAP). None accumulates a
geometry across a lifetime of tasks without gradient updates, and none writes it from its own estimates.

Our Q is an input-space metric. A fixed rule (Q7) or a meta-trained rule (the writer) writes it during the lifetime from the
network's own gradient estimates, so it changes with lifetime experience. That is closer to an online, learned version of RFM than to
a meta-learned preconditioner.

## 2. Recursive feature machines, AGOP and backpropagation-free feature learning

- **RFM** (Radhakrishnan et al., Science 2024) and **Linear RFM** (arXiv 2401.04553): AGOP recursion provably recovers low-rank
  structure in the linear case (IRLS).
- **Grokking modular arithmetic via AGOP** (Mallinar et al., arXiv 2407.20199): AGOP-driven feature learning in a non-neural model
  reproduces emergence.
- **xRFM** (arXiv 2508.10053; ICLR 2026) combines kernel RFMs with adaptive tree partitioning and reports strong tabular results
  against boosted trees and neural networks *(abstract only)*.
- **K-Inverse-RFM** (arXiv 2607.00329) *(listing only)*.
- **RFM-AGOP for refusal subspaces** (arXiv 2607.02396, ICML 2026 mechanistic interpretability workshop) *(listing only)*.
  RFM is now used as a subspace-finding tool on large models.

**Strongest relevant method:** batch RFM, and its online one-pass form (recursive AGOP), which Phase 10 showed equals trained Q7
(B3 "online RFM").

**Relation to us:** every RFM variant uses a hand-designed update (AGOP, or a power of it). Our learned writer is, to our knowledge,
the first meta-trained replacement of the AGOP write inside an online recursive feature machine. It is trained only on future
prediction error, and it improves the geometry beyond the AGOP write (Phase 12 LW: −0.007 to −0.008 on unseen worlds, with direction
changes necessary). That is a modest, new piece. Its size relative to the noise (well under the 0.044 privileged headroom) is the main
weakness.

## 3. Learned metric estimation and nonlinear multi-task representation learning

**Linear theory:**
- Tripuraneni, Jin & Jordan (arXiv 2002.11684) give optimal rates for learning a shared low-dimensional linear representation.
- Collins et al. (2021; 2022) prove FedRep, MAML and ANIL recover shared subspaces in linear tasks.

**Nonlinear theory:**
- "Sample efficient subspace-based representations for nonlinear meta-learning" (arXiv 2102.07206) shows that a method-of-moments
  (Stein-type) estimator recovers the shared subspace despite arbitrary task nonlinearities, for Gaussian inputs. Our tasks satisfy
  that assumption: Gaussian x and functions of Uᵀx.
- This is the strongest conventional estimator for our setting. Our Phase 10 B4 "Stein moments" was in this family and did not beat
  recursive AGOP.

**In-context learning of low-dimensional targets:**
- Oko, Song, Suzuki & Wu (NeurIPS 2024; arXiv 2411.02544): a pretrained transformer learns single-index targets in context, with a
  prompt length that depends on the subspace dimension r, not on d. This beats kernel ridge and directly trained networks.
- Nishikawa et al. (ICML 2025): pretrained transformers perform inference-time feature learning. They recover the feature vector
  from the prompt with no parameter update, with inference-time sample complexity beyond the CSQ lower bound.
- arXiv 2610.24441, "Transformers as adaptive kernel learners across tasks" *(references only indexed)*, treats multi-index
  functions g(Uᵀx) with a shared subspace, which is exactly our task family. It must be read in full before any submission.

**Relation to us:** this is the strongest competing paradigm. A transformer that sees the whole history in context can, in
principle, learn the subspace and the update rule implicitly. Our system differs in three ways:
- it is constant-memory and streaming: a D × D state, not a growing context;
- its geometry is an explicit, inspectable state;
- it handles non-stationary worlds (drift, abrupt and recurring changes).

None of these advantages has been tested against an in-context transformer baseline, so the claim of an advantage is unproven.

## 4. Learned online optimisers and learned update rules

**Learned optimisers:**
- L2L (Andrychowicz et al. 2016) and VeLO (Metz et al. 2022).
- Celo (Moudgil et al., arXiv 2501.12670; ICLR 2026) reports meta-generalisation beyond VeLO with about 24 GPU-hours of
  meta-training.
- Celo2 (ICLR 2026) reports stable scaling to 1.3B-parameter pretraining with about 4.5 GPU-hours of meta-training
  *(abstract and secondary sources)*.
- μLO (Thérien et al., arXiv 2406.00153) uses μP for compute-efficient meta-generalisation.
- The field's main open problem is meta-generalisation to unseen tasks. Our analogue is generalisation to unseen function classes
  and unseen worlds. We do measure that, on frozen checkpoints with independent confirmation worlds.

**Fast weights and test-time training:**
- The modern self-referential weight matrix (Irie, Schlag, Csordás & Schmidhuber, ICML 2022; arXiv 2202.05780) learns to modify
  itself with outer-product delta rules.
- TTT layers (Sun et al., ICML 2025; arXiv 2407.04620) make the hidden state a model trained by self-supervised steps at test time.
- Titans (Behrouz, Zhong & Mirrokni, NeurIPS 2025; arXiv 2501.00663) uses a neural long-term memory updated during inference by a
  surprise (gradient) signal with learned momentum and forgetting.
- These are the closest large-scale analogues of an update rule that operates during deployment. The rule's form (gradient step,
  delta rule) is hand-designed and its hyperparameters are meta-learned. That is the same status as our Q7 write plus learned rate.

**Self-referential meta-learning:**
- Kirsch & Schmidhuber (arXiv 2212.14392) eliminate explicit meta-optimisation through fitness-monotonic execution (bandits and
  control).
- GPICL (Kirsch, Harrison, Sohl-Dickstein & Metz, arXiv 2212.04458) characterises when black-box in-context learners generalise.
- Automated continual learning (arXiv 2312.00276) uses self-referential networks that meta-learn their own in-context continual
  learning algorithm.

**Meta-learned plasticity:**
- Differentiable plasticity (Miconi et al. 2018).
- Feedback with local plasticity, which matches gradient-based online meta-learning in continual regression (Lindsey & Litwin-Kumar,
  NeurIPS 2020).

**System-level recursive self-improvement:** the Darwin Gödel Machine (Zhang, Hu, Lu, Lange & Clune, arXiv 2505.22954; ICLR 2026) is
a coding agent that empirically validates edits to its own code. Its improvements compound, but its archive and selection mechanism
are fixed (DGM-Hyperagents makes them modifiable). It improves update rules during deployment, but through external evaluation and
code edits, not inside a network's forward dynamics.

## 5. Three different things, kept separate

1. **Learning representations:** the network learns features or a metric. Examples: RFM, the meta-learned representations of
   section 3, WarpGrad's warp layers, our Q.
2. **Learning update rules:** an outer loop with external gradients or evolution produces the rule a learner applies within a
   lifetime. Examples: Meta-SGD, learned optimisers (VeLO, Celo), the learned rate of Q7, and our meta-trained writer.
3. **Improving update rules during deployment:** the rule itself changes within the lifetime, without external updates, and the
   change improves later learning. Examples: self-referential weight matrices, in principle; DGM at system level, with external
   evaluation; and, weakly, Titans and TTT, whose rule state (momentum, forgetting) adapts but whose rule form does not.

Our experiments sit mainly in 1 and 2:
- **Q7:** a hand-designed update form whose rate and recursion strength are learned. Learned regulation added nothing beyond a count
  schedule (Phases 11–12).
- **The writer:** a learned update rule, fixed after meta-training.

Nothing in Phases 7–12 demonstrates 3. The Phase 12 writer is a learned improvement to the rule, fixed after meta-training, not
improved during deployment.

## 6. Strongest existing methods for our exact setting (streaming nonlinear multi-index tasks with a shared, changing subspace)

1. **Recursive (online) AGOP / RFM with a count schedule and recursion strength:** equal to trained Q7 (Phases 10–11).
2. **Stein-moment / method-of-moments subspace estimation** (arXiv 2102.07206). In Phase 10 it was not better than recursive AGOP.
3. **Batch shared-metric GP with marginal-likelihood learning of the metric:** equal to trained Q7 in Phase 10 (B5b).
4. **In-context transformers** (Oko et al. 2024; Nishikawa et al. 2025; arXiv 2610.24441): untested by us, and the main competitor
   for a 2027 venue.
5. **Learned residual writer on top of 1:** ours. A reliable but small gain (about 0.008), confirmed on independent worlds.

## Sources

- [WarpGrad, arXiv 1909.00025](https://arxiv.org/pdf/1909.00025)
- [GAP, arXiv 2304.01552](https://arxiv.org/abs/2304.01552v2)
- [Modern self-referential weight matrix, ICML 2022](https://proceedings.mlr.press/v162/irie22b.html)
- [TTT layers, arXiv 2407.04620](https://arxiv.org/html/2407.04620v4)
- [TTT layers, PMLR v267](https://proceedings.mlr.press/v267/sun25h.html)
- [Titans, arXiv 2501.00663](https://arxiv.org/abs/2501.00663)
- [Oko et al., arXiv 2411.02544](https://arxiv.org/pdf/2411.02544)
- [Nishikawa et al., ICML 2025](https://proceedings.mlr.press/v267/nishikawa25a.html)
- [Adaptive kernel learners across tasks, arXiv 2610.24441](https://arxiv.org/pdf/2610.24441)
- [Celo, arXiv 2501.12670](https://arxiv.org/html/2501.12670v2)
- [Celo2, ICLR 2026](https://iclr.cc/virtual/2026/poster/10008009)
- [μLO, arXiv 2406.00153](https://arxiv.org/abs/2406.00153)
- [Linear RFM, arXiv 2401.04553](https://arxiv.org/pdf/2401.04553)
- [Grokking via AGOP, arXiv 2407.20199](https://arxiv.org/pdf/2407.20199)
- [xRFM, arXiv 2508.10053](https://arxiv.org/pdf/2508.10053v2)
- [RFM-AGOP refusal subspaces, arXiv 2607.02396](https://arxiv.org/abs/2607.02396)
- [K-Inverse-RFM, arXiv 2607.00329](https://arxiv.org/pdf/2607.00329)
- [Tripuraneni, Jin & Jordan, arXiv 2002.11684](https://arxiv.org/pdf/2002.11684v2)
- [Nonlinear meta-learning subspaces, arXiv 2102.07206](https://arxiv.org/pdf/2102.07206)
- [Kirsch & Schmidhuber, arXiv 2212.14392](https://arxiv.org/abs/2212.14392)
- [GPICL, arXiv 2212.04458](https://arxiv.org/abs/2212.04458v2)
- [Automated continual learning, arXiv 2312.00276](https://arxiv.org/html/2312.00276v3)
- [Darwin Gödel Machine, arXiv 2505.22954](https://arxiv.org/abs/2505.22954)
- [Feedback and local plasticity, NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/file/f291e10ec3263bd7724556d62e70e25d-Paper.pdf)
- [Differentiable plasticity, arXiv 1804.02464](https://arxiv.org/pdf/1804.02464)
