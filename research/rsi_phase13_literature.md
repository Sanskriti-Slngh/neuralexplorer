# Phase 13 critical literature review: is the learned geometry writer novel? (Paper 1)

Date: 2026-12-27. Two independent adversarial searches were run, each told to look for work that would **invalidate** the novelty
claim: (A) learned update rules, fast weights and plasticity; (B) feature-learning theory, representation meta-learning and learned
metrics. Each ran 20–40 web searches over 2016–2026.

Citation marks:
- **[V]**: the title, authors and ID were confirmed from the abstract or proceedings page during the search.
- **[M]**: from memory; the ID must be checked before citing.

The summaries come from abstracts, not full texts. The area is moving fast (several relevant papers appeared May–October 2026),
so **the search must be repeated before submission.**

## 1. Verdict

- **The broad Paper 1 question is not novel as a claim.** "Networks can learn to update their own input representations from
  experience" is already claimed, in different forms, by:
  - fast-weight programmers and self-referential weight matrices;
  - test-time-training layers and learned memories (TTT, Titans, ATLAS, MesaNet, Nested Learning / Hope);
  - meta-learned plasticity and update rules (Metz et al. 2019; Metalearned Neural Memory);
  - in-context Transformers that learn low-dimensional targets (Oko et al. 2024; Nishikawa et al. 2025).
- **The specific method appears to be new.** Neither search found a method that meta-trains a network to *correct the AGOP / RFM
  input-gradient outer-product write* of a metric accumulated over a non-stationary lifetime of few-shot tasks, then freezes it.
  - Both searched explicitly for "meta-learned AGOP / RFM update", "learned central-subspace estimator" and "learned subspace
    tracker"; all came back empty [V, negative result].
- **Structurally, our writer is a gated, symmetric fast-weight programmer whose keys are corrected input-gradients.** Reviewers will
  say so, and we should say it first.
  - What distinguishes it: the written object is a PSD input metric inside a kernel learner; the write corrects a principled
    feature-learning signal (AGOP); and the result is an interpretable geometry.

**Defensible claim (narrowed):**
> A small, rotation-equivariant meta-learned writer corrects the AGOP/RFM feature-learning update of an input metric accumulated
> over a non-stationary lifetime of few-shot tasks. At matched cost it beats hand-designed RFM-family writes, online-optimised
> metrics and generic learned fast-weight writers. It transfers to unseen function classes, worlds and (to be tested) dimensions,
> and its mechanism is characterised by direct interventions.

The paper is only competitive if it wins against **both** hand-designed writes **and** black-box learned learners (fast-weight /
linear-attention writers, in-context Transformers) on at least one axis that matters. Candidate axes: dimension scaling, unfamiliar
classes, misleading prior representations, cost, interpretability.

## 2. Most dangerous prior work (ranked; merged from both searches)

1. **In-context Transformers on our exact problem family.**
   - Oko, Song, Suzuki, Wu, NeurIPS 2024, arXiv 2411.02544 [V]: the in-context sample need scales with the shared subspace rank r,
     not d; GPT-2 beats kernel ridge regression at d = 16 and 32.
   - Nishikawa et al., ICML 2025 [V]: inference-time feature learning.
   - Shen, Cloninger, Lai, Liao, arXiv 2610.24441 [V]: attention behaves as an adaptive anisotropic kernel for multi-index ICL.
   - Same setting, same D, and the same "learned adaptive metric" story. If a Transformer matches us at matched data and compute,
     the paper reduces to "a hand-structured meta-learner".
2. **The fast-weight programmer, Gated DeltaNet and test-time-regression family.**
   - Schlag, Irie, Schmidhuber, ICML 2021, arXiv 2102.11174 [M].
   - Gated DeltaNet, ICLR 2025, arXiv 2412.06464 [V]; Longhorn, arXiv 2407.14207 [V].
   - Wang, Shi, Fox, "test-time regression", arXiv 2501.12352, JMLR 2026 [V]: a taxonomy into which our writer fits as "learned
     regression weights on gradient features".
   - Irie, Csordás, Schmidhuber, "Metalearning continual learning algorithms", TMLR 2025, arXiv 2312.00276 [V].
3. **Sequentially updated PSD representations for future tasks.**
   - Denevi, Ciliberto, Stamos, Pontil, UAI 2018, arXiv 1803.08089 [V]: online projected SGD on a PSD representation matrix
     against future-task ridge error, with transfer bounds.
   - Bullins, Hazan, Kalai, Livni, ALT 2019 [V].
   - Same idea of a sequential PSD metric optimised for future tasks. The difference is a learned rule reading gradients, nonlinear
     multi-index targets, and drift.
4. **Meta-learned update rules for representations or memory.**
   - Metz, Maheswaranathan, Cheung, Sohl-Dickstein, ICLR 2019 [V]: a learned local rule updates representations and is
     meta-trained for few-shot performance.
   - Munkhdalai et al., Metalearned Neural Memory, NeurIPS 2019, arXiv 1907.09720 [V].
   - GPICL / VSML (Kirsch et al. 2021–2022) [M]: black-box learned learners that generalise beyond the training distribution.
5. **Improved hand-designed writes and new AGOP theory, which may close the gap without learning.**
   - FACT / FACT-RFM (Boix-Adsera, Mallinar, Simon, Belkin, arXiv 2507.05644) [V].
   - Zhu, Davis, Drusvyatskiy, Fazel, arXiv 2605.15082 (May 2026) [V]: the AGOP top-r eigenspace recovers U whenever a low-degree
     component spans U.
   - Exact finite-sample linear-RFM dynamics, O(√(d/n)), arXiv 2610.09196 [V].
   - Linear RFM is IRLS with an implicit low-rank bias, arXiv 2401.04553 [V].
6. **Meta-learned metrics, subspaces and kernels for few-shot regression.**
   - MT-nets, ICML 2018, arXiv 1801.05558 [V]; GAP preconditioner, CVPR 2023 [V].
   - SubGD (across-task gradient outer products in parameter space), arXiv 2206.03483 [V].
   - MetaVRF (history-dependent adaptive kernel), ICML 2020, arXiv 2006.06707 [V].
   - Deep Kernel Transfer, NeurIPS 2020 [V].
   - MOCA (task switches), NeurIPS 2020, arXiv 1912.08866 [V].
   - Classical OPG / MAVE (Xia et al. 2002), an RFM ancestor, to be cited.

## 3. What our contribution is, precisely

| | existing work | ours |
|---|---|---|
| object written | key→value matrix (FWP, TTT), parameters (learned optimisers), static metric (MT-net, DKT) | a PSD **input metric** of a kernel learner, accumulated across a lifetime of tasks |
| write signal | arbitrary learned keys and values, or a gradient step on a self-supervised loss | the predictor's own **input-gradients** (AGOP), corrected by a learned map |
| what is learned | projections, step sizes, decay (TTT / Titans); a whole black box (ICL) | the **direction** of the feature-learning write (Stage A1: about 2/3 of the gain is directions) |
| deployment | frozen rule | frozen rule (no in-lifetime rule improvement; follow-up E) |
| interpretability | low (black box) to medium | high: the geometry, its eigen-structure and per-write interventions are measurable |
| evidence so far (D = 4) | — | beats AGOP, online RFM, reweighting, powers, and fixed and conditional suppression; transfers to unseen classes and worlds; gain needs relevant history |

## 4. Baselines a sceptical ICML reviewer will demand (merged list; all are in the Phase 13 plan)

1. **ICL Transformer over the whole lifetime** (GPT-2 style, as in Garg 2022 / Oko 2024), at matched training tasks and FLOPs, in
   two or three sizes. Include a per-task-only ICL control.
2. **Generic learned fast-weight writer** (Gated-DeltaNet style), trained on the same streams with the same meta-objective. It
   writes arbitrary k kᵀ from (x, y, M), **with no gradient inputs**.
3. **Our writer without gradient inputs** (ablation) and **without label inputs**.
4. **Online meta-gradient metric** (Denevi-style SGD on M against the next task's error): the conventional "learn the metric
   online" rule.
5. **Hand-designed writes:** AGOP (the network), online RFM, AGOP^{1/2}, FACT-RFM, R-evid, fixed suppression, and conditional
   suppression (continuously optimised).
6. **Fixed meta-learned metric** (one static M meta-learned offline): tests whether *updating* the representation matters.
7. **References:** the oracle subspace P and the identity I. Report every gain as a fraction of the I→P headroom.
8. **Robustness and scaling:**
   - D = 4 / 16 / 32 with variance-normalised error;
   - r up to 4;
   - examples per task from 2 to 20;
   - unfamiliar link functions, including even links and higher leap / generative exponent, where the AGOP signal is weak;
   - misleading prior M (stale-dominant, decoy);
   - 3 or more seeds, CIs, and FLOPs, memory and wall-clock.
9. **Distillation of the writer into a closed-form rule**, already partly done (follow-ups D and E: no simple u1-axis rule
   reproduces it).

## 5. Theory to relate to

- **Multi-task linear representation rates:** per-task r/n plus dr/(nt) for learning the subspace (Tripuraneni, Jin, Jordan, arXiv
  2002.11684 [V]). Report how much of the gap to this floor each method closes.
- **When plain AGOP already recovers U:** when low-degree components span it (arXiv 2605.15082). A learned write should help
  outside that regime: high-degree-only directions, staircase structure, 5 examples per task.
- **Linear-RFM finite-sample error** is O(√(d/n)) per iteration (arXiv 2610.09196), the natural comparator for the D scaling.
- **ICL sample complexity** scales with r^{Θ(generative exponent)} (Nishikawa 2025). Links with a high generative exponent are where
  an explicit, history-accumulated metric could be expected to beat per-prompt ICL.
- **Hypothesis to test, not a claim:** with 5 examples per task, the AGOP's implicit low-rank (IRLS) bias over-commits to dominant
  directions. Our D = 4 mechanism results only partly support this: the writer's gain is not reproduced by any u1-axis rule.

## 6. Protocols to adopt

- **Oko et al. 2024 / Nishikawa et al. 2025:** shared-subspace single and multi-index targets; sample complexity against d and r.
- **MOCA:** change-point task streams.
- **OML (Javed & White 2019) and Duan et al. 2023 (ICLR, arXiv 2302.03235 [V]):** few-shot regression plasticity protocols.
- **GPICL:** meta-test on task distributions outside the training distribution.
- **Wang–Shi–Fox taxonomy:** to position the writer explicitly.

## 7. Uncertain items

[M] items need checking. The searches did not open full texts. A few 2026 arXiv items are from listings or snippets only
(2610.05484, 2609.29281, 2604.16988, 2610.01712), so their claims are unverified.
