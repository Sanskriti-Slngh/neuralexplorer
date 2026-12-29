# Critical retrospective of Phases 1–13, and a return to first principles (2026-12-28)

Written for: the project owner, deciding what to research next.

**Scope.** No experiments, training, implementation, redesign or compute were used. The current architecture is suspended. This
document stops before proposing implementations.

**Sources:**
- every findings, plan and assessment document in `research/`, and the git history;
- the Phase 13 results (`research/rsi_phase13_*_findings.md`);
- a fresh literature review by three independent searches. Each searched one cluster of topics, verified citations against arXiv,
  proceedings or publisher pages, and flagged what was missing from the earlier reviews. The full verified references are in
  `research/rsi_retrospective_literature.md`. Marks there: [U] venue unconfirmed; [S] detail from a snippet or secondary source.

Earlier verdicts and preregistered criteria are unchanged. This is a reading of them, not a revision.

---

## 0. Summary

1. **The original ambition** (12-19 to 12-23) was a network that improves its own learning algorithm during its lifetime, so that
   the improved algorithm learns unseen problems better, without external gradient updates. By Phase 13 the working question had
   narrowed to whether a frozen, meta-trained correction to a hand-designed AGOP metric write lowers few-shot regression error. That
   is a question about a learned update rule for a representation (row 2 of the Phase 7–12 assessment, section 4). The ambition sat
   in row 3.
2. **The narrowing came from about seven decisions.** Most were conveniences or assumptions, not evidence:
   - 4-D synthetic regression on CPU;
   - "mechanism" defined as a shared hidden linear structure;
   - a frozen backbone;
   - "world" = a hidden subspace;
   - a hand-written AGOP metric as the only persistent self-modification channel;
   - continuing after Phase 10 showed that learning added nothing to that channel;
   - re-scoping the goal to "representation updates" in Phase 13.
3. **The architecture cannot exhibit autonomous improvement of its learning mechanism, whatever the training quality.**
   - The only plastic state is a unit-normalised D×D PSD matrix.
   - The rule that writes it is frozen after meta-training.
   - The best any write can do is the oracle subspace.
   - The literature predicts exactly what we found: a learned correction to a fixed outer-product write becomes a learned gain.
4. **The benchmark rewards representation learning by construction.** Every task in a world is g(Uᵀx) with a shared U. Knowing U
   makes a fixed kernel learner near-optimal, so the only thing worth learning is U. There is no regime in which the optimal
   *adaptation algorithm* differs between lifetimes.
5. **Most negative results are genuine *within the imposed design*, and uninformative about the original question.** A few are
   genuine findings about learned rules in general, chiefly "learned rules learn gain, not direction, when per-task signal is weak".
   Those reproduce known results rather than adding new ones.
6. **Recommendation: abandon the architecture as the research vehicle.** The results do not support a worthwhile stand-alone ICML
   mechanism paper (section 7). At most they support a short workshop or negative-results note, or a data point inside a broader
   study.
7. **Five research questions, ranked (section 6):**
   1. When does a task distribution *require* learning an update rule rather than a representation? A formal "algorithm-headroom"
      theory and benchmark.
   2. Is selection (a population plus an internal evaluator) necessary for in-lifetime self-improvement of a learning rule, and
      does the strength of the internal evaluation signal bound it?
   3. Does self-reference pay? Rule-modifying learners vs single-level fast-weight learners at matched state and data, under a
      protocol that separates learning acceleration from accumulated knowledge.
   4. Do meta-learned learning rules lose plasticity over lifetimes far longer than meta-training, and can they learn to regulate
      it?
   5. A predictive theory of when meta-learned update rules learn directions (preconditioning) rather than gains.

---

## 1. The original ambition, and where it narrowed

### 1.1 The ambition in its broadest form

- **`rsi_plan.md` (2026-12-19):** "When a network adapts through a sequence of tasks under a fixed memory budget, does it only gain
  knowledge about the tasks, or does it also become better at adapting?"
  - Framed through a target (what the learner predicts) and an editor (how it turns examples into a change of prediction).
  - Success = an editor advantage that holds on held-out families, i.e. "a generally better mechanism".
- **`rsi_arch_plan.md` (12-20):** "the editor changes its own adaptation mechanism… and so is the rate at which it rewrites that
  preconditioner". It adds a second-order test of whether "the improvement has improved itself".
- **`rsi_phase6_proposal.md` (12-23):** "A neural network that improves its own learning algorithm during its lifetime, so that the
  improved algorithm learns previously unseen problems better, with no external gradient updates."
- **Never defined:** compounding or open-ended improvement, as a measurable target. From Phase 3 on it is only disclaimed.

### 1.2 The decisions that narrowed it

| # | Phase (date) | Decision | Stated reason | Basis | Effect on the ambition |
|---|---|---|---|---|---|
| N1 | P1 (12-19) | Synthetic function tasks in 4 D on CPU, "image data… left for later" | no CUDA GPU | **convenience**, never revisited (a TITAN RTX and ORCD were available later) | fixed a tiny scale for 13 phases; D = 16 only arrived in Phase 13 |
| N2 | P1 | "Mechanism" defined through the `subspace` stream: tasks share hidden directions | so that "the starting prediction cannot improve" | **assumption** | equated "better adaptation" with learning a prior covariance or metric, i.e. hierarchical Bayes. Every later phase inherits it |
| N3 | P3 (12-20) | Frozen backbone, no auxiliary losses, editor fixed within a lifetime | attribution: any use of structure must come from the memories | **assumption**; the proposed unfrozen ablation was never run | removed the parameters that implement learning from the modifiable set |
| N4 | P3 | Strategy memory = prior covariance written by RLS; "the design comes close to building in the ideal algorithm" | Bayes derivation | **assumption, made knowingly** | the target algorithm was built in; a learned mechanism could at best match it |
| N5 | P4–P5 (12-21/23) | 5 examples per task, 12-task streams, frozen tanh features, kept although the capacity diagnostic said 5 × 12 is badly data-limited | continuity | **convenience against evidence** | made per-task signal the binding constraint, which Phase 13's reachability check confirmed 11 phases later |
| N6 | P6 (12-23) | World = hidden linear subspace U (D = 4, r ≤ 2) | effect sizing: subspace worlds gave the largest headroom | **evidence-based sizing**, but it defines "improving the learning algorithm" as inferring one lifetime latent | the optimal learner is a metric learner. See section 3 |
| N7 | P7 (12-24) | Q = a hand-written AGOP outer product, accumulated at task close; only the rate and strength are learned | Phase 6's learned adapters failed to capture U | **assumption**; "it does not invent the form of the update" (P7 findings) | the self-modification channel became a fixed-form statistic; learning was confined to its tuning |
| N8 | P10 (12-25) | Continued with the AGOP channel after Phase 10 showed trained ≈ untrained geometry (−0.006) and online RFM matching it | — | **a pivot not taken** | from here on, learned components could only correct a conventional estimator |
| N9 | P11–P12 (12-26/27) | Searched for headroom *inside* the channel: rate regulation, retrieval, write quality | frozen decision trees | evidence-based, but conditional on N7 | every remaining question was about a D×D write |
| N10 | P13 (12-27) | Goal re-scoped to "learned representation updates"; RSI moved to Paper 2 | Phase 12 E: in-lifetime strength adaptation had no headroom | evidence-based **retreat** | the project formally left row 3 (deployment-time rule improvement), which was the original ambition |

### 1.3 Pivots considered and not taken

- **Phase 3:** the hand-coded B6 matched the learned system ("most of that is the structure, not learned self-improvement"). The
  plan's "B6 matches → report it as such" was not a success criterion, so the project went on.
- **Phase 4:** the capacity data pointed to 10 examples per task or 30–40 tasks. Phase 5 kept 5 × 12.
- **Phase 6:** a learnable representation route was offered and dropped in favour of a hand-specified Q.
- **Phases 7–9:** the problem of letting the network decide how to use carried state was handled with experimenter-imposed resets
  and gates, never with a change to the update form.
- **Phase 10:** the decision tree stopped training, but kept the architecture.

**Pattern.** When learning failed to find a structure, the next phase supplied that structure by hand and then asked the learner to
tune it. The surviving positives are, by the documents' own account, hierarchical-Bayes or AGOP behaviour that a conventional
learner matches (online RFM, the batch shared-metric GP).

---

## 2. Q1: limitations imposed by the architecture, whatever the training quality

1. **The only persistent self-modification channel is a representation, not a procedure.**
   - The lifetime state that persists and improves is M, a D×D PSD input metric. It can only change *which directions of input
     space* a fixed learner attends to.
   - The learner (GP R\* or the network's slot learners) is fixed, and so is the write form (AGOP-type outer products).
   - Even a perfect M cannot make the learner a different *algorithm*: it cannot change step sizes per example, model class,
     prior over functions, or when to stop.
   - The upper bound on any "mechanism improvement" is the oracle-subspace learner P. At D = 16 the I → P range is 0.333 NMSE (split
     b, headroom check).
2. **The rule is frozen at deployment.**
   - The writer's parameters are not part of the lifetime state, so the rule cannot change within a lifetime by construction.
   - Any "rule change" is only a state-dependent output of a fixed rule.
   - The one scalar we exposed for in-lifetime adaptation (α) had no headroom (Phase 12 E). That closes row 3 inside this design.
3. **The channel is too small to hold an algorithm.**
   - GPICL (Kirsch et al. 2022) finds that general-purpose in-context learning is bottlenecked by *accessible state size*, not
     parameter count.
   - A unit-normalised D×D PSD matrix with fixed decay can store *what has been learned* (a subspace estimate), not *how to learn*.
4. **Per-task information is limited by the benchmark, not by the writer.**
   - A write is built from 5 examples.
   - The headroom and reachability checks show what limits it:
     - the gap to true-gradient writes is about the quality of gradient directions;
     - more examples help only with true gradients (t5 → t40 ≈ 0);
     - with estimated gradients, GP with 40 examples gives ρ = +0.43, against −0.54 with 5.
   - So the remaining gap is mostly missing information per task. R0 confirmed it: 4× capacity, auxiliary true-gradient supervision
     and supervised-only training all plateau at cosine ≈ 0.5.
5. **The write form makes the learned part a gain controller.**
   - A learned correction to a fixed outer-product (Hebbian-like) write has few useful degrees of freedom beyond its gain. This is
     the Backpropamine pattern: learned neuromodulation of a fixed trace.
   - What our writer learned: 67–91% of its gain is per-task strength along u1, at D = 4 and D = 16 on 3 seeds.
   - This is the expected outcome of the design, not an emergent discovery (literature section B).
6. **Meta-gradients through a finite lifetime are myopic.**
   - Short-horizon bias (Wu et al. 2018) predicts conservative, gain-like rules under noisy, badly conditioned signals.
   - Meta-gradients failed to learn lifetime-dependent rules where ES succeeded (TA-LPG, Jackson et al. 2024).
   - The Phase 8b/9 gate never opened because of a vanishing gradient, which fits this pattern.
   - This is a property of the training *method* the architecture was built around, not of training quality.
7. **There is no editor/target separation and no internal evaluator.** No component proposes alternative learning procedures, and
   nothing in the lifetime evaluates and accepts them. Every documented case of a learning mechanism improving itself has one or
   the other (section 5).

Points 1–3 and 7 are structural. Points 4–6 come from the benchmark and the training method, so a better-trained writer would not
remove them.

---

## 3. Q2: aspects of the benchmark that reward representation learning over learning better adaptation algorithms

1. **A shared sufficient statistic.**
   - Within a world every task is g(Uᵀx). Once U is known, a fixed kernel learner on Uᵀx is near-optimal for every task.
   - Tripuraneni, Jin and Jordan (2020) make this exact for linear multi-task representations: learn the representation at rate
     dr/(nt), adapt per task at r/n.
   - The optimal "algorithm improvement" therefore *is* a better estimate of U.
2. **No algorithm heterogeneity.** Inputs are always Gaussian, noise is fixed (0.1), and examples per task are fixed (5). Nothing in
   a lifetime makes a different step size, prior family, robust loss or model class optimal. The function classes differ, but one
   GP readout handles all of them.
3. **The non-stationarity is only in U.** The seven schedules change *which* subspace, not *how* to learn. The only
   algorithm-like question left is how fast to forget. Phase 11 found that a learned count schedule settles it and that
   experience-dependent regulation has no headroom.
4. **The meta-training and test distributions share a support.**
   - Held-out classes share the world structure. The Phase 7 findings say so: "It is not transfer to arbitrary new problems."
   - Meta-learners trained on narrow, shared-structure task families learn representations and priors and do little adaptation:
     ANIL (Raghu et al. 2020); Tian et al. 2020; Raventós et al. 2023 (below a diversity threshold the model is a Bayes estimator
     over the seen-task prior); Kirsch et al. 2022 (memorisation → task identification → learning-to-learn as diversity grows).
5. **Few shots push toward task identification.** At 5 examples per task the literature predicts task identification, not a
   learned algorithm. Our results fit:
   - "works after family experience, fails on first contact";
   - "labels essential";
   - "history restricts discovery right after a change".
6. **The metrics measure prediction error under a fixed readout.**
   - e(1-10) under GP R\* isolates the geometry. It was chosen for clean attribution, and by design it measures representation
     quality.
   - No metric separates learning acceleration from accumulated knowledge. That is the open protocol problem named in the ACL
     paper (Irie et al. 2025) and in Waiting for Gödel (2026).
7. **Short lifetimes.** 72 tasks of 5 examples is too short for a change of procedure to pay off over a long horizon, and too short
   for plasticity-loss effects to appear.

**What a benchmark would need instead:**
- the optimal update rule must differ across lifetimes, and must be identifiable from in-lifetime evidence but not amortisable
  offline;
- meta-test environments must lie outside the meta-training support;
- metrics must separate "learns faster now" from "knows more now".

Section 6, RQ1, makes this the first research question.

---

## 4. Q3: genuine findings vs artefacts of our own assumptions

| result (phase) | classification | reasoning |
|---|---|---|
| Fixed-memory sequence models adapt within a family but fail on a new family (P1) | **imposed** | nothing was trained to switch (P1 findings say so) |
| DeltaNet harm and early saturation at 16–36% of the ideal's late gain (P2) | **genuine but narrow** | survived doubled training; 4-D linear tasks, 3 examples each |
| The Bayes-structured editor reaches 78–79% of the ideal, but hand-coded B6 does as well (P3) | **genuine, and it negates the claim** | the structure was built in (N4); the learned second-order effect is a textbook falling write rate |
| No model closes 50% of the gap on nonlinear families (P4) | **mostly imposed, partly confounded** | two bugs (a slot wipe; zero gradient to the fresh path); 5 × 12 data limit; frozen tanh features. The tree-representation limit is genuine |
| No cross-family adaptation (P5) | **imposed** | independent families: "even a Bayes-optimal learner gains nothing" (P6 proposal) |
| The short horizon does not explain conservatism (P5) | **genuine** | L wrote 0.3–0.7× as much as S yet adapted better |
| Adapters cannot capture U (P6) | **imposed** | a covariance prior on frozen nonlinear features "cannot express" the subspace (P6 addendum 1) |
| A lifetime-written Q works, but first contact fails (P7) | **positive genuine; negative partly structural** | a metric needs data before it can act (R5 reading 1). Claim 2 is real but hand-designed |
| A learned reset gate never opens (P8b/9) | **an optimisation artefact** | vanishing gradient through the gate's parametrisation. It says nothing about whether a network can learn *when* to reset. A hand rule removes about 90% of the gap |
| Learning adds nothing to the geometry; online RFM matches (P10) | **genuine within the benchmark** | strong equivalence (−0.006). Conditional on N6/N7: where low-degree components span U, AGOP already recovers U (Zhu et al. 2026) |
| Experience-dependent rate regulation has no headroom (P11; Stage 0 oracle reset −0.002) | **genuine within the benchmark** | conditional on schedules that only move U |
| The learned writer gives a small, reliable, transferring gain (P12; T16a −0.008 to −0.009) | **genuine** | confirmed on independent worlds and unseen classes; below P1's registered size at both D |
| The writer's gain is per-task u1-strength regulation (M0, R0) | **genuine but expected** | robust at D = 4 and 16; it reproduces what reverse engineering of learned optimisers found (Maheswaranathan et al. 2021; Agarwal et al. 2020) |
| α has no headroom, so in-lifetime adaptation is closed (P12 E) | **genuine but narrow** | tests one global scalar on a frozen rule. Not evidence about in-lifetime rule improvement in general |
| No causal estimator reaches the privileged gap (reachability, P13) | **genuine statistical finding** | data-limited at 5 examples per task |
| Redesigns (auxiliary loss, capacity, supervised-only) are null (R0) | **genuine for these designs; not a ceiling** | per amendment 5 it bounds only these architectures, inputs, objectives and budgets |
| "RSI not achieved" (all phases) | **imposed** | the rule was frozen and the channel was a representation (N3, N7). The architecture could not have shown it, so the null tells us nothing about the original question |

**Net.**
- What generalises from 13 phases:
  - (a) learned corrections of fixed-form writes become gain control when per-task signal is weak;
  - (b) a meta-learner on a shared-structure family learns the structure, and a conventional estimator of that structure matches it;
  - (c) meta-gradient-trained gates on discrete decisions can fail to train.
- All three are known in the literature. Every null that bears on the original ambition comes from N2, N3, N6 and N7.

---

## 5. Q4: prerequisites for an architecture to show autonomous improvement of its learning mechanism

Synthesised from the literature (sections A–C of the literature file) and from what our phases ruled out:

| # | prerequisite | evidence | this project |
|---|---|---|---|
| P-a | **A modification space that includes the procedure**: the parameters, program or state that *implement* learning, ideally including the modifier itself | Gödel machine; SRWM (Irie 2022); Hyperagents (2026, metacognitive self-modification); DGM's stated limit (its archive logic is fixed) | **fails**: M is a representation; the rule is frozen |
| P-b | **Enough algorithm-bearing state** | GPICL: state size predicts general-purpose ICL | **fails**: D×D PSD, unit-normalised |
| P-c | **Algorithm headroom in the environment**: the optimal update rule varies across or within lifetimes, can be identified in-lifetime, and cannot be amortised offline | Raventós 2023; Wurgaft 2025; Meta Omnium; DiscoRL scaling with environment diversity | **fails**: one shared-structure family; α headroom ≈ 0 |
| P-d | **An internal evaluation signal stronger than the proposer** (a verifier gap) | Song et al. 2025 (Mind the Gap); Huang et al. 2025 (Sharpening); Moser et al. 2026 (no reliable, non-conservative gate); the Chen et al. survey (demonstrated self-improvement tracks evaluator strength) | **weak**: 5 labels per task; no evaluator of candidate rules |
| P-e | **A proposal and selection mechanism** (population, archive, accept/reject), or a self-referential learner trained to improve its own modifications | FME (Kirsch & Schmidhuber 2022); STOP; DGM (archive ablation: 50% vs 23%); Metz et al. 2021 (self-training learned optimisers, the clearest neural-level positive); TA-LPG (ES beats meta-gradients) | **absent** |
| P-f | **Long-horizon credit assignment** for changes that pay off later | PES; BMG; HGM's clade metaproductivity | **truncated**: backpropagation through one 72-task lifetime |
| P-g | **Separate measurement** of "better at the task" and "better at improving" (editor vs target; metaproductivity) | HGM; Waiting for Gödel; the ACL open problem; the Li et al. 2026 regression audit | **absent** |
| P-h | **Accumulation without destruction**: archives or libraries, and plasticity maintenance | DreamCoder; DGM; Dohare et al. 2024 (loss of plasticity); Lyle et al. 2024 | **partial**: a single decaying accumulator |
| P-i | **Bounded, sandboxed acceptance** with a reported cost of regressions | Moser 2026; Li et al. 2026; STOP (sandbox circumvention) | trivially satisfied (no acceptance step) |

**Reading.** P-a, P-c and P-d are necessary in any design. Without P-c there is nothing to improve. Without P-a there is nowhere to
put an improvement. Without P-d improvements cannot be told apart from noise. The project lacked all three from Phase 7 on. That the
gradient-only route (meta-gradients through a frozen-rule lifetime) suffices for P-e is unproven, and the RL evidence leans against
it.

---

## 6. Q5–Q6: literature position, and five unsolved research questions

### 6.1 Where the field is (details and links in the literature file)

**Learned optimisers.**
- They beat tuned baselines in-distribution and generalise moderately with 2025–26 recipes (μLO, Celo/Celo2, ELO).
- Meta-generalisation at scale is still unreliable. Celo2 reports VeLO failing beyond about 600M parameters.
- The AlgoPerf winners were hand-designed.
- Reverse engineering shows the learned rules mostly rediscover gain control: momentum, clipping, schedules.

**Meta-meta-learning and discovered algorithms.**
- Whole update rules and objectives can be discovered and can transfer far (LPG; DiscoRL, *Nature* 2025). The decisive factor is
  environment diversity and scale.
- ES finds lifetime-aware rules that meta-gradients miss.
- Deployment-time self-improvement of the rule, measured separately from knowledge, is undemonstrated outside toy settings (FME).

**Self-modifying networks.**
- Fast weights, linear attention and TTT form one family (Schlag et al. 2021; Liu et al. ICML 2026: TTT with KV binding *is* learned
  linear attention).
- That self-reference beats a single-level learner at matched state has not been shown.

**Plasticity.**
- Learned neuromodulation of Hebbian traces is trainable.
- Loss of plasticity is real, has several mechanisms, and each has cheap fixes.
- Whether meta-learned rules themselves lose plasticity over long lifetimes is open.

**Latent and test-time adaptation.**
- Transformers implement in-context *preconditioned* gradient descent (Ahn et al. 2023). That is the in-context analogue of our M.
- In-context learners learn multi-index targets with sample need that scales with rank (Oko 2024; Nishikawa 2025; Mamba, Oh et al.
  2026).
- Explicit latent bottlenecks help little (Mittal et al. 2024).

**Hyperagents and RSI.**
- System-level self-modification of LLM agents with external evaluators works on benchmarks (DGM; SICA; Hyperagents 2026).
- Whether it compounds is disputed:
  - Waiting for Gödel (2026): evolved editors are not reliably better;
  - Li et al. (2026): net-negative held-out change after collateral regressions;
  - HGM: a mismatch between metaproductivity and performance.
- There are formal limits (Moser et al. 2026; Mind the Gap; Sharpening).
- Of the 110 papers at the ICLR 2026 RSI workshop, none is about self-modifying neural networks, judging by title. The field has
  moved to LLM agents.

**Outside our previous approach.**
- Program search over algorithms with a strong proposal prior: FunSearch, AlphaEvolve, ShinkaEvolve, Lion, DiscoPOP.
- Library learning: DreamCoder.
- Open-ended task generation: POET, PAIRED, OMNI-EPIC.
- Self-trained populations of learned optimisers (Metz et al. 2021).
- Learned data valuation (DataRater).

**Gap.** Neural-level self-improvement of learning rules sits between three literatures:
- learned optimisers (gradient-trained, frozen);
- LLM-agent RSI (selection-based, frozen weights);
- in-context learning theory (algorithm emergence through diversity).

No study connects them under one controlled protocol with measured algorithm headroom.

### 6.2 Five unsolved research questions (ranked)

Scores are my judgment on a 1–5 scale. Novelty is checked against the verified literature, and "nearest work" names the closest
papers found.

**RQ1. When does a task distribution *require* learning an update rule rather than a representation?**
- *Question:* define an **algorithm-headroom** quantity: the error gap between the best in-lifetime-adaptive update rule and the
  best fixed (meta-learned) representation plus fixed learner, on test lifetimes outside the meta-training support. Characterise
  the task distributions where it is provably positive. Then measure the task diversity at which meta-learned learners switch from
  encoding a prior to implementing an adaptive rule.
- *Why:* it is the precondition for every RSI or learned-learning claim. It explains why this project (and much of the field)
  found gain control or feature reuse, and it gives the field a falsifiable target.
- *Nearest work:* Raventós 2023 and Wurgaft 2025 (the diversity transition, for in-context *predictors*); Goddard 2025; Woerner
  2026; Naim 2026; Meta Omnium. None defines or bounds the gap between rule and representation, and none studies the transition for
  *update rules*.
- *Scores:* novelty **4**, significance **5**, falsifiability **5** (a predicted sign and threshold for the gap), feasibility **5**
  (theory in linear and Gaussian settings; small CPU experiments), ICML fit **5** (theory + benchmark; it explains known nulls).
- *Risk:* a reviewer may call it a reframing of Bayes-optimality. The contribution must be the explicit gap and the transition
  prediction, verified.

**RQ2. Is selection necessary for in-lifetime self-improvement of a learning rule, and does the internal evaluation signal bound
it?**
- *Question:* on environments with positive algorithm headroom (RQ1), compare three ways a learner can improve its own rule within
  a lifetime, at matched compute:
  - (a) gradient-only self-modification (meta-gradients, self-referential weights);
  - (b) ES-trained rules;
  - (c) in-lifetime proposal plus acceptance by the learner's own prequential error, with an archive.

  Then test whether achievable improvement is bounded by a generation–verification-gap quantity defined for rules.
- *Why:* every documented self-improving learning system uses selection or an evaluator. Meta-gradients failed on lifetime
  structure, here (the gate) and in RL (TA-LPG). A controlled answer would locate neural-level RSI.
- *Nearest work:* TA-LPG; FME; STOP; DGM and HGM; Metz 2021; Moser 2026 (gate theory, LLM setting); Mind the Gap. I found no
  controlled comparison at the neural level and no verifier bound for rules.
- *Scores:* novelty **5**, significance **5**, falsifiability **4**, feasibility **3** (moderate compute; the benchmark depends on
  RQ1), ICML fit **4**.
- *Risk:* depends on RQ1. Without positive headroom, every arm is null.

**RQ3. Does self-reference pay?**
- *Question:* compare a learner that can modify its own update rule within a lifetime (an SRWM-style modifier of the modifier) with
  a single-level fast-weight or TTT learner of matched state size and meta-training data, on lifetimes outside the meta-training
  support. Use a protocol that separates **learning acceleration** from accumulated knowledge: matched-knowledge controls, plus
  editor/target swaps in the spirit of `rsi_plan.md`'s original design.
- *Why:* self-reference is the defining claim of the self-modifying-network line, and it is untested under matched controls. The
  equivalence results (Liu et al. 2026) make an artefact likely, so either answer is informative.
- *Nearest work:* SRWM (2022); ACL (TMLR 2025); bootstrapping (Irie & Schmidhuber 2023); GPICL; Liu et al. 2026.
- *Scores:* novelty **4**, significance **4**, falsifiability **5**, feasibility **3** (sequence-model training; probably GPU for
  credible scale), ICML fit **4**.
- *Risk:* if the matched controls are not ironclad, reviewers will question them. The measurement protocol is itself a
  contribution, and it reuses this project's strongest asset, its evaluation discipline.

**RQ4. Do meta-learned learning rules lose plasticity over long lifetimes, and can they learn to regulate it?**
- *Question:* run meta-learned plasticity rules, learned optimisers and in-context learners over lifetimes 10–100× longer than
  meta-training. Do they show the Dohare and Lyle failure modes? Can a rule meta-trained with explicit long-horizon credit
  assignment (PES, BMG, ES) learn to maintain its own plasticity better than hand-designed fixes (continual backprop, ReDo,
  shrink-and-perturb)?
- *Why:* it joins two active literatures, continual learning and learned rules. It tests the long-horizon behaviour that any RSI
  claim needs, and it has a clear practical stake.
- *Nearest work:* ACL (touches it); Dohare 2024; Lyle 2023 and 2024; ReDo; dynamical isometry (ICML 2026). Open for learned rules.
- *Scores:* novelty **4**, significance **4**, falsifiability **5**, feasibility **4** (small networks on CPU are enough to see
  plasticity loss), ICML fit **4**.
- *Risk:* the result may only say that learned rules need the same fixes as hand-designed ones. That is still useful.

**RQ5. A predictive theory of when meta-learned update rules learn directions rather than gains.**
- *Question:* under which per-task signal-to-noise, dimension, horizon and diversity conditions does a meta-learned update rule
  learn preconditioning (directions) instead of magnitude (gain)? Does short-horizon bias extend from learning rates to learned
  state-write rules? Does an unbiased meta-gradient (PES, BMG) change which one is learned?
- *Why:* across learned optimisers, plasticity rules and our writer, the learned part is mostly gain. A predictive theory would
  turn a repeated descriptive observation into a law, and it would tell designers when a learned rule can add more than a schedule.
- *Nearest work:* Maheswaranathan 2021; Agarwal 2020 (grafting); Wu 2018; Harrison 2022. All are descriptive; I found no
  predictive account.
- *Scores:* novelty **3**, significance **3**, falsifiability **5**, feasibility **5** (linear-Gaussian theory plus small
  experiments; our results are one data point), ICML fit **3–4** (stronger with a clean theorem).
- *Risk:* incremental unless the theory is sharp.

**Considered and not ranked:**
- Program search vs black-box rules for few-shot regression. Goldie et al. 2025 did it for RL; it would be incremental here.
- Persistent cross-task state vs in-weight plus in-context learning in non-stationary lifetimes. Narrower, and close to the
  abandoned setting.
- A metaproductivity–performance mismatch for learned optimisers (HGM transferred to neural rules). Promising, but it depends on
  RQ2's machinery.

**Ranking rationale.** RQ1 first: it is cheap, novel, and decides whether RQ2 and RQ3 can produce anything other than nulls. That
is the lesson of 13 phases of building a mechanism before measuring whether the environment rewards one. RQ2 has the highest
ceiling and depends on RQ1. RQ3 and RQ4 are independent and feasible. RQ5 is the natural home of the current results, but it is
the least novel.

---

## 7. Q7: do the existing results support a worthwhile mechanism paper?

**The candidate claim.** A small, rotation-equivariant meta-learned writer corrects the AGOP/RFM write of an accumulated input
metric. Its gain:
- is mostly per-task, label-dependent regulation of write strength along the dominant direction (R(matched_u1) = 0.83–0.91 at
  D = 4, 0.67–0.78 at D = 16, 3 seeds each);
- transfers to unseen classes and independent worlds;
- needs relevant history.

**For:**
- The causal evidence is clean and robust: interventions, label and gradient shuffles, history controls.
- The evaluation discipline is unusually strong: pre-registration, frozen hashed checkpoints, independent worlds, never-seen
  classes.
- The mechanism survives a 4× increase in dimension.

**Against (decisive):**
1. **The size is small.**
   - −0.008 to −0.009 NMSE at D = 16, which is 2.4–2.8% of the I → P range (HF).
   - The writer captures about 8% of the privileged per-task headroom.
   - It saves about 2–8% of examples (measured at D = 4).
   - The registered P1 effect size (−0.010) was missed at D = 4 and is projected to be missed at D = 16.
2. **The mechanism is the expected one.**
   - Learned rules rediscovering gain control is an established result (Maheswaranathan et al. 2021; Agarwal et al. 2020;
     Backpropamine-style gating).
   - Short-horizon bias predicts it.
   - The surprise would have been the opposite.
3. **The substrate is not learned.**
   - The channel is a hand-designed AGOP accumulation.
   - Learning added nothing to the geometry itself (Phase 10), so the paper would describe a small learned tuner of a conventional
     estimator (online RFM).
4. **The baselines a reviewer will demand are missing:**
   - an ICL Transformer over the lifetime at matched exposure (audited, not trained);
   - a generic fast-weight / Gated-DeltaNet writer;
   - a conventional per-task strength rule on label-dependent statistics (drafted, not run).

   Ahn et al. (2023) and Oko and Nishikawa (2024–25) make it likely that the in-context baseline does the geometry adaptation itself.
5. **The scope is narrow.** Synthetic multi-index regression, D ≤ 16, rank ≤ 2 in the trained worlds. The Liu et al. (2026) equivalence results invite
   the reply "a learned operator, not a learned update".

**Verdict.**
- **Not worthwhile as a stand-alone ICML mechanism paper.** Running the missing baselines would cost compute and could only confirm
  a small effect with an expected mechanism, or erase it.
- **What the results do support:**
  - (a) a short workshop or negative-results note: "learned corrections to RFM's AGOP write reduce to per-task gain control; no
    redesign recovers direction learning at 5 examples per task". Its value is the intervention methodology and the reachability
    analysis;
  - (b) one empirical data point in RQ5;
  - (c) the evaluation protocol (frozen plans, cluster bootstrap, independent worlds, headroom fractions), reusable for RQ1–RQ4.
- **The architecture should be abandoned as the research vehicle.**
  - Nothing in it needs preserving for RQ1–RQ4.
  - The reusable assets are methodological: `cpu_cap.py` and the ledgers, the paired cluster bootstrap, the pre-registration
    practice, the headroom-first discipline, and the intervention design.

---

## 8. What this retrospective does not claim

- That neural networks cannot improve their own learning mechanisms. The architecture could not have shown it.
- That 5-example tasks have an information-theoretic ceiling at what we observed. R0 bounds only those designs.
- That any of RQ1–RQ5 will succeed. The scores are judgments, and the RQ2 and RQ3 feasibility estimates have not been profiled.

Novelty checks are as of 2026-12-28 and rest on abstracts. The areas move fast; repeat the search before committing to a question.
