# Phase 12 literature review: experience-dependent regulation of the update rate (2026-12-26)

**Purpose.** Phase 12 asks whether regulating the geometry accumulation rate η using experience can add anything achievable over:
- a tuned constant rate;
- the learned count schedule from Phase 11;
- the evidence-gated recursive AGOP (R-evid), the Phase 11 C\*.

This review collects the prior work that already answers parts of that question. For each part it states what theory predicts for our setting.

**Already covered elsewhere.** RFM/AGOP background, online subspace learning, shared-subspace meta-learning, meta-learned GP priors and the Phase 11 additions (IRLS ε schedules, hypergradients, empirical Bayes, PAST/GROUSE/BOCPD) are in `rsi_phase10_literature.md` (§1–7). They are cross-referenced here, not repeated.

**Method.** One session of targeted web searches (standard mode), with every citation checked against an arXiv, DOI or publisher listing. Unless marked otherwise, only abstracts and listings were read, not full texts. Claims about a paper's contents beyond its abstract come from prior knowledge and are flagged where they matter.

**Our setting in one line.** The learner keeps an EMA accumulator over 72 tasks: Macc ← (1−η)Macc + ηG_task, where G_task is a unit-normalised, noisy per-task AGOP estimated from 5 examples. The hidden target is a rank-1–2 projector in D = 4 that may stay put, rotate, jump (hazard 1/30–1/8) or alternate between two subspaces. The evaluation is downstream GP error.

---

## 1. Adaptive forgetting, Kalman gains and volatility learning

### 1.1 Variable forgetting in RLS and tracking theory

**Variable forgetting factors.** Fortescue, Kershenbaum & Ydstie (1981) introduced variable forgetting factors for RLS-based self-tuning regulators. The forgetting factor λ_t is set so that the a-posteriori error information stays constant, so λ drops when the prediction error is large. This is the canonical "forget faster when surprised" rule: structurally the same as our R-evid and R-adapt, with RLS in place of an AGOP accumulator.

**LMS tracking.** The analysis by Widrow, McCool, Larimore & Johnson (1976) splits the excess error of an LMS filter that tracks a first-order Markov (random-walk-like) optimum into two parts:
- a gradient-noise (misadjustment) term that grows with the step size μ;
- a lag term that shrinks with μ.

That gives an interior optimal constant μ\* ∝ √(drift variance / noise variance). The system-identification survey by Ljung & Gunnarsson (1990) generalises this. How the true parameters are assumed to vary (random walk, jumps, deterministic drift) decides the optimal gain and whether it should be time-varying.

Sutton (1992b, "Gain adaptation beats least squares?") showed that an O(n) meta-learned gain (the K1/IDBD family) can approach the optimal Kalman filter's asymptotic error on a time-varying linear system. Classical RLS and LMS stay well above it.

**What this predicts for us:**
- **Gradual rotation (random-walk drift).** The Bayes-optimal gain converges to a constant: the steady-state Kalman gain. A tuned constant η is near-optimal and adaptivity has little to add.
- **Stationary environment.** The optimal gain is 1/(N+1): Kalman with zero process noise, which is exactly R-mean.
- **Stationary prior with a non-zero assumed drift.** The gain starts high and decays to a constant floor. That is the shape of R-sched, max(1/(t+1), η_min), and of the Phase 11 learned count schedule (η ≈ 0.34 at task 48). *Theory therefore says the count schedule is the Bayes-optimal gain in expectation, before seeing any data, for a drift process with constant statistics. Adaptive regulation can only add the value of the per-task evidence on top of it.*

### 1.2 Kalman views of learning rates

In the Kalman-filter account of associative learning, the learning rate is the Kalman gain. It rises with posterior uncertainty and with assumed process noise (Dayan & Kakade, NIPS 2000, which builds on Sutton's 1992 Kalman conditioning model).

**Modern ML descendants:**
- Titsias et al. (ICLR 2024) put a Kalman filter over the weights of a linear predictor (and the last layer of a deep model). They learn the transition/forgetting coefficient online by SGD on predictive loss.
- Galashov et al. (NeurIPS 2024) model parameter drift as an Ornstein–Uhlenbeck process with an online-adapted drift parameter. The result is a "soft reset" toward the initialisation.
- Duran-Martin, Sánchez-Betancourt, Shestopaloff & Murphy (BONE, TMLR 2025) unify these as three choices:
  - a measurement model;
  - an auxiliary non-stationarity variable (run length, change-point indicator, drift scale);
  - a conditional prior.

  Our Phase 11 and 12 arms map onto this directly. Count schedules are "auxiliary variable = lifetime count". BOCPD is "auxiliary variable = run length". R-evid is a heuristic posterior over a binary "changed" variable.

*Implication:* any Phase 12 controller can be written as a choice of BONE auxiliary variable plus a belief update. That is the right frame for the novelty analysis in §7.

### 1.3 Volatility learning in humans and animals

**Behrens et al. (2007).** People adjust their learning rate to the volatility of the reward environment, in a design with stable and volatile phases, close to Bayes-optimally. A hierarchical Bayesian learner tracks volatility, and anterior cingulate activity tracks the volatility estimate.

**The hierarchical Gaussian filter (Mathys et al. 2011).** It makes this tractable. Each level is a Gaussian random walk whose step size is set by the level above. Variational updates give precision-weighted prediction errors, with an effective learning rate that rises with estimated volatility.

**Piray & Daw (2021; 2024).** Their key caveat: the learning rate should rise with *volatility* (true change) but *fall* with *stochasticity* (observation noise). A learner that cannot tell them apart misattributes noise to change. Their 2024 experiments show that humans dissociate the two from observations alone, with learning rates moving in opposite directions.

Our setting has both. Per-task stochasticity varies with function family, noise level and how informative 5 examples are. Volatility varies with environment type. A surprise-driven controller that ignores this will over-forget on hard-but-stationary tasks. This is a ready-made competing explanation for any controller that fails.

### 1.4 Change-point-adaptive delta rules

**The reduced Bayesian delta rule (Nassar et al. 2010).** The learning rate is computed from two quantities per trial:
- the change-point probability (CPP);
- relative uncertainty, which plays the role of 1/run length.

Roughly, α_t = CPP_t + (1 − CPP_t)·RU_t. Given the true hazard rate, it nearly matches the full Bayesian observer.

**Other approximations:**
- Wilson, Nassar & Gold (2013; corrected 2018) approximate the full run-length posterior by a mixture of a few delta rules with different fixed rates. This is a direct precedent for the "fast versus slow learner" signal (§5).
- Liakoni, Modirshanechi, Gerstner & Brea (2021) derive the *Bayes Factor Surprise*, the ratio of the observation's probability under the prior to its probability under the current belief. In exact Bayesian filtering under a hazard model, this ratio sets the trade-off between integrating and resetting. It is the principled form of R-evid's evidence-ratio gate.

**Prediction for Phase 12.** For piecewise-stationary (abrupt) environments, the Bayes-optimal rate has the form η_t = CPP_t + (1 − CPP_t)/(k̂_t + 1), with k̂ the expected run length:
- It equals a *run-length-indexed* 1/(k+1) schedule, not a lifetime-count schedule.
- It reduces to a count schedule only when CPP stays near its prior h. That is what happens when per-task evidence cannot separate "changed" from "noisy".

Phase 11's finding that r barely varies (realised η range ≤ 0.008) is what this account expects in the low-detectability regime.

---

## 2. Step-size adaptation and learned optimisers

### 2.1 Meta-gradient step-size adaptation

- **IDBD** (Sutton 1992a) adapts one log step size per input of an LMS learner by meta-gradient. On drifting tasks it finds the optimal step sizes.
- **Autostep** (Mahmood, Sutton, Degris & Pilarski 2012) removes IDBD's sensitivity to the meta step size.
- **SMD** (Schraudolph, IDSIA-09-99, 1999) extends this to nonlinear models with curvature-vector products.
- **Hypergradient descent** (Baydin et al., ICLR 2018) adapts a global learning rate from the dot product of consecutive gradients.
- **Step-size optimisation for continual learning** (Degris, Javed, Sharifnassab, Liu & Sutton 2024) argues that RMSProp/Adam-style normalisation does not optimise the objective, while IDBD-style meta-descent does.
- **MetaOptimize** (Sharifnassab, Salehkaleybar & Sutton, ICML 2025) recasts IDBD and hypergradients as special cases of minimising a discounted sum of future losses with respect to the step sizes.

**Relevance.** These are the conventional *causal, experience-dependent* rate controllers. They adapt η from observed loss gradients, using only past data.

For our accumulator, the meta-gradient of the next task's GP evidence (or held-out error) with respect to η is cheap to compute. A hypergradient or IDBD controller on η is therefore the natural "conventional adaptive" baseline beyond R-evid and R-adapt.

Known behaviour: meta-descent adapts on the timescale of the meta step size. It tracks slow changes in the optimal rate (for example stable → volatile blocks) well, and abrupt single changes poorly. It is complementary to change-point gating.

### 2.2 Learned optimisers and meta-learned update rules

- **L2L by gradient descent** (Andrychowicz et al., NIPS 2016) uses an LSTM optimiser.
- **Meta-SGD** (Li et al. 2017) learns per-parameter learning rates. It is the closest analogue to a learned constant η.
- **VeLO** (Metz et al. 2022) is a large-scale learned optimiser (about 4000 TPU-months). Its inputs include training-progress features, so it is partly a learned count schedule.
- **VSML** (Kirsch & Schmidhuber, NeurIPS 2021) meta-learns learning algorithms in the forward dynamics of shared tiny LSTMs.

**Lessons:**
- Learned optimisers mostly gain through *schedule-like* behaviour conditioned on progress features.
- Gains over tuned baselines tend to shrink as the baseline is tuned more carefully.
- Out-of-distribution generalisation of the learned rule is the main failure mode.

Phase 11 reproduced the first lesson: the network learned a count schedule.

### 2.3 Neuromodulated plasticity

**Differentiable plasticity / backpropamine** (Miconi, Rawal, Clune & Stanley, ICLR 2019) trains, by gradient descent, a network that outputs a neuromodulatory signal M(t) gating its own Hebbian plasticity. This is architecturally the same as Q7's q_net: a learned, input-dependent gain on a fixed plasticity operator.

The paper shows that neuromodulation helps on tasks where *when to learn* depends on observed events (cue–reward pairings). It does not show it beating a well-tuned schedule on a tracking problem.

**Meta-RL** (Wang et al., Nature Neuroscience 2018) shows that a recurrent network trained by RL with frozen weights implements a learning algorithm in its activations. That learned algorithm adapts its effective learning rate to environmental volatility, reproducing Behrens et al. (2007).

**Memory-based meta-learning** (Ortega et al., DeepMind tech. report 2019) argues that meta-trained sequence models approximate Bayes-optimal sequential predictors for the training distribution of environments.

*Implication:* "a meta-trained network learns volatility-adaptive learning rates" is established in principle. Novelty must come from elsewhere (§7).

---

## 3. Online and continual meta-learning under non-stationarity

**FTML** (Finn, Rajeswaran, Kakade & Levine, ICML 2019) gives O(log T) regret for a MAML-style learner over a stream of tasks. Its comparator is a single best meta-parameter, which is *static*.

**OML** (Javed & White, NeurIPS 2019) meta-learns representations that resist interference under online updates. It concerns *what* is updated, not *how fast*.

**MOLe** (Nagabandi, Finn & Levine, ICLR 2019) is the closest precedent for recurring environments. It keeps a mixture of task-specific models under a Chinese-restaurant-process prior, chosen by EM. It can therefore *return* to an earlier model rather than re-adapt.

**MOCA** (Harrison, Sharma, Finn & Pavone, NeurIPS 2020) wraps a meta-learner in differentiable BOCPD over run length, for streams without task boundaries. It is the most direct precedent for "meta-learning + change-point posterior". The meta-learner is conditioned on the run-length belief, which matches the run-length-indexed schedule of §1.4.

**OSAKA** (Caccia et al., NeurIPS 2020) defines a continual-meta-learning scenario with abrupt shifts, out-of-distribution tasks and *revisits* to old tasks. Continual-MAML adds a loss-spike-triggered switch between fast adaptation and accumulation. That is a hand-designed experience-dependent regulator of exactly the Phase 12 kind.

**Bayesian online meta-learning** (Yap, Ritter & Barber, ICML 2021) uses Laplace and variational posteriors over meta-parameters to prevent forgetting across task sequences.

**Relevance.** MOCA plus Continual-MAML together cover:
- a change-point posterior;
- surprise-gated switching;
- revisits.

All three are within meta-learning. None of them regulate the accumulation of a *feature metric*. All regulate a predictor's parameters or its conditioning context.

---

## 4. Non-stationary representation learning and plasticity

**Loss of plasticity.**
- Dohare et al. (Nature 2024): standard deep networks gradually lose the ability to learn in long continual streams. Continual backpropagation (selective reinitialisation of low-utility units) fixes this.
- Lyle et al. (ICML 2023): the loss is tied to loss-curvature changes, not only to saturated units.
- Ash & Adams (NeurIPS 2020) introduced shrink-and-perturb.
- Lee et al. (Hare & Tortoise, ICML 2024) pair a fast network with a slow EMA network and periodically reset the fast one to the slow one. This is a fast/slow two-timescale design.

**Relevance is limited.**
- Our accumulator cannot lose plasticity in this sense: with any η > 0 the EMA forgets geometrically.
- The analogous failure is η → 0 under a 1/N schedule, which is "plasticity loss by schedule". R-mean shows it in Phase 11.
- The soft-reset view (Galashov et al. 2024) is the useful bridge: "reset Macc toward isotropy by a learned amount" is a candidate controller output alongside η.

**Subspace tracking** (Oja; PAST, Yang 1995; GROUSE, Balzano, Nowak & Recht 2010) is covered in `rsi_phase10_literature.md` §2 and §7. It is represented in Phase 11 by R-track.

The relevant theoretical point: with a forgetting factor these trackers follow random-walk subspace drift with a constant gain. That is the same trade-off as in §1.1, with the misadjustment term set by the noise in the per-task gradient outer product.

**Concept drift.** The data-stream literature (survey: Gama, Žliobaitė, Bifet, Pechenizkiy & Bouchachia, ACM CSUR 2014) sorts drifts into sudden, gradual, incremental and recurring. Its standard taxonomy of responses:
- blind adaptation (fixed forgetting/windows);
- informed adaptation (detector-triggered reset);
- model pools for recurring concepts.

Its long-standing empirical lessons:
- **Blind forgetting is hard to beat under gradual drift.**
- **Detectors win under sudden drift with high signal-to-noise.**
- **Pools win only for recurring concepts.**

---

## 5. Change-point detection

### 5.1 Classical sequential detection

- **CUSUM** (Page 1954) accumulates the log-likelihood ratio and alarms at a threshold. Lorden (1971) proved it asymptotically minimax-optimal for trading detection delay against mean time to false alarm. Moustakides (1986) proved exact optimality for i.i.d. data with known pre- and post-change laws (cited via secondary sources).
- **The Page–Hinkley test** is the CUSUM-type mean-shift detector built on Hinkley (1971) and is common in stream mining.
- **ADWIN** (Bifet & Gavaldà, SDM 2007) keeps the largest recent window with no statistically distinguishable sub-windows. It has false-positive and false-negative guarantees.
- **Subspace change.** Xie, Xie & Moustakides (Sequential Analysis 2020; arXiv 1811.03936), and the first-order-optimal Subspace-CUSUM (arXiv 1806.10760), detect a change in a low-rank covariance structure with a largest-eigenvalue Shewhart chart or a subspace-CUSUM. Jiao, Chen & Gu (IEEE JSTSP 2018) give a CUSUM control chart for subspace change.

**The governing trade-off.** At false-alarm rate 1/γ, the minimal worst-case detection delay is ≈ log γ / KL(post ∥ pre), where KL is per observation (Lorden). For us an "observation" is one task.

So **per-task detectability KL** is the single quantity that sets the headroom for any change-gated controller:
- KL = information about the old-versus-new subspace in one 5-example task, after GP fitting and AGOP noise;
- if KL ≫ 1, one task suffices and an oracle-like reset is achievable;
- if KL ≲ 0.3, detection takes ≥ 3–10 tasks. A constant η of 0.2–0.35 already forgets most of the old geometry in that time, so detection adds little.

This can be measured directly on development worlds before any controller is built. It is the most informative single pre-experiment for Phase 12.

### 5.2 Bayesian online change-point detection

- **BOCPD** (Adams & MacKay 2007) computes the exact run-length posterior by message passing, for conjugate models with a hazard function.
- **Fearnhead & Liu (JRSS B 2007)** give exact on-line multiple-changepoint filtering with particle-style resampling to linear cost.
- **Robust BOCPD** (Knoblauch, Jewson & Damoulas, NeurIPS 2018) uses β-divergence general Bayesian inference. It cuts false change-points caused by outliers and heavy tails. That matters for us because single 5-example tasks can produce outlying AGOPs.

**BOCPD and our accumulator.** BOCPD with a predictive model per run length implies a learning rate. The posterior-mean geometry is a run-length-posterior-weighted mixture of accumulators restarted at each candidate change point. That is the Bayes-optimal causal controller for abrupt environments with a known hazard, and it is cheap in our setting:
- 72 tasks;
- run-length truncation at ~30;
- the GP evidence per run length already computed by R-evid's machinery.

**It should be the conventional reference controller in Phase 12.** It is also the natural *causal* counterpart to the change-point oracle.

### 5.3 Learned detectors

Li, Fearnhead, Fryzlewicz & Wang (JRSS B 2024) train neural classifiers to detect change points. They match CUSUM in the Gaussian mean-shift case, where CUSUM is optimal, and beat it under autocorrelated or heavy-tailed noise.

**Prediction:** a learned detector gains over likelihood-ratio statistics only when the noise model is misspecified. In our setting the GP evidence ratio is close to the correct likelihood ratio, so the expected gain from learning the detector is small.

### 5.4 Restart, soft reset and recurring-concept memory

**The options:**
- **Hard restart** at detection is optimal if detection is reliable and the old and new environments share nothing.
- **Soft reset** (raise η temporarily, or shrink toward isotropy) is better when detection is uncertain.
- **Mixtures over run lengths (BOCPD)** subsume both.

**For returns to earlier environments**, no rate controller on a *single* accumulator can recover instantly. Recovering means storing past geometries and recognising the return:
- RCD (Gonçalves & de Barros, Pattern Recognition Letters 2013) keeps a pool of classifiers, each with a sample of its training data, and runs a statistical test against the pool after drift.
- MOLe's CRP mixture (§3) and the "paired learners" line do the same job.
- Recent work frames it as "recall versus relearn". Example: arXiv 2610.36585 (2026), a mixture of in-context experts over stored contexts (*abstract not verified*).

**Fast/slow disagreement as a detector.** Bach & Maloof (ICDM 2008) pair a stable long-history learner with a reactive short-window learner. The reactive one wins only after a change, so its accuracy advantage over a recent window triggers replacement of the stable learner. This is exactly the Phase 12 "fast versus slow learner disagreement" signal, with a 2008 pedigree. Wilson et al. (2013) and Hare & Tortoise (2024) are the Bayesian and deep-learning relatives.

### 5.5 Online learning theory: when adaptivity is needed at all

**Tracking the best expert.** Fixed-share (Herbster & Warmuth, Machine Learning 1998, via secondary sources) competes with the best *piecewise-constant* sequence of experts. Running a bank of EMAs with different η as experts under fixed-share gives a parameter-light adaptive-rate controller. This is the online-learning version of Wilson et al.'s mixture of delta rules.

**Adaptive regret.** Hazan & Seshadhri (ICML 2009) and Daniely, Gonen & Shalev-Shwartz (ICML 2015) give low regret on *every* interval at logarithmic overhead. They do it by running restarted copies on geometric covering intervals.

**Non-stationary stochastic optimisation.** Besbes, Gur & Zeevi (Operations Research 2015) show:
- under a variation budget V_T, regret against the dynamic comparator is sublinear if and only if V_T is sublinear;
- a *non-adaptive* restart schedule with a tuned batch length achieves the minimax rate.

**Implication:** in the minimax sense, a well-tuned *non-adaptive* schedule (our count schedule or a tuned constant) is already rate-optimal for a given drift class. Adaptivity pays only:
- instance-dependently, when the drift class varies *within* a lifetime (stable → volatile → stable); or
- when change points are detectable well inside the restart length.

This is the formal version of the Phase 12 headroom question.

---

## 6. Recursive feature machines and AGOP

**Background.** RFM and AGOP (Radhakrishnan, Beaglehole, Pandit & Belkin, Science 2024), linear RFM, deep RFM and FACT are summarised in `rsi_phase10_literature.md` §1.

**New since that review, or relevant here:**
- **Online RFM.** Zhu, Davis, Drusvyatskiy & Fazel (arXiv 2505.08277, 2025) analyse iteratively reweighted kernel machines (IRKM) for sparse functions. They state an *online RFM* variant that draws fresh samples each step and normalises the AGOP, and they conjecture that their guarantees extend to online RFM for multi-index models. Their setting is stationary, with one target function. The variant is close to our R-mean / R-sched with per-step normalisation. It is the first published online RFM we found, after the Phase 10 search (which found none).
- **Grokking via AGOP.** Mallinar, Beaglehole, Zhu, Radhakrishnan, Pandit & Belkin (ICML 2025) show sharp "emergent" transitions in RFM on modular arithmetic. Feature quality improves while train and test loss show no progress. Relevance: AGOP-based features can change discontinuously as the predictor improves. For us, per-task G_task quality may depend non-smoothly on how well the GP already fits, which is a source of state-dependent noise in G_task (a stochasticity confound, §1.3).
- **Universal steering and monitoring.** Beaglehole, Radhakrishnan, Boix-Adserà & Belkin (arXiv 2502.03708, 2025; reported in Science 2026 by the UCSD press release, not verified) use RFM to extract concept directions from LLM activations. This application shows AGOP's reach but has no bearing on non-stationarity.
- **Non-stationary RFM/AGOP.** None found. Searches for drift, forgetting, change points or continual learning combined with RFM or AGOP returned only stationary online RFM (above) and RLS-with-forgetting over random Fourier features (arXiv 2601.22200, which uses no AGOP).

**Gap statement.** Regulated accumulation of AGOP across a non-stationary task stream (forgetting, change gating, recurrence memory) appears unpublished. This is a gap in the *substrate*: the regulation mechanisms themselves (§1, §5) are standard.

---

## 7. Synthesis for the Phase 12 questions

Notation:
- **KL₁:** per-task detectability of a change (§5.1).
- **σ_G:** per-task noise in G_task.
- **h:** hazard rate.
- **q:** rotation rate for gradual drift.

### Q1. Is there achievable headroom for adaptive regulation over tuned constant and count schedules?

**Closest prior.** Tracking theory (Widrow et al. 1976; Ljung & Gunnarsson 1990), Besbes et al. (2015), Nassar et al. (2010), and BOCPD.

**Predictions by environment:**
- **Stationary.** The optimum is 1/(N+1). Any η floor costs misadjustment ∝ η·σ_G². The learned count schedule's high floor (0.34) should *cost* something here relative to R-mean. Phase 11's stationary block measures this.
- **Gradual rotation.** The optimum is a constant η\* ∝ √(q/σ_G²). Adaptive headroom ≈ 0, apart from the initial transient, which a count schedule already captures.
- **Abrupt, known h.** The ex-ante optimal schedule as a function of lifetime count is a decaying curve with a floor near the stationary value of the BOCPD expected gain. Adaptive headroom = the value of information in per-task evidence. It grows with KL₁ and shrinks as h → 0 or h → 1.
- **Upper bound from an oracle that knows the change points.** The schedule η = 1/(k+1), with k = tasks since the last change, gives the abrupt-case ceiling analytically. The *achievable* fraction of that ceiling is roughly the fraction of changes detected within 1–2 tasks at a tolerable false-alarm rate. That fraction is set by KL₁.
- **Two separate gaps.** The **environment-level oracle** (best constant or schedule per environment type) and the **dynamic oracle** (change-point-indexed schedule) separate selection headroom from within-lifetime regulation headroom. The first can be captured by a slow, volatility-level estimator (HGF-like). Only the second needs change detection.

**Competing explanations for small headroom:**
- **(a) Low KL₁.** Five examples per task and a noisy AGOP mean changes cannot be detected quickly.
- **(b) GP insensitivity.** The downstream GP error is insensitive to moderate metric error, which compresses all differences. Phase 11's ±0.02 band on a 0.43 scale suggests this.
- **(c) Short volatile phases.** In our streams they hold only 1–3 changes, so volatility cannot be estimated within a lifetime.
- **(d) Stochasticity confound.** Variation in task difficulty masquerades as change (Piray & Daw).

Each can be tested separately:
- (a): measure KL₁.
- (b): compare metric error (a subspace-angle error) with GP error.
- (c): vary phase length.
- (d): add a noise-level-matched stationary control.

### Q2. Which evidence signals detect change?

**Closest prior.**
- **Predictive surprise:** Bayes Factor Surprise (Liakoni et al. 2021); the GP evidence ratio, which is what R-evid already uses.
- **Recent errors:** Page–Hinkley, CUSUM, ADWIN.
- **Geometry disagreement:** subspace-CUSUM and largest-eigenvalue charts (Xie, Xie & Moustakides 2020); our R-adapt.
- **Fast/slow disagreement:** paired learners (Bach & Maloof 2008); mixtures of delta rules (Wilson et al. 2013).

**Prediction.** All four signals are functions of the same 5 examples per task. Under a correct model, the log-likelihood ratio between "old geometry" and "fresh or isotropic geometry" is the sufficient statistic (Neyman–Pearson, Lorden). The GP log-evidence ratio already approximates it. So:
- the evidence ratio, or a run-length posterior built from it, should dominate in ROC terms (detection delay against false alarms);
- geometry disagreement should be weaker, because it discards the label-noise model;
- fast/slow disagreement ≈ a smoothed CUSUM and should help mainly under gradual drift;
- combining signals helps only through misspecification (robustness, Knoblauch et al. 2018; learned detectors, Li et al. 2024).

**Concrete check.** Compute each signal's ROC for "change in the last task" on development worlds, then convert to a detection delay at false-alarm rate h.

### Q3. Causal controllers against count schedules and conventional estimators

**Closest prior.**
- **Bayes-structured controllers:** BOCPD-gated accumulation (Adams & MacKay; MOCA); the reduced Bayesian delta rule (Nassar et al.).
- **Meta-gradient η:** IDBD, Autostep, hypergradient, MetaOptimize.
- **Rate banks:** fixed-share over EMAs with different rates (Herbster & Warmuth; Wilson et al.); adaptive-regret covering (Hazan & Seshadhri).
- **Learned Kalman drift:** Titsias et al. 2024; Galashov et al. 2024.

**Prediction.** At equal information, a well-specified BOCPD or Nassar-type controller should be within noise of the best achievable causal controller. A lifetime-learned controller (backpropamine- or meta-RL-style) should at best *match* it on the training distribution of environments (Ortega et al. 2019), and do worse off-distribution.

Recommended conventional arms for Phase 12, beyond the Phase 11 set:
1. BOCPD-mixture accumulation;
2. reduced-Bayesian η (CPP plus run length);
3. fixed-share over a bank of 4–6 constant-η accumulators;
4. hypergradient-on-η.

All are cheap: about K× the cost of one accumulator, K ≤ 30.

### Q4. Environments whose volatility changes (stable → volatile → stable; recurring)

**Closest prior.** Behrens et al. (2007), whose design is exactly this, and the HGF (Mathys et al. 2011). For the stochasticity confound, Piray & Daw. For adaptive regret on switching drift classes, Hazan & Seshadhri and Daniely et al.

**Prediction.** This is the regime where a single constant or count schedule is provably suboptimal: the optimal floor differs between phases, and adaptive regret beats any fixed rate. The size of the gain depends on phase length relative to the number of changes needed to estimate volatility.

With 72 tasks and h ≤ 1/8, a 24-task volatile phase has an expected 3 changes. A volatility estimator will be slow and noisy, so the gain may be small, although it is a genuine gain. Lengthening lifetimes, or raising the volatile-phase hazard to around 1/4, should increase it. That dose–response is a falsifiable prediction.

A count schedule cannot express "low rate again after the volatile phase". A run-length or volatility-indexed controller can. So the *stable-after-volatile* phase is the most diagnostic window.

### Q5. Recovery: at the change, after evidence, and on return

**Closest prior.** Detection-delay theory (Lorden), soft versus hard reset (Galashov et al.; Ash & Adams), and recurring-concept pools (RCD; MOLe; OSAKA).

**Predictions:**
- **At the instant of change** (task 0 after it), no causal controller can beat the pre-change rate. Recovery there depends only on the floor η. Any advantage comes from schedules with a higher floor, which costs stationary performance.
- **After evidence** (tasks 1–3), adaptive controllers can gain by roughly a factor set by KL₁. This is the only window where experience-dependent regulation of a single accumulator can show an advantage.
- **On return** to a previously seen environment, a single-accumulator rate controller has *no* mechanism to recover faster than for a novel change. Any return advantage requires stored geometries plus recognition (a model pool).

  Prediction: **zero return-specific advantage for every η-controller, including the network**, unless memory is added. Adding memory is a "new architecture" under the user's rules.

### Novelty analysis (candid)

**Well-known; would not be new:**
- Learning rates should rise after surprising evidence and fall with noise: Fortescue 1981, Nassar 2010, Piray & Daw 2021.
- Count schedules decaying to a floor are Bayes-optimal ex ante for constant-hazard drift: Kalman and tracking theory.
- Meta-trained networks can learn volatility-adaptive learning rates: Wang et al. 2018, Ortega et al. 2019.
- Fast/slow disagreement detects drift: Bach & Maloof 2008.
- Recurring environments need memory: RCD 2013, MOLe 2019.
- Non-adaptive schedules are minimax rate-optimal for a fixed drift class: Besbes et al. 2015.

A Phase 12 result in any of these directions *confirms* known theory in a new substrate.

**Would be new, in increasing order of strength:**
1. **Substrate.** A characterisation of regulated AGOP/RFM metric accumulation under non-stationarity, with measured KL₁, headroom ceilings and an empirical match to the tracking-theory predictions. No prior work was found on this. It is a modest but clean contribution, *and it holds whatever the sign of the result*.
2. **Learned controller against Bayes.** A lifetime-learned, frozen controller that matches a BOCPD or reduced-Bayesian controller *without* being given the hazard model, and transfers to unseen volatility regimes. Matching is expected on-distribution (Ortega et al.). Transfer off-distribution would be the notable part.
3. **Beating Bayes.** A learned controller that *beats* a well-specified BOCPD or fixed-share controller at equal information on held-out confirmation worlds. Theory says this is impossible under a correctly specified model. It could only happen through model misspecification (non-Gaussian AGOP noise, varying task difficulty), and the paper would have to identify which misspecification it exploits. A claim of this kind would need very strong controls.

**Not a contribution:** beating only R-mean or a constant η in volatility-switching streams. That is predicted by every source above.

**Bottom line.** The literature predicts small achievable headroom when per-task detectability is low. It predicts real but modest headroom in volatility-switching streams. It predicts none on returns without memory. The highest-value first experiments are therefore measurements, not controllers:
- KL₁ and signal ROCs;
- the two oracle ceilings (environment-level and change-point-indexed);
- the metric-error-to-GP-error compression.

---

## References

(Checked against the listing named. "Abstract only" applies unless noted. Items in `rsi_phase10_literature.md` are not repeated except where used above.)

**Adaptive forgetting, Kalman, volatility**
- Fortescue, T. R., Kershenbaum, L. S., & Ydstie, B. E. (1981). Implementation of self-tuning regulators with variable forgetting factors. *Automatica* 17(6), 831–835. https://doi.org/10.1016/0005-1098(81)90070-4 (listing only, no abstract seen)
- Widrow, B., McCool, J. M., Larimore, M. G., & Johnson, C. R. (1976). Stationary and nonstationary learning characteristics of the LMS adaptive filter. *Proc. IEEE* 64(8), 1151–1162. https://doi.org/10.1109/PROC.1976.10286 (DOI from memory; the listing confirmed volume and pages)
- Ljung, L., & Gunnarsson, S. (1990). Adaptation and tracking in system identification—a survey. *Automatica* 26(1), 7–21. https://doi.org/10.1016/0005-1098(90)90154-A
- Sutton, R. S. (1992b). Gain adaptation beats least squares? *Proc. 7th Yale Workshop on Adaptive and Learning Systems*, 161–166. https://papersdb.cs.ualberta.ca/~papersdb/view_publication.php?pub_id=494
- Dayan, P., & Kakade, S. (2000). Explaining away in weight space. *NIPS 13*. https://proceedings.neurips.cc/paper/2000/hash/eb1e78328c46506b46a4ac4a1e378b91-Abstract.html
- Behrens, T. E. J., Woolrich, M. W., Walton, M. E., & Rushworth, M. F. S. (2007). Learning the value of information in an uncertain world. *Nature Neuroscience* 10(9), 1214–1221. https://doi.org/10.1038/nn1954
- Mathys, C., Daunizeau, J., Friston, K. J., & Stephan, K. E. (2011). A Bayesian foundation for individual learning under uncertainty. *Frontiers in Human Neuroscience* 5:39. https://doi.org/10.3389/fnhum.2011.00039
- Piray, P., & Daw, N. D. (2021). A model for learning based on the joint estimation of stochasticity and volatility. *Nature Communications* 12:6587. https://doi.org/10.1038/s41467-021-26731-9
- Piray, P., & Daw, N. D. (2024). Computational processes of simultaneous learning of stochasticity and volatility in humans. *Nature Communications* 15:9073. https://doi.org/10.1038/s41467-024-53459-z
- Nassar, M. R., Wilson, R. C., Heasly, B., & Gold, J. I. (2010). An approximately Bayesian delta-rule model explains the dynamics of belief updating in a changing environment. *J. Neuroscience* 30(37), 12366–12378. https://doi.org/10.1523/JNEUROSCI.0822-10.2010
- Wilson, R. C., Nassar, M. R., & Gold, J. I. (2013). A mixture of delta-rules approximation to Bayesian inference in change-point problems. *PLoS Comput. Biol.* 9(7):e1003150 (correction 2018). https://doi.org/10.1371/journal.pcbi.1003150
- Liakoni, V., Modirshanechi, A., Gerstner, W., & Brea, J. (2021). Learning in volatile environments with the Bayes factor surprise. *Neural Computation* 33(2), 269–340. https://doi.org/10.1162/neco_a_01352 ; arXiv 1907.02936
- Titsias, M. K., Galashov, A., Rannen-Triki, A., Pascanu, R., Teh, Y. W., & Bornschein, J. (2024). Kalman filter for online classification of non-stationary data. *ICLR 2024*. https://arxiv.org/abs/2306.08448
- Galashov, A., Titsias, M. K., György, A., Lyle, C., Pascanu, R., Teh, Y. W., & Sahani, M. (2024). Non-stationary learning of neural networks with automatic soft parameter reset. *NeurIPS 2024*. https://arxiv.org/abs/2411.04034
- Duran-Martin, G., Sánchez-Betancourt, L., Shestopaloff, A. Y., & Murphy, K. (2025). A unifying framework for generalised Bayesian online learning in non-stationary environments (BONE). *TMLR*. https://arxiv.org/abs/2411.10153

**Step sizes, learned optimisers, plasticity**
- Sutton, R. S. (1992a). Adapting bias by gradient descent: an incremental version of delta-bar-delta. *AAAI 1992*. https://mlanthology.org/aaai/1992/sutton1992aaai-adapting
- Mahmood, A. R., Sutton, R. S., Degris, T., & Pilarski, P. M. (2012). Tuning-free step-size adaptation. *ICASSP 2012*, 2121–2124. https://doi.org/10.1109/ICASSP.2012.6288330
- Schraudolph, N. N. (1999). Local gain adaptation in stochastic gradient descent. Tech. Rep. IDSIA-09-99 (venue of a conference version not confirmed; often cited as ICANN 1999). https://typeset.io/pdf/local-gain-adaptation-in-stochastic-gradient-descent-3en7hdu2p9.pdf
- Baydin, A. G., Cornish, R., Martínez Rubio, D., Schmidt, M., & Wood, F. (2018). Online learning rate adaptation with hypergradient descent. *ICLR 2018*. https://arxiv.org/abs/1703.04782
- Degris, T., Javed, K., Sharifnassab, A., Liu, Y., & Sutton, R. S. (2024). Step-size optimization for continual learning. arXiv 2401.17401. https://arxiv.org/abs/2401.17401
- Sharifnassab, A., Salehkaleybar, S., & Sutton, R. S. (2025). MetaOptimize: a framework for optimizing step sizes and other meta-parameters. *ICML 2025*. https://arxiv.org/abs/2402.02342
- Andrychowicz, M., et al. (2016). Learning to learn by gradient descent by gradient descent. *NIPS 2016*. https://arxiv.org/abs/1606.04474
- Li, Z., Zhou, F., Chen, F., & Li, H. (2017). Meta-SGD: learning to learn quickly for few-shot learning. arXiv 1707.09835. https://arxiv.org/abs/1707.09835
- Metz, L., et al. (2022). VeLO: training versatile learned optimizers by scaling up. arXiv 2211.09760. https://arxiv.org/abs/2211.09760
- Kirsch, L., & Schmidhuber, J. (2021). Meta learning backpropagation and improving it. *NeurIPS 2021*. https://arxiv.org/abs/2012.14905
- Miconi, T., Rawal, A., Clune, J., & Stanley, K. O. (2019). Backpropamine: training self-modifying neural networks with differentiable neuromodulated plasticity. *ICLR 2019*. https://arxiv.org/abs/2002.10585
- Wang, J. X., Kurth-Nelson, Z., et al. (2018). Prefrontal cortex as a meta-reinforcement learning system. *Nature Neuroscience* 21, 860–868. https://doi.org/10.1038/s41593-018-0147-8 (page numbers from memory)
- Ortega, P. A., Wang, J. X., Rowland, M., Genewein, T., Kurth-Nelson, Z., et al. (2019). Meta-learning of sequential strategies. DeepMind tech. report, arXiv 1905.03030. https://arxiv.org/abs/1905.03030

**Online/continual meta-learning**
- Finn, C., Rajeswaran, A., Kakade, S., & Levine, S. (2019). Online meta-learning. *ICML 2019*, PMLR 97:1920–1930. https://arxiv.org/abs/1902.08438
- Javed, K., & White, M. (2019). Meta-learning representations for continual learning. *NeurIPS 2019*. https://arxiv.org/abs/1905.12588
- Nagabandi, A., Finn, C., & Levine, S. (2019). Deep online learning via meta-learning: continual adaptation for model-based RL. *ICLR 2019*. https://arxiv.org/abs/1812.07671
- Harrison, J., Sharma, A., Finn, C., & Pavone, M. (2020). Continuous meta-learning without tasks (MOCA). *NeurIPS 2020*. https://arxiv.org/abs/1912.08866
- Caccia, M., et al. (2020). Online fast adaptation and knowledge accumulation (OSAKA): a new approach to continual learning. *NeurIPS 2020*. https://arxiv.org/abs/2003.05856
- Yap, P., Ritter, H., & Barber, D. (2021). Addressing catastrophic forgetting in few-shot problems (Bayesian online meta-learning). *ICML 2021*, PMLR 139. https://arxiv.org/abs/2005.00146

**Plasticity, drift and subspace tracking**
- Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). Loss of plasticity in deep continual learning. *Nature* 632, 768–774. https://doi.org/10.1038/s41586-024-07711-7
- Lyle, C., Zheng, Z., Nikishin, E., Avila Pires, B., Pascanu, R., & Dabney, W. (2023). Understanding plasticity in neural networks. *ICML 2023*, PMLR 202. https://arxiv.org/abs/2303.01486
- Ash, J. T., & Adams, R. P. (2020). On warm-starting neural network training. *NeurIPS 2020*. https://arxiv.org/abs/1910.08475
- Lee, H., Cho, H., Kim, H., Kim, D., Min, D., Choo, J., & Lyle, C. (2024). Slow and steady wins the race: maintaining plasticity with Hare and Tortoise networks. *ICML 2024*, PMLR 235. https://arxiv.org/abs/2406.02596
- Yang, B. (1995). Projection approximation subspace tracking. *IEEE Trans. Signal Processing* 43(1), 95–107. https://doi.org/10.1109/78.365290
- Balzano, L., Nowak, R., & Recht, B. (2010). Online identification and tracking of subspaces from highly incomplete information (GROUSE). arXiv 1006.4046. https://arxiv.org/abs/1006.4046
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys* 46(4):44. https://doi.org/10.1145/2523813

**Change-point detection and adaptive online learning**
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika* 41, 100–115. https://doi.org/10.1093/biomet/41.1-2.100 (DOI from memory)
- Lorden, G. (1971). Procedures for reacting to a change in distribution. *Ann. Math. Statist.* 42, 1897–1908. https://doi.org/10.1214/aoms/1177693055 (DOI from memory)
- Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika* 58(3), 509–523. https://doi.org/10.1093/biomet/58.3.509
- Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. *SDM 2007*, 443–448. https://doi.org/10.1137/1.9781611972771.42
- Adams, R. P., & MacKay, D. J. C. (2007). Bayesian online changepoint detection. arXiv 0710.3742. https://arxiv.org/abs/0710.3742
- Fearnhead, P., & Liu, Z. (2007). On-line inference for multiple changepoint problems. *JRSS B* 69(4), 589–605. https://doi.org/10.1111/j.1467-9868.2007.00601.x
- Knoblauch, J., Jewson, J., & Damoulas, T. (2018). Doubly robust Bayesian inference for non-stationary streaming data with β-divergences. *NeurIPS 2018*. https://arxiv.org/abs/1806.02261
- Xie, L., Xie, Y., & Moustakides, G. V. (2020). Sequential subspace change point detection. *Sequential Analysis* 39(3), 307–335. https://arxiv.org/abs/1811.03936 ; see also first-order optimal Subspace-CUSUM, https://arxiv.org/abs/1806.10760
- Jiao, Y., Chen, Y., & Gu, Y. (2018). Subspace change-point detection: a new model and solution. *IEEE J. Sel. Topics Signal Process.* https://doi.org/10.1109/JSTSP.2018.2873147
- Li, J., Fearnhead, P., Fryzlewicz, P., & Wang, T. (2024). Automatic change-point detection in time series via deep learning. *JRSS B* 86(2), 273–285. https://doi.org/10.1093/jrsssb/qkae004 ; arXiv 2211.03860
- Bach, S. H., & Maloof, M. A. (2008). Paired learners for concept drift. *ICDM 2008*, 23–32. https://people.cs.georgetown.edu/~maloof/pubs/icdm08.php
- Gonçalves Jr., P. M., & de Barros, R. S. M. (2013). RCD: a recurring concept drift framework. *Pattern Recognition Letters* 34, 1018–1025. (unverified URL; bibliographic details from secondary listings)
- Authors not verified (2026). Recall or relearn? A mixture of in-context experts for recurring concept drift. arXiv 2610.36585. https://arxiv.org/abs/2610.36585 (authors and abstract not verified)
- Herbster, M., & Warmuth, M. K. (1998). Tracking the best expert. *Machine Learning* 32(2), 151–178. (verified via secondary citations only)
- Hazan, E., & Seshadhri, C. (2009). Efficient learning algorithms for changing environments. *ICML 2009*. https://icml.cc/imls/conferences/2009/papers/75.pdf
- Daniely, A., Gonen, A., & Shalev-Shwartz, S. (2015). Strongly adaptive online learning. *ICML 2015*. https://arxiv.org/abs/1502.07073
- Besbes, O., Gur, Y., & Zeevi, A. (2015). Non-stationary stochastic optimization. *Operations Research* 63(5), 1227–1244. https://arxiv.org/abs/1307.5449

**RFM / AGOP (new to this review)**
- Radhakrishnan, A., Beaglehole, D., Pandit, P., & Belkin, M. (2024). Mechanism for feature learning in neural networks and backpropagation-free machine learning models. *Science* 383, 1461–1467. https://doi.org/10.1126/science.adi5639
- Zhu, L., Davis, D., Drusvyatskiy, D., & Fazel, M. (2025). Iteratively reweighted kernel machines efficiently learn sparse functions. arXiv 2505.08277. https://arxiv.org/abs/2505.08277
- Mallinar, N., Beaglehole, D., Zhu, L., Radhakrishnan, A., Pandit, P., & Belkin, M. (2025). Emergence in non-neural models: grokking modular arithmetic via average gradient outer product. *ICML 2025*, PMLR 267. https://arxiv.org/abs/2407.20199
- Beaglehole, D., Radhakrishnan, A., Boix-Adserà, E., & Belkin, M. (2025). Toward universal steering and monitoring of AI models. arXiv 2502.03708 (Science 2026 per UCSD press release, not verified). https://arxiv.org/abs/2502.03708
