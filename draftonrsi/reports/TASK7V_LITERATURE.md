# Task 7V literature review: training-free statistical verification of candidate modifications

**Purpose:** literature for a verifier that does three things:
- chooses among about 8 candidate weight modifications using **paired** measurements on few labelled instances (4–40 per decision);
- eliminates candidates sequentially;
- accepts only with **controlled erroneous acceptance**, across a lifetime of decisions and changing model versions.

**Verification status:** two research agents checked every entry against primary sources (publisher, PMLR or JMLR, arXiv, DOI) on 2026-12-30. Corrections to commonly recalled details are marked **[corr]**. Facts that could not be confirmed from a primary page are marked **UNVERIFIED**. Statements of results are paraphrases, not quotations.

## 1. Best-arm identification (BAI) and elimination

| work | setting | key result | relevance |
|---|---|---|---|
| Even-Dar, Mannor, Mansour. *PAC Bounds for Multi-armed Bandit and Markov Decision Processes*, COLT 2002 [corr: the COLT title differs from the JMLR title]; *Action Elimination and Stopping Conditions for the Multi-Armed Bandit and Reinforcement Learning Problems*, JMLR 7:1079–1105, 2006 | fixed confidence, (ε, δ)-PAC, bounded rewards | Successive elimination: about Σᵢ Δᵢ⁻² log(n Δᵢ⁻²) samples. Median elimination: an ε-optimal arm in O((n/ε²) log(1/δ)), matching a lower bound up to constants (which are large) | the basic elimination rule we use |
| Maron & Moore. *Hoeffding Races*, NIPS 1993; *The Racing Algorithm: Model Selection for Lazy Learners*, AI Review 11:193–225, 1997 | model selection on **shared** test points | candidates evaluated in parallel on the same points; one is dropped when its Hoeffding interval is dominated by the best | the closest historical template: paired, shared evaluation instances |
| Audibert, Bubeck, Munos. *Best Arm Identification in Multi-Armed Bandits*, COLT 2010 | fixed budget, rewards in [0,1] | Successive Rejects (parameter-free): error ≤ (K(K−1)/2) exp(−(n−K)/(loḡK · H₂)). The exact loḡK definition is UNVERIFIED (from a secondary restatement) | ranking under a hard budget |
| Carpentier & Locatelli. *Tight (Lower) Bounds for the Fixed Budget Best Arm Identification Bandit Problem*, COLT 2016 | fixed budget | the log K factor is unavoidable without prior knowledge of the problem's complexity | limits what any ranking can do at small budgets |
| Kalyanakrishnan, Tewari, Auer, Stone. *PAC Subset Selection in Stochastic Multi-armed Bandits* (LUCB), ICML 2012 | fixed confidence | sample the empirical best and its strongest challenger; stop when the best's lower bound exceeds the challenger's upper bound; expected sample complexity O(H log(H/δ)) | a stopping rule for "is the leader truly best" |
| Kaufmann & Kalyanakrishnan. *Information Complexity in Bandit Subset Selection*, COLT 2013 | fixed confidence | KL-divergence confidence bounds inside LUCB; much tighter for Bernoulli rewards | exact-match (0/1) outcomes |
| Karnin, Koren, Somekh. *Almost Optimal Exploration in Multi-Armed Bandits*, ICML 2013 | fixed budget (Sequential Halving); fixed confidence (Exponential-Gap Elimination) | both within a doubly-logarithmic factor of optimal | halving schedule for our looks |
| Jamieson, Malloy, Nowak, Bubeck. *lil' UCB*, COLT 2014 | fixed confidence, sub-Gaussian | about H₁ log(1/δ) + Σ Δ⁻² log log Δ⁻² samples; the log log term is necessary (LIL) | asymptotic; constants matter at our n |
| Kaufmann, Cappé, Garivier. *On the Complexity of Best-Arm Identification in Multi-Armed Bandit Models*, JMLR 17, 2016 | both regimes | general lower bound. For two Gaussian arms with equal variances, uniform (equal) sampling is optimal. For Bernoulli arms, fixed budget is strictly easier than fixed confidence | supports evaluating every candidate on the **same** instances |
| Garivier & Kaufmann. *Optimal Best Arm Identification with Fixed Confidence* (Track-and-Stop), COLT 2016 | fixed confidence, exponential families | δ-PAC for every δ through a GLR (Chernoff) stopping rule; sample-optimal only as δ → 0 | asymptotic; not usable at n ≤ 40 |
| Jamieson & Talwalkar. *Non-stochastic Best Arm Identification and Hyperparameter Optimization*, AISTATS 2016; Li et al. *Hyperband*, JMLR 18, 2018 | arms whose losses converge, oblivious adversary | Successive Halving finds the best arm under a deterministic budget condition (no δ). Hyperband hedges the trade-off between number of configurations and budget per configuration | evaluating learning-mechanism candidates on **short lifetime segments first** (§5 of the design) |
| Russo. *Simple Bayesian Algorithms for Best-Arm Identification*, COLT 2016; Operations Research 68(6), 2020 | Bayesian, exponential family | top-two sampling rules: the posterior probability of error decays at the optimal rate among β-constrained rules. **No frequentist stopping guarantee** in this paper | ordering and allocation heuristic only |
| Saad, Blanchard, Verzelen. *Covariance Adaptive Best Arm Identification*, NeurIPS 2023 | fixed confidence, **arms sampled jointly on the same draw** and possibly dependent | sample complexity driven by the variance of **paired differences**; large gains over independent arms | the exact structure of our checks (every candidate on the same instances) |

## 2. Sequential testing

| work | key result | relevance |
|---|---|---|
| Wald. *Sequential Tests of Statistical Hypotheses*, Ann. Math. Stat. 16(2), 1945; Wald & Wolfowitz. *Optimum Character of the Sequential Probability Ratio Test*, Ann. Math. Stat. 19(3), 1948 | SPRT thresholds (approximate because of overshoot). For simple-versus-simple i.i.d. hypotheses, the SPRT minimises expected sample size under both hypotheses among tests with the same error rates | optimal for simple hypotheses. Our hypotheses are composite (paired-mean ≤ margin), so we use its supermartingale generalisation (betting) |
| Johari, Koomen, Pekelis, Walsh. *Always Valid Inference: Continuous Monitoring of A/B Tests*, Operations Research 70(3), 2022 [corr: the arXiv 1512.04922 title and author list differ] | always-valid p-values and intervals from mixture SPRTs, valid at any data-dependent stopping time; deployed at scale | the applied template for continuously monitored paired comparisons |
| Pocock, Biometrika 1977; O'Brien & Fleming, Biometrics 1979; Lan & DeMets, Biometrika 1983 | group-sequential boundaries for K planned looks; the α-spending function lets looks be unplanned | a few planned looks (4, 8, 16, 36) can be tighter than fully anytime-valid bounds |
| Berger. *Multiparameter Hypothesis Testing and Acceptance Sampling*, Technometrics 24(4), 1982 (end page UNVERIFIED; theorem confirmed through secondary sources) | intersection–union test: H₀ = ∪ᵢ H₀ᵢ, reject only if every component rejects. If each component is level α, the IUT is level α **with no multiplicity correction** (often conservative) | lets us require efficiency gain **and** correctness non-inferiority **and** retention non-inferiority without splitting α |
| Thomas, Theocharous, Ghavamzadeh. *High Confidence Policy Improvement*, ICML 2015; Thomas, da Silva, Barto, Giguere, Brun, Brunskill. *Preventing Undesirable Behavior of Intelligent Machines*, Science 366, 2019 [corr: last author Brunskill] | candidate selection on one data split; exactly one candidate tested on a separate safety split; returned policy satisfies Pr(ρ(π) < ρ₋) ≤ δ. The concentration-inequality version is "safe"; the t and bootstrap versions are explicitly "**semi-safe**". Seldonian algorithms return "No Solution Found" when no candidate passes | the template for verifying **learning-mechanism** modifications; the safe / semi-safe distinction we adopt |

## 3. Confidence sequences, anytime validity and e-values

| work | key result | relevance |
|---|---|---|
| Darling & Robbins. *Confidence Sequences for Mean, Variance, and Median*, PNAS 58(1), 1967 | origin of confidence sequences: intervals valid at all n at once with probability ≥ 1 − α. Mean case for normal data; exact theorem UNVERIFIED (PNAS page not accessible) | historical basis |
| Howard, Ramdas, McAuliffe, Sekhon. *Time-uniform Chernoff bounds via nonnegative supermartingales*, Probability Surveys 17, 2020; *Time-uniform, nonparametric, nonasymptotic confidence sequences*, Ann. Statist. 49(2), 2021 | time-uniform versions of Hoeffding, Bernstein, Freedman and empirical-Bernstein bounds; confidence sequences valid under optional stopping | anytime-valid acceptance |
| **Waudby-Smith & Ramdas. *Estimating Means of Bounded Random Variables by Betting*, JRSS-B 86(1):1–27, 2024** (online 2023; arXiv 2020) | intervals and confidence sequences for [0,1]-bounded means from nonnegative capital (betting) processes. **Valid for any predictable betting strategy** (the strategy affects only width). Variance-adaptive; much tighter than Hoeffding or empirical-Bernstein at small n | **the acceptance test implemented in our diagnostics** |
| Ramdas, Grünwald, Vovk, Shafer. *Game-Theoretic Statistics and Safe Anytime-Valid Inference*, Statistical Science 38(4), 2023 | survey: e-processes and test martingales are valid at arbitrary stopping times via Ville's inequality | framework |
| Vovk & Wang. *E-values: Calibration, Combination and Applications*, Ann. Statist. 49(3), 2021 | e-values combine by averaging under arbitrary dependence, and by product when sequential or independent | combining evidence across checks and decisions |
| Foster & Stine. *α-investing*, JRSS-B 70(2), 2008 [corr: controls **mFDR**, not FDR] | an α-wealth budget over an open-ended stream of tests | lifetime error budgeting |
| Javanmard & Montanari. *Online Rules for Control of False Discovery Rate and False Discovery Exceedance* (LORD), Ann. Statist. 46(2), 2018 [corr: FDR proof assumes **independent** null p-values; arbitrary dependence costs about a log factor] | online FDR/FDX control | lifetime control of the *fraction* of bad acceptances |
| Xu & Ramdas. *Online Multiple Testing with E-values* (e-LOND), AISTATS 2024 | online FDR under **arbitrary, unknown dependence** | the defensible choice when later candidates depend on earlier acceptances |
| Xu, Wang, Ramdas. *Post-selection Inference for E-value Based Confidence Intervals* (e-BY), Electron. J. Statist. 18, 2024 | false-coverage-rate control for intervals reported only for **selected** parameters, under arbitrary selection | valid reporting of the winner's effect size |
| Dwork, Feldman, Hardt, Pitassi, Reingold, Roth. *The Reusable Holdout*, Science 349, 2015 | naive adaptive reuse of a holdout loses validity; Thresholdout permits roughly quadratically many adaptive queries in the holdout size | update-validation data are finite: fresh data per decision, or a query budget |
| Angelopoulos, Bates, Fannjiang, Jordan, Zrnic. *Prediction-Powered Inference*, Science 382, 2023; Angelopoulos, Duchi, Zrnic. *PPI++*, arXiv 2023 | many predictions plus a few gold labels give valid intervals for any predictor (PPI++ is never asymptotically worse than labelled-only inference) | a label-free surrogate on the unlabelled deployment queries could tighten acceptance validly (tested here: §A4 of the diagnostics) |
| Kilian, Cortinovis, Caron. *Anytime-valid, Bayes-assisted, Prediction-Powered Inference*, NeurIPS 2025 | time-uniform PPI; a prior on prediction quality tightens without breaking validity | prior-assisted but valid acceptance |

## 4. Empirical Bayes and the winner's curse

| work | key result | relevance |
|---|---|---|
| Robbins. *An Empirical Bayes Approach to Statistics*, Proc. 3rd Berkeley Symp., 1956 | estimate the prior from many parallel problems | historical evidence across episodes |
| James & Stein. *Estimation with Quadratic Loss*, Proc. 4th Berkeley Symp., 1961 | for p ≥ 3, shrinkage strictly lowers total squared-error risk for **every** θ: an MSE guarantee, **not** an error-rate guarantee | shrinkage can improve estimates; it cannot certify acceptance |
| Efron & Morris. JASA 68, 1973; JASA 70, 1975 (pages UNVERIFIED) | James–Stein read as empirical Bayes; large MSE gains for exchangeable units | the normal–normal model used in our offline analysis |
| Efron. *Tweedie's Formula and Selection Bias*, JASA 106, 2011 | posterior means are unaffected by selection, so they correct the bias of reporting the largest of many estimates; validity rests on the EB model | why shrinkage removes the winner's curse **in the estimate** |
| Andrews, Kitagawa, McCloskey. *Inference on Winners*, QJE 139(1), 2024 | conditionally median-unbiased estimates and valid intervals for the selected option (asymptotically normal, known covariance) | valid winner inference, as an alternative to EB |

## 5. Nonstationary bandits (evidence under changing model versions)

| work | key result | relevance |
|---|---|---|
| Garivier & Moulines. *On Upper-Confidence Bound Policies for Switching Bandit Problems*, ALT 2011 [corr: arXiv 0805.3415 title reads "Non-Stationary"] | discounted and sliding-window UCB; regret about √(Υ T) up to log factors for Υ abrupt changes (Υ known) | discounting of old evidence |
| Besbes, Gur, Zeevi. NeurIPS 2014 (extended abstract) [corr: full version in *Stochastic Systems* 9(4), 2019] | under a total **variation budget** V_T, minimax regret of order (K V_T)^{1/3} T^{2/3} | the assumption under which pooled evidence can carry a bound |
| Auer, Cesa-Bianchi, Freund, Schapire. *The Nonstochastic Multiarmed Bandit Problem* (EXP3), SIAM J. Comput. 32(1), 2002 | adversarial regret O(√(TK ln K)); EXP3.S for switching sequences | no stochastic assumptions at all |
| Auer, Gajane, Ortner. *Adaptively Tracking the Best Bandit Arm with an Unknown Number of Distribution Changes*, COLT 2019 | change detection plus re-exploration; near-optimal without knowing the number of changes (exact theorem partly UNVERIFIED) | detecting when version changes invalidate history |

## 6. What the literature implies for our verifier

1. **Acceptance and ranking are different problems.**
   - Ranking (BAI) has PAC or fixed-budget guarantees about *finding the best*.
   - Acceptance (testing) controls *erroneous acceptance* of a candidate that is not an improvement.
   - HCPI separates the two by splitting data; Seldonian methods return "no solution" when the test fails. We adopt that split: elimination and ordering are allowed to be heuristic; acceptance must be a valid test.
2. **At n ≤ 40 with K ≈ 8, asymptotic optimality results do not apply** (Track-and-Stop, lil'UCB, top-two sampling); constants and union bounds dominate. What helps:
   - **paired** differences (Saad et al., 2023; Maron & Moore);
   - **variance-adaptive betting** bounds (Waudby-Smith & Ramdas);
   - KL bounds for 0/1 outcomes;
   - **IUT** combination of constraints, at no α cost.
3. **Pooling across versions** is valid only if the effect is unchanged, or its drift is bounded by a stated quantity (variation budget, sliding window). Then intervals can be widened by the bound. Otherwise, historical evidence may affect only **power**: order, allocation, the betting strategy, or a validated control variate (PPI). Never the decision boundary. Shrinkage lowers average error (James–Stein, Tweedie) but does not control erroneous acceptance.
4. **Lifetime control:**
   - **FWER:** levels α_i with Σ α_i ≤ α, over decisions that each use fresh data.
   - **Fraction of bad acceptances:** e-LOND / online e-BH (arbitrary dependence).
   - **Data reuse:** reusing update-validation data adaptively needs fresh data or a Thresholdout-style budget.
