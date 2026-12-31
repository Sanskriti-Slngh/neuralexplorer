# 02. Telling a new functional mechanism from a parameter change, a remembered method, a recombination, or a rewrite

Written 2026-12-30. Literature research only: no experiment was run and no code changed. Extends notes 10, 11 and 12 in `How RSI systems acquire improvement knowledge/`. Their material (SCAN, DreamCoder, Stitch, LILO, composition equivalence, "distinct by effect", shortcut tests) is not repeated.

**Marks.** [M] measured in the source. [C] claimed or interpreted by its authors. [I] my inference or proposal. [U] unverified. Quotes are verbatim from the extracted PDF text; "p" is the PDF page. I read the cited passages, not every appendix. Most 2026 items are preprints that nobody is known to have replicated.

**Unit.** One learner training plus evaluation, about 3 minutes on the laptop GPU.

## 1. Short answer

1. **"New mechanism" has no accepted test.** I found no published procedure that separates all four confounds for changes to a learning algorithm. Each has a partial, well-tested tool. Combining them is my proposal, not established practice.
2. **Novelty is always relative.** It needs a named reference library, a tuning budget, a set of probe inputs and a tolerance. Without these four the word has no testable content [I].
3. **Behaviour must be compared at two levels.** Final scores cannot tell two different algorithms apart. Step-by-step traces can, but they also separate algorithms that differ only by a harmless rescaling.
4. **The commonest false "new mechanism" is a tuning effect.** Several independent re-evaluations found this. It is also the most expensive confound to exclude.
5. **Searching over composable primitives makes everything a recombination by construction** [I]. So "new" must be judged against a library of *mechanisms*, not against the primitives.
6. **Novelty relative to human knowledge, or to a pretrained model's training data, cannot be shown.** The strongest defensible label is "not explained by this reference library at this budget".
7. **Validate the battery before using it on a generator.** Plant known answers, including a real mechanism deliberately removed from the library.

## 2. Findings

### 2.1 Checking that two programs do the same thing

| Method | What it does | Evidence | What it misses |
|---|---|---|---|
| **Behaviour fingerprint**, AutoML-Zero ([2003.03384](https://arxiv.org/abs/2003.03384), Sec. 3.2, p4-5) | Records predictions "after executing 10 training and 10 validation steps on a fixed set of examples", truncates, hashes | [M] 4x speedup | Differences that appear after step 10 or off those examples [I] |
| **Same for RL losses** ([2101.03958](https://arxiv.org/abs/2101.03958), Sec. 3.3, 4.2, p5-6) | Hashes outputs "for 10 values of randomized inputs" | [M] "roughly 70% of proposed algorithms are functionally equivalent to a previously evaluated program" | Near-duplicates: its ranks 2 to 4 all simplify to the same loss with a constant of 0.1 or 0.2 (p15) |
| **Abstract execution**, Lion search ([2302.06675](https://arxiv.org/abs/2302.06675), p5) | Hashes how outputs are computed from inputs, without running; strips dead statements | [M] Cache hits rise to ~90% and redundant statements to ~70% (Fig. 2) | Algebraic identities it was not told about [I] |
| **Graph isomorphism**, NAS-Bench-101 ([1902.09635](https://arxiv.org/abs/1902.09635), Suppl. S1, p11) | Prunes unused nodes, then hashes the graph | [M] 510M encodings (p5) reduce to 423k unique models (p1) | Different graphs that compute the same function [I] |
| **Equality saturation**, egg ([2004.03082](https://arxiv.org/abs/2004.03082), p1) | Stores many equal expressions at once by applying rewrite rules | Established tool | Proves equality only through the supplied rules. Failure to merge is not proof of difference [I] |
| **Observational equivalence**, BUSTLE ([2007.14381](https://arxiv.org/abs/2007.14381), p3) | Merges expressions with equal values on the given examples | Standard in program synthesis | Only as good as the examples [I] |
| **Formal proof**, FLARE ([2608.25220](https://arxiv.org/abs/2608.25220), p2-3) | Machine-checked certificates that two optimisation models are equivalent | [M] Exposed 5 invalid cuts and 4 invalid reformulations from earlier AI work, some of which had passed checks on instances | Works for its problem class; training loops with noise are out of reach [I] |

- **Search produces mostly repeats.** [M] With no selection pressure, "in 87% of chains, over 93% of mutations revisit a previously seen structural form", while classical random tree mutation showed no comparable convergence. — Gurkan et al., GECCO '26 workshop ([2606.05408](https://arxiv.org/abs/2606.05408), p1). A grid-world language, structure only, no behaviour measured.
- **When are two *learning algorithms* equivalent?** Audiffren and Kadri ([1406.2622](https://arxiv.org/abs/1406.2622), p1) define weak and strong equivalence, and stress that equivalent optimisation problems need not give equivalent algorithms.

### 2.2 Comparing behaviour along the way

- **BehaveSim** (ICLR 2026, [2603.02787](https://arxiv.org/abs/2603.02787)) compares sequences of intermediate solutions with time-warped distance. [M] On its curated pairs, code-similarity metrics miss same-behaviour, different-code pairs, and comparing outputs "cannot distinguish" pairs that reach the same result differently (p5). [C] It aims at separating "genuine algorithmic innovation from mere syntactic variation" (p1).
- **The distance chosen changes the answer.** [M] Three distances call CG closest to Nelder-Mead; cosine similarity of segments calls it closest to Newton-CG. Rank correlation between cosine and the others is negative, about −0.33 to −0.41 (App. B, p14-15).
- **Constants can look like behaviour.** [M] Two bin-packing programs with "slight hyperparameter variations" scored 0.90 similarity in one case and 0.59 in another (Table 5, p13). [I] So trajectory distance alone cannot exclude confound 1.
- **Same function, different path.** [M] Two transformers that compute the same function can train differently after a rescaling of paired matrices, and no standard optimiser tested preserves the equivalence under a shared learning rate ([2610.18085](https://arxiv.org/abs/2610.18085), abstract, Theorem 2, p4). [I] A trajectory difference may be a change of units.
- **Magnitude versus direction.** Grafting takes step size from one optimiser and direction from another ([2002.11803](https://arxiv.org/abs/2002.11803)). [M] Training curves cluster by the optimiser that supplied the magnitude (Sec. 3.2, p5). [C] AdaGrad's poor result "appears to be entirely due to its implicit step size schedule" (Fig. 1, p6).

### 2.3 "New" methods that were tuned old ones

- **A formal test exists for optimisers.** Rule M is a specialisation of N if settings of N can approximate M's trajectory ([1910.05446](https://arxiv.org/abs/1910.05446), Definition 1, p4). [M] "more general optimizers never underperform special cases" when tuned (p1), and rankings changed with the tuning protocol.
- [M] AdamW baselines used in optimiser papers were under-tuned: changing the learning rate alone gave up to a 2x speedup at about 100M parameters ([2509.02046](https://arxiv.org/abs/2509.02046), Fig. 1, p2). Tuned scalar optimisers, including the machine-discovered Lion, averaged under 1.2x of AdamW (p3). Matrix-based ones kept a real gain, 1.4x falling to 1.1x with scale (p1). **So some new mechanisms do survive.**
- [M] Nesterov momentum and Adam matched or beat LARS and LAMB at the batch sizes used to justify those methods ([2102.06356](https://arxiv.org/abs/2102.06356), p1-2).
- [M] Fifteen optimisers: newer methods failed "to significantly and consistently outperform" Adam ([2007.01547](https://arxiv.org/abs/2007.01547), p1).
- **Memory.** [M] Plain experience replay with five small fixes passed more elaborate rehearsal methods ([2010.05595](https://arxiv.org/abs/2010.05595), p1).
- **Architectures and losses.** Tuned LSTMs beat newer language models ([1707.05589](https://arxiv.org/abs/1707.05589), p1). Metric-learning gains over years were "marginal at best" ([2003.08505](https://arxiv.org/abs/2003.08505), p1).
- **Naming.** [C] A component-by-component analysis of six "novel" animal-themed optimisers concluded that the only novelty was "six different terminologies" (Camacho-Villalón et al. 2022, [doi 10.1111/itor.13176](https://doi.org/10.1111/itor.13176); abstract only read). **The best template I found for confounds 3 and 4** [I].
- **Unification cuts both ways.** Adam, Shampoo and Prodigy without averaging are all steepest descent under different norms ([2409.20325](https://arxiv.org/abs/2409.20325), p1). [I] At a high enough level everything is an instance of something, so the level must be fixed beforehand.

### 2.4 Showing that the claimed mechanism does the work

- [M] PPO without its clipping step, its headline mechanism, did as well as PPO with it once the same implementation details were used ([2005.12729](https://arxiv.org/abs/2005.12729), Table 3, p7-8). The details mattered more than the choice of algorithm.
- [C] Lipton and Steinhardt list "failure to identify the sources of empirical gains" as a pattern in the field ([1807.03341](https://arxiv.org/abs/1807.03341), Sec. 3.2, p3).
- **How a part is removed matters.** Removal does two things: it deletes information and it can feed the rest a misleading value ("spoofing") ([2409.09951](https://arxiv.org/abs/2409.09951), p3). [M] In language models, later layers may compensate for a removed one ([2307.15771](https://arxiv.org/abs/2307.15771), p1). [I] By analogy, a training run can compensate too, so a null knockout is not proof of irrelevance.
- **Swap tests.** Interchange interventions check whether a part plays its assigned causal role by swapping its value between runs ([2106.02997](https://arxiv.org/abs/2106.02997), p1-2).
- **Showing sameness needs its own statistics.** "Not significantly different" is not "the same". Benavoli et al. give posterior probabilities of better, worse and *practically equivalent* ([1606.04316](https://arxiv.org/abs/1606.04316), p11-12). Variance from data sampling, initialisation and tuning all affect conclusions ([2103.03098](https://arxiv.org/abs/2103.03098), p1).

### 2.5 Novelty search and quality-diversity

- Novelty search rewards behaviour far from an archive, and can beat goal-directed search when the goal misleads (Lehman and Stanley 2011, [PDF](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/lehman_ecj11.pdf), p1).
- **It depends on the chosen descriptor.** All policies that end at the same point "will collapse to the same behavior" when only the end point is recorded (same, p12). Choosing the behaviour function "requires prior knowledge" (Kistemaker and Whiteson 2011, [PDF](https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p965.pdf), p1).
- **Noise creates false novelty.** Standard archives "tend to keep solutions that have been lucky during evaluation and get outlier fitness or descriptor values" ([2304.12454](https://arxiv.org/abs/2304.12454), p1).
- **Novelty is not usefulness.** [M] Across LLM-guided searches, novelty measures did not predict final performance, and novelty helped only when search stayed near good regions ([2604.19440](https://arxiv.org/abs/2604.19440), p1-2). [I] Use novelty as a measurement, not as the generator's reward.

### 2.6 Remembered methods

- [M] Experts told to look for sources judged 24% of 50 AI-written research documents to be paraphrased or substantially borrowed; built-in detectors missed them ([2502.16487](https://arxiv.org/abs/2502.16487), p1).
- [M] The AI Scientist labelled micro-batching for SGD, a standard technique, as novel ([2502.14297](https://arxiv.org/abs/2502.14297), p1).
- **Mathematics, where correctness can be checked.** [M] Of 13 Erdős problems marked open, 9 already had solutions in the literature ([2601.22401](https://arxiv.org/abs/2601.22401), p1). [C] The authors warn of "subconscious plagiarism", found literature search harder than verification, and note formal proof does not help with it (p8).
- **AlphaEvolve.** [M] It "rediscovered the best known constructions" in 75% of cases and improved on them in 20% ([2506.13131](https://arxiv.org/abs/2506.13131), p10). On nine problems from that paper, plain sampling from the model was competitive ([2602.16805](https://arxiv.org/abs/2602.16805) and its [workshop version](https://neurips.cc/virtual/2025/131657)). [C] "the search space matters far more than the exact search algorithm" (p1). [I] This questions what earned the result, not whether the objects are new.
- **Equivalence classes matter here too.** [M] AlphaEvolve's 48-multiplication method for 4x4 matrices uses complex numbers; a rational version was then found *in the same symmetry orbit* ([2506.13242](https://arxiv.org/abs/2506.13242), p1, p4). It looks different and is formally equivalent.
- **LLM-evolved heuristics.** [M] Most evolved bin-packing rules did not generalise across benchmarks, unlike simple existing ones ([2501.11411](https://arxiv.org/abs/2501.11411), p1).
- **Prompt tests for memorised data** exist: guided completion flags contaminated instances ([2308.08493](https://arxiv.org/abs/2308.08493), p1). [I] They detect remembered text, not remembered ideas.

### 2.7 What counts as a new abstraction

- **Expressiveness.** Felleisen ([1991 PDF](https://www2.ccs.neu.edu/racket/pubs/scp91-felleisen.pdf), Sec. 3, p4) calls a construct *eliminable* if programs using it translate to the smaller language with behaviour kept, and *macro-expressible* if the translation is local and compositional. [I] This is the cleanest formal meaning of "only shorthand for known parts". It needs the "local" condition, because any general language can express everything by some global rewrite.
- **Compression.** Library learning adds a part when it shortens many programs (note 11, Sec. 3.2). [I] This measures reuse, not novelty: a well-known method will also compress. I found no work scoring a discovered learning algorithm by its description length relative to a library of known ones.

### 2.8 2026 work that defines or measures novelty of discovered methods

| Work | Definition | Result | Limit |
|---|---|---|---|
| **Heuresis** ([2606.25198](https://arxiv.org/abs/2606.25198), p1, p10-11), three model-training domains | 5-point originality scale scored by a web-searching agent, with a second check | [M] None of 3,222 scored runs rated "Original". One "Minor Similarity" idea reached a top 10 by quality | Judged by an LLM |
| **Evolved RL update rules** ([2603.28416](https://arxiv.org/abs/2603.28416), Sec. 6, p6) | Known mechanisms banned during search | [C] Results are "novel recombinations of existing reinforcement-learning mechanisms rather than from fundamentally new update forms" | Authors' reading, no test |
| **Evolved game search** ([2609.33115](https://arxiv.org/abs/2609.33115), App. J.4.1, p55-56) | Argues against memorisation: minimal seed, five independent runs with different formulas, unseen games | [C] New compositions of known principles | [I] Neither a clean prompt nor differing formulas excludes recall from weights; prompts hinted at features |
| **OPTScientist** ([2607.20486](https://arxiv.org/abs/2607.20486), App. B.6, p16) | Known optimisers written in the same typed language as candidates | A reviewer agent scores novelty | [C] New ones come "by recombining modules, states, and tensor operations" |
| **ClaimNov** ([2610.36511](https://arxiv.org/abs/2610.36511), p1) | Novelty per claim, not per proposal | [M] Caught 97% of disguised published papers at 1.5% false alarms | Text, not behaviour; reference pool supplied |
| **Axiomatic benchmark** ([2604.15145](https://arxiv.org/abs/2604.15145), p1-2) | A novelty score should fall as the pool covers more of the idea, and rise as the pool loses relevance | [M] No system satisfactory across the board | Text metrics |
| **Judge instability** ([2610.02022](https://arxiv.org/abs/2610.02022), p1; [2606.12071](https://arxiv.org/abs/2606.12071), p19) | n/a | [M] One change in prompt framing could flip verdicts on more than half of identical pairs. Expert-judge agreement was 30-40%, expert-expert 54% | Ideas and questions, not code |
| **An, workshop audit** ([OpenReview](https://openreview.net/forum?id=Ew2phMa9Ou)) | Covered, recombination, or facet-novel | [M] Retrieval found known prior art for only 25-29% of pairs | Conference abstract only read |
| **OpenFrontiers** ([2610.37739](https://arxiv.org/abs/2610.37739), p1-2) | Rediscovery without web access | [M] At most 7 of 40. [C] A date after the training cutoff "alone does not control contamination" if the model's lineage produced the answer | Mathematics |
| **Zhao et al.** ([2609.14057](https://arxiv.org/abs/2609.14057)) | Same variable and value, or same variable, tried before | Separates value changes from variable changes | **Withdrawn by the authors** on 7 Oct 2026. Do not rely on it |

**Pattern** [I]. The measures are mostly judgements about text. The functional checks exist but serve to save compute, not to support novelty claims. I found no study that joins functional equivalence, tuned references, recall tests and knockouts on discovered learning algorithms.

## 3. A working definition [I]

A proposed change *C* is **functionally novel relative to (L, H, B, P, ε)** if no member of library *L*, at any setting in its declared range *H* found within tuning budget *B*, and no composition of up to *k* members, matches *C* on probes *P* within tolerance *ε*, **and** removing the claimed part removes the difference.

Five labels, from weakest to strongest:

| Label | Meaning |
|---|---|
| **E** | Same function as an existing entry |
| **P** | An existing entry at another setting |
| **R0 / R1** | Known parts whose effects add up / known parts with a real interaction |
| **U** | Unexplained by the library at this budget |
| **Provenance tag** (separate) | Recovered from the model without evidence / not recovered |

- Provenance is a *separate axis*. A mechanism can be functionally outside the project's library and still be well known. Mixing the two causes most confusion.
- Usefulness is a third axis. A change can be new and worthless, or old and valuable.
- R1 is a respectable result. Many human advances are recombinations. It should be reported as such and not promoted to U.

## 4. Proposed test battery [I]

Everything here is inference. Thresholds are starting points to preregister, not values from the literature.

### 4.1 What to compare for each category

| Category | Behaviour trace on frozen probes | Special trap |
|---|---|---|
| Update rule | Parameter change and change in outputs, given identical weights, state and gradient sequences. Add probes that rescale, flip, delay or zero gradients | Rescaling symmetry: compare outputs as well as weights |
| Memory / replay | Which examples are shown, when and how often; loss on old and new items; response when one item is deleted from memory | Same exposure counts, different code |
| Execution harness | With model weights fixed: calls made, inputs seen, decisions, tokens used | Gain is only extra compute; match tokens and samples |
| Learning procedure | Order, weighting, targets and total exposure per example | Hidden increase in steps or data |
| Generator | Distribution of proposals on a fixed set of learner reports, true and shuffled; then paired edits from old and new generator on the same targets at the same budget | A better prompt. [M] In one re-test, the gap over a fixed editor narrowed greatly once the prompt named where the evaluation logs were ([2612.06167](https://arxiv.org/abs/2612.06167), p2) |

**Three rules for all probes.** Choose them before seeing candidates, and hide part of them from the generator. Include long probes, because short ones miss slow mechanisms. Include *diagnostic* cases where library members disagree with each other; probes on which every method behaves alike prove nothing.

**Set ε from data, not taste.** Measure three distances first: the same algorithm rerun (noise), the same algorithm rewritten (should match), and one algorithm at different settings (parameter spread).

### 4.2 The four tests

**Test 4, run first because it is cheap: syntactically different implementation.**
- *Comparison:* candidate against every library entry and every earlier candidate. First clean up: remove dead code, rename, reorder, simplify. Then compare fingerprints and traces.
- *Reference set:* the library, plus 2 or 3 rewrites of each entry as positive controls.
- *Probes:* identical starting states and random draws; about 10 steps, plus a longer rollout on survivors.
- *Pass:* distance above the 95th percentile of the rewrite null on at least one hidden probe, repeated on fresh draws.
- *Fooled by:* a trigger that fires only late or on unseen inputs (falsely "same"); numerical noise, random-number order or rescaling (falsely "different"); constants that switch the new part off.
- *Compute:* up to about 1 unit per candidate. Building the null once: 5 to 10 units.

**Test 1: parameter change.**
- *Comparison:* two stages. (a) *Imitation:* fit the settings of the nearest library entries to copy the candidate's trace, including step-size schedule and, for optimisers, grafting. (b) *Outcome:* tune references for score with the same number of trials as the candidate, then compare on fresh seeds.
- *Reference set:* at least the 3 nearest entries plus the current best tuned learner. Settings include ones usually left alone (epsilon, schedule, weight decay, replay ratio, number of steps).
- *Probes:* fit on one set, score on another, with changed gradient scale, data order, horizon and stream.
- *Pass:* the best imitator stays outside ε on held-out probes. For a claim that this *matters*, there must also be a named condition, fixed in advance, where the candidate differs in outcome from the best tuned reference, with the posterior mostly outside the equivalence zone.
- *Fooled by:* too narrow a setting range or too little tuning, both of which manufacture novelty; a reference so flexible that it imitates anything, which hides it. Report the budget and the curve of best-reference score against trials. If it is still rising, the verdict is "undecided".
- *Compute:* imitation about 2 units; tuning 16 trials × 4 methods = 64; confirmation 6 seeds × 4 methods = 24. **About 90 units, 4.5 hours.**

**Test 2: remembered known method.**
- *Comparison:* (a) *Closed-book recall:* ask the same model many times for ways to change this component, with no learner report. Run its answers through Test 4 against the candidate. (b) *Evidence dependence:* does the proposal appear as often with a shuffled or absent report? (c) *Prior art:* describe the mechanism without its name, search per claim, and have a person who knows the area look for a source.
- *Reference set:* recalled proposals, larger models' recalled proposals, retrieved papers and code. Add disguised known methods as positive controls.
- *Probes:* learners altered so that the famous fix is wrong. A generator reciting it will still propose it.
- *Pass:* not recovered in N recall samples, frequency depends on the true report, and no match from a search whose *measured* hit rate on the disguised controls is high.
- *Fooled by:* prompts that do not trigger the memory; literature the search misses (25-29% retrieval in one audit); training that taught the method; hints in the task description. The disguised controls measure the search, not the model's memory.
- *Compute:* almost no learner training, 1 to 3 units for fingerprints; mostly text generation and human time.
- *Wording:* passing gives "not recovered by our recall and search tests", never "not in the training data". With zero hits in N independent samples, the 95% upper bound on the recall rate is about 3/N *for that prompt distribution only*.

**Test 3: recombination of known parts.**
- *Comparison:* split the candidate into parts and label each known or unknown by Tests 4 and 1. Then (a) run all on/off combinations, or leave-one-out if there are more than 3 parts; (b) build the best composite of up to *k* library parts at equal compute; (c) ask for a local rewrite of any "unknown" part into library parts (the macro test).
- *Reference set:* the library closed under declared ways of combining: add, sequence, gate, schedule.
- *Probes:* those of Test 1, plus conditions where one part should matter and another should not.
- *Pass for R1:* the interaction is credibly outside the equivalence zone, on a scale fixed beforehand. *Pass for U:* a needed part that no composition of up to *k* parts reproduces on held-out probes.
- *Fooled by:* how the parts are cut, which can manufacture novelty; score ceilings that make additive effects look like interactions; missing library entries; *k* set too small. An interaction does **not** make a mechanism new.
- *Compute:* 3 parts give 8 cells × 6 seeds, of which 2 cells are already run: 36. Best composite, tuned and confirmed: 16 + 6 = 22. **About 58 units, 3 hours.**

### 4.3 Does the claimed mechanism cause the effect?

Run only on candidates that survive. Preregister what the mechanism predicts, then use four arms:
1. **Knockout,** with the rest of the system retuned lightly if affordable.
2. **Sham:** same compute, size and step magnitude, but with the claimed signal scrambled (for example, replay of randomly labelled items).
3. **Rescue or transplant:** add only that part to a plain learner.
4. **Reversal:** a learner in which the mechanism should *not* help, or should hurt.

*Pass:* knockout and sham lose the effect, transplant recovers a stated share, and reversal goes the predicted way. *Fooled by:* knockouts that break the system generally, or compensation that hides a real role. *Compute:* 4 arms × 6 seeds = 24 units, 1.2 hours.

### 4.4 Cost and order

| Stage | Units | Time |
|---|---|---|
| Test 4 screen | 1 | 3 min |
| Test 2 (learner part) | 3 | 9 min |
| Test 1 | 90 | 4.5 h |
| Test 3 | 58 | 2.9 h |
| Mechanism test | 24 | 1.2 h |
| **One full candidate** | **about 176** | **about 8.8 h** |

- These are counts from my assumed design (6 seeds, 16 trials), not measurements. Early stopping of poor trials would cut Test 1.
- **Only one or two candidates can get the full battery on a laptop.** Tests 4 and 2 must remove the rest. Published duplicate rates (Sec. 2.1) suggest they will remove many, but come from other search spaces.
- **Seeds.** By normal approximation, for paired runs with difference SD σ: detecting Δ with 80% power needs about 6.2(σ/Δ)² pairs; showing equivalence within ±δ needs about 8.6(σ/δ)² (one-sided 5%). Six pairs therefore suit only effects about as large as σ. Measure σ first.
- **Selection.** The most novel-looking of many candidates is partly noise. Always confirm on fresh seeds and probes, and report how many were screened.

### 4.5 The smallest useful experiment: test the test

Before judging any generator, give the battery 8 blinded items with known answers: 2 retuned entries, 2 rewrites, 2 known methods under invented names, 1 combination of two known parts, and **1 genuine mechanism removed from the library**.

- Replay is a natural choice for the last. In the project's own runs, hand-made replay kept retention at .470 against .009 without it (note 08, line 128), so its effect is large. It is "new" to a library without it and obviously not new to the world. That demonstrates exactly what the U label means.
- *Success:* replay is labelled U on the function axis **and** "known" on the provenance axis; the retuned and rewritten items never reach U.
- *Cost:* screening all 8 at up to 4 units each is about 32 units (1.6 h), plus the null. Full Tests 1 and 3 on replay and one retuned item add roughly 300 (about 15 h) at the design above; a cut-down version is needed if the budget is tight.
- *Limit:* 8 of 8 correct still allows a true error rate up to about 31% (95% bound). It can expose a broken battery, not certify a good one.

## 5. What can never be shown, and what can be claimed

**Never:**
1. **Novelty relative to all human knowledge.** Search is incomplete, and much practice is unpublished.
2. **Absence from a pretrained model's training data,** unless the full corpus and any teacher models can be searched. Mossel argues that with opaque training data such claims are not refutable ([2601.02380](https://arxiv.org/abs/2601.02380), p1). Even a searchable corpus would not settle whether an idea was absorbed in pieces.
3. **Equality or difference of arbitrary programs in general.** Undecidable in general (Rice's theorem, standard result, source not opened [U]). Finite probes can prove two programs *different*, up to numerical and random noise, never the same everywhere.
4. **That no setting of a known method would match.** Only that none was found within budget *B*.
5. **That nothing in a more abstract view unifies it with known methods** (Sec. 2.3, last item).
6. **How the generator "came up with it".** Its stated reasons are not evidence (note 12, Sec. 2).

**Defensible claim, if all tests pass:**

> "Within library L (version, date), setting ranges H and tuning budget B, no entry and no composition of up to k entries reproduced this change on held-out probes. The effect disappears when the named part is removed or scrambled. Our recall and literature tests, which found x of y disguised known methods, did not recover it."

**Not defensible:** "invented", "never seen before", "beyond human knowledge", or "new" with no library named.

**A stronger design for the RSI question** [I]. Absolute novelty is not needed. Withhold mechanisms from the *menu and library*, and measure the rate at which successive generators reach U-labelled, useful changes at equal budget, compared with a frozen generator and with closed-book recall. World-known mechanisms still count as expansion beyond the *given menu*. They do not count as invention. The recall arm is essential: without it, pretrained memory looks like discovery.

## 6. Consequences for the project's direction [I]

- **Composable primitives:** write every known method in the same language first, as OPTScientist does. This gives the library, the nearest-neighbour search and the macro test at once. It also fixes in advance that outputs are at least compositional.
- **State the level of description early.** "New mechanism" means new at the level of library entries.
- **Do not reward novelty scores.** A generator could earn them by noise, delays or useless complexity.
- **Do not use an LLM judge as the deciding test.** Use it to find candidates for prior art.
- **Expect mostly P, E and R.** The closest 2026 studies found few or no original ideas. A clean "all recombinations" result would agree with them and still be informative.

## 7. Gaps, conflicts and confidence

- **Not found:** functional novelty metrics tested on memory, harness or generator changes. Section 4.1 extends work on optimisers and heuristics to those by analogy.
- **Not found:** error rates for any functional novelty test on known planted mechanisms. That is why Section 4.5 comes first.
- **Conflict:** strict trace comparison (BehaveSim) says that same output does not mean same algorithm. AutoML-Zero treats equal early predictions as equal. Both suit their purpose. For claims, use traces and outcomes together.
- **Conflict:** re-evaluations often find no gain from new methods, yet matrix-based optimisers kept one. The prior should be sceptical, not absolute.
- **Bias in the evidence:** re-evaluation papers are published because they overturn something, so they overstate how often new methods fail.
- **Confidence (judgement):** high that no single test suffices; high that tuning is the main false-positive route for update rules; moderate that this holds for harness and memory changes; low on the exact compute.
- **Search limits:** about 25 web searches plus targeted reading; no Google Scholar. A late-2026 paper that joins these tests could have been missed.

## 8. Source checks

- arXiv title, first author and date were read from the listing for 20 of the 2026 papers. Other papers were identified from the first page of the PDF.
- Abstract only: Camacho-Villalón et al. (Crossref) and An (conference page). The nine-problem comparison in 2.6 is from the conference abstract of the workshop version.
- No reported result was reproduced.
