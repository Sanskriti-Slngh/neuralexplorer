# Our own "linear RSI" project: what the experiments showed, and why recursive self-improvement did not appear

Review date 2026-12-30. Read-only: nothing was trained, no stored result was changed.

**How to read the citations.** `F/x.md:10-20` means `/Users/sanskritisingh/experiments/exp2/research/rsi_x.md`, lines 10-20. `RAW/y:5` means `/Users/sanskritisingh/experiments/exp2/results/rsi/y`, line 5. All 16 branches hold the same 76 `rsi_` file names, so no phase exists only on another branch (names were compared, contents were not diffed).

---

## 1. The answer in brief

1. **Recursive self-improvement could not have appeared in this design.** A network was trained by an outer gradient loop. Its learning rule was then frozen, and only its memories changed during use. No experiment let the rule itself change during use, or let the system propose a change, test it and keep it (F/phases7_12_assessment.md:59-67; F/retrospective_2026-12-28.md:116-119, 142-144). The null on the original goal is therefore a consequence of the design, not a finding about neural networks (the retrospective says this itself, :212).
2. **What was tested is narrower.** Can outer-loop training produce a better fixed learning rule? Yes, but the gains were mostly small, or were matched by a conventional rule.
3. **None of the six proposed explanations is established as the cause of the missing recursion.** Four are partly supported as causes of narrower failures. Two (task diversity, verification cost) were never tested as causes.
4. **Better-supported reasons for the narrower failures:** little room for improvement in the quantity being learned; a hand-designed rule already close to the best possible; weak evidence inside a five-example task; harm from carried-over family knowledge; and optimisation failure in one component (likely, not proven).
5. **On our question.** The project shows a network can acquire reusable *structure of a task world*, and one small write rule that transfers to new function classes. It contains no evidence for or against a generator acquiring transferable knowledge of *model improvement*, because no such knowledge was ever a training target.

## 2. Terms

- **Task**: a small regression problem. Inputs have 4 numbers (16 in part of Phase 13), noise 0.1, outputs scaled so that the mean square is 4 (`/Users/sanskritisingh/experiments/exp2/experiments/rsi/p2_tasks.py:11-33`). **Family**: tasks that share parameters. **Kind** or **class**: the type of function. **World** (from Phase 6): a hidden low-dimensional subspace that all tasks in one lifetime depend on.
- **Lifetime / stream**: a sequence of tasks read with no outer gradient updates.
- **Editor**: the part that turns examples into a change of memory. **Outer training** (meta-training): ordinary gradient training of the editor over many streams.
- **Error**: normalised squared error; lower is better. "e(1-3)" and "e(1-10)" are means over the first 3 or 10 examples of a new task. Negative differences favour the first-named arm.
- **Told gap**: distance between a fresh Gaussian process (GP) and a privileged learner told the family's true structure.
- **Bank**: several memory slots, each with a mean, a covariance and optional small feature changes (adapters). **OM**: a conventional, hand-coded online mixture of the same shape.
- **AGOP**: average gradient outer product, a hand-designed statistic that estimates which input directions matter. **Q**: an input metric written during the lifetime with AGOP. **Online RFM**: the conventional method that repeats AGOP recursively.
- **Q7**: network with Q. **Q7r**: Q from the last task only. **N7**: no Q, same objective. **Q7init**: Q7 before outer training.
- **Swap**: giving a learner another stream's memory, to test whether that memory causes the gain.
- **Writer**: a small network that corrects each write into Q. "dir" may change directions; "rw" may only rescale.
- **Splits**: a = selection, b = estimation, c1 and conf = confirmation worlds generated after the design was frozen.
- Three seeds unless stated. Brackets are 95% intervals.

---

## 3. Experiment by experiment

### Phase 1 and 1b: does experience improve adaptation, or only knowledge?
- **Modifiable:** context or fast weights of an outer-trained Transformer, DeltaNet and SRWM (self-referential weight matrix).
- **Tasks:** linear families; the main networks trained on one stream type only (`subspace`).
- **Feedback:** labels in context; outer gradient on prediction error.
- **Controls:** known-answer learners, memory swap, matched probe.
- **Result:** in the same family, the one-example gain from better adaptation was 42-67% (Transformer), 58-72% (DeltaNet) and 50-61% (SRWM, which failed its competence check) (F/findings.md:186-196). On a new family, experience hurt all nine networks (:208-214).
- **Verdict:** "learned" within family for Transformer and DeltaNet; negative transfer across families.
- **Limit:** these networks never saw a family switch in training (:217-218).

### Phase 2: does training on family switches remove the harm?
- **Changed on purpose:** training streams that stay in one family against streams that switch.
- **Tasks:** 3-4 linear training kinds; held-out linear kinds.
- **Controls:** ideal Bayesian references, two training budgets.
- **Result:** Transformer harm fell from 30-34% to 0-1% (solved). DeltaNet fell from 105-144% to 5-6% (remains). SRWM remains (F/phase2_findings.md:57-61; RAW/p2/report_double.txt:130, 149). Networks reached only 14-36% of the ideal late gain (:74-80).
- **Verdict:** harm solved for one of three architectures; saturation not solved.

### Phase 3: does splitting knowledge from strategy give continued improvement?
- **Modifiable:** a strategy memory (a prior covariance), an evidence gate, write rates and a slow store, all with hand-designed forms.
- **Controls:** fixed editor, gated DeltaNet, component ablations, and a hand-coded version with nothing learned (B6).
- **Result:** all four registered criteria met (RAW/p3/report_main.txt:3-13; RAW/p3/verdicts_main.json). Adding the strategy memory took the `line` gain from -2% to 77%. The gate cut announced harm from 34% to 0.8%. The slow store raised linked late share from 56% to 78% and from 41% to 67% (F/phase3_findings.md:84-90).
- **The key control:** B6, with nothing learned, was better on `plane` (26 vs 20-21%) and `two-lines` (29 vs 26-27%), and worse on `line` (71 vs 82%) and linked `ellipse` (31 vs 35%) (:59-64, 76-78). The plan had said a B6 match would mean the gain is the hand-coded algorithm (F/arch_plan.md:206; F/phase3_log.md:45-46).
- **Verdict:** criteria met, but the ability came mainly from structure supplied by hand.

### Phase 4: can it discover strategies for nonlinear families?
- **Modifiable:** bank slots, including small feature changes.
- **Tasks:** 5 training kinds, 4 development kinds, 5 kinds untouched until the end.
- **Controls:** OM, one-slot bank, fixed-feature bank, Transformer.
- **Result:** no model closed 50% of the told gap on a held-out kind. The bank closed 19-31%; the best on final kinds was 38% (F/phase4_findings.md:34-41).
- **Verdict:** criteria 1-3 failed.
- **Bugs found later:** the oldest slot was wiped after every task, and one adapter gradient was exactly zero (:3-24). The component readings were withdrawn. In a one-seed, 5,000-step repeat, repairs changed gains by at most about 3 points (F/phase4_diagnostics.md:157-160).
- **Informative reference:** a learner that was *told the kind* and used the same task history reached the oracle on `tree` (0.508 vs 0.508), while the best network stayed at 0.75 or more (F/phase4_findings.md:54-66). The history held usable information there.

### Phase 5: does a short training horizon discourage self-modification?
- **Changed on purpose:** training stream length, family run length, loss weighting, gradient truncation, writable or fixed features.
- **Original hypotheses not supported:** a longer lifetime with matched switching gave -0.004 [-0.011, +0.004]; the better arm wrote *less* (0.3-0.7 times) (F/phase5_findings.md:80-99, 153-154; RAW/p5/controls_report.txt:44).
- **Replicated on 3 seeds** (F/phase5_review.md:204-211):
  - long uninterrupted runs vs short streams: -0.040 / -0.073 / -0.073;
  - learned bank with fixed features vs OM: -0.041 / -0.029 / -0.038;
  - writable features added on top: -0.015 / -0.004 / -0.010, *not* replicated under the rule.
- **Seed 0 only:** cutting the training gradient every 60 examples cost 0.084 [0.073, 0.094] (:159). The authors call this an upper bound (:171).
- **Across families:** no positive transfer for any arm or seed (:221-231). These streams held no cross-family information to use (:249).

### Phase 6: if tasks share a hidden world, does experience transfer to new classes?
- **One seed.** 5 training kinds, 4 held-out classes (quad, bump, abs, sine-two).
- **Controls:** fixed-feature bank, OM, a bank never trained on worlds, hand-coded AGOP learner, oracle.
- **Result:** world-trained banks got *worse* with same-world experience: +0.136 [0.095, 0.181] and +0.140. The bank not trained on worlds: +0.062. The hand-coded AGOP learner improved by 0.050, 37% of its ceiling (F/phase6_findings.md:23-47; RAW/p6/report.txt:12-15, 28).
- **Cause, by swap:** the learned covariance prior carries 86-98% of the world effect, and it helps only linear kinds (:80-92). Even with the true subspace supplied, carried experience still hurt by 0.11-0.19 (:107-117).
- **Verdict:** transfer, writable-feature and beat-the-conventional-learner criteria all failed.

### Phase 7: does a metric Q written during the lifetime help?
- **Modifiable:** Q, by the hand-designed AGOP write. Training learns only when and how strongly to write; it "does not invent the form of the update" (F/phase7_findings.md:48).
- **Controls:** untrained, last-task-only, no Q, Q swap, AGOP learner.
- **Result (replication seeds 1 and 2)** (:120-132; RAW/p7/rep/report.txt:7-35):
  - Claim 1, first contact with a new family: failed (2 of 4 classes on both seeds).
  - Claim 2, after 4 or 12 tasks of the new family: every rule passed. Gain -0.151 to -0.190; against no Q -0.191 to -0.219; against last-task-only -0.174 to -0.197.
  - Swapping in another world's Q removes 63% and 74% of the effect.
  - Claim 3 (3 seeds): not confirmed. Seven of eight rules passed; the absolute comparison with AGOP was -0.013 / -0.021 / -0.010 with intervals including 0 (:184-196).
- **Costs and nulls:** Q7 without experience is 0.11-0.13 worse than N7 (:146). Changing only the training objective gave +0.017 (:36).

### Phase 8 and 8b: what does the carried bank do? (evaluation only)
- **Changed on purpose:** bank carried, reset at family entry, or off.
- **Result:** with an externally imposed reset, Claim 1 passed on all 3 seeds, though absolute error on examples 1-3 was still 0.05-0.06 worse than AGOP (F/phase8_findings.md:22-46). Carrying the bank cost 0.021-0.028 (:56). Within a family the bank was worth 0.118-0.216 (:67-69).
- **Verdict:** "rung 2": a larger gain from experience than the conventional learner, not a lower first-contact error (RAW/p8/report.txt:276-281; RAW/p8b/report.txt:303-310).

### Phase 9: can the network learn *when* to reset?
- **Modifiable:** a learned gate with 193 parameters. No family labels or announcements.
- **Controls:** ungated twin, changepoint gate, oracle reset, clamped gate.
- **Result:** all five criteria failed. Learned gate vs none: -0.005 / -0.005 / -0.013; clamping the gate changed nothing (F/phase9_findings.md:13-23; RAW/p9/report.txt:5-9). An oracle reset would have cut e(1-3) from 0.859 to 0.696 (:31-32).
- **Later diagnosis:** the fresh path started with weight about 0.0025, so the gate had almost no gradient, and its evidence pointed the wrong way (:82-88). No tested within-task cue exceeded AUC 0.64 (:131-138).
- **Hand rule:** "use the fresh path for the first 3 examples" removed 89-93% of the e(1-3) gap, at a cost of about 0.04 after 12 tasks in the family (:169-180). The gate could represent this rule but did not learn it (:184-185).

### Phase 10: does outer training improve the geometry at all? (evaluation only)
- **Controls:** untrained network, online RFM, batch GP, random backbone.
- **Result:** trained minus untrained -0.006 [-0.009, -0.002]; trained minus online RFM -0.006. Both count as equivalent under the registered margin of 0.02 (F/phase10_findings.md:47-53). The gain over plain AGOP came from normalisation (-0.030) and recursion (-0.027), both conventional (:103-112). Pretrained vs random backbone: equivalent (:93).
- **Limits:** headroom was only 0.028-0.029 (:60-62). The -0.006 is small but its intervals exclude 0.

### Phase 11: can it learn an experience-dependent write rate?
- **Tasks:** stationary, gradual, abrupt and recurring worlds.
- **Controls:** the same network limited to a task-count rate; tuned conventional rules.
- **Primary: NOT MET.** Experience-dependent minus count-only: 0.000 on all seeds. Realised rates varied by at most 0.008 (F/phase11_findings.md:9-11; RAW/p11/report_conf.txt:22-24).
- **Confirmed secondary:** the learned count schedule beat the 1/(N+1) rule by 0.034-0.054 in changing settings (:13-24), but a tuned conventional rule was equivalent (difference -0.008).
- **Training is not useless:** the trained network's own readout beat the untrained one by 0.129. That is mostly calibration: with a tuned readout the difference is 0.008 (:54-59, 67).
- **Cut for budget:** six lowest-priority runs (:110).

### Phase 12, headroom and conventional alternatives (evaluation only)
- Oracle resets gained 0.002 and an oracle piecewise schedule 0.004. These are restricted oracles, so lower bounds (F/phase12_proposal.md:10-21).
- Retrieving old memories: the matched oracle gained 0.012; the causal version recovered 6% of it. Recognition AUC with perfect memories was 0.78; the trigger was the bottleneck (F/phase12_stage0_findings.md:31-35).
- None of 12 conventional write rules beat the network; primary +0.0016 / +0.0014 / +0.0016, not met (RAW/p12/s0e/report.txt:1276). True gradients at the same 5 inputs would gain 0.044 (:1282).
- With true gradients, 5 examples were as good as 10 (F/phase12_stage0e_findings.md:88-103).

### Phase 12, the learned writer: can training find a better update rule?
- **Modifiable:** an 8,519-parameter writer corrects each AGOP write. It is trained only on future-task error, then frozen (F/phase12_lw_findings.md:22-26).
- **Primary, on confirmation worlds:** -0.0083 [-0.0097, -0.0071], -0.0083 [-0.0095, -0.0071], -0.0068 [-0.0080, -0.0057]. The registered size was 0.010, so **NOT MET**, but a real improvement (:8-20; RAW/p12/lw/report.txt:82).
- **Controls:** the untrained writer equals the network. Reweighting only gains at most 0.0008 (:32-41).
- **Transfer (exploratory):** gains on four classes never used anywhere, -0.007 to -0.017 (F/phase12_lwx_findings.md:70-83). No gain when the history comes from another world (:102-111).
- **Mechanism:** in the first two tasks of a new world there is no reliable gain (F/phase12_lw_findings.md:52-63).
- **Adapting writer strength in use:** a causal rule was worse by 0.0012-0.0018 (F/phase12_gate_findings.md:86-99).

### Phase 13: mechanism, higher dimension, redesign
- **Mechanism (4 dimensions):** copying only the writer's per-task strength along the main direction kept 83-91% of the GP gain. Shuffling labels made the writer worse than no writer (F/phase13_m0_findings.md:13-46; RAW/p13/m0/report_m0.txt).
- **16 dimensions, split b:** -0.0091 [-0.0103, -0.0079], -0.0093 [-0.0106, -0.0079], -0.0079 [-0.0090, -0.0068]. That is under 3% of the total headroom (F/phase13_t16a_findings.md:27-38, 56-58). The registered primary was never run on confirmation worlds and was projected to fail (:60-65). Online RFM and other strong baselines were not run at 16 dimensions (:47-51).
- **Headroom:** the gain available from true gradients grew from 0.044 to 0.108, but the writer's share of it fell from 17% to 8% (F/phase13_head_findings.md:26-43).
- **Reachability:** no conventional estimator reached the gap from 5 examples. A GP using the current geometry scored -26% with 5 examples and +43% with 40 (F/phase13_reach_findings.md:11-30).
- **Redesign pilot: ONE SEED, development split.** Gate **NOT PASSED**. True-gradient supervision added -0.0003 [-0.0014, +0.0007]; a 4 times wider writer with richer inputs added -0.0003 [-0.0014, +0.0006]; supervision alone was worse, +0.0015 (F/phase13_r0_findings.md:12-30). The authors state this is not an information limit (:28-30).

---

## 4. Checks against raw results

**Recomputed from the stored per-stream tensors** (new cluster bootstrap, scratch script, nothing written to the repository). All match the documents to within 0.0001 on the interval ends, or to their printed rounding:

| Quantity | Recomputed, seeds 0 / 1 / 2 |
|---|---|
| Phase 10, trained - untrained | -0.0056 / -0.0062 / -0.0061 |
| Phase 10, trained - online RFM | -0.0059 / -0.0060 / -0.0063 |
| Phase 11 conf, experience-dependent - count-only | +0.0003 / +0.0001 / +0.0001 |
| Phase 11 conf, - tuned conventional rule | -0.0079 / -0.0082 / -0.0083 |
| Phase 12 writer, confirmation | -0.0083 / -0.0083 / -0.0068 |
| Phase 13 writer, 16 dimensions, split b | -0.0091 / -0.0093 / -0.0079 |
| Phase 7 Claim 2 gain (seeds 1 / 2; point values only) | n=4: -0.151 / -0.165; n=12: -0.176 / -0.190 |

**Compared with the text or JSON reports only:** headline numbers of Phases 2, 3, 5, 6, 8 (seed 0), 9, 12 Stage 0 and 0-E, and the Phase 13 checks; the reference values of Phase 4. Phase 1, 8b and the exploratory Phase 12 follow-ups were taken mainly from their findings documents.

**No arithmetic mismatch was found.** The problems are in interpretation:

| # | Statement | Problem |
|---|---|---|
| 1 | F/retrospective_2026-12-28.md:130-131: the remaining gap is "mostly missing information per task. R0 confirmed it" | R0 was one seed and says it is *not* an information ceiling (F/phase13_r0_findings.md:28-30). The retrospective itself says so at :211 and :448. Treat as a hypothesis. |
| 2 | Same file :129 compares GP with 40 examples (+0.43) to 5 examples (-0.54) | The first uses the current geometry, the second does not. Like for like it is +0.43 vs -0.26 (F/phase13_reach_findings.md:15-17). |
| 3 | Same file :83: Phase 13 "confirmed" that 5 examples x 12 tasks is the binding constraint | The Phase 4 diagnostic says its test cannot separate too little data from a weak algorithm (F/phase4_diagnostics.md:148-151, 164). |
| 4 | Same file :101-102, 217: surviving positives are matched by a conventional learner | Too strong. The learned fixed-feature bank beat OM on 3 seeds, and no tested conventional rule matched the writer. Conversely, stronger baselines remain unrun. |
| 5 | Same file :204 and F/phases7_12_assessment.md:30: the gate failed because of a vanishing gradient | A plausible later diagnosis. No gate was retrained with the gradient repaired. The offset did move, to -0.5 to -2 (F/phase9_findings.md:86). The findings say "at least partly" (:185). |
| 6 | "A hand rule removes about 90% of the gap" (same two places) | True for examples 1-3 only. It is 71-89% on 1-10, and costs about 0.04 later in the family. |
| 7 | F/phase12_lw_findings.md:64-65: the gain is "compounding over tasks" | The follow-up found it appears after 3-8 tasks, plateaus, then shrinks (F/phase12_lwx_findings.md:149-155). |
| 8 | F/phase12_gate_findings.md:103: the route to the goal "is closed" in 4 dimensions | It tested one global scalar on a frozen rule. The retrospective accepts this is narrow (:209). |
| 9 | F/phase4_findings.md:44-52 component table | Withdrawn by its own correction (:21-24). Do not quote it. |
| 10 | "Learning adds nothing" (Phase 10 shorthand) | True only for the geometry, within a 0.02 margin and with limited headroom. |
| 11 | F/phase2_findings.md:63: harm cut "by a factor of about 20" | Compares 20,000 steps with 40,000. At equal steps it is roughly 14. |
| 12 | F/phase12_stage0_findings.md: observation count explains 28% of the gap | A later test shows it is an interaction with gradient estimation, not a separate limit (F/phase12_stage0e_findings.md:101-103). |

---

## 5. The six candidate explanations

"Manipulated" means an experiment changed that factor on purpose. Numbers here without a citation are the ones cited in section 3 under the phase concerned. Each verdict is about the *narrower* failures that were measured. For the missing *recursion*, all six are hypotheses, because recursion was excluded by design.

### (1) Insufficient prior knowledge in the modifier: PARTLY SUPPORTED (task structure only)
- **For:** supplying structure by hand produced the largest gains: the strategy memory (-2% to 77%), Q against no Q (-0.16 to -0.22), normalisation plus recursion (-0.057). A learner told the kind matched the oracle on `tree`, where networks stayed far away.
- **Against:** a pretrained backbone was no better than a random one (F/phase10_findings.md:93). Hand-supplied knowledge did not create open-ended improvement.
- **Manipulated?** Knowledge of *task structure*: yes, but mixed with added expressiveness, because each addition was also a new component. Knowledge of *how to improve models*: never. For our actual question this is **hypothesis only**.

### (2) Insufficient learning feedback: PARTLY SUPPORTED, with clear counter-evidence
- **For:** cutting long-range training gradients cost 0.084 (one seed, upper bound). Shuffled labels destroy the writer's gain. The gate received almost no gradient.
- **Against:** a late-weighted loss did not help (one seed). Restoring a zero gradient changed little (one seed). Direct true-gradient supervision added -0.0003 (one seed). A new training objective alone did nothing.
- **Manipulated?** Yes, for outer-training feedback, mostly on one seed. Never for the feedback that matters here: "did this change to the learning rule make later learning better?" No arm received that signal during use.

### (3) Restricted modification expressiveness: PARTLY SUPPORTED
- **For:** a writer that can change directions beat one that can only rescale by 0.006-0.008 on 3 seeds (they also differ in size and inputs, F/phase12_lw_findings.md:37-39). Adding Q made possible what the bank could not represent. The design cannot express a change to its own rule.
- **Against:** more freedom often went unused: writable features (at most 0.015, not replicated), an experience-dependent rate (unused), a 4 times wider writer (null, one seed), and a gate that could represent a good rule but did not learn it.
- **Manipulated?** Yes, for memory and write form. The critical case, letting the rule change itself, was never manipulated.
- **Reading:** expressiveness was sometimes necessary and never sufficient.

### (4) Limited task diversity: HYPOTHESIS ONLY
- **Consistent with it:** training always used about 3-5 synthetic kinds, mostly in 4 dimensions (F/phase4_log.md:15-16; F/retrospective_2026-12-28.md:79, 84). Phase 1's networks failed on an unseen type of situation, and switch training repaired this in one architecture.
- **Against a simple "more variety helps" reading:** adding shared worlds to training made held-out transfer *worse* (+0.062 to +0.136, one seed). Long runs of *one* family, which is less variety inside a stream, helped.
- **Manipulated?** The training *distribution* was, and it had large effects in both directions. The *number or breadth* of families never was. No dose-response curve exists.

### (5) Excessive verification cost: HYPOTHESIS ONLY (untested)
- **For:** cost limited the researchers: a 100 CPU-hour cap, six runs cut, one-seed pilots, unrun baselines (F/phase11_findings.md:100-110; F/phase13_t16a_findings.md:47-51).
- **Against:** no registered null was decided by running out of budget. The system had no accept-or-reject step, so verification cost could not limit it.
- **Manipulated?** No.
- **Related but different:** evidence was *noisy*. The best writer strength at one probe did not predict the best four tasks later (F/phase12_gate_findings.md:95-98).

### (6) Inadequate mechanism for accumulating discoveries: PARTLY SUPPORTED for task knowledge, HYPOTHESIS ONLY for improvement knowledge
- **For:** accumulation is causally important: Q across tasks vs last task only -0.10 to -0.20; the slow store helped; the bank was worth 0.12-0.22 within a family.
- **Also:** *what* is carried matters. Carrying the wrong family prior hurt. Causal retrieval recovered only 6% of a small available gain.
- **Manipulated?** Yes, for facts about a world or family. No store of *discovered improvement rules* ever existed.

### Summary

| Explanation | Narrow failures | Missing recursion / improvement knowledge |
|---|---|---|
| 1 Prior knowledge | partly supported | hypothesis only |
| 2 Feedback | partly supported, mixed | hypothesis only |
| 3 Expressiveness | partly supported | excluded by design, so not tested |
| 4 Task diversity | hypothesis only | hypothesis only |
| 5 Verification cost | hypothesis only | hypothesis only |
| 6 Accumulation | partly supported (task knowledge) | hypothesis only |

None is contradicted outright. Specific strong versions are: "larger writes are better", "longer lifetimes alone help", and "more writer capacity helps" (the last on one seed).

---

## 6. Explanations the data support better

1. **The rule was frozen, with no propose-test-keep loop.** A fact of the design. It is sufficient to explain the missing recursion.
2. **Little headroom in what was being learned: supported by experiment, in this setting.** Restricted oracles for the write rate gained 0.002-0.004. The learned geometry was within 0.03 of the oracle in Phase 10. This does *not* apply everywhere: 0.108 remained in 16 dimensions.
3. **A conventional rule was already about as good: supported.** B6 in Phase 3, online RFM in Phase 10, a tuned rule in Phase 11, a constant recursion strength.
4. **Harm from carried family knowledge: supported causally** by swaps and resets in Phases 6-8. Training taught a family-specific prior that was then applied where it did not fit.
5. **Weak evidence inside a five-example task: supported for the signals tested** (AUC at most 0.64 for when to reset, 0.78 for recognition; writer direction cosine about 0.5). Not proven to be a limit in principle.
6. **Optimisation failure: likely for the Phase 9 gate,** since a better rule was representable but not learned. No repair was trained, so not proven.
7. **Implementation bugs: real in Phase 4.** They invalidated component readings but not the headline null.

## 7. Positive results that survived their controls

| Result | Strength | Limit |
|---|---|---|
| Switch training removes the Transformer's cross-family harm | 3 seeds | one architecture of three |
| Training on long uninterrupted runs improves late adaptation | 3 seeds, 0.04-0.07 | same family only |
| Learned bank updates beat the hand-coded mixture | 3 seeds, 0.03-0.04 | one conventional comparator |
| Q written in the lifetime speeds later learning of new families; the swap shows Q carries it | 2 replication seeds plus re-tested pilot weights; Claim 3 worlds on 3 seeds | the write rule is hand-designed; needs some target-family tasks, or an imposed reset |
| Learned count-based rate beats 1/(N+1) in changing worlds | 3 seeds, confirmed | a tuned conventional rule matches it |
| Learned writer improves the update rule and transfers to unseen worlds and classes | 3 seeds, 0.007-0.008, confirmed | below its registered size; learned outside the lifetime, then frozen |

The last is the closest thing here to transferable improvement knowledge. It is one narrow skill: how strongly to trust each task's write.

## 8. What this means for our question

**Supported by these experiments**
- Outer training can find a small update-rule improvement that works on unseen function classes from the same kind of world.
- Learned components tended to tune a form supplied by hand. No new form of update was discovered. None was allowed to be, so this is not evidence that networks cannot do it.
- Checking the available headroom and testing a strong hand-written rule *before* training would have predicted several nulls.

**Still hypotheses**
- That training a generator on the outcomes of many model changes would give it general improvement principles.
- That broader families of learning problems would force a general rule rather than a family-specific one.
- That storing and testing discovered rules would make later discovery better.

**Never measured here**
- Whether a system gets better at *finding* improvements.
- Whether improvement knowledge transfers between different models, architectures or kinds of modification.
- Whether learning from failed modifications helps: no failed modification was ever recorded and fed back.

No architecture is proposed here.
