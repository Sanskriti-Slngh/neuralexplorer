# 03. How to show that successive generators get better at discovering improvements

Written 2026-12-30. Extends notes 01, 02, 06, 10 and 11 of `How RSI systems acquire improvement knowledge/` and the report. Nothing was trained or run except a small CPU power calculation.

**Marks.** [M] measured in the source. [C] claimed by its authors. [I] my inference. [note NN] = taken from our earlier note, not re-read now. † = 2026 paper with no replication that I know of. Sections 1 to 6 are findings, with inferences marked. **Sections 7 to 9 are inference throughout.**

## 1. Short answer

1. **The full claim is still open, but more of it is taken than note 10 says.** I found no work in which a *trained* generator is compared across *several* generations, on *held-out kinds of model-improvement problem*, at matched budget, with a measure of whether its improvements are of new kinds. Four works found or read more closely now each cover a larger part of this than the report credits (section 2).
2. **The nearest threat is R3.** A 27B model that edits its own weights, evolved for four generations on repairing small control networks, repaired networks from an unseen environment better than its ancestor, and also improved a 9B maths model more. Its authors name the missing experiment as future work: multi-round comparison with frozen-proposer and random baselines on reserved tasks.
3. **The comparison design is no longer new either.** RSI-Compass (11 Dec 2026) has published the matched two-branch protocol and says its results are still being collected.
4. **What remains distinctive is the combination of held-out kinds, several generations, and a separation of "can now express it" from "now finds it sooner".** The one study I found that separates the last two does so in a synthetic rule-inference task.
5. **Our budget cannot show recursion.** 100 to 250 learner runs can detect a large one-step gain (about 0.10 utility or more over 8 families). They cannot detect a realistic second-step gain, and one training lineage cannot support a claim about "generators" at all.

## 2. New work, Sept to Dec 2026: what decides the novelty claim

| Work | Improver's weights trained? | Generations compared | Held-out unit | Same-start, matched budget? | Result | What it lacks |
|---|---|---|---|---|---|---|
| **[R3](https://arxiv.org/abs/2612.35479)**† v2, 22 Dec | Yes, self-edited | 0 against 4 (0 to 3 in one arm) | 1 unseen control environment; maths on another model | Yes at test | Better on both (below) | Frozen-proposer lineage; middle generations on transfer; more than one lineage; kinds of edit |
| **[MedicalRSI](https://arxiv.org/abs/2611.26806)**†, 19 Nov | Yes, RL, 10 rounds | Round 1 against 10; before against after RL | Unseen clinical workflows, 7 new solvers, 1 new database | Same solver; budget not checked | Trained improver adds 6.5 to 17.6 points over its pre-RL self (Sec. 3.4) | Improves scaffolds, not models; I found no round-by-round transfer |
| **[ErrorBook-RSI](https://arxiv.org/abs/2612.16674)**†, 10 Dec | No | 0 against final | Unseen parents; 1 other domain | Yes | See section 3 | One 3-generation run per arm |
| **[Grounded robot RSI](https://arxiv.org/abs/2611.39595)**†, v2 2 Dec | No | 0 against 1 | 11 task families, 5 of them near relatives | Yes, 3 fresh runs each | +63 and +76 passes of 297, but p = 0.15 and 0.10 over runs (Sec. 8.4) | One step |
| **[RSI-Kernel](https://arxiv.org/abs/2612.33075)**†, 20 Dec | No | 2, inherited against rewritten | 2 unseen operators | Yes, same feedback and updater budget | +0.60 and +1.19 in one replicate, **-4.26 and -5.28 in the other** (Sec. 3.4) | Sign not stable |
| **[PESCO-RSI](https://arxiv.org/abs/2612.11856)**†, 7 Dec | No | 3 proposers | 5 unseen Lean cohorts of one kind | Yes, K = 27 | 0/5, 4/5, 5/5 promotions (Table 3) | Cohorts nearly identical; new predicate builder apparently supplied by the authors [I] |
| **[FreeEvolve](https://arxiv.org/abs/2610.09197)**†, Oct | No | Seed against final | Fresh agents, other environments | Partly checked | +6.9 points over the seed skill (abstract) | Not generation by generation |
| **[Seed agent](https://arxiv.org/abs/2612.12330)**†, 8 Dec | Small fitted models, not a language model | Up to 21 cycles | Fresh worlds in 7 areas | Yes, ablations | See section 5 | Synthetic; menu of 6 procedure settings; its improver barely changed |
| **[RSI-Compass](https://arxiv.org/abs/2612.18769)**†, 11 Dec | Not required | Protocol for 2 | Near-transfer partner tasks | Yes, by design | One-step results only | "Tier 2" recursion results "are ongoing beyond v0.1" |

- **R3, Acrobot.** [M] Over nine paired sessions, generation 4 averaged 0.3892 and generation 0 averaged 0.0689 (Sec. 4.1, Table A1). There were only three controllers, and generation 0 submitted one valid patch of nine. The authors say they cannot separate repair quality "from the ability to submit on time".
- **R3, maths transfer.** [M] Patches by the control-trained editor added 2.24 points [0.46, 4.03] to a 9B model, against 0.66 [-1.12, 2.40] for generation 0 (Table 3). One selected patch per editor. The intervals cover problems, not repeated searches.
- **R3, second-order test.** [M] Given the same starting weights, generation 4 wrote a successor scoring 0.1824, against 0.1763 for generation 0 and 0.1719 for a random edit under the same constraints (Table 2). Unedited: 0.1652. Development panel only. The random edit alone gives about 40% of generation 4's gain [I].
- **MedicalRSI.** [M] Keeping the round-1 solver but using the last round's harness adds 10.1 points on one base model; the text implies 16.0 on the other (Sec. 3.3, Fig. 5). [I] This is a later improver beating an earlier one, but part of it may be co-adaptation with the solver, and I did not find it broken down by unseen workflow.
- **Earlier loop of the same shape.** [LLM as architecture designer](https://arxiv.org/abs/2601.02997) (Jan 2026) fine-tunes a model on its own successful, code-novel networks for 22 cycles. [M] Mean one-epoch CIFAR-10 accuracy rose from 28.1% to 51.0%, and plateaued after cycle 18 (abstract, App. G). "Transfer" means running the whole loop again on CIFAR-100 and SVHN, so the generator is not tested on something unseen [I]. The authors say code novelty does not guarantee functional novelty.

**Verdict [I].**

| Statement | Chance that no published work shows it |
|---|---|
| Trained generator, three or more generations, held-out *kinds* of model improvement, matched budget, **and** new kinds of improvement measured | about 88% |
| The same without "new kinds" | about 70%, down from 80% in note 10 |
| A later trained improver beats its earlier self on some held-out setting | Already published (R3 weakly, MedicalRSI for scaffolds) |

These are judgements. What we could claim is the *controlled demonstration*, not the idea.

## 3. How improver quality has been measured, and what "unseen" meant

### Takeaway
Most designs use one of three measures: gain from a fixed start with the improver frozen (imp@k), average or best reward of n proposals, or final score of a full search. "Unseen" usually means new instances or sizes. Whole kinds withheld are rare.

| Work | Measure | "Unseen" means | Distance [I] | Main missing controls |
|---|---|---|---|---|
| [HyperAgents](https://arxiv.org/abs/2603.19461) | imp@50, improver frozen, 5 runs [note 01] | Another domain (maths grading) | Far task, but a format failure at the start | Informed starting improver; restored feedback; one-sided test |
| [RSI-Opt](https://arxiv.org/abs/2610.32026)† | Improvement over baseline optimizer | 3 held-out ML tasks, 3 PDE tasks [note 02] | Medium | Matched-budget search from generation 0, acknowledged; one evolution run |
| [MLExpert](https://arxiv.org/abs/2610.22344)† | Medal rate; verifier reward | 12 component-design tasks in 12 domains (Fig. 4) | **Far** | RL's share not separated on these; one generation |
| [EFT](https://arxiv.org/abs/2606.29082) | Final search score, 3 seeds | New tasks in the same 5 domains, close relatives kept [note 10] | Near | Teacher used directly at equal cost |
| [Agentic-TTT](https://arxiv.org/abs/2610.12002)† | Utility of the chosen update, 3 runs | Whole domains withheld [note 10] | Medium to far | Cannot leave a five-method menu |
| [LM2LM](https://arxiv.org/abs/2610.23344)† | Avg@4, Best@4, real runs | "model size or training budget" (App. C.1), plus one family of 2 tasks | Near; one medium | Shuffled outcomes; repeated training; frozen-proposer data collection |
| [ThetaEvolve](https://arxiv.org/abs/2511.23473) | Best and mean score | Two other maths constructions | Near | Format-only reward not tested on transfer; best run of 3 chosen |
| [VeLO](https://arxiv.org/abs/2211.09760) | Speed against tuned baselines | 83 mostly small tasks (Sec. 4.1), then 6 larger MLCommons tasks (Sec. 4.2) | Near, then far in scale | Independent test disagrees [report 2.3] |
| [DreamCoder](https://arxiv.org/abs/2006.08381) | **Held-out accuracy after every cycle**, 20 cycles, 5 runs (Fig. 6) | New tasks, same domain | Near | A new library is grown per domain |
| [Meta-World](https://arxiv.org/abs/1910.10897) | Success on withheld task types | New manipulation tasks (ML10, ML45) | Medium | One generation |
| [Improving the Improver](https://arxiv.org/abs/2612.14010)† | Every generation 0 to 8, same reference (Table 1) | New tasks; other benchmarks | Near and medium | One lineage per setting, as far as I found |

**The most useful templates.**
- *DreamCoder* is the best curve-by-cycle design. [M] It includes a baseline that stores whole solutions without compressing them, which is the memory-only control most later work omits.
- *Improving the Improver* tests every generation from the same reference. [M] Generation 1 already matches generation 8's accuracy on its best benchmark (Sec. 5.1.1). An endpoint-only test would have hidden that the later rounds added nothing.
- *Robot RSI* names near-relative families, measures noise first (20 of 51 tasks changed outcome between identical runs, Sec. 6.3), and analyses at run level.
- *SelfImprove-Bench*† has a ladder from replay to games of another category. [M] Cross-category gain was positive in five of eight directions, with some clear harm ([Sec. 4.2, Fig. 4](https://arxiv.org/abs/2611.02797)).

**Meta-RL lesson.** [M] On Meta-World's withheld task types, MAML and RL2 reached 35% and 31% (ML10) and 39.9% and 33.3% (ML45). In [Procgen](https://arxiv.org/abs/1912.01588) agents needed "as many as 10,000 levels" to close the gap for new *instances* of one game. [I] Many instances buy instance transfer; they say little about new kinds.

**ErrorBook corrects a claim in our report.** Report 2.2 says nobody has rerun the HyperAgents maths transfer with a repaired starting point. This study did, for output format.
- [M] From the raw start, the evolved improver gained 55.8 points and the original gained 0. From a format-repaired start (62.7%), the evolved improver still beat the original, by 5.6 points (p = 0.0159, 5 runs per cell).
- [M] Both ended *below* the repaired start: 58.8% and 53.2% (Table 1).
- [I] So about nine tenths of the headline gap was a broken starting point. A real advantage remains, but it means "does less harm". I did not check whether the original improver was also told where past results are.

## 4. Controls that are usually absent

| Control | Question it answers | Who has it | What happened |
|---|---|---|---|
| Frozen generator, equal compute, over rounds | Is recursion worth anything beyond more search? | [Zhao and Ou](https://arxiv.org/abs/2612.04773)†; [Self-WSP](https://arxiv.org/abs/2611.28833)†; our 9D, 9F, 9G | +0.003 [-0.027, +0.032]; no clear benefit; about 0 |
| Partly frozen (stop at round t) | Do later rounds matter? | Improving the Improver | Best stopping point differs by task |
| Memory only | Did the generator learn, or only store? | DreamCoder; [Continual AutoResearch](https://arxiv.org/abs/2611.05108)† | See next row |
| Shuffled memory | Does the *content* of experience matter? | Continual AutoResearch, one stream (Sec. 5.5) | Matched cards helped the first attempt for three of the agents; final results changed little |
| Random edits, same constraints | Is the learned part needed? | R3, Self-WSP | R3: about 40% of the gain. Self-WSP: equal on GSM8K, worse on MATH |
| Best-of-n from the start generator | Is it just more tries? | [Simple Baselines](https://arxiv.org/abs/2602.16805) [report 2.6] | Often competitive |
| Restored feedback, informed prompt | Was the start artificially weak? | [Waiting for Gödel](https://arxiv.org/abs/2612.06167)†; ErrorBook | Gap narrows a lot |
| "Nothing withheld" start | How much growth is regaining what was removed? | Seed agent | 30 to 44% of the full agent's growth |
| Larger budget for the frozen arm | Better search or wider reach? | Seed agent (time- and scan-matched) | Cheaper rules beat the acceptance test |

[M] An audit of 114 studies found that only 4 of 26 papers claiming a better improver compare earlier and later improvers from the same start at a matched budget, and lists compounding as not measured ([2610.27610](https://arxiv.org/abs/2610.27610), Sec. 6.2).

[I] No single paper I read has frozen-proposer, shuffled-experience and informed-start controls together.

## 5. Expansion of reach, as opposed to better search

### Takeaway
One study separates the two cleanly. For a language model that writes code, "beyond the menu" needs a different definition, because code can already express everything.

**Seed agent (2612.12330).** An agent infers hidden rules from a catalogue. It can fail because the answer lies outside the part it scans (search), or because its primitives cannot express the answer (reach).
- [M] The starting language omits two of nine primitive families, by design. Ten sealed seeds, gates set beforehand.
- [M] Without learned guidance, growth was 2% of the full agent's; without invention of primitives, 64% (abstract).
- [M] On problems that need the missing families, removing invention left 7.4 to 11.8 tasks solved per world, against 17.2 to 22.7 (three seeds, Table 8 text).
- [M] A cost of expansion: in one development run, the larger language diluted search, and untrained combinations fell from 20.5 to 18.6 tasks per world.
- [M] 56 of 111 invented primitives were behaviourally new, meaning they matched none of the withheld ones.
- [C] The author calls this improvement of state, not recursive self-improvement. [I] Primitives come from a fixed grammar, so people still bound its reach.

**DreamCoder** also starts from generic operations and grows a library that then solves most of a set of physics equations. [M] Deeper libraries go with more tasks solved (Fig. 6B). [I] A library adds no expressive power in principle. It makes some solutions short enough to find.

**Open-endedness** has been defined as producing things that are both novel and learnable to an outside observer ([Hughes et al.](https://arxiv.org/abs/2406.04268)). [I] Novelty depends on the observer, so fix the reference set first.

**Working definitions [I].**
- *Strict expansion*: the solution is not in the closure of the earlier generator's language. Provable only for a restricted language, by enumeration or a closure argument.
- *Effective expansion at budget B*: the earlier generator, given B samples, does not produce the mechanism, and the later one does. This is always relative to B, so report hit rate against budget at 1x, 10x and 100x.
- *Better search*: both reach it, the later one sooner.
- Proposals are cheap to sample without running a learner. If a mechanism appears 0 times in 3,000 samples from the first generator, its rate is below about 0.1% (95% bound, 3/n). This test costs no learner runs.
- Whether two proposals are the "same mechanism" must be judged by behaviour, not by code text (see the companion notes and note 11).

## 6. Saturation, forgetting, collapse, gaming, and small-sample statistics

**Saturation and collapse.**
- [M] RSI-Opt: held-out ML score +8.71, +9.75, +7.51, +8.23 while the training score kept rising [note 02].
- [M] LM2LM saturates on its main tasks after the second calibration (App. G.1). Its reward model degrades without fresh real runs [note 02].
- [M] RL on real outcomes: from 51 to 119 of 128 ideas were one of two simple ideas [note 02].
- [M] R3: 56.8% gain on the selection panel, 8.3% on fresh seeds. The first two generations were *below* the start on fresh seeds (Table 1).
- [M] [RSIBench](https://arxiv.org/abs/2612.41450)†: in two 30-round searches nothing was accepted after round 4.
- [M] MetaRSI's per-step lead shrinks 2.3, 1.5, 1.0, 0.7 [note 10].
- [I] A shrinking gain does not prove a weaker improver, because less room remains ("Waiting for Gödel" agrees). Restart every generation from the same start.

**Gaming and selection noise.**
- [M] In greedy self-improvement loops, the current best was overstated by 13.6 ± 1.7 points after 11 to 20 generations with 16 selection items, and by 1.7 ± 0.6 with 256 ([Winner's Curse](https://arxiv.org/abs/2610.09239)†, Sec. 5.2).
- [M] Across seven evolution methods, selection picked the better of two candidates about half the time ([Resolution Hypothesis](https://arxiv.org/abs/2611.23068)†, Sec. 1, 5.2).
- [M] All 19 systems in [RSI-Exam](https://arxiv.org/abs/2612.12838)† scored 8.1 to 20.4% lower on hidden than on visible inputs. The score is never returned during the run.
- [M] Seed agent: accepting everything grew as much as testing, but let in more harmful changes (58 of 210, against 10 of 117).

**How many families and seeds.**
- [M] Randomisation tests with few clusters can take only a few p-values, and bootstrap methods can over- or under-reject badly when treated clusters are few ([MacKinnon and Webb](https://www.econ.queensu.ca/sites/econ.queensu.ca/files/qed_wp_1404.pdf), abstract, Sec. 1).
- [I, arithmetic] With paired sign-flips the smallest one-sided p is 0.0625 for 4 families and 0.031 for 5. Two-sided, 6 are needed. With separate runs per arm, 3 against 3 gives 0.05 at best.
- [M] [Agarwal et al.](https://arxiv.org/abs/2108.13264) show that point estimates from a few runs mislead, and recommend interval estimates.
- [M] Zhao and Ou needed 30 paired blocks, found more variance than planned (SD 0.095 against 0.064), and their positive control failed. A null without a working positive control is weak.
- [M] The robot study's lesson: pooled over episodes the result looked decisive, over runs it was not.

**Sequential testing.** PESCO-RSI uses tests that stay valid when one stops early, plus a holdout that each candidate may touch once. [I] Sensible for *accepting changes inside* the loop. For the final claim, a fixed-size test on sealed families is simpler and has more power.

**Generated families.** Seed agent, SelfImprove-Bench and Procgen generate instances, but people wrote the kinds. [I] So the number of kinds, not of instances, sets the sample size.

## 7. A minimal convincing protocol (inference)

**Three claims, tested separately.** Each can be true without the others.

| Claim | Contrast |
|---|---|
| Transfer: the trained generator is better on unseen kinds | G1 against G0 |
| Recursion: learning from a better generator's experience helps further | G_t against G_t-frozen, below |
| Expansion: new kinds of improvement become reachable | Hit rate by budget, on kinds the start cannot reach |

**Arms.** All start from the same G0 and get the same learner runs, training steps and proposal tokens.

| Arm | Description | Rules out |
|---|---|---|
| **A. Recursive** | Each round, the *current* generator collects experience, then is trained on it | |
| **B. Frozen collector** | Same training, but all experience is collected by G0 | "More data" as the explanation. **A minus B is recursion** |
| C. Memory only | G0 never trained; sees the same records in its prompt | Storage |
| D. Shuffled outcomes | As A, with outcomes permuted within family | Style, length and format effects |
| E. Extra search | G0 spends the training budget on more proposals | Best-of-n |
| F. Informed start | G0 with a strong human prompt and complete feedback | A weak start |
| G. Random legal proposals | | A narrow or easy space |

**Held-out families.**
- Define a *kind* by the mechanism that limits the learner and the type of change that relieves it, not by data set or size.
- Seal at least 12 kinds before any training. Record for each its nearest training kind, and report near and far ones separately.
- Qualify each beforehand with a human-written fix: it must have room to improve, and the best fix from the training kinds must *not* solve it. Otherwise "transfer" is only repetition.
- Include some where the usual fix *hurts*, and some healthy learners where the right answer is no change.
- At least a third should need a primitive that G0's restricted language lacks. Add a "nothing withheld" start to measure how much is regained and how much is new.
- Someone other than the designer should write some kinds. Held-out scores are never returned.

**Budget.** Charge everything: experience, failed runs, training, checks. Report the break-even point, meaning how many new problems are needed before training costs less than extra search.

**Primary statistic.** For lineage r, generation t and family f, let J be the mean share of available room closed by n unselected proposals, always from the same start. The primary quantity is **J(A, last) minus J(B, last)**, averaged over families, with lineages and families both treated as random. Best-of-k is secondary, and must be rescored on fresh streams.

**Order of tests** (each only if the last passes, so no correction is needed): G1 above G0; A above D; A above B at the last generation; then two *successive* gains, G2 above G1 and G3 above G2, for any use of "progressive".

**What would falsify it.**

| Outcome | Conclusion |
|---|---|
| A equals B | Training helps; recursion does not |
| A equals D | The content of the outcomes was not learned |
| A equals C or E | Memory or search is enough |
| F closes the gap | The start was artificially weak |
| Gain on near kinds only | Transfer within kinds, not across |
| G1 above G0, then flat | One step of improvement, not progressive |
| G0 finds the same mechanisms at 10x to 100x samples | Better search, not expansion |
| New code, same behaviour as known fixes | No new mechanism |
| Human fix does not register | The test is insensitive; no conclusion |

**Size.** With the assumptions in section 8, five lineages by 12 families by four proposals detect about 0.10 utility with 80% power, at 480 learner runs for the primary contrast. Eight by 12 detect about 0.08 at 768 runs. All arms, generations and experience collection come to a few thousand runs. At about two minutes each, 2,600 runs are roughly 85 GPU-hours.

## 8. A precursor with 100 to 250 learner runs (inference)

**What it can decide:** whether one round of training on real outcomes makes this generator propose better changes for unseen kinds, and whether the outcome content is the reason. **What it cannot decide:** recursion, progress over generations, or anything general about generators, because there is one lineage.

| Step | Learner runs |
|---|---|
| 0. Sample thousands of proposals from G0 per family; measure which mechanisms ever appear | **0** |
| 1. Qualify 8 held-out kinds: baseline and human fix, 2 streams each | 32 |
| 2. Collect experience on training kinds with G0 | 40 |
| 3. Test G0, G1, and G1 trained on shuffled outcomes: 8 kinds x 4 proposals x 3 arms | 96 |
| **Core total** | **168** |
| 4. Optional: G1 collects 40 more, G2 tested on the same 32 cells | 72 |
| **With option** | **240** |

- At a measured mean of 116 s per run, 240 runs take about 7.7 hours; at 3 minutes, 12 hours. Generator training and sampling are extra and not estimated here.
- Proposals that turn out identical share one learner run, so real cost is probably lower.
- Use the same streams for all arms, and fresh streams for anything selected.
- LM2LM found that fine-tuning on a few hundred real outcomes did *worse* than no training [note 02]. Forty outcomes may simply be too few. That is the main risk, and a null here would not be evidence against the general idea.
- Step 0 comes first because it can remove the premise: if G0 already produces every needed mechanism, there is nothing to expand and only selection is being tested.

**Stop rules, set in advance.** Stop if fewer than 6 of 8 kinds qualify; if the human fix is not detected; or if G1 does not beat both G0 and the shuffled arm.

### Power calculation

Standard-library Python, CPU, 1,500 simulated studies per cell, one-sided exact sign-flip test over families at 5%.

**Assumptions.**
- *Noise.* From the 8 single-fault learners already saved in `results/modelrsi/h2/diagnosis/runs.json` (learner scores only, no model replies). The change in utility against the healthy learner varied across 4 paired streams with SD 0.05 to 0.16, root mean square 0.09. That implies about 0.064 per run. It mixes seed noise with real differences between streams.
- *Spread between proposals from one generator:* SD 0.10. **A guess.** It matters most.
- *Spread of the true effect across families:* SD 0.03 or 0.08. **A guess.**
- Normal errors, and families that are truly independent, which hand-made families may not be.

| Families x proposals per arm | Runs for 2 arms | Power at true gain 0.05 | 0.10 | 0.15 |
|---|---|---|---|---|
| 5 x 4 | 40 | 0.13 to 0.19 | 0.34 to 0.49 | 0.59 to 0.80 |
| 6 x 4 | 48 | 0.20 to 0.31 | 0.55 to 0.74 | 0.83 to 0.95 |
| 8 x 2 | 32 | 0.18 to 0.25 | 0.52 to 0.65 | 0.83 to 0.93 |
| **8 x 4** | **64** | **0.29 to 0.39** | **0.69 to 0.88** | **0.94 to 0.99** |
| 8 x 6 | 96 | 0.34 to 0.51 | 0.77 to 0.96 | 0.97 to 1.00 |
| 10 x 4 | 80 | 0.37 to 0.48 | 0.80 to 0.94 | 0.98 to 1.00 |

Ranges run from the larger to the smaller family spread. Requiring G1 to beat *both* G0 and the shuffled arm has lower power than any single entry.

**Readings.**
- Planted faults in our saved data mostly cost 0.04 to 0.52 utility. Large ones are easy to detect; subtle ones, more like real improvement, are not.
- A second-generation gain of 0.05 would be missed more often than found, so a flat G2 means nothing at this size.
- Treating proposals as independent, instead of families, raises false positives from 5% to about 15% with 4 families x 8 proposals, and to 26% with 4 x 30 (family spread 0.08).
- Picking the best of 4 useless proposals, each measured on two streams, looks like a gain of about 0.065. Best of 16 looks like 0.11. Hence the rule about fresh streams.

For the full study I used spreads of 0.04 between lineages, 0.06 between families and 0.04 for their interaction. These are also guesses, and the precursor cannot estimate the first.

## 9. Consequences for the direction (inference)

1. **Do not claim novelty for** a trained improver that transfers, a weight-editing improver evolved over generations, a same-start improver comparison, or a matched two-branch protocol.
2. **Defensible claim if the full protocol succeeds:** the first controlled demonstration, with frozen-collector and shuffled-outcome arms, that later generations discover better on withheld *kinds* of model improvement, separating reach from search.
3. **A clean null would also be useful.** Most nulls so far concern frozen language models editing scaffolds. A powered null for trained weights would be new.
4. **Menu or composable primitives?** A restricted, enumerable language allows strict proof of expansion but limits what counts as interesting. Free code allows only the budget-relative version. A small typed language with a few primitives withheld is the only option I see that makes the reach test decidable at our scale.

## 10. Corrections to earlier notes and the report

1. **Report 2.2** ("nobody has rerun the maths transfer test with an informed starting improver"): partly out of date. ErrorBook-RSI reran it from a format-repaired start (section 3).
2. **Report 2.4 and 5.1 on R3** quote only +0.0053. That omits the four-generation transfer to an unseen environment and to maths. Note 04 mentions Acrobot but not the maths transfer. R3 belongs among the closest systems.
3. **Note 10, section 7** says a trained proposer beating its earlier self is shown for scaffolds in "One step, on mostly the same tasks". MedicalRSI goes further: ten rounds, unseen workflows, new solvers.
4. **Note 10's 80%** for the weaker gap should be about 70%.
5. **Note 10** had read only the abstract of the robot study. Its improver step was tested on 11 held-out families, and its run-level p-values are 0.15 and 0.10.

## 11. Search record and limits

- **Searches.** About 47 Hugging Face paper queries (recursion over generations, trained proposers, benchmarks, controls, weight editing), 9 web searches on novelty, and an arXiv interface run in which 4 of 8 queries failed. About 35 abstracts read. No Google Scholar or OpenReview search.
- **Depth.** Main text largely read: ErrorBook-RSI, PESCO-RSI, R3 (method and results). Results and method sections read: Seed agent, robot RSI, RSI-Kernel, Skill∞. Targeted passages only: MedicalRSI, RSI-Compass, SelfImprove-Bench, RSIBench, RSI-Exam, FreeEvolve, Continual AutoResearch, Winner's Curse, Resolution Hypothesis, DreamCoder, Meta-World, Procgen, Agarwal et al., MacKinnon and Webb.
- **Also seen, not placed in the tables.** [Skill∞](https://arxiv.org/abs/2610.35434)† refines a text meta-skill, then reuses it: 60.7% against 55.9% without self-improvement (Table 1). One refinement phase, and I did not find an overlap check. [Self-Improvement Memory](https://arxiv.org/abs/2611.18856)† adds 2.36 points over ten paired runs by carrying the optimizer's edit history (abstract).
- **Not checked.** No code or data was run or inspected for any paper. PESCO-RSI and Seed agent are very small-team preprints; treat them with extra care.
- **Numbers** were read from extracted PDF text; some tables lose their layout. Figures were not measured.
- **Likeliest miss:** a trained improver tested over generations outside the "recursive self-improvement" vocabulary, for example in heuristic design or chemistry.
