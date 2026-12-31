# 10. Closest systems and a systematic gap search

Written 2026-12-30. Follows the report `reports/How RSI systems acquire improvement knowledge.md` and note 09. No architecture is proposed here.

**Question.** Is there published work in which a NEURAL generator (a) learns improvement knowledge from outcomes across several MODEL-improvement problems, (b) is tested on held-out problem families, and (c) then becomes measurably better at discovering new kinds of improvement over repeated rounds?

**Marks.** [M] measured in the paper. [C] claimed by its authors. [I] my inference. Quotes are verbatim from the PDF text and were checked by script (section 6).

**Short answer.** I found no work that does all three. But the report understates how much of (a) and (b) is done, and it missed one swap test of a proposer whose own weights changed. The gap is now almost entirely (c).

## 1. The five papers, read in full with appendices

### 1.1 MetaRSI (2609.06396v2, 9 Sep 2026, Tan et al.)

- **Controls.** [M] Two copies of one released system, one improved by the original improver and one by the meta-updated improver, same budget. The first step gains 4.9 and 7.2 points. The report has this right.
- **Seeds.** [M] "every reported number is the mean over five independent outer seeds" (2609.06396). I found no SD or interval anywhere in it.
- **Where the headline comes from.** [I, arithmetic] The five-term totals (26.2 and 20.7) both include the same +10.9 of term 1. The meta-updated arm's own lead is 15.3 against 9.8 over terms 2 to 5, and its lead per term shrinks: 2.3, 1.5, 1.0, 0.7. The total lead grows; the advantage per step does not.
- **Test problems.** New instances of the same four benchmarks. Not new tasks or families.
- **What was learned.** Instruction text that directs the improver. [C] "What the meta-update changed is the size of the step, not where the improver looks." (2609.06396, Sec. 5.4). This rests on the four benchmarks ranking in the same order under both improvers. The kinds of edit were not compared.
- **Reuse.** Yes, over terms. But the outermost level is fixed: "it revises ϕ but is not itself revised, so the hierarchy terminates at this outermost level" (2609.06396, Sec. 4.5).
- **Invention.** Not shown. The authors' own law: "No loop creates capability; every gain is imported." (2609.06396).
- **Missing controls.** No arm with random or uninformed rewrites of the improver.
- **Code.** The public RSI-Harness repository has a genome loader, interface and two genomes. I saw no scheduler, meta-agent, data or model operator, or experiment code. It does not let anyone reproduce the main result.

### 1.2 ThetaEvolve (2511.23473v1, 28 Nov 2025; ICML 2026, PMLR 306)

- **Controls for transfer.** [M] One: the untrained model, in Fig. 3 only. The format-reward and static-environment controls were run on the training or target task, not on transfer.
- **Selection.** [M] The transferred checkpoint comes "from the best w/ RL run" (2511.23473) of three seeds, at step 150.
- **Seeds.** Three, SD shaded.
- **Test problems.** Other mathematical tasks of the same type: evolve a program that builds a construction. New tasks, not a new kind of problem, and not model improvement.
- **Invention.** Not shown for the weights. One record (FirstAutoCorrIneq) had "No RL runs" (2511.23473) and started from an existing record solution. On circle packing the arm without RL reached the same best value. Prompts carry expert hints, some written with frontier models.
- **Reuse.** The trained checkpoint is not used to train further on another task.
- **Code.** Public, and matches (RL switch, run script, some results). I did not find the transfer checkpoint.

### 1.3 Evolution Fine-Tuning / Finch (2606.29082v2, 27 Dec 2026; header says NeurIPS 2026)

- **Controls.** Same model before training; ablations by number of tasks and type of step. I found no arm that uses the teacher directly at equal cost.
- **Seeds.** [M] Three, with SD, in Appendix Tables 8 to 18. The NeurIPS checklist still answers N/A on statistical significance.
- **Test problems.** New tasks in the same five domains. Close relatives stay in training (third autocorrelation inequality, rectangular circle packing, Heilbronn). The four systems tasks are the only group with no counterpart that I could find.
- **What was learned.** [M] The trained model "devotes more of its attempts to designing the algorithm itself (49.0% vs. 37.9%) and fewer to tuning the loop, objective, or solver (7.1% vs. 19.1%)" (2606.29082, App. G.2). This is the most concrete evidence in the five papers of what a trained proposer learned. The report omits it.
- **Reuse for further learning.** [M] Almost nothing. In test-time RL (Table 4) the plain and the pre-trained 8B model tie on both circle-packing tasks to six decimals and reach 0.380956 and 0.380948 on Erdős. The authors claim synergy. The numbers do not support a useful one.
- **Internal inconsistency.** The Erdős and circle-packing values in Tables 2 and 3 do not match the per-seed tables in the appendix. Finch-8B's 0.381236 equals its best seed, and its 24.56 on circle packing is far from the roughly 31 average of Table 18. Treat the ablation as single values.
- **Invention.** Not shown. The transferred strategies in the case studies are known methods present in the teacher's data.
- **Code.** Data, models and repository public. The model card still shows v1 numbers.

### 1.4 LM2LM (2610.23344v2, 2 Nov 2026, Lin et al.)

- **Test problems.** [M] Ordinary held-out tasks are the same families at another scale: "held-out tasks, which differ from training tasks in model size or training budget" (2610.23344, App. C.1). The one held-out family is Qwen3: 2 tasks, 12 states, one training run.
- **Controls.** Base, in-context learning, real-outcome fine-tuning, static and random calibration. The real-outcome control is rejection-sampling fine-tuning on 114 positive pairs, not RL on real rewards.
- **Uncertainty.** No intervals on the main table's gains. Each proposal was run once.
- **What was learned.** [M] Conditional choice from a library. Use of an orthogonalised-momentum optimizer rose from 7% to 78% on OLMo-3 and stayed at 0% on NanoChat, where it hurts.
- **Reuse over rounds.** Yes, and the report misses it. The proposer's own proposals are run, the reward model is recalibrated on them, and training continues. Gain by checkpoint (Table 11): 1.81, 10.85, 18.01, 17.06, 19.40. The authors say best-of-four saturates after the second calibration.
- **Invention.** No. The human library "defines the action space shared by all proposers" (2610.23344).
- **Dependence on one family.** [M] Without Qwen3, LM2LM's autoregressive average falls from 17.06 to 4.42 "vs. at most 3.09" (2610.23344, App. F.1).
- **Code.** No link in the paper; none found on GitHub or Hugging Face.

### 1.5 SpecRSI (2610.16491v2, 2 Nov 2026, Xu et al.)

- **Same-start test.** [M] +1.20 points [1.112, 1.288], five seeds, in-search gains. The report has this right.
- **What Fig. 7B adds up.** [M] The 42.1 against 21.2 is a sum of within-seed in-search gains over rounds 2 to 20, with the best output carried forward. It is not a held-out score.
- **Interaction.** [M] The claimed synergy between its two parts has an interval that includes zero ([−0.520, 1.520]).
- **Test problems.** Transfer is to other task models, with the improver frozen, not to other problem families. One improver is trained per scientific domain.
- **What it improves.** Agents and simulator controllers, mostly not models. Fixed menu and fixed outer rule.
- **Code.** Public and substantial. Weights are not included. The learned example that runs is HotpotQA, which is not one of the paper's benchmarks.

## 2. Corrections to the report

The first four change a conclusion. The rest are precision.

1. **Section 5.1, row on transfer for *model* improvement, rests on LM2LM alone.** That is out of date. MLExpert, RSI-Dojo, RSI-Prime, WMRL and Agentic-TTT (section 3) all train a model on model-building or model-training work and test it on held-out tasks, often better powered than LM2LM's 12 states. The row should cite them.
2. **Section 5.2, "Proposers with trained weights ... were trained and then stopped" and the LM2LM row of the Section 1 table, "Better proposals once".** Not so for LM2LM, which retrains on its own results over several calibrations, nor for Evo² and Self-HPO (section 3), where the trained proposer drives the next round. What is missing is a held-out test of whether later rounds discover better.
3. **Note 04, on MASS (2610.12176): "I found no swap test".** There is one. The original model runs workflows written by the once-trained model and by itself: the trained model's win 64% of comparisons. [C] "This provides stronger evidence that the workflow optimizer itself naturally improves after post-training." (2610.12176, Sec. 4.2). The report should cite it beside MetaRSI and SpecRSI.
4. **Section 5.2, on MetaRSI: "what improved was how much each step gained, not the kinds of change it finds".** The paper did not measure kinds of change. It only shows that the ranking of benchmark gains is unchanged. Say "not measured".
5. **ThetaEvolve: neither a format reward nor RL in a static environment "produced this" transfer.** Those controls were not run on transfer.
6. **LM2LM: "fine-tuning directly on real outcomes was worse than no training".** True for autoregressive models only. On diffusion models it was slightly better than no training (−3.72 against −4.18). It was also rejection-sampling on 114 pairs, so it says little about RL on real outcomes. The authors' own wording is "directly fine-tuning on a few hundred past proposals is insufficient" (2610.23344).
7. **EFT: "no-change and worsening steps" damage training.** The no-change steps alone have mixed effects (Table 19). The clear harm is from worsening steps. The quoted ablation values are single numbers that disagree with the paper's per-seed tables.
8. **EFT is now a NeurIPS 2026 paper, and ThetaEvolve an ICML 2026 paper.** Neither is only a preprint.
9. **EFT's 16 against 22 test tasks** [I]: 355 of 371 tasks train the released models and 16 are held out; the evaluation adds tasks that were never in the collection. The authors do not give the exact mapping.
10. **SpecRSI, "Over 20 rounds ... 42.1 pp against 21.2".** Add that this is a sum of in-search gains, as for the 1.20.
11. **Section 6.1, H4 (solving and improving are separate skills) now has evidence against it.** MASS trained only on task-solving runs and its workflow optimiser improved [M], in one swap with mixed causes.
12. **Worth adding on MetaRSI:** no spread is reported, and the per-step lead shrinks from 2.3 to 0.7. "A growing lead" is true of the total only.

## 3. New candidates, read and scored

Score: yes / part / no. (a) learned from outcomes over several model-improvement problems. (b) held-out problem families. (c) better at finding new kinds of improvement over repeated rounds.

| Work | (a) | (b) | (c) | Main reason it falls short |
|---|---|---|---|---|
| [MLExpert](https://arxiv.org/abs/2610.22344) 2610.22344, 15 Oct 2026, Du et al. | yes | **yes** | no | Trained once, then frozen |
| [RSI-Dojo](https://arxiv.org/abs/2611.03698) 2611.03698v2, 9 Nov 2026, Gao et al. | part | part | no | Learns from a teacher's filtered runs; loop not closed |
| [RSI-Prime](https://arxiv.org/abs/2611.23138) 2611.23138, 17 Nov 2026, Zheng et al. | part | part | no | Same; test families overlap training |
| [Agentic-TTT](https://arxiv.org/abs/2610.12002) 2610.12002, 8 Oct 2026, Lu and Kankanhalli | yes | **yes** | no | Chooses among five human-made methods |
| [Evo²](https://arxiv.org/abs/2610.13025) 2610.13025, 9 Oct 2026, Xu et al. | part | no | part | Improves scaffolds; trained proposer not tested on new families |
| [MASS](https://arxiv.org/abs/2610.12176) 2610.12176, 8 Oct 2026, Lee et al. | part | part | part | Improves workflows; one-generation swap; learns from task-solving traces |
| [Self-HPO](https://arxiv.org/abs/2610.22791) 2610.22791, 16 Oct 2026, Wei et al. | no | part | no | Proposer changes only as a by-product of learning to code; never isolated |
| [HarnessTTT](https://arxiv.org/abs/2610.17370) 2610.17370, 12 Oct 2026, Ma et al. | no | no | part | A new proposer per task; single campaigns |
| [Self-Developing](https://arxiv.org/abs/2410.15639) 2410.15639v5, NAACL 2025, Ishibashi et al. | part | no | part | One model, one kind of improvement (merging), no control for extra search |

**MLExpert: the strongest (a)+(b).** A 35B model is trained by imitation, then by RL on experiment results, over real machine-learning tasks.
- [M] MLE-Bench Lite medal rate 37.9% to 72.7%, three evaluations, SEM given. RL on outcomes adds 10.6 points over imitation alone (62.1%).
- [M] It transfers to different kinds of work. "MLExpert improves the mean verifier reward from 0.322 to 0.425, outperforming Base on ten tasks, tying on one, and scoring lower on one" (2610.22344, Sec. 5.5), over 12 tasks in 12 domains. Agent-scaffold design: 43.7% held-out against 23.3%.
- [M] Overlap is handled: "Any training tasks overlapping with MLE-Bench or NatureBench [12] are excluded" (2610.22344, Sec. 5.1).
- [I] RL's own share of the 12-domain transfer is not separated from imitation. The improvement loop is run once.

**RSI-Dojo.** 281 post-training environments; 9B and 35B agents learn from frontier models' runs, kept only if they improved the target model.
- [M] PostTrainBench 13.08 to 29.95 for the 35B agent. Filtering on behaviour and outcome together gives 53.29 on the Lite test, against 26.13 for outcome only.
- [M] What was learned is concrete and known: full fine-tuning rather than LoRA, correct end-of-sequence settings, better datasets.
- [M] It fails where the data lacked the method: gains on Arena-Hard rely on distillation, "but such trajectories are absent from our training data" (2611.03698, Sec. 5.3). [I] That is direct evidence of the limit set by the teacher.
- [C] "we do not close the loop by using our trained models to train an improved successor of themselves" (2611.03698, Sec. 7). The authors name the gap themselves.
- A text search finds no mention of an overlap or contamination check between its 281 tasks and the test benchmarks. Its training covers the maths and medical families it is tested on.

**RSI-Prime.** Same idea with 350 trajectories and masking of poor decisions.
- [M] 36.56 to 48.24 on PostTrainBench v1.2; masking poor decisions adds 2.63 points over plain imitation.
- [M] "The training corpus contains HumanEval-related content, resulting in training–evaluation content overlap for this task." (2611.23138, Sec. 4). The three-run average "applies only to the original GLM-5.3 agent" (2611.23138, App. B), so the trained agent's spread is unknown.

**Agentic-TTT.** A model learns when to adapt its own weights and with which of five methods.
- [M] Utility 0.256 to 0.510 ± 0.012, three training runs. Imitation alone 0.375, so RL on measured gains adds 0.135.
- [M] Whole domains withheld: "the gains on held-out domains are broadly comparable to those on domains seen during training" (2610.12002, Sec. 3.3). More training domains gave better transfer to two never-seen domains.
- [I] The cleanest held-out-family result for learned choice of a weight change. It cannot invent: the methods are fixed. The authors also enriched the test stream with queries where adaptation helps.

**Evo².** One model proposes scaffold edits and diagnoses results; RL on the measured change trains it, round after round.
- [M] Trained against untrained proposer, same parents and search: Polyglot +16.3 (p .001), SWE-bench +5.0 (p .086), LoCoMo +9.3 (Table 5).
- [M] What transfers across benchmarks is the finished scaffold. The paper says the trained proposer "can run the same search procedure on a new initial harness given an evaluator for its tasks" (2610.13025, Sec. 3.3.3), but I found no test of that on an unseen family.
- [I] No comparison of round 1, 2, 3 proposers at equal budget.

**MASS.** The same weights solve, optimise workflows and judge; training on the best workflow runs repeats twice.
- [M] Swap test described in correction 3. Agreement of its own judge with outside judges: 0.73, 0.91, 0.93.
- [M] Limits: only generation 1 is swapped, over 12 tasks of which 9 were for training, pooled. No interval. "During their discovery, each workflow set used its generation’s executor and evaluator." (2610.12176, App. C.3), so better judging and better proposing are mixed.
- [M] First-generation gain on the three unseen tasks was 53.9% wins, about even. Terminal-Bench and SWE-bench fell slightly.

**Self-Developing.** The oldest direct hit (October 2024), and the report never cites it. A 7B model writes model-merging code and is trained by preference on which code worked, for three rounds.
- [M] Best test score by round: GSM8k 75.8, 76.0, 76.1; MATH 7.0, 7.5, 8.5.
- [C] "we are the first to recursively improve an algorithm-generating LLM by training it to generate better algorithms" (2410.15639, Sec. 5).
- [I] Most of the GSM8k gain (from 70.1) is there in round 1, before any training. Sampling temperature falls each round and earlier winners are carried forward, and there is no arm that keeps the generator untrained at equal samples.
- [M] MATH-derived algorithms nearly all collapse on new models: 8.50 to 0.08 for the best one (Table 4). The abstract reports only the GSM8k transfer.
- [I] The discovered code mixes averages, maxima and distance weights. New as formulas; not shown to be a new kind of method.

**HarnessTTT.** [M] A trained proposer beats a frozen one at equal width on two tasks (frozen reaches 0.14 and 0.21 of the trained arm's normalised gain), but "Each condition is a single campaign." (2610.17370, Sec. 4.3), and the proposer starts afresh for each task.

**Self-HPO.** [M] Two rounds, average resolve rate 57.8% to 64.8%. The updated model is the next proposer, but whether it proposes better than the original was not tested in a swap.

**Read in part only.** [WMRL](https://arxiv.org/abs/2608.12564) (RL on 45 Kaggle tasks, 14 held out, trained once); [HACE](https://arxiv.org/abs/2610.16078) (agent and specialist model train each other; removing agent training hurts, 3 seeds; each domain separate); [HASE](https://arxiv.org/abs/2607.03935) (co-trains weights and scaffold; four settings, no held-out transfer found); [PAST](https://arxiv.org/abs/2612.44312) (reuses earlier trained proposers; per task); [RSIFlow](https://arxiv.org/abs/2610.21791) and [Sivia](https://arxiv.org/abs/2609.33386) (same-start tests of a better improver, but text rather than weights).

**Excluded.** AutoResearch-RL (2603.07300): arXiv shows it as withdrawn. Abstract only: Robot RSI (2611.39595), which gains on unseen task families with frozen weights, and whose abstract calls its one improver step "not resolved over runs".

## 4. An independent audit points the same way

[2610.27610](https://arxiv.org/abs/2610.27610), "Auditing the Product, Not the Recursion", Chen, Zhu and Zheng, 20 Oct 2026, coded 114 studies, 90 self-described as RSI.
- [M] 26 claim a better improver. "Only 4 (15%, interval 6–34) compare an earlier and a later improver from identical starting artifacts at a matched budget." (2610.27610, Sec. 6.2). The four are STOP, MetaRSI, Sivia and MASS. SpecRSI, Self-Developing and RSIFlow do so without stating a matched budget.
- [M] For compounding improver gains the paper records the evidence as not measured.
- [I] Of the seven same-start studies, MASS and Self-Developing change a language model's weights, and SpecRSI trains its improver too. None of the seven tests the later improver on held-out model-improvement families.
- Limit: codes were proposed with a language model's help; humans checked a sample and the improver comparisons.

## 5. Search log

**Web search** (relevance judged from titles, then abstracts):

| # | Query (shortened) | What it returned |
|---|---|---|
| 1 | meta-learned research agent, RL on outcomes, unseen ML tasks | Agent-RL papers; nothing with (c) |
| 2 | self-improving proposer across generations, held-out families | Harness evolution, frozen weights |
| 3 | iterated improver training | Known papers |
| 4 | learned intervention policy for training runs | Only robotics |
| 5 | trained mutation operator, citing EFT and ThetaEvolve | HarnessTTT, SOAR |
| 6 | improve the improver, GitHub | RSI-Harness, demos |
| 7 | LLM discovers optimizers with RL, unseen architectures | No trained LLM |
| 8 | OpenReview 2026 RSI workshop, proposer meta-learning | Workshop list; 110 titles scanned |
| 9 | "Learning to Evolve", relative-progress RL | Molecules, not models |
| 10 | one follow-up query whose wording I did not keep | Nothing new |

**Hugging Face paper search, set 1: 22 queries, up to 25 results each** (mostly known papers and off-topic hits; the weights-and-harness query found Evo²): meta-learned research agents transfer to unseen machine learning tasks; reinforcement learning on research outcomes to train AI scientist; self-improving proposer trained across generations; iterated improver training; recursive self-improvement training improver weights; learned intervention policy for training runs; AI scientist RL transfer to held-out domains; open-ended algorithm discovery with trained proposer; meta-meta-learning; learning to discover learning algorithms with language models; automated discovery of learning algorithms across generations; train language model to propose neural architecture improvements; LLM invents algorithms to improve language models reinforcement learning; learning research taste from experiment outcomes; machine learning engineering agent trained with RL generalizes to held-out competitions; improver gets better at improving, frozen improver comparison; self-play automated research agent model improvement; co-evolving model weights and harness recursive self-improvement; learned optimizer trains itself recursively; expert iteration for scientific discovery proposer fine-tuning; cross-task transfer of evolutionary search capability language model; learn to optimize machine learning pipelines across datasets with LLM fine-tuned.

**Set 2: 15 queries.** Improving the improver, held-out tasks across rounds; language model trained to improve language models (found RSI-Prime); RL of research agents on many ML tasks (WMRL); autoresearch agent post-training; agent learns from past training experiments; second-order improvement; recursive improvement of meta-agent weights; discovery model fine-tuned on its own discoveries; evolutionary search fine-tuned on its own traces; trained architecture proposer; in-context meta-learning of optimizers; nested loops; AI trains AI (AutoTrainess: scaffold only); compounding gains; learning to edit a harness.

**Sets 3 to 5: 13 queries.** RSI-Dojo and post-training agents (MLExpert appeared here); learning from training experience (Agentic-TTT, MetaExp); Zevo; Harness-R1; harness proposer weights (HarnessTTT, WHALE); WHALE; learned experiment selector; trained optimizer, swap test; weights updated by outcomes, unseen harnesses; meta-RL of a research agent; successor trains successor. The last four gave nothing with (c).

**Forward citations (Semantic Scholar).** ThetaEvolve about 75; EFT 12 (HarnessTTT); LM2LM 4; MetaRSI 18; SpecRSI 9; Self-Developing 8; 2601.14525 34; AIDE² 62; R3 1. Plus references followed from RSI-Prime (to RSI-Dojo) and the audit (to MASS's swap test, HACE, RSIFlow, Sivia).

**GitHub API.** MetaRSI 12 hits, RSI-Harness 214, SpecRSI 1, LM2LM 0, Finch.

**What failed.** The arXiv API run of 16 queries never returned and was stopped. No Google Scholar access. OpenReview was reached only through web search and the workshop list, so papers there without an arXiv copy could be missed.

## 6. Checks

- Quotes: script-checked against the saved texts, ignoring whitespace, hyphens and ligatures. 24 of 24 passed for quotes carrying an arXiv id. Quotes from the report, note 04 and the Robot RSI abstract were compared by eye.
- Existence of every paper in the section 3 table and in section 4: title, authors, id and date read from its arXiv page or PDF.
- Not checked: whether any reported number reproduces. No code was run.

## 7. Verdict

**The gap still stands, but it is narrower than the report says.**

- **(a)+(b) together are done, or very nearly.** MLExpert (open-ended, 12 domains) and Agentic-TTT (whole domains withheld, choice from a fixed menu) are the evidence. A claim that a neural generator can learn transferable model-improvement skill from outcomes would not be new.
- **A trained proposer that beats its earlier self is shown**, for scaffolds and workflows: Evo² and MASS. One step, on mostly the same tasks.
- **(c) is not shown by anyone I found.** Three pieces are missing everywhere: a later-round proposer tested against earlier ones on held-out model-improvement families; several rounds of that; and a measurement that the *kinds* of improvement are new relative to the library, teacher and pretraining. RSI-Dojo's authors state the first as future work.
- **Why nobody shows it** [I]: agents that learn to train models learn from stronger teachers and are trained once; systems that iterate work on scaffolds, where a trial is cheap.

**Confidence.**
- That no paper shows all three: about 90%.
- That no paper shows (a), (b) and a plain multi-round gain in the proposer, ignoring "new kinds": about 80%. This is the likelier place for a miss. The field is growing fast, and I read closely only nine new papers out of hundreds of titles.
- That the gap stays open for long: low. RSI-Dojo and RSI-Prime appeared within three weeks of each other and each is one step away.

These percentages are judgement, not calculation.
