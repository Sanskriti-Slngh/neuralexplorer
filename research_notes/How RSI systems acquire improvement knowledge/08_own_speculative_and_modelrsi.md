# Our own experiments: "draftonrsi" and "modelrsi"

What these two projects showed about why recursive self-improvement (RSI) did or did not appear. Written from the projects' records on 2026-12-30. Nothing was run, trained or changed.

**How to read the citations.** `R/` is `draftonrsi/reports/`. `9g:R/`, `arc:R/` and `t10:R/` are the same folder on branches `impl/task9g`, `impl/arcmini-v3`, `impl/task10-gsm` (worktrees `draftonrsi_9g`, `draftonrsi_arc`, `draftonrsi_t10`). `M/` is `results/modelrsi/`. The number after the colon is the line. Intervals are the reports' 95% intervals unless marked "lower bound". "pp" is percentage points.

## 0. Short answer

1. **Only three experiments ever let a generator change itself and then use the changed version (Tasks 9D, 9F, 9G).** All three used a noise-free linear toy problem, and edited 70-198 generator numbers. In all three, using the changed generator gave the same result as keeping the updater frozen (difference about 0).
2. **In the best test (9G) the generator did improve as a learner**, by about as much as outside training achieved. But it did not become better at improving, and the frozen updater got there just as well.
3. **The most specific reason the records support:** there was one easily found direction of improvement, and the starting generator already proposed a near-best step. Its proposals were also no better than the best of 8 random directions. So there was no improvement knowledge left to gain, and nothing in the objective rewarded gaining it.
4. **No experiment has tested whether knowledge of model improvement transfers**, because no generator was trained on improving varied models and then tested on a different kind of model or problem.
5. **modelrsi has not run a generator on a model that it could improve.** It cannot be counted as an RSI failure.

## 1. Labels

| Label | Meaning |
|---|---|
| Solver | The network that does the task. S0 is the frozen flood-fill solver; S1 is S0 after ordinary training |
| G1 | A learned update rule (about 40k numbers). It sees the solver's gradients on a few examples and writes a low-rank weight edit over 8 steps |
| metasgd, G0, conv_blind | G1 variants: learned step sizes only; no gradients given; correction term without gradient features |
| H1 (draftonrsi) | A larger network (2.64M) that emits one whole weight edit. Not modelrsi's experiment H1 |
| C1 | One fixed edit, trained offline, used for every task |
| W | Wrong-answer area over loops. Lower is better |
| AULC / K8 / K16 | Loss averaged over the adaptation curve / loss after 8 / after 16 steps. All gains below are reductions |
| Arm C / arm D | Self-modification with a frozen updater / with the updater it has just changed. **D - C is the measure of recursion** |
| Arm B, "external" | The generator improved by ordinary outside training |
| I0 / I1 | The part of the generator that may be edited: 70 / 198 numbers |
| PSV | A statistical test that must pass before a change becomes permanent |
| R1, R2, R3 | Richer versions of the linear task |
| Views Q / C / Ca | Comparison at equal steps / equal reserved compute / equal actual compute |
| Valid (modelrsi) | Right answer reached by right working |

## 2. Which experiments tested a self-improving generator?

| Level | Experiments |
|---|---|
| No modifier, or a hand-made one | Tasks 1-5H, 7B, 7H-C; every completed modelrsi experiment; ARC-Mini gate 1 (no model run) |
| Learned generator that edits a solver, never itself | 6B, 6C, 6C-R, 6C-T, 7-PoC, 7-PoC-D, 7H-B, 7S-B, 7S, 7V |
| Same, with permanent changes to the solver | Task 8 (generator frozen, recursion off, `R/TASK8_REPORT.md:12-17`) |
| Generator improved, but by outside training | 9C; the external arms of 9F and 9G |
| **Generator edits itself** | **9D, 9F, 9G only** |
| Learned selector and editors choosing among given settings | Task 10. Recursion was not run (`t10:R/TASK10_FINAL_SUMMARY.md:31`) |

## 3. draftonrsi, experiment by experiment

### 3a. Tasks 1-5H: building the solver (no learned modifier)

| Task | Question and mechanism | Main result | Seeds, verdict, source |
|---|---|---|---|
| 1, 1B | Hand-built data, 45,000 episodes from 58 generators | Far transfer is thin: one far family | No model. `R/REPORT_v2.md:3,12-24,82-84` |
| 2 | Can a looped backbone learn it? | Pilot failed | `R/TASK2_REPORT.md:7-12,75-84` |
| 2B | Same, revised; ordinary training | Held-out familiar exact 8.4% at 1 loop, 26.5% at 16 (+18.1pp [16.4,19.8]). Unfamiliar families 1 of 300 | 1 seed; six criteria pass. `R/TASK2B_REPORT.md:10-16,84,102,130-141` |
| 3 | Does it use the demonstrations? Learned stopping | Shuffled pairs cost nothing (27.9%). Changed rule followed 3.4%, old rule 23.1% | 1 seed. `R/TASK3_REPORT.md:11-19,36-50,147` |
| 4A | Hand-specified gradient adaptation (LoRA with AdamW), 12 unfamiliar families, 64 examples | Cells +18.7pp [17.8,19.6]; exact +4.4pp [2.9,6.0], below the +5 needed; changed rule 0% | 1 seed; fails. `R/TASK4A_REPORT.md:11-17,57-71,149-152,169` |
| Audit | What does the data teach? | 21 of 36 generators solvable from family identity plus query; 3 need the pairing. Warns that a generator trained here could learn updates keyed to the family | `R/TRAINING_AUDIT.md:17-25,125-131,212` |
| 5B | Verified identifiable rules | All but one criterion fail; operations 0% | `R/TASK5B_REPORT.md:13-22` |
| 5D | Small task with an explicit rule token | 0.953-1.000 per operation | Passes. `R/TASK5D_REPORT.md:5-16` |
| 5E, then 5F | Infer the rule from demonstrations: query loss only, then with direct supervision of the rule representation | 5E: 0.213 with the frozen core. 5F, same encoder: 0.964 after the supervision was removed | **Causal evidence that a richer training signal matters, for the solver.** `R/TASK5E_REPORT.md:7-25`, `R/TASK5F_REPORT.md:7-22` |
| 5G | New, unseen rules | 0.000 before and after 32 updates | 3 seeds; fails. `R/TASK5G_REPORT.md:7-19,84-105` |
| 5H | More updates | 0.000 at 8,192 updates. When given the rule token: 0.987 at 512 | Executing a new rule is learnable; inferring it is not. `R/TASK5H_REPORT.md:9-23,113-121` |

### 3b. Tasks 6-7: learned generators that edit a solver

| Task | What the generator did | Feedback | Main numbers | Controls | Seeds, verdict, cost, source |
|---|---|---|---|---|---|
| 6B | First G1, on the small grid tasks | Gradients, query loss | +3.4pp over LoRA-Adam [-1.3,+8.6]; retention 0.953 to 0 | LoRA-Adam | 1 seed, 40 tasks; not shown. 1,286 GPU-s. `R/TASK6B_REPORT.md:26-31,147-151,182-192,227` |
| 6C | Overfit one task | Same | 0.904 to 0.419; needed 0.05. Outputs saturated and gradients were 0, so 6B's negatives need rereading | - | Fails. `R/TASK6C_REPORT.md:7-12,51-56,84-91` |
| 6C-R | Stabilised G1 | Same | 0.018 (0.511 without the learned correction), but fails a health check | Ablations | 1 task, 1 seed; "none passes". `R/TASK6CR_REPORT.md:12-29,107-121` |
| **6C-T** | G1 trained across many linear teacher tasks | Gradients | Error after 8 steps **0.037** against 0.156 for the best ordinary optimiser (difference 0.119 [0.098,0.140]) and 0.411 with learned step sizes only. Held-out family 0.038 | Four optimisers, metasgd, shuffled labels, no gradients | 1 seed; **passes all five.** 821 CPU-s. At equal wall-clock ordinary optimisers win about 10 times over; fails on unstructured rank-4 tasks. `R/TASK6CT_REPORT.md:7-24,109-118,150-193` |
| 7B | Ordinary training of the flood-fill solver | - | W 4.54 to 0.69. No generator trained | - | Stopped at a gate. `R/TASK7B_REPORT.md:7-21,50-55` |
| 7-PoC | G1 edits flood-fill S0 so it needs fewer loops | Gradients from 4-5 input types, one rule | W reduced by 0.685 [0.629,0.742], needed 1.0. Dense Adam better by 0.307. **C1 far better: W 1.94 against G1 3.84** | Six baselines, shuffled support | 1 seed; fails. 3,518 GPU-s. `R/TASK7POC_REPORT.md:11-26,57-68,106-117,176` |
| 7-PoC-D | Teach G1 to output C1's edit | Direct target | A free table with a 4x scale reaches cosine 0.951; G1's coordinate-wise network reaches 0.2-0.245 with either scale | Scale and network class both varied | 1 seed. **Causal: G1's form could not express the edit.** `R/TASK7POCD_REPORT.md:16-23,67-87` |
| 7H-B | H1 replaces G1 | Gradients of examples | W 2.33 against 3.87 (1.54 [1.46,1.62] better). But using another task's examples changes nothing (-0.006 [-0.014,0.003]), and C1 is still better (1.96) | Shuffled, constant input, C1 | 1 seed; passes three, fails "uses the task". 2,061 GPU-s. `R/TASK7HB_REPORT.md:13-45,126` |
| 7H-C | Specialists per input type (hand-made) | - | Room for task-specific edits 0.143, 0.325, 0.224, 0.058 loops; only 1 of 4 reaches 0.25 | Equal-compute control | 1 seed; not shown. `R/TASK7HC_REPORT.md:10-27,40-46` |
| 7S-B | Diverse candidates from frozen output heads | - | No useful diversity | Free edits reach the targets | `R/TASK7SB_REPORT.md:9-25,85-90` |
| 7S | Six candidate decoders and a learned judge | Outcome of each candidate | Judge beats random by 0.092 and trying all by 0.055 [0.023,0.088]; **C1 better than everything by 0.136 [0.096,0.177]** | Random, Taylor, exhaustive, fixed slot, C1 | 1 seed; its four gates pass, but none compares with C1. 1,733 GPU-s. `R/TASK7SF_REPORT.md:12-31,106-148` |
| 7V | Statistics of verification | - | Picking the best overstates gains by 0.27 W. Showing "no harm" within 2% needs about 239 paired units; a large gain needs about 20 | - | Limited by data, not compute. `R/TASK7V_REPORT.md:46-61,139-162` |

### 3c. Task 8: keeping changes over a lifetime

- **Setup.** Frozen generator, permanent solver changes gated by PSV, 800 experiences, 6 lifetimes (3 seeds in 2 orders).
- **Result.** 8 of 8 test windows were accepted, then a plateau after at most 2 commits, by experience 86 (`R/TASK8_REPORT.md:32-43,248-267`). Successive edits were the same direction (cosine 0.993, :292-295).
- **Why it stopped.** Proposals were usable 100% of the time at the starting weights, 75% after a drift of 0.025, 0.5% after 0.05 and never at 0.075 (:282-288). The report calls the cause (the proposer was trained only at the starting weights) a hypothesis (:299-301). Drift was observed, not set by the experimenter.
- **Controls.** Worse than C1 (correct -0.026, loops +0.59) and than resetting each time (-0.018, +0.54) (:44-47). Ungated Adam forgets: retention 0.935 to 0.591 (:57-62).
- **Cost.** Verification 4.37 TFLOP per lifetime against 60.5 for adaptation, so not the bottleneck here (:63-66,230-245). ARC certification was put off: at least 173 units needed, 20 available (:67,353-363). 4,138 GPU-s.

### 3d. Task 9: improving the generator itself (linear environment)

| Task | Question | Main numbers | Seeds, verdict, cost, source |
|---|---|---|---|
| 9C | Does G1 have room to improve? Outside training | K8 error -0.0108 [-0.0138,-0.0081] (15%). Editing 70 numbers gets 78% of that. Only 1 of 3 successive stages gave a gain; "one functional improvement" | 3 streams; room yes, successive improvement no. 868.5 CPU-s. `R/TASK9C_REPORT.md:13-19,75-90,128` |
| **9D** | First recursion test, 6 generations | **D - C = +0.0000 [0.0000,0.0001]**, same decisions in all 18 generations. C and D +0.0054; outside AdamW +0.0166. The updater changed by only 0.4-2.5%. 0 of 19 certified | 3 seeds; not shown. The report says it "could not test" a substantially changed updater. `R/TASK9D_REPORT.md:13-22,97-110,161` |
| 9E | Why no recursion? 38 updaters compared | Proposals nearly identical (cosine 0.99). Better updaters do not propose better (+0.00002). **Skill at teaching solvers does not predict skill at improving generators: -0.09 [-0.33,0.20]** | Correlational. `R/TASK9E_REPORT.md:18-25,68-77,115-119` |
| **9F** | Was the editable part too small? I0 against I1 | Self-modification +0.0040 / +0.0044 against outside +0.0168 / +0.0172. D - C 0.0000 in both | 3 seeds; hypothesis not supported. 1,380 CPU-s. `R/TASK9F_REPORT.md:12-30,121-131` |
| **9G A** | Do richer tasks give more room? | About 3 times more (+0.054 against +0.017), but still **one direction** (0 of 3 cells distinct) and the "substantial" criterion fails | 2 seeds per arm. `9g:R/TASK9G_REPORT.md:11-22,45-80` |
| **9G B** | Let changes accumulate with no per-step check, 40 steps | Recursive +0.052 (93% of outside), frozen updater +0.053 (96%), cautious rule 10%. D - C = -0.0014. 0 of 30 checkpoints accepted: all cost long-run accuracy (K16), as does outside training | 3 seeds. `:23-30,92-104,119-122` |
| **9G C** | Do self-improved generators improve better? | **No:** -0.0006 against the frozen route, 3 of 9 pairs positive. G1's own proposal is already 83% as good as the outside direction, and **level with the best of 8 random directions** | Recursion not shown. 765 CPU-s. `:31-35,152-163` |

### 3e. ARC-Mini v3 and Task 10

- **ARC-Mini:** 30 hidden-program families pass integrity checks. No model has been run (`arc:R/ARCMINI_GATE1_REPORT.md:3-27,61-75`).
- **Task 10:** a linear system with 18 typed settings plus weights, five editors, a learned selector and a verifier. By design "it cannot invent a new lever type" (`t10:R/TASK10_DESIGN.md:41,69-76`). It was closed today, during this review (`t10:R/TASK10_FINAL_SUMMARY.md:3-6`).

| Part | Result | Source (`t10:R/`) |
|---|---|---|
| Choose what to fix, unseen fault families | **Fails.** 0.155, the same as always choosing "tools"; scores-only 0.190; best possible 0.237 | `TASK10_GATE2_REPORT.md:17-41` |
| Same, known families at new severities | **Passes.** 0.223 of a possible 0.242. Beats random by 0.141, best fixed by 0.090, scores-only by 0.057, shuffled report by 0.113 | `TASK10_DISCOVERY_REPORT.md:30-51` |
| Discovery, equal steps, 5 seeds | +0.048 (lower bound 0.043); switched on line search in 5 of 5 lifetimes. But a random selector gets +0.047 and frozen editors +0.055 | `:67-79,134-139` |
| Discovery, equal compute | **-0.349** | `:69,86-93` |
| Generate from all editors at once | Fails 4 of 5 tests: no better than selector-first, random or frozen editors. Passes one: +0.0089 (lower bound 0.0071) at equal compute, all from weight edits. Candidates do not improve over generations | `TASK10_PG_REPORT.md:25-48,63-74,118-127` |
| Cost | Finding changes costs 1.2-2.1 x 10^5 forward-equivalents per lifetime; at least 24,000 tasks to pay back | `TASK10_FINAL_SUMMARY.md:30` |
| Audit: does a useful non-weight change exist? 56 configurations, no training | None passes the protected criteria at equal compute. Weight-only edits give +0.016, but 3 of 5 seeds break the same criteria (section 5) | `TASK10_AUDIT.md:18-50` |

Total 5,698 CPU-s.

## 4. modelrsi (Qwen3-1.7B learning invented rules with LoRA)

**State of the generator.** Code for a generator and improvement loop was committed today (`aef63fe`). It chooses from a fixed menu and "writes no code" (`impl/modelrsi:modelrsi/mrsi/generator.py:1-2,20-29`). I found no recorded run of it on the model, so no proposed edit has been evaluated. Everything below is a hand-made learner or change.

| Experiment | Question | Main numbers | Verdict, cost, source |
|---|---|---|---|
| h1 | Can a fixed learner acquire 7 kinds of rule? 3 streams | Familiar .59, unseen .30. 2 of 7 kinds reach .70. Familiar retention .588 to .009 | Fails C1. 3,205 GPU-s. `M/h1/REPORT.md:6-28,47-57` |
| h1_diag | More examples or more updates? | +.101 [-.015,.220] for more updates; -.074 [-.253,.051] for new examples | Inconclusive. `M/h1_diag/REPORT.md:5-18` |
| h1_probe | Is old knowledge gone or hidden? | Recognition .50 [.36,.64] against .22 for never learned; cannot use it (.03-.04) | Exploratory. `M/h1_probe/REPORT.md:9-31` |
| audit | Is the scoring sound? | Counting only valid working, unseen falls .30 to .17, and 1 kind reaches .70, not 2 | `M/audit/REPORT.md:13-14` |
| exec_check | Calculator while answering (hand-made) | +.113 [.057,.175]; breaks no valid answer (0 of 348) | Fails its second rule (3.5%), not adopted. `M/exec_check/REPORT.md:6-34` |
| **replay** | Rehearse old examples (hand-made) | Retention **.470 against .009**; valid gain +.384 [.280,.493]; new learning -.071 [-.123,-.022] | Passes. 2,332 GPU-s. `M/replay/REPORT.md:6-20,41-45` |
| env_v2 difficulty | Is the new benchmark usable? | Unseen problems measurable in 2 of 7 kinds; wrong working behind 15.06% of right answers (limit 15%) | Not validated. `M/env_v2/difficulty/REPORT.md:5-31` |
| defects | Are answers determined by the examples? | Yes, except 4 of 960 graph tests | CPU only. `impl/modelrsi-curriculum:M/env_v2/defects/REPORT.md:10-34` |
| H3 verifier | What does proof cost? | 544-1,050 concept runs per certificate; 81,600+ to certify all 100 edits, about 4,100 with screening | Calculated and simulated, not run on the model. `modelrsi/docs/H3_PLAN.md:93-107` |

**Running now, described from its preregistration only:** does Qwen3-1.7B name the right kind of change for a learner with one planted fault, *because of* the report? It uses 8 faults in 4 categories. It must beat swapped reports (permutation p < .05), beat random by .10, and give at least 80% legal answers. Cap 6,000 GPU-s (`M/h2/diagnosis/PREREG.md:3-48`). It tests diagnosis, not self-improvement.

Not started or draft only: hand-built combinations (`modelrsi/docs/H1B_PLAN.md:3-5`) and the recursion test (`modelrsi/docs/H4_PLAN.md:3-4`).

## 5. Checks against the raw files

**Matched on the headline values I compared:** 6C-T, 7-PoC, 7H-B, 7S and its controls, 8, 9C, 9D, 9F, 9G, Task 10 (`analysis.json`, `analysis_pg.json`, audit files), and modelrsi h1, h1_diag, h1_probe, replay, exec_check and difficulty. I found no wrong headline number. **Not checked:** Tasks 1-5H, 6B-6C-R, 7B, 7-PoC-D, 7H-C, 7S-B, 7V, and 9E's correlations.

**Statements that say more than the data:**

1. **Task 10 audit, "the only strong non-weight candidate at equal compute"** is workspace initialisation (`t10:R/TASK10_AUDIT.md:64`). The raw sweep has larger gains the text does not mention: half-size minibatches +0.071 (lower bound 0.061, retention +0.006) and a larger step size +0.031 to +0.040. All were ruled out by the K16 limit (-0.017, -0.012, -0.023) (`draftonrsi_t10/draftonrsi/runs10/audit_sweep.json`, key `gains`). These are sweep values that were never re-tested. The verdict still holds *given the protected criteria*. But "the environment leaves little" partly means "the K16 limit excludes it".
   - **The weight-only reference was not held to the same rule.** The audit calls weight edits "the only confirmed improvement route" at +0.016 (`t10:R/TASK10_AUDIT.md:46-50`). In the raw file, 3 of its 5 seeds fail the K16 limit (gains +0.027, +0.020, +0.019). The two that pass gain only +0.005 and +0.010. For the parallel-generation weights (+0.009), 4 of 5 pass (`draftonrsi_t10/draftonrsi/runs10/audit_confirm.json`, `gains.Ca.feasible`).
2. **Task 10, "found and installed line search autonomously"** (`t10:R/TASK10_FINAL_SUMMARY.md:27`). This is switching on a hand-written option. Random selection did as well, and it loses at equal compute. The summary does limit its scope at :33.
3. **9E, "main cause" and "central obstacle"** (`R/TASK9E_REPORT.md:18,169-172`) for similar proposals. It was correlational, and 9G later found the similarity "largely benign" (`9g:R/TASK9G_REPORT.md:157`).
4. **9G, "93%" and "96%"** compare 3 self-modified seeds with one outside run (:104). Step size and acceptance were changed together, so their effects are not separated.
5. **7S, "G1-G4 pass"** leaves out C1, which beats the system. The report says so (`R/TASK7SF_REPORT.md:145-148`).
6. **Unseen-fault failure against known-fault pass in Task 10:** training coverage, probes and test type all changed together, so no single cause can be named.
7. **modelrsi README** still says v2 "passes its 13 checks, no model has seen it" (`modelrsi/README.md:11`), which is out of date. `modelrsi/docs/TYPED_MODIFICATION_PROPOSAL.md:4` says no generator exists; the code now does.
8. **Test count:** the Task 10 audit says 53 tests, but its table adds to 54 (`t10:R/TASK10_AUDIT.md:86-94`).

**General limit:** Tasks 6B-7S mostly have one training seed, so their intervals cover tasks, not retraining. Task 8's six lifetimes are three independent seeds.

## 6. The six explanations

"Manipulated" means an experiment changed that factor on purpose.

### 1. Insufficient prior knowledge in the modifier: **hypothesis only**
- **For:** proposals no better than the best of 8 random directions (`9g:R/TASK9G_REPORT.md:155`); the selector fails on fault families it was not trained on (`t10:R/TASK10_GATE2_REPORT.md:17-41`).
- **Against:** more training of the usual kind did not help. Better solver-teachers were not better improvers (9E, 9G C). This counts against "more of the same training", not against prior knowledge in general.
- **Manipulated?** No. No run compared modifiers with more and less knowledge of model improvement. The running Qwen test is the first to use a pretrained modifier, and it has no arm without pretraining.

### 2. Insufficient learning feedback: **partly supported**
- **For:** without gradients the generator learned to make no edit (`R/TASK6CT_REPORT.md:112,166-177`), though its design differs too. Direct supervision rescued the solver (5E to 5F). A full, correct report beat scores-only and shuffled reports (Task 10, known faults).
- **Against:** in open discovery, editors that learned from outcomes did no better than frozen ones (`t10:R/TASK10_PG_REPORT.md:25-33`).
- **Manipulated?** Yes, for solving and for choosing among known levers. Not for recursion: no generator was ever rewarded for becoming a better improver.

### 3. Restricted modification expressiveness: **partly supported for early generators; contradicted, within the range tested, as the reason recursion was absent**
- **For:** G1 could not express the known good edit, and changing its form fixed much of that (7-PoC-D, 7H-B). Task 10's audit argues its one promising lever needs a conditional rule the menu cannot express; that is an argument, not a test.
- **Against:** nearly tripling the editable part added nothing (9F). In 9G the edits reached 93% of outside improvement, yet D - C stayed at about 0.
- **Manipulated?** Yes, on a small scale. **Inventing a change outside a predefined menu was never tested.**

### 4. Limited task diversity: **partly supported for room to improve; hypothesis only for recursion and transfer**
- **For:** richer tasks gave about 3 times more room (9G A). Flood fill had one rule, and generators there ignored the task (7H-B).
- **Against:** the richer tasks still held one direction of improvement, and recursion stayed at zero.
- **Manipulated?** Yes, but only within one linear family. Varied problems or varied learners were never tried.

### 5. Excessive verification cost: **supported as a limit on certifying; contradicted as the cause of missing recursion**
- **For:** calculated needs exceed available data (7V, Task 8, 9C's 297-704 lifetimes at `R/TASK9C_REPORT.md:174-188`, H3). In Task 10, discovery never paid back.
- **Against:** 9G removed per-step checks. Gains rose from 10% to 93%, but recursion did not appear. Its final rejections came from K16, not cost.
- **Manipulated?** The checking rule was, in 9G. Cost itself was not. The certification needs are mostly estimates.

### 6. Inadequate accumulation of discoveries: **partly supported**
- **For:** letting changes accumulate raised gains from 10% to 93% (9G, together with step size). Task 8 stopped after at most 2 commits.
- **Against:** the accumulated changes made a better learner, not a better improver, and the frozen updater accumulated equally well.
- **Manipulated?** Accumulation of weight changes, yes. **A store of reusable discoveries was never built or tested.** Replay in modelrsi shows accumulation of task knowledge, not of improvement knowledge.

## 7. Explanations the data support better

| Explanation | Evidence | Strength |
|---|---|---|
| **Nothing left to learn about improving here.** One direction, and the starting generator already proposes near the best step | 9C, 9G A and C | Strongest; measured directly, only in the linear toy |
| **The objective rewarded solving, not improving.** The two skills were unrelated | 9E, 9G C | Correlation for the skills; that the objective is the cause is untested |
| **What was learned was generic.** One fixed edit matched or beat task-specific generators | 7-PoC, 7H-B, 7S | Repeated with controls; 1 seed each, one task |
| **Gains bought with compute** | 6C-T, Task 10 | Measured directly |
| **The two goals conflict:** faster early learning costs long-run accuracy, so the rule rejects it | 9G B, Task 10 sweep | Seen in both; the limit itself was not varied |
| **The proposer stops working once the model moves** | Task 8 | Strong association, cause not tested |
| **Training faults early on** (saturated outputs) | 6C to 6C-R | Causal, 1 task |
| **The learner was too weak to improve on** | Tasks 2-5, modelrsi h1 | Plausible for those stages |

## 8. Positive results that survived their controls

1. **A learned update rule that transfers to unseen tasks of the same linear type** and beats ordinary optimisers at equal steps (6C-T). Not at equal time; 1 seed.
2. **Self-modification can reach outside-training quality** (9G B), and the gain carries to held-out subspaces. A frozen updater does as well, and the protected criteria reject it.
3. **A diagnosis report helps choose among known levers** (Task 10, known fault types).
4. **A small equal-compute gain from weight edits** (+0.009, 5 seeds, one of which breaks the long-run accuracy limit on the audit set). The larger +0.016 for weight-only edits mostly breaks that limit (section 5).
5. **A learned judge picks better than random or exhaustive choice** (7S), though C1 beats the whole system.
6. **A better-shaped generator beats G1** (7H-B), with a generic edit.
7. **Gated permanent changes avoid the forgetting seen with ungated Adam** (Task 8).
8. **Replay largely fixes forgetting; a calculator fixes much false arithmetic** (modelrsi, hand-made).
9. **Direct supervision lets the same encoder infer rules** (5F), but not new ones (5G, 5H).

None of these shows knowledge of model improvement transferring to a new kind of problem or model, and none shows recursion.

## 9. What remains untested

- A generator trained on *improving* varied learners, then tested on an unseen kind of learner or problem.
- An objective that rewards becoming a better improver.
- A pretrained modifier against the same modifier without pretraining.
- A modifier that builds changes outside a given menu.
- A reusable store of discoveries, against the same system with the store emptied.
- Recursion where several distinct improvements are known to exist and the starting generator is known to be far from best.
