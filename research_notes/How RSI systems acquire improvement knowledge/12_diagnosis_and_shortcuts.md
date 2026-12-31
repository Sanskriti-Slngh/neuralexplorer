# Diagnosis from evidence, the step from diagnosis to fix, and shortcuts, in small language models

Question: how do language models, especially small ones (about 1-8B), diagnose causes from evidence and choose the right intervention; how can real causal diagnosis be told apart from pattern matching; and how has the ability been taught?

**Conventions.** **(a)** = measured in the source. **(b)** = claimed or interpreted by its authors. **(c)** = my inference. Text in double quotes is verbatim from the extracted PDF text; "p" is the PDF page. Papers marked † are preprints or workshop papers with no peer-reviewed record that I confirmed. I read the sections cited, not every appendix.

**Independence.** These notes use published papers only. I did not open any result of this project's own diagnosis experiment. I knew that one is running and which model family it uses.

**A limit that applies throughout.** Few of these papers test 1-8B models *and* model-training failures together. Evidence on small models comes mostly from cloud systems, telecom networks, code, building equipment and medicine. Evidence on training runs comes mostly from very large models or from ordinary classifiers. Joining the two is my inference.

## Short answer

1. **Untrained small models diagnose poorly, but not uniformly at chance.** Results run from chance level (telecom, 8 options) to about 47-51% (building equipment and medicine), and drop to about 14-17% when the reasoning path must also be right.
2. **Knowing the field is not the same as diagnosing in it.** One 7B model scored 96.8% on operations questions and 8.1% on operations diagnosis.
3. **Naming the cause and choosing the fix come apart in both directions.** Models fix systems whose fault they misname, and choose invalid fixes for faults they named correctly.
4. **More evidence helps only when it is relevant and easy to compare.** Raw, bulky or off-topic evidence often lowers accuracy.
5. **The skill can be trained into 1.5-9B models with planted faults.** Transfer to new instances is well supported. Transfer to new fault *types* is weakly supported.
6. **Correct answers and fluent explanations are both weak evidence of causal diagnosis.** The better tests change the evidence and check whether the answer changes in the right way.

## 1. Diagnosis from symptoms

### Takeaway
Size helps less consistently than expected, and format failures are common in the smallest models. The typical error is to blame the most visible symptom.

### Cited findings

**Accuracy by size**

| Study and task | Small models | Larger models | Chance or floor |
|---|---|---|---|
| [TeleLogs](https://arxiv.org/abs/2507.21974)†, 8 listed causes (Table III, p7) | Qwen2.5 1.5B 11.25; 7B 12.05 | Qwen2.5 32B 18.85; Qwen3 32B 33.77 | 12.5 (c: 1 of 8) |
| [OpsLLM](https://arxiv.org/abs/2605.02906)†, component and fault type both right (Table I, p8; easy / mid / hard) | Qwen2.5-7B 8.1 / 4.0 / 4.4 | Qwen2.5-32B 11.3 / 8.7 / 6.0; GPT-5.2 22.6 / 10.3 / 21.6 | not given |
| [Riddell et al.](https://arxiv.org/abs/2601.22208), system A, direct prompt, top-1 location (Table 3, p7) | Llama 3.2 3B 0.13; Qwen 3 4B 0.31 | Qwen 3 32B 0.36; Llama 3.3 70B 0.35 | 0.10 |
| Same paper, system B (60 entities) | 3B 0.03; 4B 0.07 | 32B 0.07; 70B 0.03 | 0.02 |
| [DiagLoop](https://arxiv.org/abs/2608.03674), building equipment / medicine (Table 1, p6) | Qwen3-8B 46.9 / 51.2 | Claude Sonnet 4.6 86.1 / 82.3 | not given |
| [Haroon et al.](https://arxiv.org/abs/2504.04372)†, find the faulty Python line (Table II, p6; range over 4 bug types) | Llama 3.1 8B 9.31-16.33; Qwen2.5-coder 7B 11.14-17.53 | Claude 4.5 Sonnet 31.86-58.75 | not given |

- (a) All cells above are measured. They are not comparable across rows, because tasks and option counts differ.
- (a) Size is not the whole story: "Qwen 3 (4B) performs competitively with Qwen 3 (32B) for Straight-Shot and ReAct" (§4.1, p6). In multi-step agent use it collapsed: "Qwen 3 (4B) and Llama 3.2 suffer high failure rates under Plan-and-Execute (87.3% and 77.3%, respectively)" (Obs. 4, p7). — [Riddell et al.](https://arxiv.org/abs/2601.22208)

**Mistaking a symptom for the cause**

- (a) A labelled failure type in 48,000 runs is "Attributes causation to the component observing a symptom rather than its true source" (RF-03, Table 1, p6). Such domain-specific errors showed "few clear trends across models" (Obs. 9, p8), so size did not remove them. Labels come from a GPT-5 judge. — [Riddell et al.](https://arxiv.org/abs/2601.22208)
- (a, from reading a sample of agent traces) Frontier agents "converge on the service whose error or latency aggregates carry the strongest abnormal-versus-normal delta, even when those signals are pure downstream amplification" (§3.3, p7). They also "treat absence of observed activity as evidence of normal operation" (§3.3, p7), so a silent component is missed. — [Fang et al., OpenRCA 2.0](https://arxiv.org/abs/2606.27154)†
- (b) "LLMs across different capability tiers tend to mistake symptoms for causes" (§V.D, p10). The authors cite another study for this and do not measure a rate. — [OpsLLM](https://arxiv.org/abs/2605.02906)†

**Does more evidence help?** It depends on the kind.

- (a) Helps: removing metrics cost Qwen 3 4B location accuracy ("ΔLA = −0.155", Obs. 5, p7), and removing logs cost it fault-type accuracy ("ΔTA = −0.128", Obs. 6, p8). — [Riddell et al.](https://arxiv.org/abs/2601.22208)
- (a) Hurts: "excluding traces typically increases PA (up to +0.28) and HA (up to +0.06)" (Obs. 7, p8). PA is propagation-path accuracy and HA is whole-hypothesis accuracy. (b) The authors blame volume and noise. — same source
- (a) Collecting more did not help within a model: "Experiment count is likewise uncorrelated with diagnosis within models" (§4.1, p4). Agents met evidence that separated the candidate causes in 91% of sessions, "yet diagnosis accuracy in these sessions is only 0.30" (§4.3, p6). — [Gogleva et al., Treating the Symptom](https://arxiv.org/abs/2611.04473)†
- (a) **The missing step is prediction.** Given the same log, accuracy was 0.88-1.00 when the text stated what each candidate cause predicts, and "accuracy falls to 0.51–0.74" (§4.5, p8) when models had to derive those predictions. Seven models, none stated to be small. — same source
- (a) Models also over-read weak evidence. Where the result could not separate two causes, "accuracy falls to 0.30–0.53" (§4.5, p8), because models usually picked the closer cause and did not call the result uninformative. — same source

**Training runs of neural networks**

- (a) **The logs themselves limit what anyone can diagnose.** Deep4ge has 14,227 runs with planted faults in seven categories, 4 metrics and 26 features per epoch. A random forest using whole-run features reached macro-F1 0.381 on held-out programs, against 0.141 for a random guesser (Table V, p4). "Layer, Optimization, and Regularization faults closely track the baseline and are the hardest to distinguish from loss alone" (§IV, p3). No language model was tested. — [Jahan, Deep4ge](https://arxiv.org/abs/2607.12868)
- (a) With component-level measurements from inside a transformer, a trained classifier reached F1 0.851-0.867 for root cause (p37). On 11 reproduced real faults it named the root cause for 4: "FD = 8/11, FC = 8/11, RC = 4/11" (§9, p32). — [Jahan et al., DEFault++](https://arxiv.org/abs/2604.28118)†
- (a) **Matching settings to curves.** Shown two loss curves and two configurations, models must say which produced which. Five large models averaged 0.82-0.86; "Three models are at chance in every stage" (App. E.2, p39), including an 80B open model and Claude Haiku 4.5. No 1-9B model is in that table. — [Zhao et al., Tea Leaves](https://arxiv.org/abs/2611.30141)†

### Inferences
- (c) Accuracy on such a task depends heavily on whether the evidence *names* the cause (an error string, a metric with the same name) or only *implies* it through a comparison.
- (c) A ceiling should be measured before a model is blamed. If a simple classifier on the same report cannot separate two faults, neither should a language model be expected to.

### Gaps
- **Correction to earlier notes.** File 06, section 3 and report section 3.1 say no benchmark was found that asks for the cause of a bad training run from its curves and logs. Deep4ge and DEFault-bench do this for *classifiers*. The gap still stands, as far as I found, for language models that must explain the cause and choose a fix.
- I found no study that adds training-run evidence step by step and measures a small language model's diagnosis.

## 2. From diagnosis to action, and whether stated reasons can be trusted

### Takeaway
Both gaps are large in capable models. In small models the evidence is mainly about flawed reasoning behind correct answers.

### Cited findings

**Right cause, wrong fix**

- (a) "Even when both the root-cause service and fault type are correct, recovery-oriented methods still choose invalid actions for 39.5%–62.0% of correctly diagnosed incidents" (abstract, p1). That range is for the retrieval-augmented versions. Without retrieval it was 59.1-75.3% (Table VI, p9). 302 incidents, five large model families. — [Qi et al., R2Act](https://arxiv.org/abs/2607.04623)†
- (a) The main error is the choice of operation: "wrong operation selection as the dominant source of invalid plans, accounting for 67.9% of all invalid predictions" (§VI.D, p9).
- (a) More evidence did not close this gap. For one method, correct service diagnosis went from 93.1% to 99.0% while valid recovery went from 32.1% (logs) to 48.0% (all evidence) (Table V, p9).
- **Caveat (a, c).** Even the true cause passed through a fixed rule gave only 59.9% valid plans (Table VI, p9), and both DNS faults scored 0% because "the predicted plans often omit the required dependency target" (§VI.E, p10). Part of the gap is therefore a strict plan format, not a failure to understand.

**Right fix, wrong cause**

- (a) "Claude Opus 4.6 rescues all 20 organisms but correctly diagnoses only 55%" (§3, p3). Qwen 3.5 rescued 0.90 and diagnosed 0.20 (Table 2, App. B.1). A simple non-LLM heuristic rescued 0.70 and diagnosed 0.10, so rescue can be reached with almost no diagnosis. Wide intervals: 20 systems per model. — [Gogleva et al.](https://arxiv.org/abs/2611.04473)†

**Right answer, wrong reason**

- (a) Frontier agents name a correct service in 76.0% of cases "but ground that service in a verified causal propagation path to the observed symptom in only 61.5%" (abstract, p1). — [OpenRCA 2.0](https://arxiv.org/abs/2606.27154)†
- (a) Untrained Qwen3-8B: 46.9% correct cause, 14.3% correct cause with a fully correct path; in medicine 51.2% and 16.5% (Table 1, p6). (c) So roughly one correct answer in three was properly supported. Claude Sonnet 4.6 showed the same pattern in medicine: 82.3% and 57.1%. — [DiagLoop](https://arxiv.org/abs/2608.03674)
- (a) In 7-8B models, "50–69% of correct final answers exhibit flawed reasoning (RIS < 0.8)" (Results, p3). Self-critique and verification prompts "harm performance in 78% of conditions" (p3). Weaknesses: one author, workshop paper, LLM judges, a threshold chosen by the author, and maths and question-answering tasks rather than diagnosis. — [Advani](https://arxiv.org/abs/2601.00513)

**Explanations can be written after the fact**

- (a) A hidden bias in the prompt changed answers, and "When we bias models toward incorrect answers, they frequently generate CoT explanations rationalizing those answers" (abstract, p1). Accuracy fell by up to 36 points on 13 tasks. Older, large models (GPT-3.5, Claude 1.0). — [Turpin et al.](https://arxiv.org/abs/2305.04388)

### Inferences
- (c) Score cause, reason and fix separately, and report the fix rate *given* a correct cause and *given* a wrong cause. If the two rates are equal, the stated diagnosis is not driving the fix.
- (c) When many causes share one fix, a good fix rate says little about diagnosis.

### Gaps
- I found no measurement of fix validity given correct diagnosis for a 1-8B model, and none for training interventions.

## 3. Shortcut tests

### Takeaway
Small models show large option-position effects and rely more on prior associations. But at least one careful audit of 4-8B models found that most of their evidence use was reasonable, so pure pattern matching should be tested for, not assumed.

### Cited findings

- **Option position (a).** Moving the correct answer to position A raised a 30B model's score by 15 points: "llama-30b is boosted by 15.2" (§1, p1). Imbalance across positions was larger for many small models: the spread of per-position recall on MMLU was 23.0 for Llama-2-7B and 4.1 for Llama-2-70B; 18.5 for LLaMA-7B and 8.3 for LLaMA-65B (Table 3, p22). It is not monotonic: Vicuna-v1.3-7B had 5.3 and the 33B 8.2. These are 2023 models. — [Zheng et al.](https://arxiv.org/abs/2309.03882)
- **Same labels, new surface (a).** Shuffling cause identifiers and table order cost *trained* small models most: 87.56 to 75.90 for 1.5B, 87.01 to 77.95 for 7B, 95.86 to 93.23 for 32B (Table III, p7). (b) The authors read this as robust causal reasoning; (c) I read a 9-12 point loss as partial shortcut use. — [TeleLogs](https://arxiv.org/abs/2507.21974)†
- **Irrelevant code (a).** After edits that do not change behaviour, models "fail to localize the same fault in 78% of cases" (§I, p2). Dead code did more harm than misleading names or comments. "Open-source models, including Llama3.1:8B and Qwen variants, exhibit the most significant performance declines" (§V.A, p7). — [Haroon et al.](https://arxiv.org/abs/2504.04372)†
- **Irrelevant text (a).** Adding distracting statements to exam questions: "general open-source models experienced a 10.9% decline compared to only a 3.8% decline in proprietary models" (Results, p4). Telling models to ignore irrelevant information "had no significant effect on performance (p = 0.341" (p4). Adding genuine textbook passages changed accuracy by -10.3% to +1.9% (p4). The split is open against closed, not purely by size. — [Vishwanath et al.](https://arxiv.org/abs/2504.01201)†
- **Changed evidence, same answer (a).** Paired medical cases differ only in the finding that decides the diagnosis. Of the cases a model first got right, it kept the old answer on the changed twin 54.19% of the time for Qwen3-14B, 43.46% for 32B and 43.32% for 235B; 60.90% for Gemini 2.5 Pro (Table 1, p7). Accuracy on changed cases was only 11-12% for those Qwen models. (b) The authors see "no meaningful correlation" (§5.5, p8) between size and robustness. Changed cases were written and checked by LLMs, so some labels may be wrong (c). — [MedEinst](https://arxiv.org/abs/2601.06636)
- **Prior against context (a).** With all example labels flipped, "Small models, on the other hand, do not flip their predictions and thus are unable to override semantic priors" (§3, p4). With meaningless labels, small models lost more accuracy than large ones (Fig. 3, p5). The smallest PaLM was 8B. These are 2022-23 models; I found no direct repeat on current 1-8B models. — [Wei et al.](https://arxiv.org/abs/2303.03846)†
- **Renaming variables (a).** Models trained to infer causes from correlations scored F1 94.74, then 55.45 after rewording and 67.87 after renaming variables (Table 5, p8). — [Jin et al., Corr2Cause](https://arxiv.org/abs/2306.05836)
- **Counter-evidence (a).** An audit removed and rewrote evidence for five 4-8B models. "Across datasets, faithful support and differential conflict or cancellation account for most interaction strength" (abstract, p1). Shortcuts existed but were specific: removing a family-history line that named the disease cut one model's margin by 9.50 without changing the answer, and changed the answer in another (Table 6, p6). Accuracy on these multiple-choice cases was 54.6-74.0 on DDXPlus (Table 2, p4). — [Liao et al.](https://arxiv.org/abs/2607.20848)†

### Tests that separate diagnosis from pattern matching (c, built from the papers above)

| Test | A causal diagnoser | A shortcut user | Source of the idea |
|---|---|---|---|
| Permute option order and labels | Same cause chosen | Answer follows position | Zheng; TeleLogs |
| Flip only the deciding evidence | Answer changes to the *specific* new cause | Answer stays, or changes at random | MedEinst |
| Change irrelevant evidence of equal length | Answer stays | Answer moves | Haroon; Vishwanath |
| Remove words shared by symptom and cause name | Small loss | Large loss | Wei; Liao; Corr2Cause |
| Same loud symptom, two different causes | Separates them | Gives both the usual cause | OpenRCA 2.0; Gogleva |
| Undecidable case | Says evidence is insufficient | Names a cause confidently | Gogleva |
| Supply each cause's predicted readings | Little change | Large gain: the prediction step was missing | Gogleva |
| Simple classifier and always-most-common-answer baselines | Beats both | Matches one of them | Deep4ge |

### Gaps
- I found no study that runs this whole set on one small model for one diagnosis task.
- Lexical overlap between symptom and cause name was not isolated in any diagnosis paper I read.

## 4. What small models know about machine-learning practice, and thinking against direct answers

### Takeaway
Direct evidence by size is thin. Small models give unstable hyperparameter advice and often fail the format. Thinking mode helps them on multi-step deduction more than on recall.

### Cited findings

- (a) Models up to 3.8B "exhibited a lack of consistency in their responses, making it difficult to extract hyperparameters reliably" (p7). Repeated identical prompts gave widely spread learning rates (Fig. 2, p5). No accuracy score is reported for them. — [Naphade et al.](https://arxiv.org/abs/2509.15561)†
- (a) **Digested evidence helped.** With a fixed program that summarises training logs, a 14B/32B tuning pipeline scored 87.00 against 69.70 without it on one image task, and 84.75 against 81.17 on CIFAR-10. It scored higher on all six tasks, sometimes by little (Table 1, p7). (b) The authors describe small models' "tendency to hallucinate or produce superficial analysis when presented with large, unstructured contexts like raw training logs" (p4). — same source
- (a) Forecasting real training curves without thinking, Qwen3.5 0.8B, 2B and 4B gave "no parsable forecast on 49%, 52%, and 80% of the forecasting requests" (App. A, p25). — [Tea Leaves](https://arxiv.org/abs/2611.30141)†
- (a) **Knowledge without diagnosis.** Qwen2.5-7B scored 96.8 / 97.0 / 66.1 on operations questions and 8.1 / 4.0 / 4.4 on operations diagnosis (Table I, p8). The question sets are multiple choice and the diagnosis needs two exact matches, so the formats differ. — [OpsLLM](https://arxiv.org/abs/2605.02906)†
- (a) **Thinking against direct answers, same Qwen3 model** (Tables 17-20, pp18-19):

| Model | General knowledge (MMLU-Redux), thinking / direct | Hard science (GPQA) | Logic puzzles (ZebraLogic) |
|---|---|---|---|
| Qwen3-8B | 87.5 / 79.5 | 62.0 / 39.3 | 84.8 / 26.7 |
| Qwen3-4B | 83.7 / 77.3 | 55.9 / 41.7 | 81.0 / 35.2 |
| Qwen3-1.7B | 73.9 / 64.4 | 40.1 / 28.6 | 63.2 / 12.8 |

  These are the developer's own numbers. — [Qwen3 report](https://arxiv.org/abs/2505.09388)†
- (a) Counter-evidence: for Llama-3-8B relatives, distilled reasoning training "worsened both baseline MedQA accuracy (p = 5.47 × 10−6) and resilience to distractions" (p4); the second effect was significant in one of two tests. — [Vishwanath et al.](https://arxiv.org/abs/2504.01201)†
- (a) DeepSeek-R1 distilled into 70B was not better than Llama 3.3 70B at top-1 location: 0.34 against 0.35 (Table 3, p7). — [Riddell et al.](https://arxiv.org/abs/2601.22208)

### Inferences
- (c) Thinking should help most when a diagnosis needs elimination among several causes. It cannot supply a missing fact about training dynamics.

### Gaps
- I found one dedicated machine-learning knowledge test, [HardML](https://arxiv.org/abs/2501.15627)†. Its text describes an easier set for small models, but the only smaller model it says it evaluated is GPT-4o-mini. I found no per-size table for 1-8B open models.
- I found no thinking-against-direct comparison of small models on diagnosis itself.

## 5. Teaching diagnosis

### Takeaway
Planted faults with known causes are an effective training source for small models. Outcome-only RL from a weak start is the least reliable route. Evidence for new fault types is thin.

### Cited findings

| Study | How it was taught | Gain | What was held out |
|---|---|---|---|
| [TeleLogs](https://arxiv.org/abs/2507.21974)† | Imitate checked reasoning from larger models, then outcome RL | 1.5B: 11.25 to 87.56; 7B: 12.05 to 87.01 (Table III) | New instances; same 8 causes |
| [DiagLoop](https://arxiv.org/abs/2608.03674) | Larger model builds cases from a *given* cause; checker scores each stage | 8B: cause 46.9 to 94.7, path 14.3 to 92.0 (equipment) | Benchmark cases; one split holds out configurations |
| [OpsLLM](https://arxiv.org/abs/2605.02906)† | Imitation, then RL with a process reward | 7B: 4.0 to 41.3 on new injected faults; 4.4 to 12.9 on an outside dataset | Outside dataset |
| [RootReasoner](https://arxiv.org/abs/2612.28117)† | 9B writes reasons for known causes, then corrects itself | Cause type 55.62 to 86.16; 31.86 to 75.15 | New fault injections; other datasets |
| [AOI](https://arxiv.org/abs/2603.03378)† | RL on a 14B observer, 23 tasks | 33.7 to 42.9 average success | 15 fault types unseen |
| [Tea Leaves](https://arxiv.org/abs/2611.30141)† | Fine-tune on logged public training runs | 9B: skill 0.38 / 0.47 to 0.73 / 0.71 on loss curves | Sweep families; later runs (2B only) |

- (a) **Outcome-only RL struggled at small scale.** At 1.5B, imitation alone and RL alone both failed: the combination was "outperforming both SFT (19.6%) and RL (19.79%) by a large margin" (§VI.A, p7). At 7B, RL alone reached 39.2% and imitation alone 48.43%, against 87% combined. At 32B, RL alone reached 91.32%. The same text gives 80.41% for the 1.5B result that Table III lists as 87.56, an unexplained mismatch. — [TeleLogs](https://arxiv.org/abs/2507.21974)†
- (a) **Good data did much of the work.** For the 8B model, imitation of checked cases reached path 80.4, plain RL 79.1, and the full stage-wise method 92.0 (Table 1, p6). A control with the routing scrambled still reached 88.1. — [DiagLoop](https://arxiv.org/abs/2608.03674)
- (a) **Building a case from a known cause is easier than diagnosing.** The large teacher passed "only 41.6%/38.2% of cases under direct diagnosis" but 78.4%/74.9% on first drafts when given the cause (§5.2, p6). — same source
- (b) On rewarding only results: "Final-result rewards alone cannot rule out cases where the model arrives at the correct answer by chance" (§V.B, p10). The text gives no numbers for the no-process-reward comparison. — [OpsLLM](https://arxiv.org/abs/2605.02906)†

**Does it transfer to unseen fault types?**

- (a) **Best direct test, and it is mixed.** On 63 held-out tasks (48 with unseen types, 15 with seen types) detection rose from 65.5 to 90.9, but "Localization drops from 22.7% to 18.2%" (§5.3, p11), cause analysis rose from 6.7 to 16.7, and repair stayed at 14.3 (Table 3, p11). (c) Cause analysis covers 12 tasks, so that gain is about one task on average. (b) The authors say patterns transfer across fault categories; (c) the data support better *detection*, not better diagnosis. — [AOI](https://arxiv.org/abs/2603.03378)†
- (a) New configurations, same mechanisms: "every arm degrades, and the drop is ordered by configuration exposure" (App. C.3); the best model's path score went from 92.0 to 82.7. (b) The authors limit their claim: "verified generalization holds within codified mechanism families" (§6, p7). — [DiagLoop](https://arxiv.org/abs/2608.03674)
- (a) New datasets: the largest relative gain, 83.9% in cause type, "benefits from the shared root-cause label set and similar microservice architecture" (p6). Gains on the two datasets with partly different causes were smaller: +1.5% to +20.1%, reading the figure labels in order (c). — [RootReasoner](https://arxiv.org/abs/2612.28117)†
- (a) Training can also hurt outside its strength: on RL reward curves "the 9B reader falls from −0.08 on the reference pool to −0.64 on the largest" as more runs were added (§4.3, p9). — [Tea Leaves](https://arxiv.org/abs/2611.30141)†
- (a) Fine-tuned causal reasoning did not survive rewording or renaming (section 3). — [Corr2Cause](https://arxiv.org/abs/2306.05836)

### Inferences
- (c) Three kinds of "unseen" should be reported separately: new instances, new settings, and new causes. Most headline claims cover the first.
- (c) A high score after training on a closed cause list can be classification. The change-the-evidence tests above are needed after training as well as before.

### Gaps
- I found no study of a 1-8B model that trains on some fault types, tests on wholly different ones, and scores cause, reason and fix.
- I found no paper that trains a language model on planted *training-run* faults to diagnose and repair them. [MLToolBench](https://arxiv.org/abs/2609.36679) (file 06, section 3) is the nearest: diagnostic tools helped only after training.

## 6. What to expect from a small, untrained model: predictions

Setting assumed: a 1-8B general model with no task training reads a report on an underperforming learner, names the cause and picks an intervention. **All predictions are (c).** Numbers come from other domains and are guides, not forecasts of exact values.

| # | Prediction | Basis | What would count against it | Confidence |
|---|---|---|---|---|
| 1 | Cause accuracy is above chance only where the report nearly names the cause. Overall it falls between chance and about half. | TeleLogs 11-12 (chance 12.5); Riddell 0.31 (chance 0.10); DiagLoop 46.9-51.2 | Well over half correct on causes that need a comparison between readings | Medium-high |
| 2 | Far fewer answers have a correct cause *and* a correct supporting reason; perhaps a third of the correct ones. | DiagLoop 46.9 to 14.3; Advani 50-69% flawed | Reasons correct in most correct answers | Medium |
| 3 | Typical errors name the loudest symptom (for example poor held-out accuracy) as the cause, and miss silent faults such as something that never ran. | OpenRCA 2.0; Riddell RF-03 | Errors spread evenly over causes | Medium-high |
| 4 | Errors pile up on a few familiar answers, such as overfitting or learning rate. No source tests these two answers. | Wei; MedEinst; Zheng | Answer frequencies track true cause frequencies | Medium |
| 5 | When only the deciding evidence is swapped, the answer often stays the same; about half the time in cases first answered correctly. | MedEinst 43-54% (14B and larger) | Answers switch to the right new cause most of the time | Medium |
| 6 | Reordering options changes a noticeable share of answers, more in the smallest models. Newer models may be better than the 2023 evidence suggests. | Zheng; TeleLogs | Stable answers across all orders | Medium |
| 7 | Extra evidence helps if short, relevant and already compared (for example "train error low, held-out error high"). Raw logs add little or hurt. | Riddell; Naphade; Vishwanath; Gogleva | Steady gains as raw evidence is added | Medium-high |
| 8 | Stating what each candidate cause would predict helps more than adding readings. | Gogleva 0.88-1.00 against 0.51-0.74 (larger models) | No gain from stated predictions | Medium |
| 9 | A correct cause does not ensure a valid fix, and some fixes are right despite a wrong cause. The gap shrinks if fixes are a short list that maps one-to-one to causes. | R2Act 40-75% invalid; Gogleva 0.90 rescue against 0.20 diagnosis | Fix validity near 100% given correct cause, and near chance otherwise | High on direction, low on size |
| 10 | Fluent, correct statements about ML concepts coexist with poor diagnosis. | OpsLLM 96.8 against 8.1; Tea Leaves matching at chance for three capable models | Knowledge questions predict diagnosis closely | Medium-high |
| 11 | Specific values (learning rate, regularisation strength) vary between repeats more than the named cause does. The first half is measured; the comparison is my guess. | Naphade Fig. 2 | Stable values across repeats | Medium |
| 12 | Thinking beats direct answers where causes must be eliminated, with little gain on subtle training dynamics. The written reasoning is not proof of how the answer was reached. | Qwen3 Tables 17-20; Turpin | No gain, or equal gain on all fault types | Medium |
| 13 | The model rarely says that the evidence is insufficient. | Gogleva 0.30-0.53 on uninformative results | Appropriate abstention on undecidable cases | Medium |
| 14 | Below about 4B, some failures are format failures. They should be counted separately from wrong diagnoses. | Tea Leaves 49-80% unparsable; Riddell 77-87% agent failures | Nearly all answers parse | Medium-high; lower for simple multiple choice |
| 15 | Size within 1-8B helps on average, but not on every fault. | Riddell 4B about equal to 32B; OpsLLM and TeleLogs small gains | A smooth, large rise with size | Medium |

**How to read a surprise (c).** High accuracy alone would not refute the shortcut account; it must survive swapped evidence, reordered options and a simple-classifier baseline. Low accuracy alone would not show missing knowledge; first check format failures and whether the report contains enough information to separate the causes.

## 7. Source record

I matched the title, authors and first-submission date against each paper's arXiv abstract page. Venues are as stated there.

| Paper | Authors | arXiv id | First submitted | Venue as stated |
|---|---|---|---|---|
| OpsLLM: Construction of LLM for Software Operations | He, Chen, Wu et al. | 2605.02906 | 2026-04-06 | none stated |
| Stalled, Biased, and Confused | Riddell, Riddell, Sun et al. | 2601.22208 | 2026-01-29 | FORGE 2026 |
| OpenRCA 2.0 | Fang, Yang et al. | 2606.27154 | 2026-06-25 | work in progress |
| Code Changes and Fault Localizability of LLMs | Haroon, Khan, Humayun et al. | 2504.04372 | 2025-04-06 | under review |
| Counterfactual Worlds, Real Diagnosis (DiagLoop) | Zhang, Liu, Wang | 2608.03674 | 2026-08-04 | AAAI-27 |
| Treating the Symptom, Missing the Cause | Gogleva, Charman, Balla et al. | 2611.04473 | 2026-11-03 | NeurIPS 2026 workshop |
| Can LLMs Really Recover Microservice Failures? (R2Act) | Qi, Luan, Zhang et al. | 2607.04623 | 2026-07-06 | none stated |
| When Small Models Are Right for Wrong Reasons | Advani | 2601.00513 | 2026-01-01 | AAAI 2026 workshop |
| LLMs Are Not Robust Multiple Choice Selectors | Zheng, Zhou, Meng et al. | 2309.03882 | 2023-09-07 | ICLR 2024 |
| MedEinst | Chen, Zhu, Huang et al. | 2601.06636 | 2026-01-10 | ACL 2026 (ACL Anthology) |
| Medical LLMs Are Easily Distracted | Vishwanath, Alyakin, Alber et al. | 2504.01201 | 2025-04-01 | none stated |
| Larger Language Models Do In-Context Learning Differently | Wei, Wei, Tay et al. | 2303.03846 | 2023-03-07 | none stated |
| Auditing Evidence Use in Medical LLM Diagnosis | Liao, Deng, Ren | 2607.20848 | 2026-07-23 | none stated |
| Can LLMs Infer Causation from Correlation? | Jin, Liu, Lyu et al. | 2306.05836 | 2023-06-09 | ICLR 2024 |
| Reading the Tea Leaves, Again | Zhao, Li, Chen et al. | 2611.30141 | 2026-11-23 | none stated |
| Small LLMs with Expert Blocks | Naphade, Bansal, Pareek | 2509.15561 | 2025-09-19 | none stated |
| Qwen3 Technical Report | Yang et al. | 2505.09388 | 2025-05-14 | none stated |
| Reasoning LMs for RCA in 5G (TeleLogs) | Sana, Piovesan, De Domenico et al. | 2507.21974 | 2025-07-29 | none stated |
| AOI: Failed Trajectories into Training Signals | Yang, Chen, Zheng et al. | 2603.03378 | 2026-03-03 | none stated |
| RootReasoner | Zhang, He, Zhang et al. | 2612.28117 | 2026-12-17 | AAAI 2027 |
| Deep4ge | Jahan | 2607.12868 | 2026-07-14 | ICSME 2026 data track |

Supporting only: DEFault++ ([2604.28118](https://arxiv.org/abs/2604.28118), Jahan et al., 2026-04-30, submitted to TOSEM); Turpin et al. ([2305.04388](https://arxiv.org/abs/2305.04388), NeurIPS 2023); HardML ([2501.15627](https://arxiv.org/abs/2501.15627), Pricope, 2025-01-26).

**Downloaded but not used as evidence:** ThinkFL (2504.18776), CloudIR-Bench (2610.29185), ORCA-bench (2607.28545), MicroRemed (2511.01166) and the original OpenRCA (ICLR 2025). They overlap with the sources above.
