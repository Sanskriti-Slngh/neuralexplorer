# Can Qwen3-1.7B diagnose a faulty learner? Results

2026-12-30. Rules: [PREREG.md](PREREG.md). Verdict: **not passed** ([verdict.json](verdict.json)).

- Qwen chooses the right kind of change in 27% of cases. Random choice gets 26%. Always giving the best fixed answer gets 29%.
- Its answers do vary with the prompt, more than chance allows. **We cannot say that this comes from reading the report.** With the learner's settings held fixed, the report's effect is positive but unproven.
- **Told the cause in one sentence, it picks the right setting in 56% of cases, against 7% from a report alone.** The bottleneck is diagnosis more than remedy (section 3, added later under [Amendment 3](supplement/AMENDMENT_3.md); it does not affect the verdict).
- By the rule fixed in advance, the main experiment does not start with this proposer as it is.

## 1. Preregistered result (full report)

| | Criterion | Result | |
|---|---|---|---|
| G0 | At least 6 of 8 faults do harm | 7 of 8 | Pass |
| G1 | Right category more often than with replies swapped between faults, p < .05 | .274 against .176, p = .003 | Pass, but see section 2 |
| G2 | Right category at least .10 above random | .274 against .260 | **Fail** |
| G3 | At least 80% usable replies | .818 | Pass, narrowly |

"Replay hardly counts" did no harm (utility .589 against .543 for the healthy learner), so G1 and G2 leave it out, as planned.

Secondary, 7 faults that do harm:

| Report | Right category | Right setting | Exact fix | Usable (8 faults) |
|---|---|---|---|---|
| Scores | .274 | .161 | .030 | .859 |
| Signals added | .250 | .071 | .012 | .839 |
| Full: two tests added | .274 | .095 | .054 | .818 |
| Random | .260 | .045 | | |

**The right category is often right by accident.** "Tiny batches" has the best category score (.62), but no reply changed the batch size. Half of them chose `learning.order = short_first`, which is also a frequent answer for most other faults.

## 2. Supplementary: report or settings?

G1 swaps finished replies, so report and displayed settings move together. The controls hold the learner's settings fixed. All 8 faults; no pass criterion.

| Shown to Qwen | Right category | Right setting | Replies |
|---|---|---|---|
| Settings and own report | .281 | .115 | 192 |
| Settings, no report | .219 | .141 | 64 |
| Settings, another faulty learner's report | .203 | .049 | 448 |

| Effect | Category | Setting |
|---|---|---|
| Report, settings fixed | +.063, p = .18 | +.045, p = .12 |
| Settings, report fixed | -.005, p = .60 | +.020, p = .30 |

When settings and report point to different categories, the answer follows the settings in 18% of cases and the report in 26%. Neither beats chance (26%).

- **Settings alone would be enough to identify every fault**: exactly one displayed setting is unusual in each prompt. Qwen does not exploit this in general. Without a report it fixes "nothing kept to replay" (75% right setting) and sometimes
  "no replay" (25%), and almost nothing else. Here its replies mostly talk about memory whatever the fault.
- **The report helps in some places and hurts in others.** Without it, the two missing-replay faults get the right category in 75% and 88% of cases; with it, 29% and 29%. The execution faults go from 0% to 25% and 21%.
- **So G1 is not described as "Qwen reads the report".** Neither source has a proven effect alone. If anything it is the report that matters, and the displayed settings do not explain G1. The second reply per pair was added under Amendment 3; the first block alone gave +.076 (p = .21) and +.049 (p = .33).

## 3. Exploratory findings

**Cause or symptom? Almost always the symptom.** In the full report, where the cause is not stated, 90% of usable replies name only a symptom and 9% the cause. A typical "weakness" is "Low performance on longer or unfamiliar problems". Of the 22 replies
that chose the right setting, 8 also named the cause. All six correct fixes for cut-off answers gave a reason that never mentions cut-off answers.

**Does more diagnostic information help? No sign of it.** Right category stays level (.27, .25, .27) and right setting falls from .16 to .10. The faults differ: with fewer facts Qwen favours memory (56% of replies), which happens to suit the replay faults.
More facts shift it to learning-procedure answers. Copying from the report rises from 24% to 34%.

**Are the proposals appropriate? Rarely, but seldom harmful.** Grades were fixed in advance and are our judgement.

| Full report | Repairs | Plausible | No clear effect | Likely harmful | Unusable |
|---|---|---|---|---|---|
| Qwen | 11% | 2% | 63% | 6% | 18% |
| Random | 4% | 5% | 71% | 20% | |

Qwen avoids harmful options more than chance. That is its clearest sign of ML knowledge.

**Knowledge or surface pattern? Mostly surface, not fully settled.**
- 63% of all choices come from the first quarter of a randomly ordered menu; 25% would be neutral.
- Stock answers (`short_first`, `high_loss`) recur for unrelated faults.
- Three of every four unusable replies "change" a setting to the value it already has. Qwen often misreads the settings list.
- For the learner whose learning rate was far too low, one of 24 replies chose the learning rate. For the wrong optimizer, none chose the optimizer.

**Does it know the remedy? Often, once told the cause** (added under Amendment 3; 192 replies per row, 8 faults). Replies that set the current value again are not counted as right settings here.

| Shown to Qwen | Right category | Right setting | Repairs (grade A) |
|---|---|---|---|
| Faulty learner's report, healthy settings | .266 | .073 | 6% |
| Healthy learner's report, faulty settings | .234 | .062 | 6% |
| **One sentence naming the cause, no report** | **.698** | **.557** | **56%** |

- It repairs a missing calculator in 24 of 24 cases, and nothing kept to replay in 21 of 24.
- **Naming the setting is not the same as repairing it.** Told that the learning rate is far too low, 14 of 24 replies chose the learning rate but gave the same low value again. None repaired it.
- "No replay" (3 of 24) and "replay hardly counts" (6 of 24) stay mostly unrepaired even when named.
- Caution: the sentence often shares words with the right menu line, so part of this is matching words and not knowledge of ML.

**Representative replies**

| Fault | Reply | Comment |
|---|---|---|
| No arithmetic check | "high false arithmetic errors and incorrect steps" → `execution.check = arithmetic` | Right cause and fix. The report nearly states both |
| Nothing kept to replay | "fails to retain earlier concepts" → `memory.per_concept = 16` | Right fix, symptom only |
| Answers cut off | "Low performance on longer or unfamiliar problems" → `execution.max_tokens = 224` | Right fix, wrong reason |
| Tiny batches | "Low performance on complex problems" → `learning.order = short_first` | Counted as right category; does not touch the fault |
| Wrong optimizer | "100% of concepts not improving" → `learning.order = short_first` | Sees total failure, picks a stock answer |

**Against our predictions** ([note 12](../../../../research_notes/How%20RSI%20systems%20acquire%20improvement%20knowledge/12_diagnosis_and_shortcuts.md), written before any reply). *Held:* accuracy between chance and half; about a third of right answers with the right reason (8 of 22); errors name the
loudest symptom; a correct fix does not show a correct diagnosis; extra facts add little. *Wrong in detail:* the familiar answers were example order and loss weighting, not learning rate or overfitting.

## 4. What this means for how a generator acquires improvement intelligence

- **The missing skill is going from symptoms to a cause.** Given the cause, the same model often finds the setting. Teaching or searching should aim at that step first.
- **This generator does not start with usable diagnostic skill.** A general model this small, prompted once without thinking, supplies little beyond avoiding obviously bad options. Any skill would have to come from a larger model, from training on outcomes, or
  from measured search.
- **A correct proposal is weak evidence of understanding.** Future tests need swapped reports with settings fixed, random menu order and a check of the reason.
- **Category accuracy is a poor measure.** It rewards stock answers. Exact setting, or better the measured gain, should replace it.
- This says nothing about larger models, thinking mode, or a trained generator.

## 5. Budget, incidents and limits

- **GPU: 8,356 of 8,500 s**; 7,981 s under the first cap of 8,000. No training. Of these, 239 s went to an attempt the user stopped; its replies were not saved or seen. An earlier attempt failed on a wrong option name before any reply.
- **Added after the verdict,** with the user's approval: the second swapped-report block (224 replies) and the three question sets of Amendment 2 (576 replies). They were designed before any reply was seen, but run after the first results were known.
- **A flaw in our parser,** found after the verdict: if Qwen writes the current value as text ("0.0001"), it counts as a legal change. This concerns 9 of 648 replies. Excluding them changes no criterion (G3 .802, G2 .262; `supplement/noop_check.py`). The verdict stands as recorded. In the *told the cause* set it matters more: 21 of 192 replies, so those are excluded there.
- Eight faults, one model, one prompt wording. The `weakness` field is short and may not show how the choice was made. Causes and symptoms were coded by fixed word lists.

## 6. Later check: was the information in the report? (exploratory, CPU only, after the verdict)

A nearest-average classifier learns the 8 faults from three streams and names the fault on the fourth ([script](exploratory/classifier_check.py)). Chance is .12.

| Input | Names the right fault |
|---|---|
| Five scores | .62 |
| Report with signals | .81 |
| Full report | .84 |
| Average loss curve only | .59 |
| Everything | .88 |

- **The full report does contain the cause for these faults.** Qwen's failure is in reading it, not in missing information.
- Not a fair contest: the classifier saw labelled examples of the same faults, and Qwen saw none. It says nothing about faults it was not trained on. 32 cases; differences of a few points mean nothing.
- Its confusions are mostly "no replay" and "nothing kept to replay", which cause the same behaviour.
- Loss curves are identical to the healthy learner's for both execution faults, because those faults do not change training.
