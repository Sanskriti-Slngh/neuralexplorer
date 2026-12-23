# Latent self-improvement, Phase 1 plan

Written 2026-12-19, before any result was seen. Changes after that are logged at the bottom.

## Question

When a network adapts through a sequence of tasks under a fixed memory budget, does it only
gain knowledge about the tasks, or does it also become better at adapting?

No new architecture in this phase. CPU only.

## What the papers document

| Paper | Documented weakness to check | Official code |
|---|---|---|
| Garg et al. 2022 (in-context function learning) | Input scale x3: error 0.58 at 40 examples against 0.0006 normally. Skewed inputs: error stops falling after about 10 examples. | Yes, with trained weights |
| Devos and Dandi 2021 (MALTML) | MAML gains little from a meta-update on 5 related tasks; MALTML gains a lot. | None found |
| Irie et al. 2022 (SRWM) | Unlucky seeds stay at chance. The authors say they have not measured self-improvement. | Yes, CUDA only |
| Irie et al. 2025 (ACL) | Without a loss term for old tasks, the first task falls to chance after the second. Even with the term, accuracy falls on longer task sequences than trained. | Yes, CUDA only |
| Surina et al. 2026 (Waiting for Gödel) | Self-edited agents score higher but are not reliably better editors. | None found |

## Experiments, cheapest first

**E0. Official Transformer, no training.** Evaluate the released Garg et al. checkpoint on their own
conditions. It counts as reproduced if the normal condition is within 2x of the published error at
20 and 40 examples, and if the x3 input scale and skewed inputs fail as published.

**E1. Test the measuring instrument on learners whose answer is known.** See "Evaluation" below.
If the evaluation mislabels a learner we built by hand, it cannot be used on neural networks.

**E2. Sine families, MAML against MALTML.** The Devos toy protocol: family = phase, task = amplitude,
2x40 ReLU network, step sizes 0.001 / 0.01 / 0.001, 10 families per batch, 5 tasks of 5+5 examples.
Baselines: ordinary pretraining plus SGD, and an oracle. Three seeds, averaged over many test families.
Step sizes are also tuned for each baseline at test time, on separate families, so that no baseline
fails only because of a bad setting.

**E3. Sequential tasks in context.** Small SRWM, DeltaNet, GRU and Transformer learn short streams of
linear functions. Part (a): two tasks, trained with and without the loss on the old task (forgetting),
then tested on longer streams. Part (b): streams of related tasks, scored with the E1 evaluation.

## Evaluation: knowledge or mechanism?

In "Waiting for Gödel", editor A changes target B, and editors are compared on the *same* target. Here:

- *target* = what the learner currently predicts (its knowledge),
- *editor* = how it turns new examples into a change of prediction (its adaptation mechanism),
- *reward* = minus the error on a new task after k examples.

Three tests:

1. **Component swap**, when the two parts can be separated. Cross target (before, middle, after
   experience) with editor (before, middle, after). The editor advantage is the mean difference between
   the experienced and the initial editor over the same targets.
2. **Matched-headroom probe**, for black boxes. Read out the learner's prediction before any example
   of the new task, h(x). Then give it the task y = h(x) + f(x), with the same f for the experienced
   and the fresh learner. Both start with exactly the same error, so a lower error after k examples
   must come from the editor.
3. **Held-out families.** Repeat with families the stream never contained. An advantage only on the
   experienced family means the editor has stored family knowledge. An advantage on new families too
   means a generally better mechanism.

Stream types, all with the same average task size:

| Stream | What experience can teach |
|---|---|
| `mean`: tasks share a centre | Knowledge: a better starting prediction |
| `subspace`: tasks share hidden directions, centre zero | Mechanism: fewer examples needed. The starting prediction cannot improve |
| `none`: unrelated tasks | Nothing |

Known-answer learners: fixed; knowledge only; editor only; both; and a step-size tuner, which improves
the mechanism for every family.

**Pass rule for E1.** An effect counts if its 95% interval excludes zero and it is at least 5% of the
error the fresh learner has left. The probe must agree with the swap on whether the editor improved,
for every learner and stream.

## Predictions

1. E0 reproduces.
2. The usual measure (error per task falls along the stream) cannot tell knowledge-only from
   editor-only learners. The swap and the probe can.
3. MALTML beats MAML after the meta-update, as published. But most of the gain is a better starting
   prediction, not better adaptation.
4. Without the old-task loss, SRWM and DeltaNet forget. A Transformer trained the same way may also
   fail, although its context still holds the first task.
5. SRWM: no prediction. DeltaNet's slow weights are fixed, so its editor can only change through its
   fast weights.

## Limits accepted in advance

Function tasks stand in for the image tasks of the SRWM and ACL papers, so E3 checks whether the failure
appears here. It does not reproduce their numbers. Image data needs a CUDA GPU and is left for later.

## Change log

1. **E1 failed its pass rule on the first run** (kept in `results/rsi/e1_known_v1_failed_rule.*`).
   On the `mean` stream with the editor-only learner, the swap said improved (+0.76) and the probe said
   worse (-1.04). Cause: the probe drew arbitrary deviations f, while the swap used the errors that the
   stored targets really make on the stream's tasks. Fix: f is now the error that target B still makes,
   for the same three targets as the swap. For these linear learners the two are then equal by algebra,
   so their agreement after the fix checks the code, not the idea. The independent check comes from
   networks where both can be measured (SRWM in E3).
2. E0: the authors divide errors at input scale s by s^2 as well as by d. `garg_eval.py` divides by d only,
   so multiply or divide by s^2 when comparing with the numbers in the paper's text.
3. E2: Eq. 2 of the paper can be read as a sum or an average over the five tasks. I trained the sum first. MALTML then lost
   to MAML, so I added the averaged reading (`maltml_mean`) before drawing a conclusion. Both are reported.
4. E2: the paper's toy figure shows one test task, so I also evaluate on that exact task over 600 random draws.
5. E3: SRWM at 6,000 steps had not learned even one task well (error 0.25 to 0.32). Changing the learning rate did not help;
   20,000 steps did (0.10). The forgetting test uses 20,000 steps for SRWM and 6,000 for the others.
6. E3b: the first pilots (2 layers, a mix of stream types) showed no gain in adaptation for DeltaNet or the Transformer.
   I added controls before accepting that: training only on `subspace` streams, and 4 layers. The 4-layer Transformer
   then did learn to adapt faster, so the first reading was wrong as a general statement.
7. E3b: added 4-layer SRWM, DeltaNet and Transformer at equal steps (7,500), chosen after seeing item 6.

## Phase 1b: matched 4-layer comparison (approved by the user; written before any of its results)

SRWM, DeltaNet and the Transformer, 4 layers, `subspace` streams only, 15,000 steps, rate 0.001, 3 seeds each.
The Transformer's seed 0 is the run already reported in Phase 1.

- **Measure:** probe gain on the sixth task after one example, same family, as a share of the fresh network's error.
- **Learned to adapt faster:** gain of at least 5% with a 95% interval above zero, in all 3 seeds. One or two seeds: "unreliable".
- **Competence check:** error on the first task after 6 examples must be below 0.15. A network that fails this is undertrained,
  and its result says nothing about adaptation.
- **Reading:** fixed-memory networks fail and the Transformer succeeds: the memory design is the likely gap. All succeed:
  the gap is transfer to new families. The Transformer fails in seeds 1 and 2: the Phase 1 result was luck.
- Same steps is not the same as equally trained. If SRWM or DeltaNet is competent but shows no gain while its loss is still
  falling, the answer is "not within 15,000 steps".

**Result (2026-12-19):** Transformer learned (3 of 3), DeltaNet learned (3 of 3), SRWM failed the competence check in all 3 seeds
(0.24, 0.36, 0.25), so no verdict, although its gains were positive. The rule was not changed. Details: rsi_findings.md, Phase 1b.
