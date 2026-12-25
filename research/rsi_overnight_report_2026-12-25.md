# Overnight report: latent RSI, 2026-12-25 (work 01:39–10:35, laptop CPU)

Detailed findings: `research/rsi_phase8b_findings.md` (Phase 8b main result and the reset diagnostic) and `research/rsi_phase9_findings.md` (Branch A; geometry × learner). Plans were committed before each result: `research/rsi_phase8b_plan.md` and `research/rsi_phase9_plan.md`. Every change, failure and deviation is in `research/rsi_phase9_log.md`. Phase 7 and 8 verdicts are unchanged. Confirmation families and data were not touched.

## The short answers

> **Update 2026-12-25 afternoon (Phase 10, `research/rsi_phase10_findings.md`).** Point 1 below needs qualifying. The Q7-written geometry is near-oracle and beats AGOP-sum, but that comes from the *form* of the write (per-task normalisation plus recursion, an online recursive feature machine), not from learning. The untrained network and a conventional one-pass recursive AGOP are practically equivalent to the trained network (within 0.006 on every seed).


1. **What we learned.** The part of the lifetime mechanism that transfers is the input metric Q, which the network writes from the AGOP of its own predictions. That metric is good: nearly as good as the true subspace, and better than the metric a conventional online AGOP learner builds from the same experience. The weak parts are the network's own within-task learner and its task-specific slot bank. The learner is worse than a plain GP at every geometry. The bank helps within a family but harms the first contact with a different one, and the network cannot tell when to stop using it.
2. **Does the autonomous mechanism work? No.** The learned gate fails all five pre-registered criteria. It learned to trust the bank always, so its decisions have no causal effect. The hand-designed changepoint gate moves in the right direction but far too little. Neither recovers any of the cost of an unannounced switch to a different kind of family.
   - The gain is reachable by a gate of this form: forcing the fresh path on the right task recovers all of it.
   - Detecting the switch is not necessary. A fixed rule with no boundary information, "use the fresh path for the first three examples of every task", recovers about 90% of the first-contact gap. On fresh worlds, every seed, examples 1–3: 0.695 against 0.863 with the network's own weights and 0.677 with the oracle reset. It costs about 0.04 within a family after 12 tasks.
   - The learned gate could have represented this rule but did not learn it: it started where its gradient vanishes. So the failure is at least partly one of optimisation, not of information.
   - The rule is hand-designed, so it is not evidence for the goal.
3. **Strongest existing method.**
   - **On the first three examples of an unseen family:** conventional online AGOP with a GP is strongest. It beats every network variant, including those given oracle resets (about 0.65 against 0.68–0.70).
   - **Over the first ten examples, and within a family:** Q7 with a reset at known family starts is strongest (0.462 against AGOP's 0.503 over ten examples; 0.59 against 0.66 after four tasks in the family).
   - **Without boundary information:** AGOP is strongest at first contact on every measure, and Q7 still wins within the family.
   - **Best combination tested:** a conventional GP running on the geometry the network wrote (0.490 over examples 1–3 against AGOP's 0.531, on the section X worlds). It is a hybrid, not an existing method.
4. **The claim the evidence supports** is stated in the last section.

## What ran

| Work | When | Result |
|---|---|---|
| Phase 8b main: the fourth bank condition (*marked*: reset at every announced family start), evaluation only, fresh worlds | 01:40–02:30 | *marked* reaches rung 2 on all three seeds: Claim 1 (cross-family) and Claim 2 (within-family) both pass, A1 fails. This selected Branch A mechanically. |
| Phase 8b diagnostic: reset at genuine / periodic / random (matched-rate) / no boundaries, variable family lengths | 01:40–04:26 | Where the reset falls matters. Genuine beats rate-matched random resets by 0.03 at first contact and by 0.11 after 12 tasks in the family. |
| Phase 9 X: geometry × learner, evaluation only | 02:00–02:30 | The gain is a better representation, not a better learner. There is no interaction. |
| Phase 9 Branch A: learned gate (LG), conventional changepoint gate (CG), matched ungated model (U); 3 seeds each; evaluation on fresh unannounced worlds | 02:31–10:35 | **Does not work** (G1–G5 all fail). |

**Compute.** About 37 CPU-hours of training (9 runs, 0 failed) and about 10 CPU-hours of evaluation; peak about 1.3 GB per training. Wall time was about 9 hours, inside the 10–12-hour target.

**Training speed.** The six concurrent trainings ran about 2× slower than benchmarked, because the machine was in heavy memory compression with the other applications open. Results do not depend on this.

## What we learned, in more detail

**1. The transferable memory (Q) is a good representation; the network's learner is the bottleneck** (section X, worlds `cross-rep10`, examples 1–3 / 1–10, averages):

| Learner \ geometry | identity | Q7-written | AGOP | oracle |
|---|---|---|---|---|
| network's learner | 0.730 / 0.574 | 0.586 / 0.364 | 0.612 / 0.447 | 0.580 / 0.351 |
| GP | 0.616 / 0.470 | **0.490 / 0.310** | 0.531 / 0.376 | 0.483 / 0.293 |

- Q7's geometry beats AGOP's for both learners on all seeds, and is within 0.005–0.018 of the oracle.
- The network's learner is worse than the GP by 0.05–0.12 at every geometry.
- Both conclusions survive a wider tuning grid, and AGOP's own native convention.

**2. The slot bank is useful within a family and harmful across a boundary.**
- Carried into an unseen family, it raises error on examples 1–3 by 0.05–0.07 when boundaries are announced. Unannounced, the rise is 0.16 (Phase 8b; Phase 9).
- After a switch between *known* families, the cost depends on the kind of switch:
  - **related switch** (same kind, new parameters): costs nothing (0.55 against 0.56 with an oracle reset);
  - **different kind:** about 0.19 on the first task (0.69 against 0.50).

**3. Where the reset happens matters, not how often** (diagnostic).
- At first contact, a genuine reset at every true family start beats the same number of randomly placed resets by about 0.03.
- After 12 target tasks it beats them by about 0.11. Resets inside a family destroy the within-family gain, which is the second job of a good reset policy.
- Rate-matched blind resets cannot substitute for boundary knowledge.

**4. With announced boundaries, resetting at each one keeps both benefits** (Phase 8b *marked*: rung 2 on all seeds). That is a reset policy the experimenter imposes. It uses only tokens the network sees, but it is not learned.

**5. Without announcements, neither gate finds the boundaries.**
- The learned gate's fresh-path weight is 0.00 throughout a new family.
- A diagnostic run after the result shows why. After 48 tasks the fresh path starts at log-odds of about −6, so an additive gate initialised at zero gets almost no gradient, and it learned a small *negative* offset.
- More fundamentally, the network's own per-path likelihoods favour the carried bank on a new family (falling to about −8 over ten examples), even though the bank is the wrong choice there.
- A gate that reads that evidence, learned or Bayesian, is pushed the wrong way. The changepoint gate also suffers from this. With its training hazard it is also too conservative: even a fixed 50/50 weighting beats its own decisions.
- **Two exploratory checks after the result** (evaluation only, development worlds; Phase 9 findings A9):
  - **The gate design could work.** Forcing the fresh path for just the first task of the new family recovers the whole reset gain on examples 1–3, on all seeds.
  - **The information to detect a switch is missing within a task.** No causal cue separates a harmful switch from a safe task per stream better than AUC 0.64 within ten examples. 0.5 is chance.
  - **But detection is not needed.** Hedging early in every task works: the fresh path for the first two or three examples of each task, then the network's own weights. That rule, chosen on development worlds and tested once on fresh worlds, removes about 90% (m = 3) or about 58% (m = 2) of the first-contact gap. The within-family cost is about 0.04 or 0.013 respectively.
  - The learned gate could represent this rule but did not learn it, because an offset that starts at zero against log-odds of about −6 gets almost no gradient.

## Which existing method is strongest (absolute error)

| Situation | Best | Runner-up |
|---|---|---|
| First 3 examples of an unseen family, announced boundaries | AGOP 0.656 | Q7 with reset on entry 0.699 |
| First 3 examples, unannounced | AGOP 0.656 | CG 0.843, LG 0.851, U 0.859 |
| First 10 examples, announced | Q7 with reset on entry 0.462 | AGOP 0.503 |
| First 10 examples, unannounced | AGOP 0.500 | CG 0.513 |
| Within a family (after 4 / 12 tasks), any setting | Q7 (0.59–0.61 / 0.49–0.52) | AGOP 0.657 / 0.658 |
| Best combination tested (hybrid) | GP on Q7's geometry 0.490 / 0.310 | GP on AGOP's geometry 0.531 / 0.376 |

The worlds differ between rows, so compare within a row.

## What claim the evidence supports

**Supported.** A network meta-trained by gradient descent writes, during its lifetime and with no gradient step, an input metric that transfers across task families.
- That metric is nearly as good as the true shared subspace, and better than the metric a conventional online AGOP learner extracts from the same 48 tasks.
- It makes the network's later learning on unseen families better than with no experience, beyond what AGOP gains from the same history (Claim 1, rung 2, on all three seeds and on two independent world sets), provided the task-specific bank is reset at family boundaries.

**Not supported:**
- **That the network learns better than a conventional learner on the first examples of a new family** (A1 fails everywhere). Its own within-task learner is the limitation.
- **That it manages its own memory autonomously.** Without being told where families start, it keeps using the bank where it hurts, and neither gate tested fixes this. A hand-designed rule (fresh path for the first examples of every task) recovers about 90% of the loss. The network did not learn it.
- **Recursive self-improvement, or "learning to improve its own learning algorithm".** The form of the lifetime update (accumulate the AGOP of one's own predictions into a metric) was designed by us. What the network learned is the predictor that the update feeds on, and a within-task learner. The lifetime change is a change of representation inside a fixed, hand-designed algorithm. It is not a change of the algorithm itself, and the network does not decide when or how to apply it.

## Limits

- Three seeds of one training recipe.
- Synthetic regression families that share subspace structure with the training worlds.
- One stream design per phase.
- The GP's hyperparameters were not retuned.
- The learned gate is one small design: a 10 → 16 → 1 MLP offset on the fresh-path log-odds. Its failure shows that this design, with these inputs, does not work. It does not show that no learned gate could.

## Possible next steps (none started; each needs approval)

1. **Retrain the gate so that it can learn early hedging (a redesign, so it needs approval).** Keep the inputs, but start the gate open, or parametrise it as a posterior with a learned, count-dependent prior. Then test whether a *learned* policy matches or beats the hand-designed "first m examples" rule on the pre-registered criteria. This is the most direct remaining path towards the autonomous part of the goal. It costs about 5 hours of laptop training for three seeds plus matched controls.
2. **Address the learner, which section X identifies as the bottleneck.** This is the Branch B design: a fresh-start objective and randomised history removal. It was pre-registered but not selected tonight.
3. **Keep the claim as stated above** until a mechanism the network controls itself passes the pre-registered criteria.
