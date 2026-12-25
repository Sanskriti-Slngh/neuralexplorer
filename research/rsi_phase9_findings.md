# Phase 9 findings (2026-12-25, overnight)

Plan: `research/rsi_phase9_plan.md` (pre-registered `69671f7`, before the branch-deciding result and before any training). Branch A selected mechanically at 02:31 (`0ba2f14`). Log of every change, failure and deviation: `research/rsi_phase9_log.md`.

## A. Branch A: the learned autonomous gate (trained and evaluated; complete)

Rules: `research/rsi_phase9_plan.md` A4, applied unchanged by `experiments/rsi/p9_report.py`. Raw output: `results/rsi/p9/report.txt`, `report.json`. Interim LG-versus-U report before CG finished: `report_interim_LG_U.txt`.
- Worlds: `var10` (fresh), variable family lengths 2–6, **unannounced throughout**. N = 300 streams per held-out class, plus 150 per training class for the known-family switches.
- Nine trainings (LG, U, CG × seeds 0–2), 0 failed; 21 evaluation jobs, 0 failed.

### A1. Verdict: **does not work** (all five criteria fail on the three-seed rule)

| | Seed 0 | Seed 1 | Seed 2 | Holds? |
|---|---|---|---|---|
| G1 LG − U, first contact: e(1–10) ≤ −0.02 and e(1–3) upper < 0 | −0.005 / −0.026 | −0.005 / −0.004 | −0.013 / +0.008 | **fail** on every seed |
| G2 LG − CG, same thresholds | +0.010 / +0.000 | +0.023 / +0.009 | +0.015 / +0.016 | **fail** (the learned gate is, if anything, *worse* than the hand-designed one over examples 1–10) |
| G3 within-family learning (n_t = 4 and 12): LG − U upper < +0.02 and LG − U(off) ≤ −0.05 | fail (n_t = 12 upper +0.032) | pass | pass | **fail** (2 of 3) |
| G4 removes ≥ half of the interference U − U(oracle) | interference +0.079, removed 7% | +0.065, 8% | +0.052, 25% | **fail** |
| G5 clamping the gate to 0 hurts: ≥ +0.02 | −0.002 | −0.000 | −0.001 | **fail**: the gate has no causal effect |

Values are e(1–10) / e(1–3) for G1 and G2.

There was cross-family interference to remove (G4's precondition holds on every seed: U − oracle reset is +0.05 to +0.08 on examples 1–10). The learned gate did not remove it.

### A2. Absolute errors at first contact with an unseen family (averages of seeds 0–2; examples 1–3 / 1–10)

| | No history | 48 same-world tasks | 48 different-world tasks |
|---|---|---|---|
| **LG** (learned gate) | 0.837 / 0.693 | 0.851 / 0.529 | 1.003 / 0.745 |
| **CG** (changepoint gate) | 0.838 / 0.694 | 0.843 / 0.513 | 0.976 / 0.730 |
| **U** (ungated), auto | 0.826 / 0.682 | 0.859 / 0.537 | 1.012 / 0.744 |
| U, oracle boundary reset | 0.826 / 0.682 | **0.696 / 0.472** | 0.865 / 0.702 |
| U, no bank | 0.826 / 0.682 | 0.696 / 0.480 | 0.862 / 0.703 |
| P7 (Phase 7 Q7, trained with announcements) | 0.838 / 0.688 | 0.858 / 0.522 | 1.006 / 0.744 |
| AGOP (conventional, same history) | – | **0.656 / 0.500** | 0.690 / 0.558 |
| Fresh GP | 0.710 / 0.562 | – | – |
| Oracle-subspace GP | 0.572 / 0.377 | – | – |

- **Without boundary information, every network arm is worse than AGOP:** by +0.18 to +0.22 on examples 1–3, all seeds, and by 0.00 to +0.04 on examples 1–10.
- With the oracle reset, U beats AGOP over examples 1–10 (0.472 against 0.500), but not on examples 1–3.
- The same-world history *does not help* any autonomous arm on examples 1–3. Δ = e(same48) − e(none) is −0.006 to +0.046, with every interval including 0. With the oracle reset it would be about −0.13.

### A3. Within the family (examples 1–3, same-world history)

| | n_t = 4 | n_t = 12 |
|---|---|---|
| LG | 0.608 | 0.505 |
| CG | 0.620 | 0.512 |
| U | 0.613 | 0.519 |
| U, oracle reset | 0.582 | 0.486 |
| U, no bank | 0.694 | 0.694 |
| AGOP | 0.657 | 0.658 |

Every arm keeps accumulating within the family, well below AGOP and the no-bank model. The gate causes no material unnecessary forgetting. LG − U at n_t = 12 is +0.010 / −0.001 / −0.049; only seed 0's interval reaches past +0.02, to +0.032, which is what fails G3 there. The bank's within-family value survives in all arms.

### A4. Switches between known families (training kinds as targets; examples 1–3, averages)

| | First task, related (same kind as last family) | First task, different kind | n_t = 4 | n_t = 12 |
|---|---|---|---|---|
| LG | 0.547 | 0.687 | 0.386 | 0.328 |
| CG | 0.569 | 0.689 | 0.393 | 0.333 |
| U, auto | 0.552 | 0.693 | 0.387 | 0.330 |
| U, oracle reset | 0.556 | **0.496** | 0.365 | 0.323 |
| U, no bank | 0.564 | 0.502 | 0.497 | 0.470 |

- **Recovery after an unannounced switch to a *different* kind costs about 0.19 on the first task for every autonomous arm**, against the oracle reset. Neither gate recovers any of it.
- After a *related* switch, the carried bank costs nothing (0.547–0.569 against 0.556).
- So the interference is specific to switches between different kinds, and no gate tells them apart.

### A5. Interventions and gate trajectories (first contact, same-world history; examples 1–3 / 1–10)

| | auto | clamp 0 | clamp +8 (always fresh) | clamp −8 (always bank) |
|---|---|---|---|---|
| LG | 0.851 / 0.529 | 0.850 / 0.528 | 0.745 / 0.592 | 0.853 / 0.530 |
| CG | 0.843 / 0.513 | 0.770 / 0.495 | 0.724 / 0.491 | 0.902 / 0.552 |

- **LG's own decisions equal "always bank".** Its fresh-path weight is 0.00 at every k = 0…10 after a same-world history. With no history it is 0.05–0.13.
- **CG moves in the right direction but too little.** Its fresh weight starts at the hazard prior 0.17 and rises to 0.24–0.31 over ten examples.
- Both CG's even-odds clamp (0.770) and its always-fresh clamp (0.724) beat its own decisions on examples 1–3. A changepoint posterior with the training hazard is too conservative here.
- No arm or clamp reaches the oracle reset on examples 1–3 (0.696). A clamp fixes the weighting for the whole lifetime, including the history. So it is not the same as a reset at the right moment.

### A6. Why the learned gate does nothing (explanatory diagnostic, added after the result; development worlds; `results/rsi/p9/diag_gate.txt`)

- **At entry to an unseen family after 48 tasks:** the fresh path's log-odds against the bank are about −6 before the gate, on all seeds. So its weight is about 0.0025.
- **Over the first ten examples:** the log-odds fall further, to about −8. The network's own likelihood evidence favours the bank on a new family, even though a bank reset lowers error by about 0.16 on examples 1–3.
- **What the gate learned:** a small negative offset, −0.5 to −2.
- **No training signal:** the derivative of the mixture weight with respect to the offset is w(1 − w) ≈ 0. An additive log-odds gate initialised at zero starts where its gradient vanishes, so training gave it no signal to open.
- **The cue points the wrong way:** the evidence it reads (the per-path likelihood ratio) points the wrong way for the decision it needs to make.

CG avoids the first problem by construction, because it replaces the prior with the hazard 1/6. It still inherits the second, the weak and misleading likelihood evidence.

### A7. Compute and memory

| Arm | CPU-hours per training (seeds 0 / 1 / 2) | Parameters | Peak RSS | Final validation loss |
|---|---|---|---|---|
| U | 4.76 / 4.79 / 4.77 | 28,165 | 1.23 GB | 0.301 / 0.298 / 0.292 |
| LG | 5.02 / 4.98 / 5.02 | 28,358 | 1.31 GB | 0.295 / 0.295 / 0.297 |
| CG | 2.63 / 2.65 / 2.63 | 28,165 | 1.33 GB | 0.302 / 0.303 / 0.299 |

- **Total:** 37.3 CPU-hours of training. Evaluation: about 2 CPU-hours.
- **Speed:** LG and U ran about 2× slower per step than benchmarked, because the six concurrent runs (with the other applications) pushed the machine into memory compression; logged at 05:05. CG ran alone afterwards at the benchmarked speed.
- **Effect on results:** results do not depend on concurrency (single-threaded, seeded).

### A8. What Branch A shows

1. **No autonomous gate tested here manages the two kinds of memory.** The learned gate is inert, and the hand-designed changepoint gate is too conservative. Neither recovers any of the 0.19 first-task cost of an unannounced switch between different kinds. The oracle reset still shows that the benefit is there to be had.
2. **The decision is the problem, not the design space or only the optimiser** (section A9). Forcing the fresh path for the first task of the new family recovers the whole reset gain, so a gate of this form *could* work. But no causal cue available within a task tells it when: not the likelihood ratio it read, not prediction error, not the bank's own surprise. Detection, however, turns out not to be necessary: a fixed boundary-free rule (fresh path for the first examples of every task) recovers about 90% of the first-contact gap (A10). The learned gate could represent that rule but did not learn it.
3. **Within-family learning is robust.** Every arm keeps it, and gating does not damage it.

### A9. Exploratory diagnostics after the result: could any gate of this form work? (evaluation only; development worlds `var-dev`, N = 60 per class; U networks; enter no verdict)

**Is the oracle's benefit inside the gate's design space? Yes.** `results/rsi/p9/diag_reset_vs_fresh.txt`. First task of an unseen family after 48 same-world tasks, query error on examples 1–3 / 1–10:

| U seed | auto (carried bank) | reset at the target entry | reset at every true start | **fresh path forced, target task only** | bank forced, target task only |
|---|---|---|---|---|---|
| 0 | 0.707 / 0.436 | 0.592 / 0.386 | 0.595 / 0.386 | **0.597** / 0.407 | 0.708 / 0.436 |
| 1 | 0.705 / 0.447 | 0.599 / 0.452 | 0.605 / 0.429 | **0.600** / 0.415 | 0.705 / 0.447 |
| 2 | 0.698 / 0.436 | 0.606 / 0.419 | 0.603 / 0.419 | **0.604** / 0.412 | 0.699 / 0.436 |

A gate that opened the fresh path on the right task would recover the whole entry-reset gain on examples 1–3, and most of it over 1–10. The lifetime-wide clamps in A5 understate this, because they also change the history.

**Is there a causal cue that tells it when? No, not within a task.** `p9_diag_cue.py`, `results/rsi/p9/diag_cue.txt`, `diag_cue_perobs.txt`. Cues are computed from the network's own state before each observation is used, and averaged over the first k = 1, 2, 3, 5, 10 observations of the task:
- **llr**, the likelihood ratio the gate read;
- **dse**, the log squared-error ratio, fresh against the bank's mixture prediction;
- **zb**, the bank's calibration surprise.

The groups to separate are:
- the first task of an unseen family, where a reset helps by about 0.11–0.16, against the same probe after four tasks in the family, where the bank helps;
- the first task after a switch to a different known kind (reset helps by about 0.19) against one after a related switch (the bank costs nothing).

| | Best AUC over k = 1–10, seeds 0 / 1 / 2 | At k = 3 |
|---|---|---|
| unseen family vs within family, llr | 0.64 / 0.64 / 0.63 | 0.62 / 0.60 / 0.61 |
| unseen family vs within family, dse | 0.56 / 0.57 / 0.58 | 0.54 / 0.53 / 0.55 |
| unseen family vs within family, zb | 0.57 / 0.57 / 0.58 | 0.54 / 0.54 / 0.55 |
| different vs related kind, llr | 0.53 / 0.53 / 0.52 | 0.52 / 0.51 / 0.52 |
| different vs related kind, dse | 0.55 / 0.64 / 0.55 | 0.53 / 0.61 / 0.48 |
| different vs related kind, zb | 0.59 / 0.60 / 0.60 | 0.57 / 0.57 / 0.57 |

0.5 is chance.
- On average (seed 0, `diag_cue_perobs.txt`), the fresh path does predict better on the second and third observations of a new family, by 10–15% lower squared error.
- But per stream it beats the bank on only 45–57% of observations, because single-observation errors are very noisy.
- Within the few examples of one task, no cue tested detects a harmful switch reliably enough to act on.
- On averaged likelihood the gate was not just unlucky: the evidence leans the wrong way. On single observations it is close to a coin flip.

**Consequence:**
- **What a working gate needs:** better evidence than the first task's few examples provide, for example many more examples per task or cues in the inputs. Evidence pooled across tasks does not exist for the first task of a family; from the second task on, the bank already works.
- **What a gate of the tested form can do:** with the information it has, no policy in this family can do much better than a fixed trade-off between first-contact cost and within-family benefit.
- **Status:** this is a statement about these networks and this stream design, not about all gates.

### A10. A boundary-free rule recovers most of the first-contact gap (exploratory; chosen on development worlds, tested once on fresh worlds)

The 11:20 conclusion that no autonomous gate could close the gap was wrong. Detection is not needed: hedging early in every task is enough for most of it.

The rule: **predict with the fresh path for the first m examples of every task, then with the network's own weights.**
- It uses no boundary information. The bank writes are unchanged, because the offset is off at task end.
- It was found on development worlds (`p9_diag_policy.py`, `results/rsi/p9/diag_policy.txt`).
- It was then tested once, as specified in the log at 11:35 before running, on fresh worlds `var11` (N = 300 per held-out class, U networks, same-world history, unannounced; `p9_policy_test.py`, `results/rsi/p9/var11/policy_test.txt`).

| Cell (averages of seeds 0–2) | U, own weights | **first 2** | **first 3** | U, oracle reset | AGOP |
|---|---|---|---|---|---|
| first contact, examples 1–3 | 0.863 | 0.756 | **0.695** | 0.677 | 0.641 |
| first contact, examples 1–10 | 0.519 | 0.487 | **0.468** | 0.454 | 0.479 |
| within family, n_t = 4, examples 1–3 | 0.597 | 0.593 | 0.606 | 0.579 | 0.642 |
| within family, n_t = 12, examples 1–3 | 0.522 | 0.535 | 0.562 | 0.508 | 0.644 |

Per seed (95% paired intervals in the output file):

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| first 3 − own weights, first contact e(1–3) | −0.166 | −0.174 | −0.165 |
| share of the gap to the oracle reset removed, e(1–3) | 89% | 89% | 93% |
| first 3 − own weights, first contact e(1–10) | −0.050 | −0.052 | −0.049 |
| share removed, e(1–10) | 75% | 71% | 89% |
| first 3 − AGOP, e(1–3) | +0.054 | +0.056 | +0.052 (all exclude 0) |
| first 3 − AGOP, e(1–10) | −0.005 | −0.007 | −0.020 (all include 0) |
| first 3 − own weights, n_t = 12 e(1–3) | +0.039 | +0.040 | +0.044 |
| first 2 − own weights, n_t = 12 e(1–3) | +0.012 | +0.013 | +0.015 |

- **The trade-off is set by m.** "First 2" removes 54–62% of the first-contact gap on examples 1–3 at a within-family cost of about 0.013. "First 3" removes about 90% at a cost of about 0.04 after 12 tasks in the family.
- **It still does not beat AGOP on examples 1–3** (A1 would still fail). It ties AGOP over examples 1–10.

**What this means for Branch A:**
- The learned gate had the observation count among its inputs, so it could represent this rule (an offset of about +8 while the count is below m). It did not learn it, which fits A6: an additive offset starting at 0 against log-odds of about −6 receives almost no gradient.
- The failure of Branch A is therefore at least partly one of optimisation and parametrisation, not of information.
- This rule is hand-designed, so it is not evidence for the goal. It shows that a learnable gate with a different starting point, for example initialised open or parametrised as a posterior with a learned count-dependent prior, has a concrete target to reach.
- Training one is a redesign and is not done here.

## X. Independent experiment: geometry × learner (evaluation only; complete)

Script `experiments/rsi/p9x_cross.py`; report `experiments/rsi/p9x_report.py`.
- Raw output: `results/rsi/p9/cross/report.txt` (pre-registered analysis), `report_wide.txt` (sensitivity, logged deviation), `native.txt` (robustness check, added after the results).
- Setup: test worlds `cross-rep10` (fresh), N = 300 per class, the three Phase 7 Q7 networks; ε tuned per (geometry, learner) on development worlds only (`cross-rep8`).
- Cell: the first task of an unseen family after a 48-task same-world history.

### X1. Result (pre-registered analysis; mean error, averaged over seeds; per-seed values in the report)

| Learner \ geometry | identity | **Q7-written** | AGOP | oracle |
|---|---|---|---|---|
| examples 1–3: Q7 network's learner | 0.730 | 0.586 | 0.612 | 0.580 |
| examples 1–3: conventional GP learner | 0.616 | **0.490** | 0.531 | 0.483 |
| examples 1–10: Q7 network's learner | 0.574 | 0.364 | 0.447 | 0.351 |
| examples 1–10: conventional GP learner | 0.470 | **0.310** | 0.376 | 0.293 |

| Pre-registered contrast | Examples 1–3 (seeds 0 / 1 / 2) | Examples 1–10 | Verdict |
|---|---|---|---|
| representation, GP learner: Q7 geometry − AGOP geometry | −0.041 / −0.041 / −0.042 | −0.066 / −0.067 / −0.068 | **Q7's geometry is better, on all seeds** |
| representation, Q7 learner: Q7 geometry − AGOP geometry | −0.023 / −0.030 / −0.024 | −0.087 / −0.082 / −0.080 | **better, on all seeds** |
| learner at AGOP geometry: Q7 learner − GP | +0.088 / +0.074 / +0.081 | +0.079 / +0.062 / +0.072 | **Q7's learner is worse, on all seeds** |
| learner at Q7 geometry | +0.106 / +0.085 / +0.099 | +0.058 / +0.047 / +0.060 | worse, all seeds |
| learner at identity | +0.122 / +0.105 / +0.115 | +0.109 / +0.092 / +0.112 | worse, all seeds |
| learner at oracle geometry | +0.106 / +0.087 / +0.100 | +0.066 / +0.046 / +0.064 | worse, all seeds |
| interaction | +0.018 / +0.011 / +0.018 (n.s.) | −0.021 / −0.015 / −0.012 | no material interaction |

Not a rule:
- **Q7's geometry is within 0.005–0.018 of the oracle geometry** for either learner.
- The full Q7 system (its own learner on its own geometry) against the conventional system (GP on AGOP geometry): +0.045 to +0.065 worse on examples 1–3, and within ±0.02 on examples 1–10.

### X2. Robustness

- **Wider ε grid** (logged deviation 02:09, decided before any test output was read, because development optima sat at the grid edge): AGOP gains 0.002 at most. Every conclusion is unchanged except one: the representation contrast for the Q7 learner on examples 1–3 becomes "neither", because one seed's interval reaches +0.002.
- **AGOP's native convention** (G = M/λmax + 0.05 I, untuned, as in every earlier AGOP reference; added after the results and reported as such): AGOP's geometry does *worse* in its own convention (0.559 on examples 1–3). Q7's geometry still beats it by −0.057 [−0.068, −0.049] on every seed. The shared convention of the pre-registered analysis was, if anything, favourable to AGOP.


> **Note added 2026-12-25 (Phase 10; numbers above unchanged).** Phase 10 (`research/rsi_phase10_findings.md`) re-examined this result under a pre-registered design. The advantage of Q7's geometry over AGOP here (−0.066 on examples 1–10) is explained by two conventional operations, not by learning:
> - per-task normalisation of the gradient outer products, with an evidence-weighted predictor: −0.030;
> - recursion, i.e. online recursive-feature-machine updates: −0.027.
>
> Meta-learning adds −0.006, practically equivalent. The untrained network, a conventional one-pass recursive AGOP, and a batch shared-metric GP all write practically equivalent geometries. The interpretation in X3, "the contribution of the lifetime mechanism is a better representation", stands only in the sense that the *form* of the write gives a better representation than AGOP-sum. Training does not.

### X3. What this answers

The contribution of the lifetime mechanism is a **better representation**, not a better way of using one.
- The input geometry the network writes into Q during its lifetime, with no gradient step, beats the geometry a conventional online AGOP learner builds from the same 48 tasks. It is close to the true subspace.
- The network's own learner is the weak part: worse than a plain GP at every geometry, including the oracle.
- The two effects do not interact materially.

Hence the earlier pattern: "Q7 gains more from experience than AGOP but is not lower in absolute error on first contact." A conventional GP given the network's geometry has the lowest first-contact error of any combination tested except the oracle (0.490 on examples 1–3, against AGOP's 0.531 and the fresh GP's 0.616).

**Limits:** three networks from one training recipe; one stream design; held-out families share the training worlds' subspace structure; the GP learner's hyperparameters (length-scale grid, noise) are those of every earlier reference, not re-tuned.
