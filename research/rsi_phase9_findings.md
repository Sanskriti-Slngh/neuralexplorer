# Phase 9 findings (2026-12-25, overnight)

Plan: `research/rsi_phase9_plan.md` (pre-registered `69671f7`, before the branch-deciding result and before any training). Branch A selected mechanically at 02:31 (`0ba2f14`). Log of every change, failure and deviation: `research/rsi_phase9_log.md`.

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

### X3. What this answers

The contribution of the lifetime mechanism is a **better representation**, not a better way of using one.
- The input geometry the network writes into Q during its lifetime, with no gradient step, beats the geometry a conventional online AGOP learner builds from the same 48 tasks. It is close to the true subspace.
- The network's own learner is the weak part: worse than a plain GP at every geometry, including the oracle.
- The two effects do not interact materially.

Hence the earlier pattern: "Q7 gains more from experience than AGOP but is not lower in absolute error on first contact." A conventional GP given the network's geometry has the lowest first-contact error of any combination tested except the oracle (0.490 on examples 1–3, against AGOP's 0.531 and the fresh GP's 0.616).

**Limits:** three networks from one training recipe; one stream design; held-out families share the training worlds' subspace structure; the GP learner's hyperparameters (length-scale grid, noise) are those of every earlier reference, not re-tuned.
