# Phase 9: autonomous management of transferable and task-specific memory (pre-registered 2026-12-25, before the branch-deciding result and before any training)

Authorised 2026-12-25 as an overnight workload (target 10–12 h wall, hard maximum 14 h from 01:39, so 15:39). Laptop CPU only, under the runner's thermal and battery guard; no paid or external compute.

This file specifies **both** branches in full, and the independent experiment, *before* the Phase 8b result that selects the branch exists. The selection rule is in `research/rsi_phase8b_plan.md` section 2 and is applied mechanically. Nothing below is edited after the selection except a dated line recording which branch was selected. All earlier verdicts (Phases 7, 8, 8b) stand unchanged.

## 0. Review of Phase 8 (the basis for this phase)

- The input metric Q, written during the lifetime, is the mechanism that transfers across families. It is nearly as good as an oracle Q, and it does not need the bank to be built (Phase 8, H-build).
- The slot bank is what accumulates within a family. Carried into an unseen family, it harms (H-carry). Without it, the first-contact claim passes on all three seeds (Claim 1, rung 2). With it, it fails.
- The remaining gap to rung 1 is absolute error on examples 1–3 against AGOP. With no experience, trained Q7 starts 0.11–0.13 worse than a fresh GP.
- **Development-data design check (2026-12-25 02:10, already-seen `cross-rep8` worlds, seed 1, 150 streams per class; not a test):** on a new family, the network's own fresh path alone matches the oracle bank reset on examples 1–3 (0.579 against 0.572) but not over ten (0.437 against 0.374). The slots are better later in a task. With no history, fresh-only beats all paths on examples 1–3 (0.634 against 0.684). So a gate on the fresh-versus-bank weighting that changes as evidence arrives is the natural, cheap design. That is the Branch A design below.

## Branch A — learned autonomous gate (selected if the Phase 8b rule says so)

### A1. Models (`experiments/rsi/p9_model.py`; tests `test_p9.py`, all pass)

All arms are Q7 with Q and its update unchanged (Q is still the AGOP of the network's own mixture prediction, written at task end). The bank's influence on a task is the weight of its slot paths against the fresh path in the task's mixture prediction, and in the task-end write, which uses the same responsibilities. Every arm sets that weight through ell_eff = ell + [b, 0, …, 0]: a log-odds offset for the fresh path, recomputed causally after every observation.

| Arm | b | Learned? |
|---|---|---|
| **U** — matched ungated Q7 | 0 (identical to Phase 7 Q7; test 1) | – |
| **LG** — learned autonomous gate | gate_net(features): a 10 → 16 → 1 MLP, last layer zero-initialised (so LG = U at initialisation; test 2) | yes |
| **CG** — conventional evidence-based gate | replaces the fresh-versus-bank split by a Bayesian two-hypothesis changepoint posterior: P(new family \| this task's observations) = sigmoid(logit(1/6) + λ), where 1/6 is the training streams' mean switch hazard; slots share the rest in their own relative weights | no (hand-designed) |

**Gate features** (detached, causal; test 4):
- λ: the accumulated log-likelihood ratio, fresh path against the bank's slot mixture, over the current task's observations so far (Gaussian predictive likelihoods from residuals and predictive variances computed before each observation was used);
- that ratio for the latest observation;
- the number of observations in the task;
- the squared fresh-versus-bank disagreement on the latest observation;
- the fresh and bank log predictive variances;
- λ at the end of the previous task;
- the fresh path's final weight in the previous task.

The gate receives no family identity, boundary marker, announcement, task count, task id, future label or subspace information (test 5, a source check). Every decision uses only observations already seen (test 4).

### A2. Training (`experiments/rsi/p9_train.py`, `p9_tasks.py`)

- **Streams:** `p9_tasks.batch_world9` = the Phase 7 streams (Phase 6 worlds; geometric family lengths with switch hazard 0.05, 0.15 or 0.3 per task; task lengths 5 or 10; the new-family final segment weighted ×2) with two changes for every arm:
  1. **no announcements at all**, so every switch is unannounced and no arm ever sees a family mark;
  2. **related and different consecutive families:** at each switch before the final segment, with probability 0.5 the new family keeps the previous family's kind with new parameters. Measured on development streams: 62% of switches keep the kind, 38% change it.
- **Budget, identical for every arm:** 5,000 steps, lr 0.003, 12 streams × 480 examples per step, the Phase 7 objective, the same seeds 0, 1, 2, the same backbone. LG adds 193 parameters (28,358 against 28,165).
- **Order:** LG and U at seeds 0–2 first (six at once, the memory-safe maximum on this machine); then CG at seeds 0–2.

### A3. Evaluation (`experiments/rsi/p9_eval.py`)

- **Worlds:** variable-length streams (`p8b_tasks.cross_streams_var`, history family lengths uniform on 2–6, boundaries at unpredictable positions) on a fresh, unused tag `var10`. References (fresh GP, oracle-subspace GP, AGOP) are rebuilt on them. **Unannounced throughout.**
- **Periodicity and task counts:** neither can be exploited. Training switches are geometric (no period), evaluation family lengths are random, and no gate input contains a task count.
- **Schedules for every arm:** *auto* (the network's own lifetime; the autonomous condition), *oracle* (bank reset at every true family start: **the oracle boundary reset reference**), *off* (no bank).
- **Histories:** none, 48 same-world tasks, 48 different-world tasks. Probe after n_t = 0, 4, 12 target-family tasks (5 examples each); errors after 0–10 probe examples.
- **Interventions (LG, CG):** the gate clamped for the whole lifetime to 0 (LG: no gating, i.e. U's behaviour with LG's weights; CG: even odds), to +8 (always fresh) and to −8 (always bank).
- **Also evaluated:** training classes as targets (a switch to a family of a known kind; split by whether it is the same kind as the last history family), N = 150, no interventions. The Phase 7 Q7 (P7) at seeds 0–2 as a further reference.
- **Statistics:** N = 300 per held-out class, paired per stream, 1,000 bootstrap resamples, 95% intervals. Each seed is judged separately; a criterion holds only if it holds on **all three seeds**.

### A4. Success criteria (fixed now; `experiments/rsi/p9_report.py`)

Primary cell: the first task of an unseen family (n_t = 0) after a same-world history. e(1–3) is the mean error over probe examples 1–3, e(1–10) over 1–10.

| | Criterion | Threshold |
|---|---|---|
| **G1** beats the matched ungated model | LG − U | e(1–10) ≤ −0.02 with interval excluding 0, **and** e(1–3) upper bound < 0 |
| **G2** beats the conventional evidence-based gate | LG − CG | the same thresholds |
| **G3** preserves within-family learning | at n_t = 4 and 12, e(1–3): LG − U upper bound < +0.02 (no material unnecessary forgetting), **and** LG − U(off) ≤ −0.05 with interval excluding 0 (keeps accumulating) | both cells |
| **G4** reduces cross-family interference, approaching the oracle | requires interference: U − U(oracle) ≥ +0.02 with interval excluding 0 on e(1–10); then LG removes at least half of it: (U − LG) / (U − U(oracle)) ≥ 0.5 with bootstrap lower bound > 0. If there is no interference, G4 fails ("nothing to remove") | – |
| **G5** the gate's decisions cause the gain | LG with its gate clamped to 0 for the whole lifetime, minus free LG: e(1–10) ≥ +0.02 with interval excluding 0 | – |

**Verdict:**
- *Works* = G1–G5 all hold.
- *Partial* = G1 and G5 hold, others do not (named).
- *Does not work* = otherwise.

**Reported without rules:** absolute errors for every arm and schedule against AGOP, fresh GP and oracle; Δ = e(same48) − e(none); recovery on the first task after a switch between known families (related against different); within-family forgetting on known families; fresh-path weight trajectories; intervention effects; compute and memory.

**Recorded expectation, not a criterion:** no autonomous gate can match the oracle on the first probe example, which comes before any evidence about the new task. Any advantage should appear from the second example on.

### A5. Stopping rules

- At most 6 trainings at once (memory). The runner's thermal and battery guard stays on.
- A training that fails (for example, a non-finite loss) is resumed once from its last checkpoint. If it fails again, it is reported as failed. **No replacement seed is drawn.**
- If the CG trainings cannot finish by 12:30, G2 is judged on the CG seeds that finished, and that is stated.
- Evaluation starts per arm as soon as its training finishes. All work stops by 15:39 whatever its state.
- No architecture change beyond the three arms above. No branch switch after selection.

## Branch B — the starting learner (selected otherwise)

Do not build the gate. Controlled training on the Phase 7 streams (`p7_tasks.batch_world7`, unchanged), seeds 0–2:

| Arm | Objective | Trainings |
|---|---|---|
| **B-orig** | the original Q7 objective | none: the existing Phase 7 checkpoints, same code, streams and budget |
| **B-fresh** | + a fresh-start objective: every query of the first task of each stream (no experience: Q = I, empty bank) weighted ×10 | 3 |
| **B-rand** | randomised history removal: at each task start after the first, with probability 0.15, the whole lifetime state (bank, Q, Macc, N) is reset to its initial values | 3 |

Budget as Phase 7 (5,000 steps, lr 0.003, 12 × 480). Evaluation: the Phase 8b harness (normal / entry / off / marked, announced) on fresh worlds `cross-rep10`, all Phase 8 rules unchanged, plus:
- **B1:** starting deficit removed: e(1–3, no history) − fresh GP upper bound < +0.02;
- **B2:** experience benefit kept: Δ(arm) − Δ(B-orig) upper bound < +0.02, normal and entry;
- **B3:** A1 passes in the normal or the marked condition.

Each on all three seeds.

## X. Independent experiment (either branch): geometry × learner (`experiments/rsi/p9x_cross.py`)

**Question:** does the contribution come from a better representation (the geometry Q7 writes), from using a representation better (Q7's learner), or from their interaction?

- **Cell:** the first task of an unseen family (n_t = 0, announced, held-out classes) after a 48-task same-world history, original fixed-length streams.
- **Geometries:**
  - identity;
  - **Q7** — the Macc the trained network wrote over the history, bank active;
  - **AGOP** — the conventional learner's summed per-task AGOP over the same history;
  - **oracle** — U Uᵀ.
- **Learners:**
  - **Q7** — the trained network's own learner, bank reset (the Phase 8 entry state), input metric set to the geometry;
  - **GP** — the conventional GP learner of `p6_refs`.
- **One convention for both:** inputs become Q_ε(M) x, with Q_ε(M) = (M + εI)/(‖M‖_F + ε), the network's own map from Macc to Q. Every geometry is scaled to the Frobenius norm of the Macc the network wrote in that stream, so at the learned ε the Q7 geometry is exactly the network's own Q (checked: matches the stored Phase 8 entry result to 9e-5). The GP gets G = Q_ε(M)² / λ_max; its x → x G^{1/2} is the same map up to a scale its length-scale mixture absorbs (checked: GP with identity reproduces the stored fresh GP exactly).
- **Fair tuning:** ε is the only free scalar, chosen per (geometry, learner) from {¼, ½, 1, 2, 4} × the learned ε on **development worlds only** (`cross-rep8`, already seen), minimising e(1–10). Identity needs no tuning.
- **Test:** fresh worlds `cross-rep10`, N = 300 per class, the three Phase 7 Q7 seeds.
- **Pre-registered contrasts** (e(1–3) and e(1–10), each seed; "lower" or "higher" means ≥ 0.02 with interval excluding 0 on all three seeds):
  - **representation:** e(GP, Q7 geometry) − e(GP, AGOP geometry);
  - **learner:** e(Q7 learner, AGOP geometry) − e(GP, AGOP geometry), and the same at identity and at oracle geometry;
  - **interaction:** e(Q7, Q7) − e(Q7, AGOP) − e(GP, Q7) + e(GP, AGOP).

## Logging

Every implementation change, failure and deviation goes into `research/rsi_phase9_log.md` with a time stamp. Code, plans and finished findings are committed and pushed as usual.

---

**Branch selection (2026-12-25 02:31, mechanical, per `rsi_phase8b_plan.md` section 2):** in the Phase 8b main evaluation (`results/rsi/p8b/report.txt`, worlds `cross-rep9`), condition *marked*, announced: Claim 1 passes on seeds 0, 1, 2 (S1: 3 of 4 classes on each; B1 passes on each), and Claim 2 passes on seeds 0, 1, 2. **Branch A is selected.** Nothing above was edited.
