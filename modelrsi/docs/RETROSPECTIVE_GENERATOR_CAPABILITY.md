# Retrospective and the generator-capability hypothesis (read-only review, 2026-12-30)

**Scope.** This is a read-only audit of ARC-Mini, Tasks 9–10 and ModelRSI. Every number was checked against the original report or its raw results; all paths below are relative to `experiments/exp2/`. Nothing was run, and no result, preregistration, branch or checkpoint was changed.

The environment v4 check is **on hold** (`modelrsi_hr/results/modelrsi/env_v4/difficulty/RUN_NOTES.md`). Its code, audit (16 of 16 checks pass) and frozen preregistration are complete. It has used no GPU time.

---

## 1. Verified historical record

The quoted numbers are all correct. Several mean something narrower than the summary wording suggests.

### ARC-Mini LoRA adaptation, 0% → 4.4%

| | |
|---|---|
| **Verified value** | 0.000 → 0.044 exact-episode accuracy (21 of 480), Δ +0.044 [0.029, 0.060] |
| **Experiment and conditions** | Task 4A on **ARC-Mini v2**, not v3: frozen 409k-parameter looped Transformer, rank-4 LoRA, 16 steps, 64 examples, 1 seed. "Unfamiliar" = the 12 metatrain families |
| **Status** | **Failed** its preregistered ≥ 5-point criterion ("Not met"). No generator or verifier involved. Full AdamW reached +5.0; an oracle depth choice 9.6% |
| **Source** | `draftonrsi_arc/draftonrsi/reports/TASK4A_REPORT.md:61,149` |

**ARC-Mini v3** has no model result. It stopped at Gate 1 of 4 for review (`ARCMINI_GATE1_REPORT.md:3`).

### Task 9G: 93% / 96% / 10%

| | |
|---|---|
| **Verified value** | Fractions of the AULC gain of one external AdamW trajectory (B3, seed 0, +0.0558): recursive +0.052 (93%), frozen updater +0.053 (96%), conservative rule +0.0058 (10%) |
| **Experiment and conditions** | Synthetic linear environment (d = 16, rank-4 edits), 3 seeds, 40 unverified self-steps. **Not accuracies, not ARC** |
| **Status** | Exploratory. Recursion did not beat frozen: D − C = −0.0014. 0 of 30 checkpoints accepted, so the deployed system stayed G1. The preregistered recursive-feedback criterion: "**Not demonstrated**" |
| **Source** | `draftonrsi_9g/draftonrsi/reports/TASK9G_REPORT.md:24,100–104,121,163` |

### Task 10 B1′: 0.223 vs oracle 0.242 (92%)

| | |
|---|---|
| **Verified value** | 0.2231 vs 0.2415 = 92.4% |
| **Experiment and conditions** | **Repair of planted faults** in a learned optimiser, 60 held-out episodes (new severities and new instances). The "oracle" is the best of the editors' own *uninformed* proposals, not the true headroom. Random already reaches 0.082 |
| **Status** | Preregistered (Amendment 4), but redesigned **after B1 failed**. B1 (choosing for unseen fault *families*) failed: 0.155 vs scores-only 0.190 |
| **Source** | `draftonrsi_t10/draftonrsi/reports/TASK10_DISCOVERY_REPORT.md:31`; `runs10/gate2b.json` |

### B1′ best editor in 68%; all five controls passed

| | |
|---|---|
| **Verified value** | 41 of 60 episodes (p ≈ 10⁻¹⁸ vs 1/6). Margins over the five controls: random +0.141, best fixed +0.090, scores-only +0.057, shuffled +0.113, round-robin +0.122. All lower bounds > 0 |
| **Experiment and conditions** | The 68% is a reported metric, not a criterion |
| **Status** | Confirmed, but on the new-instance-only subset B1′ **fails** against always-tools (+0.046 [−0.004]) |
| **Source** | `TASK10_DISCOVERY_REPORT.md:33–42` |

### Discovery gains +0.048 / +0.034 / +0.005

| | |
|---|---|
| **Verified value** | Arm E vs G1 +0.048; E vs B (weights-only) +0.034; E vs G1 + line search +0.005 |
| **Experiment and conditions** | **Equal steps only** (view Q) |
| **Status** | At **equal compute** the same comparisons are **−0.349, −0.363 and −0.170**. Frozen editors (+0.055) and random strategy choice (+0.047) matched E. What E "discovered" was line search, which pays only at equal steps |
| **Source** | `TASK10_DISCOVERY_REPORT.md:69,84–86` |

### Five modification interfaces

| | |
|---|---|
| **Verified value** | Present in **Task 10 only** (`srsi_gsm/system.py:60–78`). Weights are edited by a gradient-based weight editor. The other four are typed setting blocks: learning = learning-rate, weighting and minibatch settings; execution = retries and early stop; tools = line search and projection; workspace = initialisation of edits from memory |
| **Experiment and conditions** | ARC-Mini and Task 9 have weights only |
| **Status** | Correct, but four of the five are typed hyperparameter blocks |

### Mechanisms that modify the improvement process

| | |
|---|---|
| **Verified value** | Implemented: Task 10 `mechanism.py` and ModelRSI `SELF_MENU` / `evolve` |
| **Status** | **Never run** on a real system. ModelRSI's verifier refuses generator edits ("not built yet", `modelrsi/mrsi/verify/verifier.py:126`). In Task 9, recursion ran (the generator updating itself) with no measurable effect |

### Accumulation and context-dependent selection

| | |
|---|---|
| **Verified value** | E found line search in all 5 lifetimes and committed it. B1′ chooses the right lever for *known kinds* of failure |
| **Status** | "Better discoverer: Not demonstrated" (`TASK10_FINAL_SUMMARY.md:29`). Recursion "Not run" (`:31`) |

### ModelRSI

| Experiment | Verified result |
|---|---|
| H1 | Fails C1: 2 of 7 kinds reach ≥ .70. Retention .588 → .009, and 73% of familiar errors are execution slips (`results/modelrsi/h1/REPORT.md`) |
| Replay | Restores retention to .470 |
| Arithmetic checker | +.113, but not adopted because 3.5% of right answers were broken |
| H2 (LLM diagnosis) | Not passed: right category **.274 vs random .260** (`results/modelrsi/h2/diagnosis/REPORT.md:17`) |
| Environments v2 and v3 | Failed their difficulty checks |
| H3, H4, H5 | H3: the verifier is validated only on synthetic data. H4 and H5: not started |

**Fair summary: it is a working architectural proof of concept.**

What the record does show:
- generators that propose changes;
- independent verification with acceptance, rejection and exact rollback;
- accumulation of accepted changes;
- equal-steps and equal-compute accounting;
- choosing a known lever for a known kind of failure.

What has never been demonstrated, anywhere in the record:
- that an improving improver beats a frozen one;
- any improvement found at equal compute other than through weight changes;
- discovery beyond what exhaustive or random search finds;
- choosing a lever for a new kind of failure.

---

## 2. Architecture

```
                       EXISTING (Tasks 9-10, ModelRSI)
 ┌───────────────────────────────────────────────────────────────────────────┐
 │  learner  ─── trains on a stream of concepts ───▶ measured behaviour      │
 │     ▲                                               │ scores, signals,    │
 │     │ apply accepted change                         ▼ probes, gradients*  │
 │  system description (typed settings:  ◀── generator: picks ONE value      │
 │   weights · memory · execution ·          from a fixed MENU               │
 │   learning · generator)                   (Task 10: learned editors +     │
 │     ▲                                      selector; ModelRSI: Qwen3-1.7B │
 │     │ accept / reject / rollback           no-thinking, 160 tokens)       │
 │  VERIFIER (own data pools; ModelRSI: own process, JSON ports;             │
 │   equal-steps + equal-compute views; certification)                       │
 │  SELF_MENU / MetaConfig: generator changes its own 5 settings (built,     │
 │   never run; verifier refuses generator edits)                            │
 └───────────────────────────────────────────────────────────────────────────┘
   * gradients feed the weight editor only (Task 9-10); ModelRSI has none

                       PROPOSED EXTENSION (staged; nothing built)
 ┌───────────────────────────────────────────────────────────────────────────┐
 │  diagnostics: losses, per-example gradient statistics, probe results,     │
 │   a statistical fault reader (the old style of generator)                 │
 │          │ quantitative summary                                           │
 │          ▼                                                                │
 │  LLM generator (capability ladder; may think) ──▶ candidate in a TYPED    │
 │   reasons about cause → writes a change               language:           │
 │          ▲                                    menu value  │  conditional  │
 │          │ library of accepted procedures     rule (if signal then A else │
 │          │ + its own strategy notes           B)  │  composition of rules │
 │          │                                          ▼                     │
 │  meta level: the generator revises its        same VERIFIER, unchanged,   │
 │   strategy notes / library; judged only by     independent; total compute │
 │   the verifier on HELD-OUT families against    = proposal tokens +        │
 │   a FROZEN copy of itself                       verification + training   │
 └───────────────────────────────────────────────────────────────────────────┘
```

---

## 3. The generator-capability hypothesis against the record

### Evidence against, within fixed menus: the generator was not the binding constraint
- **Task 9:**
  - proposals were "almost invariant to which generator proposes" (cosine 0.99, `TASK9E_REPORT.md:17`);
  - G1's proposal reached 83% of the quality of the external improvement's direction, level with the best of 8 random directions;
  - the headroom was a single direction (`TASK9G_REPORT.md:80,152–157`).
- **Task 10:**
  - in normal operation (an unbroken learner), "the editors **did** propose every lever the audit found" (`TASK10_AUDIT.md:69,82`);
  - frozen and random generators matched learned ones;
  - there was essentially no improvement in the space at equal compute: "No useful compute-efficient non-weight modification exists in this modification space" (`:20`).
- **The 92% in B1′** means a better *selector* over that menu could add at most 0.018.

In every fixed menu we tested, a stronger generator had little left to find. The verifier cannot accept a change that is never proposed. But here the useful changes *were* proposed. What limited the results was the space and the environment.

### Evidence for: reading failures is where generator capability bound
- **ModelRSI H2:** Qwen3-1.7B (no thinking, 160 tokens, one-line JSON) diagnosed planted faults no better than random (.274 vs .260). Yet the information was there: a simple nearest-average classifier recovers the fault from the same report **84%** of the time (`h2/diagnosis/REPORT.md:131`). Told the cause in one sentence, the model picks the right setting **55.7%** of the time (`:83`).
- **Task 10 repair episodes:** good repairs existed that the uninformed editors never proposed. For the learning-rate-too-low fault, the intended editor's best was 0.062 against an oracle of 0.178. For the weight fault it was 0.023 against 0.254.

### Insufficient: what has never been tested
- **No capability ladder.** No experiment varied generator capability while holding everything else fixed. ModelRSI never tried a larger model, thinking mode or more output tokens.
- **No construction.** No generator could write anything outside its menu. The menu is fixed, and ModelRSI's operator registry has no path by which the generator adds an operator.
- **Recursion.** It ran only in Task 9, where it added nothing measurable. Elsewhere it was built but never run.

### Competing explanations, and the evidence on each

| Explanation | Evidence |
|---|---|
| Modification space caps every generator at selection | Strong: Task 10 audit, ModelRSI menu |
| Environment leaves little equal-compute headroom | Strong: Task 9 has one direction; the Task 10 linear environment had a well-tuned G1 |
| Equal-compute accounting erases equal-step gains | Strong: Task 10 E goes from +0.048 to −0.349 |
| Acceptance rule rejects real gains | Task 9G: 0/30 accepted, all on the K16 rule |
| Learned generators lack feedback | Task 10: about 12 observations per editor per lifetime |
| Learner capacity limits headroom | Untested; H1 shows large in-menu headroom (replay +.461 retention), so capacity is not obviously binding |
| Generator capability | Binding for reading diagnostics (H2); untested for construction |

**Conclusion.**
- Generator capability can only matter once the modification space allows changes a weak generator would miss. A construction interface is therefore a precondition for testing the hypothesis, not an optional extra.
- Within today's menus, the record mostly contradicts the hypothesis.
- For reading failures, the record supports it weakly: one small model in a restrictive format.
- For construction and recursion, the record says nothing.

---

## 4. What can be reused

| Component | Where | Reuse | Notes |
|---|---|---|---|
| Verifier (own process, JSON ports, pools, certification, rollback) | `modelrsi/mrsi/verify/` | **As is** | Best verifier in the record. Task 10's runs in the same process |
| Equal-compute matching and attribution | `modelrsi_hr/.../verify/compute.py`, `verifier.attribute` | As is | **Only on the unmerged headroom branch.** The branches have drifted (evaluate, lifetime, system, verifier). Merge before reusing |
| Compute views (equal steps, reserved, actual) and payback | `draftonrsi_t10/.../srsi_gsm/compute.py` | Port the idea | Generator inference cost must be added. Task 10's compute units exclude it |
| Generator interface | `modelrsi/mrsi/generator.py:151` `llm(prompts, T, seed)`; Task 10 `Editor.propose` | **As is** | Either accepts a new LLM generator with no other change |
| H2 planted-fault records (648 prompts, plus swapped-report and settings-only controls) | `results/modelrsi/h2/diagnosis/` | **As is, no learner training** | Cheapest capability test available. Caveat: a displayed setting reveals each fault, so it measures *reading*, not discovery |
| Task 10 environment and planted-fault episodes | `draftonrsi_t10` | As is, CPU | 5.3 CPU-s per episode; about 30 CPU-s per 12-generation lifetime. Little headroom in normal operation; repair has headroom. An LLM could leak the answer by "resetting to the default" |
| ModelRSI learner, evaluator, cache, reference mechanisms | `modelrsi/mrsi/`, `modelrsi_hr/.../reference.py` | As is | About 135–200 GPU-s per 3-concept unit trained; 22–43 GPU-s for answering-only changes |
| Environment v4 | `modelrsi_hr/.../tasks4.py` | Built, check on hold | Needed only for claims about transfer across environments. Costs ≤ 2,300 GPU-s to validate |
| Task 9 linear environment | `draftonrsi_9g` | Not useful | One direction of headroom; continuous parameters give an LLM nothing to reason about |
| ARC-Mini v2 / v3 | `draftonrsi_arc` | Not now | Backbone too weak (0% frozen), v3 has no learner, and a pretrained LLM has probably seen ARC-TGI and arc-dsl |

**Duplication and regressions in ModelRSI relative to Task 10:**
- **Rebuilt rather than imported** (justified by the change of stack): typed edits, store, imp@k, diagnosis probes.
- **Lost:**
  - gradient-informed generation (the weight editor);
  - generators that learn from outcomes (Task 10's ridge selector and editors);
  - parallel generation with measured choice;
  - in-loop compute views;
  - discovery-cost accounting.

**Does ModelRSI use the LLM's reasoning?** No. It is a selector over a fixed menu:
- one-line JSON restricted to exact menu values, no thinking, 160 tokens;
- 63% of its picks come from the first quarter of a shuffled menu;
- for the learning-rate fault, 1 of 24 replies chose the learning rate (`h2/diagnosis/REPORT.md:72–75`).

The format leaves no room for reasoning, and the model is small. H2 cannot separate these two causes.

---

## 5. The smallest decisive experiment

**Design principle.** Each stage answers one question and gates the next. The cheapest stage uses recorded data and needs no environment work. Nothing below is implemented or run.

### Stage 1: generator-capability ladder on recorded failures

- **Cost:** inference only, about 2.5–3 GPU-hours. No learner training, no new environment.
- **Basis of the estimate:** 432 replies per arm (216 prompts plus their controls) × 4 new arms, at about 2 s (1.7B) to 8 s (8B 4-bit) per thinking reply. A timing smoke replaces this estimate before any run.
- **Question:** does reading a failure and choosing a fix improve with generator capability? Does an LLM add anything to a quantitative (gradient- or statistics-based) reader?
- **Data:** the H2 planted-fault records. Use a stratified third (216 prompts), plus H2's swapped-report and settings-only controls, which separate reading the report from matching a setting name.
- **Arms** (same prompts, same menu, same scoring as H2):

| Arm | Generator |
|---|---|
| R | Random (H2's) |
| A | Statistical reader (H2's nearest-average classifier, 84% right category): the old style of generator |
| B0 | Qwen3-1.7B, no thinking, 160 tokens (H2 as recorded; no new run) |
| B1 | Qwen3-1.7B with thinking (separates format from capability) |
| C | Qwen3-4B and Qwen3-8B with thinking, 4-bit, local |
| D | The best of C, also given A's ranked hypotheses and the raw signals (hybrid) |

- **Metrics:**
  - share of replies with the right category, and with the exact fix;
  - share of likely-harmful choices;
  - generator compute per correct fix;
  - performance under the swapped-report control (it should fall).
- **Statistics:** paired by prompt. With 216 prompts, the MDE is about 0.08–0.10 in a proportion (α = .05, 80% power).
- **Falsification, fixed before running:**
  - **F1:** if C (8B, thinking) does not beat B0 by ≥ 0.10 in right-category share (95% CI > 0), "capability limits reading" is not supported. If B1 alone closes the gap, the format was the bottleneck, not capability.
  - **F2:** if D does not beat A on exact-fix rate, the LLM adds nothing beyond the statistical reader, and the hybrid in this form is not supported.
  - **F3:** if the gain survives the swapped-report control, it is setting-matching, not reading, and is not counted.
- **Limits:** this tests only *selection* of known levers. It cannot show construction or recursion, and stronger initial intelligence alone is not evidence of RSI. Its value is cheap evidence on whether stronger generators interpret failures better, which is the premise of the hybrid.

### Stage 0, in parallel: is there anything to construct?

- **Cost:** about 600 CPU-s in the Task 10 environment. ModelRSI's own version is H1b Q6, which waits for v4.
- **Question:** does any hand-written *conditional* procedure beat its in-menu counterpart at equal compute?
- **Candidates:** Task 10's audit names one: use workspace initialisation only when the task resembles stored experience. It helps on R3 (+0.044) but hurts held-out subspaces (−0.016) when used unconditionally. Add 2–3 others, for example line search only on a loss plateau.
- **Rule:** if none passes, no generator can demonstrate construction in this environment. Stop there, and move the construction test to ModelRSI (H1b Q6 on v4).

### Stage 2: construction ladder, recursion against a frozen generator

- **Cost:** about 5–8 GPU-hours of LLM inference and about 2,000 CPU-s, in the Task 10 environment.
- **Basis of the estimate:** about 30 LLM lifetimes × 12 generations × 5 proposals × about 8 s, plus the generator-quality probes. A timing smoke replaces this estimate.
- **Runs only if:** Stage 0 shows headroom, and Stage 1 shows that capability matters.
- **Modification language:** the smallest extension beyond the menu. A candidate is a menu value, *or* a conditional rule `if <signal> <op> <threshold> then <setting change> else <setting change>`, *or* a sequence of up to 3 such rules. Every candidate is typed, checked before running, and executed by the runner. This is not the full procedural language.
- **Arms:** equal total compute, counting proposal tokens, verification and training; same verifier and held-out families.

| Arm | Generator |
|---|---|
| A | Task 10's editors and selector (uninformed baseline) |
| A′ | Random and best-of-N in the same language |
| B | Qwen3-1.7B |
| C | Qwen3-8B |
| D | C + gradient and diagnostic summaries (hybrid) |
| E | D, plus it may revise a strategy library (notes and accepted procedures) between generations |
| E-frozen | D with the library frozen at generation 0 |
| Swap | E's final library given to a fresh D |

- **Metrics:**
  - verified-beneficial proposal rate;
  - verified gain per unit of total compute;
  - gain on held-out families;
  - retention;
  - functional novelty: share of accepted procedures whose behaviour differs from every menu configuration;
  - **generator-quality curve:** proposal quality on a fixed held-out probe set at generations 0, 3, 6 and 9.
- **Falsification:**
  - **Capability:** if C or D do not beat A, A′ and B in gain per total compute on held-out families, capability is not supported for construction.
  - **Hybrid:** if D does not beat C, gradient information adds nothing.
  - **RSI:** if E does not beat E-frozen at equal total compute on held-out families, with a rising generator-quality curve, recursion is not demonstrated. If Swap reproduces E's gain, the improvement lies in the transferable library (still a positive result, but a different one). A stronger E-frozen alone is **not** RSI.

### Separate question: does a more capable learner have more headroom?
- This is a different experiment: H1b-style headroom on ModelRSI with two learner sizes (for example Qwen3-0.6B and 1.7B).
- It does not belong in Stages 0–2, because it would confound the generator comparison.

---

## 6. What would be a genuinely novel contribution

**Already demonstrated by others:**

| Line of work | Examples | Caveat |
|---|---|---|
| Frozen LLMs as proposers inside verified search | FunSearch; AlphaEvolve; LLM-proposed preference-optimisation losses (DiscoPOP, Sakana's LLM²); [benchmarks of ML algorithm discovery](https://arxiv.org/abs/2603.17863) | Generator fixed |
| Recursive improvement of agent scaffolds | [STOP](https://arxiv.org/abs/2310.02304); [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954), SWE-bench 20% → 50%; [Huxley-Gödel Machine](https://arxiv.org/abs/2510.21614) | HGM shows high-scoring agents can be poor parents. In all of these, model weights are fixed |
| Generators trained on outcomes | [EvoTune](https://arxiv.org/abs/2504.05108) (RL on the generator during evolutionary search); [SEAL](https://arxiv.org/abs/2506.10943) | SEAL is closest to us: a model writes its own fine-tuning data and hyperparameters, RL improves that ability, and one test is a simplified ARC subset |

**Where our contribution could be new.** The novelty would come from the controlled answer, not from the architecture:
1. **A controlled separation of generator capability from recursion,** at equal *total* compute (proposal + verification + training), with an independent verifier and held-out families. Published systems seldom measure a capability ladder and a frozen-versus-recursive comparison together, and seldom count proposal cost.
2. **Hybrid gradient-informed LLM proposals for learning procedures.** A search found no paper that gives gradient statistics to an LLM as explicit input for proposing new learning procedures. That could mean it is unpublished, or only that it was not indexed; this needs a second search before any claim.
3. **New relative to a named library.** Proposals that are functionally novel learning procedures relative to an explicit library and menu, judged by behaviour, not by text.
4. **An honest null is also a contribution.** For example: capability helps reading, but recursion adds nothing at equal compute.

---

## 7. Decisions for you
1. **Approve Stage 1** (inference only, about 3 GPU-hours (estimate), H2 records) **and Stage 0** (about 600 CPU-s, Task 10 environment), with preregistrations written first. Or change the order.
2. **Stronger generator models:** download quantized Qwen3-4B and Qwen3-8B (local; only the 1.7B models are usable now, and 8B has only its configuration on disk). Or use an external API model, which would send experiment content to an outside service and conflicts with the recall concerns about ARC-like data.
3. **The two ModelRSI branches** (`impl/modelrsi`, `impl/modelrsi-headroom`) should be merged before Stage 2. Equal-compute matching exists only on the headroom branch.
4. **Environment v4** stays on hold unless the construction test moves to ModelRSI. It is fully built, so resuming it would be a run, not a redesign.
