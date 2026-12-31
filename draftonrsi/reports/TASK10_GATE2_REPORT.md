# Task 10, Gate 2: B1 (context-dependent selection), stopped at the preregistered gate

**Result: B1 failed its preregistered criterion.** `runs10/STOP_B1_FAILED` is written and every later stage refuses to run (`require_b1`). F0/F1, certification, regime O, O-LS, A2, the baselines and the final evaluations wait for your review, as Amendment 2 §7.3 / Amendment 3 §6 specify.

**Run.**
- Preregistration: `reports/TASK10_PREREG_AMENDMENT3.md`, commit `ca19738` (driver mechanics `904771e`), committed before the run.
- Episodes: 90 pool episodes (training fault types) and 72 held-out-type episodes.
- **CPU:** 1,103.3 of the 1,140 sub-cap (`runs10/full_ledger.json`). Experiment total 1,103 / 8,600; implementation 64.7 / 100.

## 1. The preregistered test

- **The selector:** a learned behaviour-feature selector, fitted on the pool with full information. λ = 10, chosen by leave-one-out on the pool only.
- **The episodes:** 72 held-out episodes over four fault types never seen in development or in the pool: workspace, learning-rate-too-high, minibatch-too-small, backtracking-too-aggressive.
- **Realised outcome per strategy:** each editor's best proposal, chosen on the episode's selection tasks and scored on its **sealed** evaluation tasks.
- **Pass rule:** the selector must beat **every** control, with a one-sided paired 95% bootstrap lower bound > 0.

| Control | Selector minus control (mean) | Lower 95% | Beaten? |
|---|---|---|---|
| E-rand (random strategy) | +0.056 | +0.034 | **yes** |
| Always line search (fixed install) | +0.049 | +0.024 | **yes** |
| Best fixed single modification from the pool | +0.155 | +0.113 | yes (see caveat 1) |
| **D-best (always the tool editor)** | +0.0003 | −0.004 | **no** |
| **E-shuf (report from a different fault type)** | +0.012 | −0.003 | **no** |
| **E-score (scores-only selector)** | **−0.035** | −0.062 | **no: the scores-only selector is better** |

**Mean realised AULC gains on held-out episodes:**

| Policy | Mean gain |
|---|---|
| Oracle | 0.237 |
| Scores-only | 0.190 |
| Learned selector | 0.155 |
| D-best | 0.155 |
| E-shuf | 0.143 |
| Always line search | 0.107 |
| Random | 0.099 |
| Best fixed modification | 0.000 |

Accuracy against the oracle was 0.22 (16/72; exact binomial p = 0.14 against chance 1/6).

**Verdict for capability (ii), context-dependent adaptation: not demonstrated under the tested conditions.**

## 2. Why it failed (analysis of saved outcomes; no further model runs)

| Held-out fault type | Strategy the oracle chose | What the learned selector chose | Learned | Scores-only | Always tools | Oracle |
|---|---|---|---|---|---|---|
| Workspace | workspace 11, tools 4, learning 2, none 1 | tools 17, execution 1 | 0.035 | 0.037 | 0.037 | 0.076 |
| Learning rate too high | execution 11, tools 4, learning 3 | tools 17, execution 1 | 0.498 | **0.635** | 0.496 | 0.700 |
| Minibatch too small | learning 15, tools 2, weights 1 | tools 18 | 0.012 | 0.012 | 0.012 | 0.077 |
| Backtracking too aggressive | tools 6, learning 5, execution 4, none 3 | learning 12, tools 6 | 0.076 | 0.074 | 0.074 | 0.096 |

1. **The selector learned the pool's dominant lever.** In the training pool the tool editor was the oracle in 54 of 90 episodes, execution in 24, learning in 9, weights in 3 and **workspace in 0**. The selector chose tools in 58 of 72 held-out episodes and is statistically indistinguishable from "always the tool editor" (D-best).
2. **The held-out types need levers that rarely or never paid off in training.** Workspace faults need the workspace editor (oracle in 11/18), which never won a pool episode. Minibatch faults need the learning editor (15/18), which won only 9 pool episodes. A selector trained on realised outcomes cannot pick a lever it has never seen succeed. B1, as designed, asks for extrapolation to new interventions, not only to new situations, and the pool did not cover it.
3. **The scores-only selector did better (0.190).** Its single feature, "how bad is the current score", sends severe failures to execution (backtracking), and that pays off on the learning-rate-too-high type (0.635 vs 0.498). The 17-feature diagnosis did not add usable information beyond severity at this pool size. The probes carried no signal that transferred to new fault types.
4. **The shuffled-report control** (another fault type's report) is close to the real report (0.143 vs 0.155; lower bound −0.003). The diagnosis content is barely used.

**Caveats, reported as found:**
- **Caveat 1: the best fixed control was degenerate.** The preregistered "best fixed single modification" turned out to be `tools.ls_grid → narrow, tools.ls_subset → 28`. It was selected because it repaired the planted line-search faults in the pool. On starts where line search is off it does nothing, which is why its gain is 0.000. The comparison against it passed, but trivially. The meaningful fixed control is "always line search", which the selector does beat.
- **Uninformed editors.** The realised outcomes come from the editors' *uninformed* initial policies, so editor-policy learning (tested in regime O and F) cannot affect B1.

## 3. Status of the three capabilities

| Capability | Status | Note |
|---|---|---|
| Autonomous discovery | **Not run** (gate). Not a negative result | Stage 4's exploratory finding is unchanged: G1 + line search gave +0.049 AULC on fresh data (provisional). Here, the selector plus uninformed editors also repaired held-out faults by +0.155 on average against 0 for no change, beating random choice and always-line-search. That is evidence of repair ability, but it is not the preregistered discovery criterion (regime O, E vs G1) |
| Context-dependent adaptation | **Not demonstrated** under the tested conditions (B1 failed) | Partial: the selector beats random and always-line-search, but not always-tools, scores-only or shuffled-report |
| Recursive self-improvement | **Not run** (gate). Neither demonstrated nor refuted | |

## 4. Options for your decision (nothing below has been started)

1. **Stop Task 10 here.** Report B1 as the result.
2. **Run regime O only** (discovery A1/A-disc, the four baselines, O-LS, A2, final): about 3,700 CPU-s of the remaining 7,497. These answer capability (i) and do not depend logically on B1. Amendment 2 nevertheless gated them, so they need your approval.
3. **A new, separately preregistered selection test (B1').** The current failure stands; B1' would be a different test, not a re-run.
   - **Pool coverage:** every editor's lever must be the oracle in some training faults, for example adding training-only workspace and minibatch fault *variants*.
   - **What is held out:** severities and instances, not intervention types. That tests "recognise which known lever fits this situation".
   - **Separately, as an exploratory extrapolation test:** keep held-out types.
   - **Budget:** fits in the remaining experiment budget (about 1,100 CPU-s).
4. **Run F0/F1 anyway.** Recursion (a self-modified selection mechanism) could in principle fix exactly this failure, for example by learning to explore rarely rewarded levers. The preregistered gate says not to proceed, so this needs your explicit override.

**Decision needed:** which of options 1–4, if any, should run next.
