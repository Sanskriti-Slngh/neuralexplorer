# Task 10, Stages 2–4: implementation, correctness tests and small diagnostic

**Branch:** `impl/task10-gsm`.
**Stage 4 budget:** 213.4 of a self-imposed 300 CPU-s (`runs10/cpu_ledger.json`). About 1 CPU-s of identity sanity checks ran outside the ledger.
**Not done:** no training; no GPU.
**Status of all results:** Stage-4 diagnostics on the selection data the generator side may see, except where marked "fresh". Nothing is certified.

## Stage 2: what was built (`srsi_gsm/`)

| Module | Content | Reused from |
|---|---|---|
| `system.py` | `System = (typed config, I1 θ)`, schema with 18 settings, system-aware adaptation. Learning, tools and execution act through a rule wrapper inside the **unchanged** `adapt_core`; the workspace acts through an edit-space proxy that supplies the initial A factors. Memory is a deterministic function of (system, experience set). | `adapt_core`, `EditSpace`, G1, I1 interface |
| `modification.py` | `Modification` (component, changes, parent hash, editor, rationale, evidence, targets, predicted gain). Authorised scopes, stale-parent refusal, exact inverse, ordered `Composite`. | `modelrsi` edit schema |
| `editors.py` | Four config editors with learned proposal policies. They start uninformed, mix local / uniform / domain-edge moves, and learn by reward-weighted regression. The weight editor is the existing 9D–9G learned self-modification, recursive or frozen-root. | `propose_learned`, `project_ball` |
| `diagnose.py` | Support-only report: support-loss trajectory, increases, early stops, line-search scales, saturation, plus 7 one-change probes. Refuses any task view that carries evaluation data. | — |
| `selector.py` | Fixed, random and learned selectors. The learned one is a per-strategy Bayesian ridge with optional Thompson sampling, a frozen flag and modifiable hyperparameters. | — |
| `verify.py` | `SystemVerifier` subclasses `FrozenVerifier`: same metrics, clipping, provisional rule and PSV certification. `Sealed` acceptance and retention data; fresh data roles; `SystemVersionStore` subclasses `GenVersionStore`: commit needs the verifier decision naming the version, and rollback is exact. | `FrozenVerifier`, `GenVersionStore`, PSV |
| `loop.py` | One generation: diagnose → select → propose → choose on selection data → verify on sealed data → commit or reject → append-only log → selector and editor learning. | `run_generation` pattern |

**Baseline preserved.** The default system reproduces G1's 9D–9G verifier curve **bit-exactly** (tested). G1's checkpoint hash is unchanged. No existing module was edited.

## Stage 3: correctness tests (`tests/test_gsm.py`, 12/12 pass)

| Required property | Test |
|---|---|
| Each editor modifies only its authorised component | Proposals stay in scope. A forged cross-component modification, a verifier modification and an out-of-schema value are refused. A weight modification leaves the config unchanged. |
| Original unchanged before acceptance | `apply` returns a new system. A proposed version leaves the head unchanged, and evaluating a candidate leaves no trace. |
| Rejected proposals leave the system unchanged | Head, hash and curve are identical after rejection. |
| Rollback restores the exact previous state | After commit then rollback: θ is `torch.equal`, config and hash are equal, the curve is identical, and save/load round-trips. |
| Composed modifications work | Composite equals sequential application. Out-of-order application is refused. The exact inverse restores the root. Both members take effect. |
| Selector receives no evaluation labels | Diagnosis refuses task views that carry evaluation data, and its report is invariant to the evaluation targets. |
| Generator cannot access acceptance or retention data | `Sealed.get()` raises outside the verifier context. The generator view has no acceptance or retention keys. Namespaces are disjoint. |
| Later proposals depend on accepted modifications | Proposals are parented on the new head and record its values. Proposals made before the commit become stale. The weight editor proposes from the current head. |
| (also) The generator cannot certify itself | Commit without the verifier's decision object raises. |
| (also) Every setting changes behaviour | For each of 10 non-default settings, the solver edit differs from the default system's. |

## Stage 4: diagnostic results

The criteria M, R, S and C were committed before any Stage-4 run (`32cdd0f`, `scripts/task10_stage4.py`).

### M: does each editor change what it is meant to change? **11 of 11 checks pass.**

| Check (8 diagnosis tasks) | Predicted | Result |
|---|---|---|
| Learning-rate scale ×e / ×e⁻¹: first-step size | > 1 / < 1 | 2.6–3.6× / 0.37–0.41× on 8/8 |
| Example weighting (p = 1): residual spread | < 1 | 6/8 |
| Minibatch 0.5: first-step direction | cos < 0.999 | 8/8 (cos 0.32–0.97) |
| Backtracking with an unstable learning rate: steps that increase support loss | fewer | 0.13 vs 0.42 on average, 8/8 |
| Early stopping (tol 0.05): steps saved | > 0 | 7/8 |
| Line search: steps rescaled | > 0 | 8/8 (25–75% of steps) |
| Gradient projection: A-update energy inside the workspace subspace | higher | 0.40–0.83 vs 0.22–0.52, 8/8 |
| Workspace initialisation: overlap with the true row space of structured tasks | higher than the random A0 | 0.50–0.60 vs 0.23–0.25, 5/5 |
| Workspace initialisation: support loss at K = 4 on structured tasks | < 1 | 4/5 |
| Weight editor (scale 0.1): change in the solver edit | > 0 | 5–12% on 8/8 |

The two workspace checks read the tasks' hidden edits, but only for this experimenter-side analysis. The system never receives them.

### R: planted faults. Is the intended editor the best repair? **3 of 6 fault types yes; 4 of 7 including the held-out variant are no.**

**Setup.**
- One component of G1 is broken, or nothing is.
- Every editor makes uninformed proposals: 6 per config editor, and the weight editor's 3 scales.
- For each strategy, the best gain on selection-set AULC is recorded.
- 24 train, 12 test and 2 held-out-variant episodes.

Mean best gain (rows: fault; columns: strategy). "Restoring G1" is the gain from simply undoing the fault.

| Fault | Restoring G1 | weights | learning | execution | tools | workspace | Best strategy | Intended best? |
|---|---|---|---|---|---|---|---|---|
| Learning rate far too low | +0.424 | 0.005 | 0.128 | 0.000 | **0.178** | 0 | tools | **no** |
| Early stopping far too aggressive | +0.453 | 0.010 | 0.002 | **0.432** | 0.047 | 0 | execution | yes |
| Line search misconfigured (extreme grid, 1–3 examples) | +0.393 | 0.015 | 0.189 | 0.141 | **0.404** | 0 | tools | yes |
| Over-compressed workspace (rank 1–2, global) | +0.098 | 0.007 | 0.046 | 0.006 | 0.043 | **0.101** | workspace | yes |
| Generator weights pushed uphill (0.6–1.0 trust radius) | +0.661 | 0.033 | 0.191 | **0.238** | 0.111 | 0 | execution | **no** |
| Nothing broken | 0 | 0.006 | 0.002 | 0.001 | **0.043** | 0 | tools (not "no change") | **no** |
| *Held-out variant:* learning rate far too high | +0.751 | 0.007 | 0.095 | **0.505** | 0.303 | 0 | execution | **no** |

**What this shows.**
1. **Components compensate for one another.** A low learning rate is better repaired by turning on line search, which can enlarge steps, than by uninformed learning-rate proposals. Bad weights are partly compensated by execution changes (backtracking) and learning changes. A learning rate that is too high is best handled by backtracking.

   So in this environment "the intended lever" is **not a valid ground truth** for selection. The realised-outcome oracle is used throughout. This is a substantive finding: the right intervention depends on which levers can compensate, not only on where the fault is.
2. **The weight editor is weak at repair.** It recovers 0.033 of 0.661 for its own fault, because 9D–9G's scales of at most 0.1 throttle it. This is the 9G finding again (magnitude, not direction).
3. **Uninformed config editors repair a lot when they happen to touch the right setting.** Execution reached 0.432 of 0.453, and tools exceeded restoring G1. Their misses (learning editor: 0.128 of 0.424) come from random parameter choice. Editor-policy learning is needed and has not yet been tested.
4. **The workspace never helps outside its own fault**, so every workspace column outside that row is 0. The workspace was off in those systems, and no uninformed proposal turned it on usefully.

### S: does a learned selector choose better than controls? **Fails as preregistered.**

Test episodes: 12, at held-out severities.

| Selector (test) | Accuracy vs oracle | Mean realised gain |
|---|---|---|
| Oracle | 1.00 | 0.255 |
| **Learned, behaviour features** (λ = 1, preregistered) | **0.25** (p = 0.32 vs 1/6) | **0.120** |
| Learned, scores only (one aggregate feature) | 0.50 | 0.160 |
| Learned, shuffled report | 0.33 | 0.113 |
| Fixed best on train (tools) | 0.33 | 0.122 |
| Random over 5 strategies | 0.20 | 0.075 |
| Learned, with config features (*can read the settings; reported separately*) | 0.67 | 0.194 |

- The preregistered behaviour-only selector beats random but **not** the fixed, scores-only or shuffled-report controls.
- On the 2 held-out-variant episodes it chose badly (weights, learning), against an oracle of execution and tools.

**Exploratory, added after the preregistered analysis:** λ chosen by leave-one-episode-out cross-validation on the training episodes only (λ = 10).
- Test accuracy 0.50 (p = 0.008 vs 1/6); realised gain 0.187.
- That beats fixed (0.122) and random (0.075). It ties scores-only on accuracy (0.50) but beats it on gain (0.160).
- Likely reading: 24 training episodes are too few for 17 features at λ = 1. This is a hypothesis for Stage 5, not a result.

### C: composition. **Passes (2 of 2 seeds).**

**Double fault** (learning rate too low **and** early stopping too aggressive). Gains on fresh verifier-only data:

| Repair | Seed 0 | Seed 1 |
|---|---|---|
| Fix learning only | 0.109 | 0.120 |
| Fix execution only | 0.085 | 0.098 |
| **Composite** | **0.550** | **0.531** |
| Composite of the editors' own best proposals | 0.551 | 0.331 |

The composite is strongly **super-additive**: each single repair leaves the other fault crippling.

**Interactions in the unbroken system** (24 fresh tasks):
- Workspace with example weighting: interaction −0.006 (none).
- Workspace with gradient projection: **−0.247**. Projection at full strength is harmful, and neither setting does anything alone. The interaction is real, and negative.

The user's example of a workspace reorganisation that example selection then exploits has **no counterpart here**: example weighting does not read the workspace in this implementation.

### Exploratory: an improvement to the *unbroken* G1 found by a non-weight editor

**What was checked.** "Turn on line search (grid 0.5/1/2)" was the best proposal in all 6 no-fault episodes. It was checked on **fresh** verifier-only data: 48 tasks plus 24 retention tasks.

| | AULC | K8 | K16 | Retention |
|---|---|---|---|---|
| Gain over G1 | **+0.049** | +0.014 | **+0.007** | +0.007 |

- **Decision:** provisional acceptance passes; the PSV certification window stays open (not certified at 48 units).
- **Cost:** 3 extra support forward passes per generator step.
- **Comparison with 9G:** the size is close to 9G's external I1 weight training (+0.054). Unlike every 9G weight improvement it does **not** worsen K16, so it would pass the long-horizon acceptance rule that rejected all 30 9G checkpoints.
- **Claim level:** a learning improvement (and a small solver improvement), found by a typed editor with an uninformed policy. **Not** recursion.

## Limitations and disclosures

**About the tests and data:**
- **The proposal sets were correlated.** The editors' random generators were seeded per (episode seed, strategy), so episodes with the same seed drew the same proposal sequence. Episodes differ in the faulted system, not in the proposals. Stage 5 must seed per episode identifier.
- **Small samples.** 12 test episodes, 2 held-out-variant episodes, 2 composition seeds.
- **Selection gains are biased upward.** They are the best of 6 proposals. Only the line-search result and the composition table use fresh data.
- **The diagnostic instrument (probes) is hand-designed.** Positive selection results would mean "selects given this instrument".

**About the design:**
- **Domain-edge moves.** The editors' proposal mix includes them, and several defaults lie on domain edges, so an edge move can act as "reset to default". This helps repair planted faults. It is generic across settings, not specific to any fault.
- **The weight editor ignores other components.** Its gradient uses the plain inner loop, not the system's tools and execution settings.

**About process:**
- **One analysis bug** (the shuffled-control permutation) was fixed after the first analysis attempt crashed. It involved no model evaluation and no change to any criterion.
