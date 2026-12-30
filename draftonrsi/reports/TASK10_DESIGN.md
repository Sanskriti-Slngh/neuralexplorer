# Task 10: from a weight-update generator to a general self-modification system

**Status:** Stage 1 (repository audit and architecture design). Written before any implementation.
**Branch:** `impl/task10-gsm`, from `impl/task9g` (`e0f8cb9`); separate worktree `draftonrsi_t10`.

**Left unchanged:**
- main;
- G1 (`runs6ct/rank4/ckpt/main_G1.pt`, sha256 `341f827a…abce9e`, re-checked);
- the 9C–9G code and results;
- the frozen ARC dataset v2;
- the ARC-Mini branch (stopped at Gate 1).

**Research question:** can a learning system find which part of its own learning and execution process limits it, change that part, and become progressively better at finding and making further improvements?

## 1. Audit: what exists, mapped to the five strategies

| Strategy | Existing partial implementation | Where | Status for Task 10 |
|---|---|---|---|
| **Weight editor** | Generator self-modification over typed interfaces: I0 (70 params), I1 (+ rank-2 LoRA on coord2, 198), I2 (326). Learned proposal (`propose_learned`, K_self = 2, post- or in-trajectory scaling); controls (`propose_gd`, calibrated GD, AdamW). Trust-radius projection, matched functional norm, the 9G cumulative route (`Cum`) | `srsi_meta/selfmod.py`, `gen_lora.py`, `scripts/task9f.py`, `scripts/task9g.py` | **Reuse directly.** It is the only fully implemented strategy |
| **Learning-mechanism editor** | Only through weights: G1's learned step sizes (`log_alpha`, `log_sigma`, part of I0) and the fixed `lr0`. Task 8 `ProtectedCore` and `MechanismProposal`/`MechanismRegistry` describe "L1 learning-parameter" changes as an inactive interface. No example selection, loss weighting or memory policy exists in the linear environment | `generator.py`, `srsi_persist/core.py` | **Partial.** The learning-rate path exists inside the weights; example selection, loss weighting, schedule and memory policy are new |
| **Execution-policy editor** | Halting (`stability_halt`, `srsi_model/halting.py`) and FLOP accounting exist only for the looped grid reasoner (Task 7). The linear inner loop is a fixed K-step loop (`adapt_core`). The trust region τ is protected | `flood_adapt.py`, `srsi_persist/compute.py`, `trust.py` | **New for the linear environment:** backtracking/retry, early stopping, compute accounting. τ stays protected and cannot be edited |
| **Tool editor** | None. The closed-form least-squares oracle and the projected-gradient step exist as *baselines* | `linear.py` | **New.** Oracle-like tools are excluded (§4) |
| **Workspace editor** | None for the linear solver: edits reset per task, with no cross-task memory. Task 8's `VersionStore` stores persistent solver weights, which is not a workspace | `versioning.py` | **New:** a cross-task memory of the system's own adapted solutions, with organisation, retrieval and use settings |
| **Shared infrastructure** | `FrozenVerifier` (clipped AULC, K8, K16, retention; provisional acceptance; PSV certification); `PSVWindow`, `LifetimeAlpha`; `GenVersionStore` (sha256-guarded, float64-exact versions, commit/reject/rollback); `EvidenceRegistry`; `Held` + `adaptation_lock` (data isolation); `generation_tasks` (disjoint data roles); `CPUBudget` ledgers | `selfmod.py`, `srsi_persist/*`, `srsi_meta/adapt.py`, `srsi_model/budget.py` | **Reuse:** the verifier metrics and thresholds unchanged, the version store extended by subclassing, and the data-role pattern extended |

**A related proposal elsewhere.** `modelrsi/docs/TYPED_MODIFICATION_PROPOSAL.md` (separate LLM track, not implemented, on its own branch) proposes the same five families for a Qwen3-1.7B reasoner. This design keeps its edit schema (typed edit, parent hash, targets, predicted gain), its planted-fault test of lever selection, its "scores only" and "shuffled report" controls, and its four claim levels, so the two tracks stay comparable. Nothing in `modelrsi/` is touched.

## 2. Where each editor can be evaluated

| Environment | What it can test | What it cannot | Available now? |
|---|---|---|---|
| **Linear 9C/9G environment** (d = 16, rank-4 solver edits, families C0–C5 / H9G0–3, n_S = 32, or 12 in R3) | All five strategies in reduced but real form (§3). Cheap, exact, deterministic, and has the 9C–9G baselines | Reasoning workspaces, symbolic tools, answer-level verification, strategy switching between solvers | **Yes. This is the Task 10 proof-of-concept environment** |
| Looped grid reasoner (Task 7, flood fill) | Execution policy over reasoning depth (halting, loops) | Breadth; standing rule: "Do not retrain the generator on flood fill" | Not used |
| ARC-Mini v3 | Real workspace (intermediate grids), program tools, execution (search, verify, retry) | Needs the base reasoner (Gate 3); stopped at Gate 1 for review | **No** |
| `modelrsi` (LLM) | Prompt workspace, retrieval, voting, step tools | Separate track; H1 in progress | Separate project |

### What cannot yet be tested, and why
1. **Tool creation and open-ended composition.** The linear solver has no programs, so tools are a fixed library of support-only operators that the editor turns on, configures and orders. Model-written tools need process isolation and a reasoner that can use them (ARC-Mini after Gate 3).
2. **A reasoning workspace** (scratchpad, intermediate results). The linear solver has no reasoning trace. The only meaningful workspace here is **cross-task memory**: what the system stores from earlier tasks, how it is organised and retrieved, and how it is used.
3. **Strategy switching between solvers, and answer-level verification and retry.** Only step-level verification exists (backtracking on support loss) plus early stopping.
4. **A sixth strategy.** Editors act over typed parameter spaces. The system can learn *which* typed lever to pull and *how*, but it cannot invent a new lever type. That is an explicit limitation of this proof of concept, not a property of the architecture's interfaces, which are extensible.
5. **Transfer to real task families** (ARC). "Generalisation" in Task 10 means held-out linear families (H9G0–3), held-out fault types and changed difficulty (R2 ρ, R3 n_S = 12).

## 3. Architecture

```
            diagnosis tasks (construction role, support data only)
                        |
 system vN --> DIAGNOSIS (features + one-change probes) --> SELECTOR --> strategy s (or "no change")
     ^                                                                        |
     |                                                                 EDITOR_s.propose
     |                                                                        v
     |                               Modification records (typed, parented, reversible, with rationale and evidence)
     |                                                                        |
     |             selection tasks (generator side): pick the best candidate; outcome -> selector / editor learning
     |                                                                        v
     |                 SystemVerifier (independent; acceptance and retention data are Sealed): accept or reject
     +--- commit vN+1 (or keep vN; rollback exact) <--------------------------+
                        |
                 ExperienceRecord appended (what was diagnosed, chosen, proposed, measured, decided)
```

### 3.1 The system description (versioned, hashed, serialisable)

`System = (config, theta)`:
- `theta` holds the generator's editable tensors under interface I1. G1 plus LoRA with B = 0 is exactly G1, as tested in 9F.
- `config` is a typed nested dictionary validated against a schema.

| Component | Settings (schema) | G1 default (identity) |
|---|---|---|
| `weights` | `theta` (I1, 198 parameters) | G1 |
| `learning` | `log_lr_scale` ∈ [−3, 3]; `lr_decay` ∈ [0, 0.5]; `example_power` p ∈ [0, 2] (support examples weighted ∝ residual^p); `minibatch_frac` ∈ [0.25, 1]; `write_policy` ∈ {all, improved, none} (memory writes) | 0, 0, 0, 1, all |
| `execution` | `backtrack_retries` ∈ {0..3}; `backtrack_shrink` ∈ [0.1, 0.9]; `early_stop_tol` ∈ [0, 0.5] (stop when the relative support-loss decrease < tol) | 0, 0.5, 0 |
| `tools` | `linesearch` ∈ {off, on}, with `ls_grid` (multipliers) and `ls_subset` (support examples used, 0 = all); `grad_project` β ∈ [0, 1] (A-factor gradients blended toward the workspace basis) | off, (0.5, 1, 2), 0, 0 |
| `workspace` | `enabled`; `organization` ∈ {svd, raw}; `capacity` ∈ [4, 32]; `rank` ∈ {1..4}; `retrieval` ∈ {global, nearest}; `init_mix` β ∈ [0, 1] (A-factor initialisation blended toward the retrieved basis) | off |
| `meta.selector`, `meta.editor.*` | Selector and editor-policy parameters and hyperparameters (§3.4) | uninformed |

**Identity requirement.** The default `System` must reproduce the existing `FrozenVerifier` numbers **bit-exactly**. This is a Stage 3 test, so A (G1) is preserved as a baseline inside the new system.

**Memory is derived, not edited.** The workspace's *content* is written by experience:
- the system adapts on the generation's **experience tasks**, using support data only;
- it stores each adapted edit and a support-gradient key, subject to `learning.write_policy` and the workspace capacity.

The content is therefore a deterministic function of (system, experience set), cached by hash. A candidate is always evaluated with the memory *its own* mechanism would build. Rollback of the configuration restores the memory exactly.

### 3.2 Modification records

```python
@dataclass(frozen=True)
class Modification:
    component: str        # weights | learning | execution | tools | workspace | meta.selector | meta.editor.<name>
    changes: tuple        # ((path, old, new), ...); for weights: old and new theta (exact)
    parent: str           # hash of the system it modifies (the rollback target)
    editor: str           # which editor proposed it
    rationale: str        # why it is expected to help (generated from the diagnosis features that drove it)
    evidence: dict        # the diagnosis features, probes and selection-set measurements behind it
    targets: tuple        # failure signals it is expected to reduce
    predicted_gain: float
```
- **`apply(system, mod)`:**
  - returns a **new** system, leaving the original unchanged;
  - checks `mod.parent == system.hash()`;
  - checks that every changed path is inside the proposing editor's authorised scope;
  - validates against the schema.
- **`inverse()`** is exact: configuration changes swap old and new; weight records keep the old θ. Rollback in the version store never relies on arithmetic inverses.
- **`Composite(mods)`** applies several modifications in order, each parented on the previous result. Its inverse is the reverse sequence. Arms that compose are allowed only after the individual editors pass Stage 4.

### 3.3 Editor contract

```python
class Editor:
    name: str; component: str; scope: tuple[str]                   # authorised paths only
    def propose(self, view, system, diagnosis, rng, n) -> list[Modification]
    def learn(self, records)                                        # from its own past outcomes
    policy: dict                                                    # its proposal parameters: versioned, modifiable
```
- **Weight editor:** the existing learned self-modification (`propose_learned`, scales {0.01, 0.03, 0.1} × proposal, trust radius 0.10‖θ_G1‖). Its "policy" is the generator itself, so this editor is the 9D–9G recursion.
- **Learning, execution, tool and workspace editors:**
  - each samples a **typed change** from a learned proposal policy over its own settings: a Gaussian on transformed continuous settings and a categorical over discrete ones, with a mean conditioned linearly on the diagnosis features;
  - the policy starts **uninformed** (zero feature weights, a broad prior) and is updated by reward-weighted regression on its own past outcomes (selection-set gains);
  - no table maps failures to fixes: that mapping is what the editor and the selector must learn.

### 3.4 Strategy selector

- **Input:** a diagnosis report computed **only from support data** of diagnosis tasks (construction role, with `eval`/`hidden` stripped). Its contents:
  - support-loss trajectory (k = 1, 2, 4, 8, 16);
  - fraction of steps where support loss rose;
  - step-norm and trust-region saturation;
  - early-stop and line-search statistics;
  - the current settings;
  - **one-change probes** on diagnosis tasks: learning rate ×3 and ×1/3, backtracking on, early stop off, line search toggled, workspace toggled, root-generator θ.
- **Output:** one of {weights, learning, execution, tools, workspace, no change}.
- **Variants:**
  - fixed strategy;
  - uniform random;
  - learned: per-strategy Bayesian ridge regression of the outcome on the features, with Thompson sampling;
  - frozen learned: trained, then no further updates;
  - self-improved: the system may propose `meta.selector` modifications, judged by whether the modified selector picks better modifications on fresh episodes.
- **Controls** (from `modelrsi`): *scores only* (aggregate score as the only feature) and *shuffled report* (another episode's report).
- **Honest scope.** The probes are a hand-designed diagnostic instrument; the mapping from probe to strategy is learned. A positive result means "selects the right lever given this instrument", not unaided diagnosis.

### 3.5 Data roles per generation

Each role is a separate, fresh namespace:

| Role | Used by | Notes |
|---|---|---|
| `construct` | Editors (weight-editor gradients, as in 9D) and diagnosis (support only) | |
| `experience` | Workspace writes (support only) | |
| `select` | Generator side: choosing among candidates, and the outcome signal for selector and editor learning | |
| `accept`, `retain` | **Verifier only** | Held in `Sealed` containers that raise if read outside the verifier context |
| `final` | Sealed; scored once, after all arms are frozen | |

The selector and editors receive the verifier's accept/reject bit, but never acceptance or retention values. The generator cannot certify: commit requires a verifier decision object, as in `GenVersionStore.commit`.

## 4. Design choices that guard against "five hand-engineered optimisers"

1. **No oracle tools.** Here the noise is 0 and n_S ≥ d, so least squares, Newton or exact preconditioning would solve every task in one step. They are excluded from the tool library; the library has only line search and workspace-subspace gradient projection. Otherwise the comparison would measure one trivial tool, not self-improvement.
2. **No hand-coded fault-to-fix mapping** anywhere in the selector or editors.
3. **Separated benefits.** The benefit of additional modification capacity is kept apart from recursion by frozen-editor and frozen-selector controls at equal budget (Stage 5). A better configuration alone is at most "solver improvement" or "learning improvement", never "recursive improvement".

## 5. Claim levels (Task 9G definitions, extended)

| Level | Evidence |
|---|---|
| Solver improvement | Better K16/K8 after adaptation on new tasks |
| Learning improvement | Better AULC (adaptation speed and quality) on new tasks |
| Lever selection | Learned selector beats random, fixed and scores-only selectors on held-out planted faults |
| Recursive improvement | A modified selector or editor produces **better subsequent modifications** than its frozen version (matched budget, fresh episodes, unseen fault types), with gains accumulating over generations |

## 6. Stages

1. **Stage 1:** this document.
2. **Stage 2:** `srsi_gsm/` (system, modifications, editors, diagnosis, selector, verifier wrapper, version store, generation loop).
3. **Stage 3:** correctness tests (§3; the eight properties in the request).
4. **Stage 4:** small diagnostic, a self-imposed cap of **300 CPU-s** (`runs10/cpu_ledger.json`) because no budget was set for this stage:
   1. a manipulation check per editor;
   2. planted faults, one per component plus "nothing broken": does the intended editor actually give the best repair?
   3. a selector trained on some fault instances and tested on held-out ones against random, fixed, scores-only and shuffled-report selectors;
   4. one composition check: a double fault repaired by a composite modification against either single repair.
5. **Stage 5:** preregistration of the full experiment (arms A–F, controls, budget, statistics). **Stop for review** before any substantive training.
