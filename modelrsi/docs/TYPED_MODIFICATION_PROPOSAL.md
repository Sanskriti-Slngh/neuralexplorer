# Architecture: a generator that chooses what kind of change to make

Status: **revision 2, 2026-12-30**, after the user's review. Direction approved. Nothing here is implemented. No model has
been run in `modelrsi` yet, so every expected effect below is a hypothesis.

Decisions in force: H1 runs unchanged as the weight-only baseline, with everything recorded. H1b comes next. H3 (verifier) is
built before H2 (generator). Proposals are structured and typed, with no trained chooser at first. The generator receives detailed
diagnostics. Planted-fault and natural-failure experiments are separate. Plans: [H1B_PLAN.md](H1B_PLAN.md), [H3_PLAN.md](H3_PLAN.md).

## 1. Summary

- Replace "the generator outputs a weight update" with "the generator outputs a **typed edit** to a versioned
  system description". LoRA belongs to one edit family out of seven.
- Let the learning mechanism store what it learns in **weights, workspace, or both**. H1's current learner is the
  weights-only case and stays as it is.
- Give the generator detailed diagnostics on its own data pool. With natural failures, nothing derived from the hidden rule is
  included. Test whether the detail helps, because the paper does not show that it does.
- Test lever selection against **planted faults** whose right fix is known, before using it on open-ended failures.
- Compare weight-only, harness-only and combined first with hand-built systems, then with the generator choosing.
- Measure generator improvement separately from system improvement. A better harness alone is not recursion.

## 2. What the papers support

**Harness Evolution Hits a Ceiling** ([2610.11655](https://arxiv.org/abs/2610.11655))

| Finding | Consequence here |
|---|---|
| Harness edits fixed process failures (loops, undelivered plans). Poor-content failures did not fall: 10% to 28% of trajectories on the 4B model, flat at 25% on the 9B | Different failures may need different levers. This is the main motivation |
| Weights and harness **stacked** on 4B (+0.04 dev, +0.08 held-out on top of the harness) and **substituted** on 9B | "Combined is best" cannot be assumed; measure the interaction |
| Three weaker models gained nothing from harness evolution, including a 2B one | Our 1.7B model may be in this group. Harness-only may fail here for reasons of model size |
| The authors call the ceiling "a property of this loop's evidence package, not of harness evolution in general" | It is not a general limit on harnesses |
| Their first attempt to show failure composition to the proposer gave no resolvable gain | Better diagnosis is a hypothesis to test, not a known fix |
| The proposer was Kimi K3, much larger than the models being improved | Our planned 1.7B proposer is a serious risk (section 9) |
| No comparison with test-time search at equal compute | We should include one |

The paper does not claim recursive self-improvement. Its diagnosis rule was applied by the authors; the system did not
learn it.

**HyperAgents** ([2603.19461](https://arxiv.org/abs/2603.19461)) keeps model weights frozen and edits agent code, including the
meta agent. Two controls carry over:
- **imp@k**: freeze a generator, give it k proposals from a fixed starting agent, and measure the best result's gain.
  Their initial meta agent scored 0.0 at k=50 on a new domain; transferred ones scored 0.63.
- Ablations that remove self-modification or the archive. Both were needed in their experiments.

## 3. What the current code allows

There is no generator in `modelrsi` yet, so nothing needs undoing there. The weight assumption sits in the runner.

| Component | Where | Editable without changing weights today? |
|---|---|---|
| Learning rate, warm-up, Adam constants, clipping | `learner.py` spec | Yes |
| Replay fraction, examples kept per concept | `learner.py` spec | Yes, but memory feeds training only and never reaches the prompt |
| Example selection, loss weighting | `learner.py` hooks | Only by subclassing. The `rule` fields in the spec are **not read yet** |
| Worked examples in the prompt | `accuracy(prefix=...)` | Yes, but only the `icl` reference stage uses it |
| Output token limit | `accuracy(max_tokens=...)` | Yes; lifetimes use the default |
| Prompt format | `tasks.fmt_prompt` | No, it is fixed when the example is created |
| Decoding, stopping, retries, voting, tools | none | No: one greedy pass until the end token |

Three things block the wider design:
1. `run_lifetime` always computes gradients and installs a new adapter. A learner cannot choose otherwise.
2. `score()` discards the generated text, so failures cannot be diagnosed afterwards.
3. The learner runs in the same process as the evaluation instances. That is acceptable for numeric settings but
   not once a generator can supply code.

## 4. Architecture

```
                 diagnosis pool (train-split concepts)
                          |
 system vN --> failure report --> GENERATOR --> typed edit + prediction
     ^                               ^                 |
     |                               |                 v
     |                     verdict and reason      VERIFIER (separate process,
     +-------- accepted ----------- <-----------   own data, fixed budgets)
               vN+1, vN kept for rollback
```
Accepted and rejected candidates are both also run on the diagnosis pool, so the generator can see what each edit changed.

**System description** (serialisable, hashed, versioned):

| Family | Contents | Example edits |
|---|---|---|
| `weights` | Starting adapter, rank, target layers, whether weights are trained | Install a new starting adapter; change rank |
| `workspace` | Prompt layout, scratchpad and intermediate formats | Write one operation per line |
| `memory` | Example store, notes, retrieval rule, what is kept or dropped | Show the 8 most similar worked examples |
| `execution` | Token limit, stopping, step loop, retry, voting | Check each step; retry on a failed check |
| `tools` | Enabled tools and when they are called | Turn on an arithmetic tool |
| `learning` | The five learner hooks, and which stores they may write to | Prioritise forgotten examples; write to both stores |
| `generator` | Its report format, proposal rules, exploration order, operator registry | Add a new operator |

The seventh family, `generator`, uses the same edit format in its own namespace. Checkers, data pools, budgets and the acceptance
rule belong to no family, so no edit can address them.

**Operators are data, not fixed code paths.** Each edit applies a registered operator:
```python
class Operator:
    name: str; family: str; version: str
    schema: Schema                       # which payloads are legal
    def apply(self, system, payload): ...  # pure: returns a new system description
    def cost(self, system, payload): ...   # declared compute
    checks: tuple                        # type-preserving, deterministic, within budget, actually executed
```
Growth path, each step needing its own review:
1. Hand-written operators that set or swap components (first implementation).
2. The generator builds new operators by composing existing ones. The result is still declarative.
3. The generator writes operator code, once process isolation exists.

A new operator is itself an edit in the `generator` family. Passing its checks only makes it usable; it counts as an improvement
only if later edits made with it are accepted.

```python
@dataclass(frozen=True)
class Edit:
    family: str       # weights | workspace | memory | execution | tools | learning | generator
    level: str        # solver | learning | generator, assigned by a fixed table, not by the proposer
    op: str           # name and version of a registered operator
    path: str         # e.g. "execution.retry.max"
    payload: object   # validated against the schema for `path`
    parent: str       # hash of the version it modifies; also the rollback target
    targets: tuple    # failure classes it should reduce
    predicted: float  # expected gain
    cost: Cost        # declared adaptation and inference compute; exceeding it is a rejection
```

"No edit" is always a legal output. `targets` and `predicted` make each proposal falsifiable: an edit that raises the score
without reducing its target failure was right for the wrong reason, and is logged that way.

**Weight changes come in two kinds, which must not be mixed:**
- *Learning a concept*: LoRA updates during a lifetime. The learning mechanism does this; it is not a generator edit.
- *A weight edit*: a new starting adapter, trained on many train-split concepts and used for every later lifetime.

**Learner interface.** Hooks return state updates, which the runner applies and meters:
```python
def learn(self, arrived, history, budget) -> list[WeightUpdate | StoreUpdate]
```
H1's learner becomes the case that returns only `WeightUpdate`. A regression test must show identical losses before and after.

## 5. Diagnosis: why did it fail?

Two settings, never mixed in one experiment or one result table.

| | Planted faults | Natural failures |
|---|---|---|
| Cause | Known, because we broke one thing | Unknown |
| Purpose | Test whether the generator can pick the right lever | Test whether it can infer the cause itself |
| Report may include oracle evidence | Only in an arm labelled "oracle report" | **Never** |
| Scored by | Planted cause | Verified gain of the chosen edit |

**Available in both settings (no hidden information):**
- Learning curves, loss per example, gradient norms, forgetting, compute used.
- Full generated answers on the diagnosis pool, and whether each was right.
- Process signals: token limit reached, no final answer, repeated lines, invalid code.
- First line that differs from the worked solution, for problems whose worked solution the learner was given. That is ordinary
  experience, shown as plain text without an error category.
- One-change probes that need no hidden information: longer limit, arithmetic corrected by a calculator, more or fewer retrieved
  examples, correct earlier steps from a given worked solution, adapter restored from when the concept was learned.

**Oracle evidence (planted-fault oracle arm, or our own analysis only):**
- The hidden rule, or a probe that states it in the prompt.
- Error categories computed from the rule, such as "wrong rule constant".
- Worked solutions for problems whose solution the learner was not given.
- The planted cause.

In natural-failure experiments we compute the oracle report privately, after the generator has committed to its diagnosis, to score
how accurate that diagnosis was. The generator never gets a table mapping causes to fixes.

## 6. Non-weight changes possible with Qwen and MLX now

| Change | Work | Cost at inference | Note |
|---|---|---|---|
| Token limit, stopping text | Trivial | None or lower | |
| Retrieved worked examples in the prompt (memory) | Small; prefix support exists | Longer prompts | The harness-only way to learn a concept |
| Prompt layout | Small | None | Example must store the problem body separately |
| Voting over several samples | Small | Multiplied by sample count | Also the test-time-search control |
| Check and retry | Moderate | Up to the retry limit | May check arithmetic and format only |
| Step loop with arithmetic tool | Moderate; batched generation must pause per line | More calls | Fixes calculation, cannot supply the rule |
| Notes written by the model | Moderate, uncertain | Longer prompts | A 1.7B base model may write poor notes |
| Backtracking to an earlier step | Moderate, after the step loop | More calls | |

**Defer:** model-written tools or learner code (needs process isolation first), architecture changes, and retrieval from outside
the learner's own experience.

**Forbidden in every arm:** a tool that runs the hidden rule or the invented library, or that reads the task module. That would
hand over the answer instead of learning it.

## 7. Comparing weight-only, harness-only and combined

**Experiment A (stage H1b): hand-built, no generator.** Which kind of learning works here? Details: [H1B_PLAN.md](H1B_PLAN.md).

| | No memory learning | Memory learning |
|---|---|---|
| **No weight learning** | Frozen base | Harness-only: retrieved examples |
| **Weight learning** | Weight-only: H1 learner | Combined |

- Same concepts, example order and evaluation instances in all four cells.
- Interaction = (combined - weight-only) - (harness-only - base). Positive means they stack; negative means they substitute.
- Execution and tool changes are then added one at a time to each cell.
- Control: frozen base with voting, at the same compute as the most expensive cell.
- Placebos: retrieved examples from a different concept; LoRA trained on shuffled answers.

**Experiment B: the generator chooses.**

| Arm | What it may do | Question |
|---|---|---|
| W | `weights` and weight-writing `learning` edits | |
| H | `workspace`, `memory`, `execution`, `tools` and store-writing `learning` edits | |
| WH | All families | Does choice beat the better of W and H? |
| WH, random family | Same edits, family drawn at random | Is selection better than chance? |
| WH, scores only | Aggregate score instead of the failure report | Does diagnosis help? |
| WH, shuffled report | Another system's report | Is the content of the report used? |
| Best fixed family | Chosen from Experiment A | Is choosing needed at all? |

The primary test is **WH against the better of W and H**, not against the base.

**Equal budgets.** Every arm gets the same number of proposals, verifier evaluations, and total GPU-seconds for adaptation plus
inference. WH gets no extra budget for its larger search space. Weights cost compute once while a harness costs it on
every answer, so accuracy is also reported at several numbers of answers per concept.

**Planted faults: can it find the right lever?** Start from a working system, break one thing, and see which family the generator picks.

| Planted condition | Right family |
|---|---|
| Token limit too short | `execution` |
| Replay removed in a multi-concept stream | `learning` |
| Learning rate far too low | `learning` |
| Retrieval returns unrelated examples | `memory` |
| Harmful starting adapter | `weights` |
| Nothing broken | No edit |
| Failure that no available edit repairs | No edit |

First confirm that the intended fix really is the best single family for each condition. Report selection accuracy against random
choice and against always picking the most common family. Keep some fault types out of generator development.

## 8. Keeping the verifier independent

| Pool | Source | Who sees it |
|---|---|---|
| Learning stream | Concept being learned | Learner |
| Diagnosis | Train split | Generator, as failure reports |
| Acceptance | Selection split, new concepts for each decision | Verifier only; generator gets the verdict and which requirement failed |
| Final | Evaluation split, sealed | Scored once, after all arms are frozen |

- The verifier runs in its own process. Checkers, data, budgets, ledger and acceptance rule are outside every editable namespace,
  and their file hashes are checked before each decision.
- The generator gets detailed diagnostics, but from the diagnosis pool. From the acceptance pool it gets the verdict and the failed
  requirement (gain, retention, cost or validity), never scores or examples. This keeps the detail useful without letting it tune to
  the test.
- Each verdict still reveals a little about the acceptance pool. Fresh concepts and an error budget shared across all proposals
  limit this.
- Edits are *screened*, then held on reversible *probation*, and only persistent checkpoints are *certified*. Certification requires a gain,
  a retention loss below 0.05 and staying within the declared compute. Only certified versions may be called improvements.
- Every edit must be shown to have executed. The paper found three accepted edits that had never run because of a bug.
- One problem family is kept out of generator development as the transfer test.

**Sample size.** See [H3_PLAN.md](H3_PLAN.md) for simulated costs. H1 supplies the noise level and time per concept.

## 9. Three separate measurements

| | Question | Measurement | Not evidence |
|---|---|---|---|
| **M1. Task-solving system** | Does the system solve or learn better? | (a) accuracy on new concepts **before** experience; (b) gain **from** experience, after subtracting (a) | |
| **M2. Modification mechanism** | Does the generator produce better changes? | imp@k of the new generator minus imp@k of the original. Both frozen, same starting system, same budget, unseen family | A better system (M1), or merely different proposals |
| **M3. Repeated self-improvement** | Does an improved generator get better at improving generators? | Generators produced by G1 have higher imp@k than generators produced by G0 at equal budget, and this holds again for G2 | One successful self-edit, or an M1 gain that keeps growing under a frozen generator |

Reports state all three separately, including "not measured". A new prompt, tool or loop is M1(a) until shown otherwise. An
arithmetic tool, for example, will probably raise M1(a) and leave M1(b) unchanged. Only M3 supports a claim of recursive
self-improvement.

**Generator, first version.** Qwen3-1.7B writes typed proposals into a schema. Families are explored in balanced order, not by a
learned chooser, so that outcomes are collected without selection bias. Every proposal, report, prediction and verdict is
logged. Main risk: the paper's proposer was far larger than ours. The share of valid proposals is measured first, and a
random-payload arm shows whether the model's proposals add anything.

**When is a learned chooser justified?** Only if the logged outcomes show that (1) the best family differs between failures, and
(2) the report predicts the best family better than always choosing the most successful one, on kinds of problem left out of the
fit. Otherwise it is not built.

## 10. Roadmap

| Order | Stage | Content | Gate to the next stage |
|---|---|---|---|
| 1 | **H1** | Weight-only baseline, unchanged criteria, everything recorded | Report against preregistered C0-C3 |
| 2 | **H1b** | Hand-built weight-only, harness-only, combined, and their interactions | Which kinds of improvement exist here |
| 2b | **Environment v2** | More rules, splits by behaviour, contamination checks | All checks pass |
| 3 | **H3** | Independent verifier, versioning, rollback, isolation | Passes null, known-good, known-bad and attack tests |
| 4 | **H2** | Typed generator: (a) planted faults, (b) natural failures | Beats random choice on planted faults |
| 5 | **H4** | Six arms A-F. C (frozen generator) and D (self-modifying) use all families, compared on M2 and M3 | |
| 6 | **H5** | Transfer the system description and learning mechanism to a fresh model, without its adapters or stored examples | |

Each stage ends with a report and stops for review.

**Stop conditions**
- H1 fails its criteria: review the environment before H1b.
- Harness-only and combined do not beat their placebos in H1b: the harness route is not demonstrated at this model size. Review
  before H2.
- The generator does not beat random choice on planted faults: do not start H4.
- Verification costs from H3 make H4 unaffordable: shrink the design or change hardware first.
