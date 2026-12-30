# Proposal: a generator that chooses what kind of change to make

Status: **for review, 2026-12-30.** Nothing here is implemented. No model has been run in `modelrsi` yet, so
every expected effect below is a hypothesis.

## 1. Summary

- Replace "the generator outputs a weight update" with "the generator outputs a **typed edit** to a versioned
  system description". LoRA is one edit family out of five.
- Let the learning mechanism store what it learns in **weights, workspace, or both**. H1's current learner is the
  weights-only case and stays as it is.
- Give the generator evidence about causes: where the first error occurs, and whether changing one
  thing repairs the failure. Test whether that evidence helps, because the paper does not show that it does.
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
     |                        accept / reject      VERIFIER (separate process,
     +-------- accepted ----------- only <------   own data, fixed budgets)
               vN+1, vN kept for rollback
```

**System description** (serialisable, hashed, versioned):

| Family | Contents | Example edits |
|---|---|---|
| `weights` | Starting adapter, rank, target layers, whether weights are trained | Install a new starting adapter; change rank |
| `workspace` | Prompt layout, example store, retrieval rule, notes format | Show the 8 most similar worked examples |
| `execution` | Token limit, stopping, step loop, retry, voting | Check each step; retry on a failed check |
| `tools` | Enabled tools and when they are called | Turn on an arithmetic tool |
| `learning` | The five learner hooks, and which stores they may write to | Prioritise forgotten examples; write to both stores |

The generator's own settings use the same edit format in a separate `generator` namespace.

```python
@dataclass(frozen=True)
class Edit:
    family: str       # weights | workspace | execution | tools | learning | generator
    level: str        # solver | learning | generator, assigned by a fixed table, not by the proposer
    op: str           # set | install_adapter | replace_component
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

The worked solutions have one operation per line, so failures can be located exactly by a program.

**Layer 1, process signals (no reference needed):** hit the token limit, no final answer, repeated lines, invalid code.

**Layer 2, first wrong step (compared with the reference):** wrong rule constant, arithmetic slip with the right rule, wrong
operation or order, missing or extra step, right steps but wrong final answer. For code: wrong library call, wrong number of
calls, or a forbidden construct.

**Layer 3, one-change probes (causal).** Rerun a failed item with one thing changed:

| Probe | If it repairs the failure, the problem was |
|---|---|
| State the rule in the prompt | Not knowing the rule |
| Supply correct steps up to the first error | Accumulated earlier errors |
| Correct the arithmetic at each step | Calculation |
| Raise the token limit | Stopping |
| Restore the adapter from when the concept was learned | Forgetting |

Failures can have several causes, so the report gives a repair rate per probe rather than one label per failure.

**Safeguards**
- Reports come only from the diagnosis pool, never from acceptance or final data.
- The generator receives rates and train-split examples. It does not get a table mapping causes to fixes, because hand-coding
  that would answer the research question ourselves.
- Layers 2 and 3 use reference solutions and a checker we wrote. A result must therefore be described as "selects the right
  change given this diagnostic instrument", not as fully unaided diagnosis.

## 6. Non-weight changes possible with Qwen and MLX now

| Change | Work | Cost at inference | Note |
|---|---|---|---|
| Token limit, stopping text | Trivial | None or lower | |
| Retrieved worked examples in the prompt | Small; prefix support exists | Longer prompts | The harness-only way to learn a concept |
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

**Experiment A: hand-built, no generator.** Which kind of learning works here?

| | No workspace learning | Workspace learning |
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
| H | `workspace`, `execution`, `tools` and store-writing `learning` edits | |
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
| Retrieval returns unrelated examples | `workspace` |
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
| Acceptance | Selection split, new concepts for each decision | Verifier only; generator gets accept or reject |
| Final | Evaluation split, sealed | Scored once, after all arms are frozen |

- The verifier runs in its own process. Checkers, data, budgets, ledger and acceptance rule are outside every editable namespace,
  and their file hashes are checked before each decision.
- Each accept or reject reveals a little about the acceptance pool. Fresh concepts and an error budget shared across all
  proposals limit this.
- Acceptance requires a gain, no loss of retention, and staying within the declared compute.
- Every edit must be shown to have executed. The paper found three accepted edits that had never run because of a bug.
- One problem family is kept out of generator development as the transfer test.

**Sample size.** To detect a gain of 0.05 with 80% power at one-sided 5%, a fixed-size paired test needs about 6.2 s²/0.05²
concepts, where s is the SD of paired differences. If s = 0.15 that is 56 concepts per decision, and sequential testing with
many candidates needs more. H1 measures s and the time per concept, which decides how many generations are affordable here.

## 9. What may be claimed

| Level | Evidence required |
|---|---|
| 1. Better solver | Higher accuracy **before** any experience on new concepts |
| 2. Better learning | Larger gain **from** experience on new concepts, after subtracting level 1 |
| 3. Better generator | Higher imp@k than the original generator: both frozen, same starting system, same budget, unseen family |
| 4. Recursion | Level 3 repeated, with a later generator produced by an already improved one, and gains accumulating |

A new prompt, tool or loop is level 1 at most until shown otherwise. An arithmetic tool will probably raise level 1 and leave
level 2 unchanged. "Selects the right kind of change" is a separate result and is not recursion either.

**Main risk: the proposer.** Qwen3-1.7B may be too weak to propose useful edits. Options:

| Option | For | Against |
|---|---|---|
| **1. Learned chooser + 1.7B fills in settings (recommended)** | Cheap, measurable, its policy can be edited | Limited to a fixed menu of edits |
| 2. 1.7B writes free-form proposals | Closest to the original plan | Likely many invalid edits |
| 3. Larger local or API proposer | Closest to the paper | Cost, less self-contained; API sends data out |

In option 1 the chooser is a small model of P(family helps | failure report), starting uninformed and updated only from
verifier decisions. It is the first generator component that self-modification could change.

## 10. Effect on H1 and later stages

| Stage | Change |
|---|---|
| H1 | Criteria and learner unchanged; it is the weight-only cell. **One requested addition before it runs: save generated text**, so failures can be diagnosed without paying for the runs again. The planned `icl` stage gives a first look at harness-only |
| H1b (new) | Workspace store and Experiment A |
| H3, moved before H2 | Verifier first, since lever choices cannot be judged without it |
| H2 | Typed edits, failure reports, planted faults, then Experiment B |
| H4 | The six arms stay. C (frozen generator) and D (self-modifying) both use all families, compared by imp@k |
| H5 | Transfer the system description and learning mechanism to a fresh model, without concept-specific adapters or stored examples |

**Stop conditions**
- Harness-only and combined both fail to beat their placebos in H1b: the harness route is not demonstrated at this model size.
  Review before H2.
- The generator does not beat random choice on planted faults: do not start H4.
- H1's timings make the required sample sizes unaffordable: shrink the design or change hardware before H3.

## 11. Decisions needed

1. **H1:** run it as preregistered, with generated text saved? Recommended: yes.
2. **Proposer:** option 1, 2 or 3 in section 9? Recommended: 1.
3. **First edit space:** settings and built-in components only, with model-written code after process isolation? Recommended: yes.
4. **Order:** add H1b and move the verifier (H3) before the generator (H2)? Recommended: yes.
