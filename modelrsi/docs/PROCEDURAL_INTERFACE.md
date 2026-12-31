# The next modification interface: constructing conditional and compositional learning procedures (design; nothing implemented)

**Status:** design for review, 2026-12-30. It does not change H2, H3 or H4, or any preregistration. Building it depends on H1b-headroom question Q6 (`H1B_HEADROOM_PLAN.md`).

**Objective (user).** Not a better optimiser over a fixed menu: a generator that can construct new conditional and compositional learning procedures, and later new operators. The verifier stays the independent authority, and the generator can never modify its own evaluation criteria.

## 1. What the evidence says the current interface lacks

| Finding | Source | Missing capability |
|---|---|---|
| The generator picks one of about 60 predefined options | `mrsi/generator.py` | Constructing procedures |
| The one promising non-weight lever in Task 10 (workspace initialisation) helped under-determined tasks and hurt retention; it needed *gating* | draftonrsi `TASK10_AUDIT.md` | **Conditions** on learner-visible signals |
| Replay triggered by forgetting could not be written even by hand: the hooks never saw per-example losses | `mrsi/lifetime.py` (fixed by the optional `observe` hook) | A **signal surface** for procedures |
| Retrieval, execution and weight learning were mixed in one "learning" score | `mrsi/evaluate.py` (fixed: attribution) | Attribution in the verifier |
| Gains bought with compute look like better learning | Task 10 E6 / A1-C; ModelRSI cost check is ratio-only | **Equal-compute** verification |
| Generator recursion has only 5 settings | `SELF_MENU` | A procedural **meta-level** |

## 2. Representation: procedures as typed data executed by the runner

A **procedure** is a small typed program. The runner calls it at fixed **events** and applies the **actions** it returns. The runner keeps everything it owns today: data arrival, budgets and evaluation. A procedure can therefore read only what the learner can see, and can never buy compute beyond what it declares.

**Events:**
- `on_batch_start`
- `on_batch_end(per-example losses, new / replayed)`
- `on_concept_end`
- `on_answer(prompt, store)`
- `on_answer_done(text)`

**Signals:** learner-visible only.
- Per-example loss (new or replayed), loss trend, gradient norm.
- **Forgetting** (rise of replayed loss since last trained).
- Retrieval similarity and distinctiveness.
- Self-check flags: false arithmetic, cut off, no answer.
- Concept index and age, store size.
- **Compute spent so far.**
- **Never available:** hidden rules, tests, or verifier data.

**Actions:** the current menu operations become parameterised primitives.
- `replay(share, rule)`, `keep(n)`, `retrieve(k, rule)`, `check(arith)`, `vote(k)`, `retry(n)`, `lr(scale)`, `weight(examples, w)`, `order(rule)`.

**Control:**
- `when(signal op threshold, then, else)`;
- `schedule(phase-condition, procedure)`;
- `seq`;
- local state: counters and EMAs, bounded;
- **macros:** named subprocedures that later edits can reuse.

**Cost.** Every primitive declares a compute cost. The procedure's declared total is checked statically, and the in-loop budget, as in Task 10's hard FE budget, enforces it at run time.

**Expressiveness test (built first).** The hand-coded references in `mrsi/reference.py` must be writable in the language **and reproduce the hand-coded results exactly**:
- gated retrieval;
- conditional replay;
- loss-gated curriculum;
- learning rate on plateau.

This is an equivalence test, like the identity tests in Task 10.

## 3. Edits the generator can make

These are typed patches to the procedure tree, validated by the existing `Registry` pattern: a new family `procedure` with registered operators.
- insert / replace / delete a node;
- set a parameter;
- wrap a node in a condition;
- compose two procedures (`seq`, `schedule`);
- define / retire a macro.

**Later: new operators.** Macros promoted to primitives after verification; much later, model-written operator code in a separate sandboxed process with no access to data pools, the verifier, or the runner internals.

**Proposing.** The LLM proposer emits patches in a constrained JSON grammar. A cheap validator rejects ill-typed or over-budget patches before any evaluation. Random-program and enumerative searches over the same grammar are the **controls**.

## 4. Independence of the verifier (unchanged authority)

- **Procedures are data.** The verifier evaluates frozen system descriptions in its own process, on its own pools, as it does now.
- **No category reaches the evaluation criteria.** The five measurements, the attribution, compute accounting, data pools, budgets, acceptance rules and margins are outside every editable namespace. Their code is hash-guarded (`Verifier(guarded=…)`), and a test asserts that no patch can reach them.
- **The generator's own procedure** (Section 5) lives in a separate namespace. It is judged by the generator-level test (imp@k on practice learners), never by changing how learners are scored.

## 5. What a genuine recursive self-improvement test needs

1. **Headroom outside the menu:** H1b-headroom Q6. Without it, a compositional interface has nothing to find on this environment.
2. **Construction, not selection:** a **rediscovery benchmark**. Can the generator build the reference procedures (or better ones) from primitives, when and only when they help? It is compared with random-program search and enumerative search, at equal discovery budget.
3. **Equal-compute verification with attribution:** implemented in `verify/compute.py` and `verifier.compare`. It must also be added to screen and certify before any learner claim.
4. **Discovery cost counted**, against payback (Task 10's lesson).
5. **A procedural meta-level.** The generator's proposal procedure (which signals to inspect, which probes to run, the search strategy, the macro library, notes) is itself a procedure it can patch.
6. **The recursion criterion**, as in H4:
   - generators *produced by the improved generator* propose better learner procedures (imp@k on unseen learners and fault types) than generators produced by the original, at equal budget, and again for another generation;
   - controls: self-changes proposed by the unchanged generator, and random self-changes kept by the same rule.
7. **Accumulation:** the macro library is a measurable recursive asset. Does a library built at generation t speed up discovery at t + 1 on unseen learners, compared with an empty or a random library?

## 6. Staging (each stage stops for review)

| Stage | Content | Compute |
|---|---|---|
| S0 (now) | H2 finishes; environment v3 and its validation; H1b-headroom | GPU, as approved |
| S1 | Procedure language, runner events, validator, cost declarations; references written as procedures; equivalence tests | CPU |
| S2 | Rediscovery benchmark: LLM proposer vs random and enumerative program search, at equal discovery budget and equal compute | GPU |
| S3 | Procedural meta-level and the recursion test (H4 on the new interface) | GPU |

**Gate between S0 and S1:** H1b-headroom Q6 (decision rule in `H1B_HEADROOM_PLAN.md`).
