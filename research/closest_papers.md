# Closest papers: what they solved and what they left open

Read 2026-12-19. "Read" = main text read, at least in large part. "Abstract" = abstract only, so treat the gap column as provisional.

## The paper that matters most
**Wang et al., "When Do Two Hops Suffice?" ([2612.15632](https://arxiv.org/abs/2612.15632), 9 Dec 2026). Read.**

- **Problem:** a looped transformer that does one operation per loop fails past its training depth. The cause is not the single step. Operations that have to *wait* drift until the shared block can no longer read them, and written results are slightly off as well.
- **Fix:** Waiting-State Consistency (Wait-CS). Build a synthetic mid-computation state, run one loop, and train waiting positions to come back unchanged. The stronger version adds noise, so the loop pulls disturbed states back.
- **Result:** trained on answers of at most 2 hops, 99.92% at 2,048 hops. Completed depth-128 answers also survive to loop 256.
- **What this means for us:** "a latent state decays while other loops run" is already identified and largely fixed for a single chain.
- **Left open, in their words:** "autonomous halting and non-chain dependency graphs". Every experiment is one chain at a time. Nothing in the text mentions interleaved or concurrent chains. The method also needs to be told which positions wait.

## Neighbours

| Paper | What it settles | What it does not test | Basis |
|---|---|---|---|
| PAR, [2610.27628](https://arxiv.org/abs/2610.27628) | Supervising loop k with the state after k operations, plus fixing the state's norm, gives 16x length on swap-S5 | More than one computation | Read (intro, method) |
| Recurrent Looped Transformer, [2610.07591](https://arxiv.org/abs/2610.07591) | Feeding the last token's decoder state forward gives long parity and S5 tracking | Several states sharing that one feedback path | Abstract |
| RecurTrace, [2609.03379](https://arxiv.org/abs/2609.03379) | Letting loops attend to their own earlier states helps maths QA | Returning to a suspended computation | Abstract |
| Native Latent Communication, [2612.16395](https://arxiv.org/abs/2612.16395) | One looped model's state can be handed to another copy and used directly | Handing it back later, after other work | Abstract |
| How do LMs track state, [2503.02854](https://arxiv.org/abs/2503.02854) | Transformers compose permutations with an associative scan rather than step by step | Interleaving | Abstract |
| Do LMs track entities, [2605.30233](https://arxiv.org/abs/2605.30233) | LMs do not keep running states; they gather the relevant operations when asked | Controlled interleaving | Abstract |
| Induction bias, [2602.18333](https://arxiv.org/abs/2602.18333) | Transformers need far more data than RNNs for state tracking | Interleaving | Abstract |

## Older work with the same ingredients
- **Recurrent Entity Networks** ([1612.03969](https://arxiv.org/abs/1612.03969)): parallel memory slots, one per tracked entity. This is close to learned checkpointing.
- **Neural Programmer-Interpreters** ([1511.06279](https://arxiv.org/abs/1511.06279)): subprogram calls, plus a scratch pad that caches intermediate results.
- **Recurrent Independent Mechanisms** ([1909.10893](https://arxiv.org/abs/1909.10893)): separate recurrent modules that update only when relevant.

## Interruption at the agent level
- **PIFR** ([2610.35576](https://arxiv.org/abs/2610.35576)) and **IHBench** ([2606.19595](https://arxiv.org/abs/2606.19595)) score agents on resuming a task after an interruption. Both are behavioural and say nothing about the latent state. (Abstracts only.)

## Consequences for the experiment
1. Decay while waiting is not a new finding. A new finding would have to come from **interleaving**.
2. A standard transformer may have nothing to suspend. It can re-read every operation from its context, and the evidence above suggests that is what it does. The hypothesis is most plausible for models with a bounded carried state.
3. Saving state by thread id solves the problem by construction. The fair test is whether a model *learns* to do so.

No paper found tests interleaving of latent computations directly. That comes from about a dozen searches, so it is not proof that none exists.
