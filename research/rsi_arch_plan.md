# Latent RSI, Phase 3 proposal: a split-memory self-editor

Written 2026-12-20, for approval. Nothing here has been built or run. Phase 2 results it rests on: `research/rsi_phase2_findings.md`.

## What Phase 2 asks of an architecture

| Phase 2 finding | What a design has to do |
|---|---|
| DeltaNet and SRWM are hurt by earlier families, in the mechanism, more after more old tasks, and DeltaNet even when the switch is announced | Remove old family structure globally and quickly, without being told, and without losing what does carry over |
| The Transformer is not hurt | Content-based, global down-weighting of old context is enough for that failure |
| All three networks keep only 16 to 36% of the ideal's late gain, and the curves flatten | Keep improving the learning rule itself as tasks accumulate |
| Restarting the memory every 4 tasks cuts harm but keeps 17% of the gain | Drop old state on evidence of a switch, not on a schedule |

## The architecture

Four parts, ordered from slowest to fastest. Only the two bottom rows change during a lifetime, and both have a fixed size.

| Part | Holds | Written by | Changes | Size (toy) |
|---|---|---|---|---|
| Backbone $f_\theta$ | general competence | pretraining, then frozen | never after pretraining | ~9k weights |
| Editor weights $\psi$ | the learned, persistent learning strategy | meta-training | never during a lifetime | ~100k weights |
| **Strategy memory** $S$ | how to learn right now: preconditioners, write rate, evidence | the editor | at task ends and on switch evidence | ~800 floats |
| **Knowledge memory** $K$ | what to predict: the current task's adapter and the family mean $\mu$ | the editor | every example | ~1,600 floats |

The lifetime state is about 2,400 floats, below DeltaNet's 4,096 (4 layers, 4 heads of 16×16) and far below SRWM's 18,544.

**Backbone.** A small MLP $x \in \mathbb{R}^4 \to 64 \to 64 \to \hat y$. Its first two weight matrices carry low-rank adapters,
$W_\ell + A_\ell B_\ell^\top$ (rank 4). It is pretrained on single, unrelated tasks (`none`), with the adapters fitted to each task by
plain gradient steps, so that adapting through the adapters works. Then it is frozen. It never sees a family, so any use of family
structure has to come from the memories and the editor.

**Knowledge memory** $K = \{A_\ell, B_\ell\}$, plus the family mean $\mu$ (same shape). A task starts at $K = \mu$. Each example
writes a rank-1 change to each adapter. When the task ends, $\mu$ moves toward the task's final $K$.

**Strategy memory** $S$ holds, for each adapted layer, low-rank preconditioner factors on the input side and the output side, in a fast
part (the current family) and a slow part (the whole stream). It also holds a family count $n$, a running evidence statistic, and the
write rates. **$S$ has no path to the prediction:** it only changes how the editor writes $K$, and how it writes $S$ itself.

**Editor** $E_{\psi}$. After each example $(x_t, y_t)$, with error $e_t = y_t - \hat y_t$, input activation $h_t$ at an adapted layer
and output sensitivity $\delta_t = \partial \hat y / \partial(\text{layer output})$:

1. **Knowledge write**, a preconditioned delta rule in adapter space:

   $$\Delta W_\ell \mathrel{+}= \alpha_t\,(P^{\text{out}}_S\,\tilde a_t)(P^{\text{in}}_S\,\tilde b_t)^\top,
   \qquad P_S = c\,I + U^{\text{fast}}U^{\text{fast}\top} + U^{\text{slow}}U^{\text{slow}\top}$$

   $\tilde a_t, \tilde b_t, \alpha_t$ are small-network outputs of $(\delta_t e_t,\ h_t,\ e_t,\ \text{marks},\ \text{summaries of } S)$.
   The rank is then cut back to 4. With $\tilde a = \delta e$, $\tilde b = h$ and $P = I$, this is exactly SGD on a LoRA: the
   conventional baseline is a special case.
2. **Strategy write**, at each task end, from the task's change $\hat z = K_{\text{end}} - \mu$:

   $$U^{\text{fast}} \leftarrow \text{Oja}_{\eta_n}\big(U^{\text{fast}},\ E^{\text{dir}}_{\psi,S}(\hat z)\big),\qquad
   \mu \leftarrow \mu + \eta'_n(K_{\text{end}} - \mu),\qquad n \leftarrow n + 1$$

   with $\eta_n, \eta'_n = E^{\text{rate}}_\psi(n, \text{evidence})$. The slow factor is updated the same way with its own rate.
   **This is where the editor changes its own adaptation mechanism.** The preconditioner it will use for the next task is
   written by the editor itself, and so is the rate at which it rewrites that preconditioner.
3. **Evidence gate**, on each example of a new task:

   $$g_t = \sigma\!\big(E^{\text{gate}}_\psi(\ell_t,\ \text{mark}_t,\ \text{use}_t)\big),\qquad
   \ell_t = \log\frac{p(y_{1:t}\mid S,\mu)}{p(y_{1:t}\mid S_0,\mu_0)}$$

   $$U^{\text{fast}} \leftarrow g_t U^{\text{fast}},\quad \mu \leftarrow g_t\mu + (1-g_t)\mu_0,\quad n \leftarrow g_t n$$

   The gate leaves $U^{\text{slow}}$ alone (the shared plane in linked streams). It is an approximate Bayesian changepoint test, in the
   spirit of MOCA.

**Knowledge and strategy are separated by construction.** Before the first example of a task, the prediction is $f_\theta(x;\mu)$,
which does not depend on $S$. Two lifetimes with the same $\mu$ make the same starting prediction, so a difference in their later
learning can only come from $S$: mechanism, in the Phase 1 sense. Any pair $(K \text{ from lifetime A},\ S \text{ from lifetime B})$ is
also a valid model state. That makes the Waiting-for-Gödel editor swap exact here, where for black-box networks we needed the
matched probe.

## How it addresses the two Phase 2 failures

All of the following uses the linearization $\hat y(x;z) \approx \hat y_0(x) + g(x)^\top z$ in adapter coordinates $z$. For the
linear tasks this is close to exact. A family is then a Gaussian prior $z \sim N(\mu_F, \Sigma_F)$, and the Bayes update after
examples $X, y$ is

$$z = \mu_F + \Sigma_F X^\top (X\Sigma_F X^\top + \sigma^2 I)^{-1}(y - X\mu_F)$$

The mean $\mu_F$ is knowledge (it sets the starting prediction). The covariance $\Sigma_F$ is mechanism (it decides which
directions learn quickly). The knowledge write above is this update computed one example at a time, recursive-least-squares style,
with $P_S$ in the role of $\Sigma_F$.

### Negative transfer: global, evidence-driven forgetting with a reachable fresh state

**Why a delta rule keeps old families.** DeltaNet's update is $W \leftarrow W(I - \beta k k^\top) + \beta v k^\top$. After a new
task's examples with keys $k_1, \dots, k_n$,

$$W_{\text{after}}\,u = W_{\text{old}}\,u + (\text{new content})\,u \qquad \text{for every } u \perp \text{span}(k_1,\dots,k_n)$$

Old content is erased only along the keys the new examples happen to use. A task has 3 examples, and each head's key space has 16
dimensions, so at least 13 dimensions per head keep the old family untouched. The leftover interference grows with the stored
old content, which grows with the number of old tasks. An announcement is only an extra input on the new family's first example,
which still writes along a single key, so it cannot clear the memory either. That
matches all three Phase 2 observations: the harm grows with old tasks, it is in the mechanism, and it persists when the switch is
announced. The Transformer escapes because attention can down-weight all old tokens at once.

**What the design changes.** The gate removes the old family's state in every direction at once ($U^{\text{fast}} \leftarrow g\,U^{\text{fast}}$),
however few examples the new task has. The fresh state $(\mu_0, S_0)$ is exactly reachable, because the memory is an additive
low-rank change to a frozen backbone and the fresh learner is the zero change. If the gate behaves like a Bayesian mixture over
"same family" and "new family", with switch probability $h$, the standard mixture bound gives

$$\text{loss}(\text{model}) \le \text{loss}(\text{fresh learner}) + \log(1/h) \quad \text{(cumulative log loss, per switch)}$$

That bound does not depend on how long the old family lasted, unlike the delta-rule interference. Gain lost to false alarms
scales with the false-alarm rate, not with a fixed schedule, which is how it should improve on the restart baseline.

**The cheap alternative this predicts.** A global gate alone should fix the announced case. Gated DeltaNet (Yang et al., ICLR 2025)
has exactly that, a data-dependent decay $W \leftarrow \alpha_t W(\dots)$. It is therefore a required baseline. If it removes the
harm as well as this design does, the design adds nothing on negative transfer.

### Saturation: a write rate that the learner sets for itself

**Why constant-rate memories stop improving.** Family structure is learned from per-task estimates $\hat z_i$, with
$E[\hat z \hat z^\top] = \Sigma_F + C$. A memory that writes at a constant rate $\beta$ is an exponential average: its estimate
of $\Sigma_F$ keeps a variance proportional to $\beta / (2 - \beta)$, however many tasks it has seen. Its effective memory is about
$2/\beta$ tasks, after which the gain stops. The ideal learner's estimate has variance proportional to $1/n$, so its error keeps
falling with every task. That is the late gain from task 4 to 12 that the networks miss.

**What the design changes.** A $1/n$ rate needs a step size that depends on the learner's own history, through the count $n$
held in $S$. DeltaNet cannot do this: its $\beta_t$ depends only on the current token, and the inputs carry no position. Here
$\eta_n = E^{\text{rate}}_\psi(n, \cdot)$ can learn $1/(n+1)$. Then the estimate is consistent and the late gain keeps the ideal's
$1/n$ shape. The gate also resets $n$, so plasticity jumps back up after a switch and falls as evidence builds, like a Kalman gain.
**One state therefore drives both fixes:** the evidence that decides whether to forget also decides how fast to learn.

**Why the Transformer is a weaker case for this argument.** Uniform attention already averages over all past examples. But it
has to infer each past task's estimate and their second moments implicitly, from raw examples, within 4 layers. In this design
the task estimate $\hat z_i$ is an explicit object (the knowledge memory at task end), so the second-order statistic is one write
away. That is a hypothesis, not a derivation. The fixed-editor control below tests it.

### Where it may fail

- `two-lines` needs a two-part prior, and one Gaussian with a low-rank covariance cannot represent it. The ceiling gets 76% and
  the training-kinds ideal 58%. Only the editor's nonlinearity could get past a single Gaussian.
- `ellipsoid` can show no failure, because training cannot teach it (Phase 2).
- For linear-Gaussian families, the design comes close to building in the ideal algorithm. The hand-coded baseline below
  measures how much comes from that alone.

## Training objective

- **Loss:** the same as Phase 2. Squared error on query points after 0 to 6 examples of every task in the stream, from the same
  generator (`p2_tasks.batch`, `switch` condition, unlinked and linked streams), batch 96, Adam with the same cosine schedule.
  Gradients flow through the whole stream: 48 writes, 16 task ends.
- **Only $\psi$ is trained.** The backbone is frozen, and the memories are lifetime state.
- **No auxiliary losses.** The gate, rates and write directions are learned from prediction error alone, so nothing tells the model
  where switches are beyond the same marks the baselines get.
- **Bounds:** fixed ranks, Frobenius-norm clipping on $K$ and $S$, and gate and rates squashed into (0, 1).
- **Matched budget:** trained for the same steps as the Phase 2 main runs (20,000), with the learning rate picked from the same
  3-value grid on the same 5,000-step budget. Backbone pretraining counts in the compute total.

## Comparisons

**Simple alternatives**, no new idea:

| Code | Alternative | New training |
|---|---|---|
| B1 | Conventional LoRA: same frozen backbone and adapter, plain SGD on each task's examples (rate and steps tuned). Variants: reset per task, carried over, reset at announced switches | no (tuning only) |
| B2 | **Fixed learned editor:** the same editor writes $K$, with no strategy memory. This is the MEND / Text-to-LoRA family of methods, run online | yes |
| B3 | Switch-aware resets: oracle reset at announced switches, and restart every 4 tasks, applied at evaluation to every model | no |
| B4 | **Gated DeltaNet:** Phase 2's DeltaNet plus a data-dependent forgetting gate | yes |
| B5 | DeltaNet, SRWM, Transformer: the Phase 2 checkpoints at 20,000 and 40,000 steps | no |
| B6 | Hand-coded empirical Bayes on raw inputs: Gaussian family prior, $1/n$ rate, Bayesian changepoint gate | no |

**Incremental ablations**, each adding one part, so each step tests one claim:

| Step | Adds | Should improve, if the reasoning is right |
|---|---|---|
| L0 = B1 | LoRA with SGD | (reference) |
| L1 = B2 | learned editor | within-task learning |
| L2 | strategy memory, constant rate | within-family gain, attributed to mechanism |
| L3 | rate set from the editor's own state | late gain (saturation) |
| L4 | evidence gate | harm after a switch, with the gain kept |
| L5 = full | slow strategy memory | linked `ellipse` |

Two side ablations: **one shared memory** (strategy and knowledge merged, so the strategy part can affect predictions directly,
SRWM-like), which tests whether the separation matters; and an **unfrozen backbone**, which tests what freezing costs.

## Measures and decision rules

All Phase 2 rules are reused unchanged (`p2_rules.py`): entry check, harm, gain, late gain against both ideals, recovery, the
matched probe. Two additions:

- **Exact editor swap**, possible because the memories are separate: $K$ from a fresh lifetime with $S$ from an experienced one, and
  the reverse.
- **Second-order test** (exploratory, not a pass criterion): swap only the strategy-writing state ($n$, evidence, rates) between
  experienced and fresh copies, keeping $S$'s content. If the experienced writer makes $S$ improve faster afterwards, the
  improvement has improved itself.

One deviation from Phase 2, logged in advance: no `stay` runs are trained, so "keeps the gain" means a within-family gain after
12 tasks on `line`, `plane` and `mean` at least as large as Phase 2's Transformer `switch` runs at the same steps.

**Stage 1 succeeds** if the full model, in all 3 seeds:
1. passes the entry check;
2. has harm **solved** by the Phase 2 rule, while keeping the gain;
3. has late gain **above 50% of the training-kinds ideal's** on at least one of `plane`, linked `ellipse` and linked `mix`, where every
   Phase 2 network was below;
4. beats both B2 and B4 on criterion 2 or 3, with intervals that do not overlap.

| Stage 1 outcome | Reading | Next |
|---|---|---|
| Succeeds | the split memory does something the simple alternatives don't | Stage 2: ablation ladder, to attribute it |
| B4 removes harm as well | negative transfer has an existing fix | the claim narrows to saturation |
| B2 matches the full model | self-modification isn't needed at this scale | stop and report |
| B6 matches the full model | the gain comes from the hand-coded algorithm, not learned self-improvement | report it as such; no RSI claim |
| Fails the entry check, or training is unstable | – | stop and report; at most one revision, logged |

## Smallest meaningful experiment

| Stage | Work | Runs | CPU-hours | Elapsed, 5 jobs |
|---|---|---|---|---|
| 0 | Build, tests. Rules labelling hand-built learners (reused). Backbone pretraining, 1 per seed. Check that B1 with SGD passes the entry check on the frozen backbone. Time 200 steps | 3 short | under 2 | about 1.5 h |
| 1 | Full model, B2, B4; 3 seeds, 20,000 steps; tuning for the full model (3 × 5,000 steps; B2 shares its rate, B4 uses DeltaNet's). B1, B3, B5, B6 at evaluation only | 12 | 15 to 30 | 4 to 7 h |
| 2, only if Stage 1 succeeds | L2, L3, L4, one shared memory; 3 seeds | 12 | 15 to 30 | 4 to 7 h |
| 3, only where a rule requires it | doubled training (40,000 steps), as in Phase 2 | – | – | – |

The model's cost per step is an estimate, put at 0.2 to 0.5 CPU seconds against DeltaNet's 0.34. Stage 0 measures it.
**Stop points:** Stage 1 projects over 10 hours; the frozen backbone with plain SGD fails the entry check; the rules mislabel a
hand-built learner. Laptop only, at most 5 jobs, the same heat and battery limits as Phase 2. The TITAN RTX is not needed at this
size; I would time it first if a later stage grows.

## Novelty: what is new, and what is not

**Not new on its own**, with the closest prior work:

| Ingredient | Prior work |
|---|---|
| Self-modifying weights | SRWM (Irie et al. 2022); self-referential meta-learning (Kirsch and Schmidhuber 2022) |
| A model that learns its own update algorithm, with memory at several speeds | Titans, and Nested Learning / Hope (Behrouz et al., NeurIPS 2025): the closest work. I have read only the abstract and the blog post so far |
| A global forgetting gate on a delta-rule memory | Gated DeltaNet (Yang et al., ICLR 2025); Gated DeltaNet-2 (2026) separates erase from write |
| Meta-learning with Bayesian changepoint detection | MOCA (Harrison et al., NeurIPS 2020) |
| A learned editor or hypernetwork that writes low-rank adapters | MEND (Mitchell et al. 2022); Text-to-LoRA (Charakorn et al., ICML 2025) and Doc-to-LoRA (2026); HyLoVQA and CLASP (2026); Microfitting (2026). In all of these the editor is fixed once trained |
| Preconditioners and $1/n$ rates | recursive least squares, Kalman filtering, Robbins–Monro: textbook |

**Possibly new**, in order of how strongly I would defend it:
1. **A typed, bounded self-modifying memory in which the strategy part has no direct path to the prediction.** That makes
   "the learning mechanism improved" a property you can check with an exact component swap, not just infer.
2. **One evidence state that drives both forgetting and plasticity,** aimed at negative transfer and saturation together. Each
   half exists separately (gating; learned rates).
3. **An evaluation against ideal learners** that separates adaptation failure from missing information, with the same rules for
   every model.

So the novelty rests on the combination and on the evidence, not on any single part. That makes Stage 1's comparison with
B2 and B4 the real test of whether there is anything here.

**Before any write-up,** Nested Learning and "Fast Weight Attention for Continual Learning" (2026) need a full read, which I have
not done.

## Limits accepted in advance

- Linear tasks, 4 input dimensions, small networks. A Gaussian family prior is close to the truth for most training kinds, which
  favours this design. B6 and the held-out non-Gaussian kinds are there to show how much.
- Twenty thousand steps and one learning rate per model. As in Phase 2, failures count only if they survive doubled training.
- The mathematical arguments explain the Phase 2 failures and show the design *can* represent the fix. They do not show it will
  learn it.

## Sources checked for novelty (2026-12-20)

- Nested Learning / Hope: https://arxiv.org/abs/2512.24695 and https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/
- Gated DeltaNet: https://arxiv.org/abs/2412.06464 ; Gated DeltaNet-2: https://arxiv.org/abs/2605.22791
- MOCA: https://arxiv.org/abs/1912.08866
- Text-to-LoRA: https://arxiv.org/abs/2506.06105 ; Doc-to-LoRA: https://sakana.ai/doc-to-lora/
- CLASP: https://arxiv.org/abs/2610.01331 ; HyLoVQA: https://arxiv.org/abs/2605.22035 ; Microfitting: https://arxiv.org/pdf/2611.20258
- Fast Weight Attention for Continual Learning: https://arxiv.org/pdf/2608.27763
- MEND (Mitchell et al., ICLR 2022): cited from memory, not rechecked
