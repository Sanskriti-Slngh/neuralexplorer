# Task 9A design (revision 2): measuring successive improvement headroom, with references and controls

**Status:** design only, for review. Branch `design/task9`, 2026-12-30.
- **Not done:** no training, no GPU or CPU experiments, no new data, no ARC access.
- **History:** revision 1 was `777ae16`; no earlier 9A or 9B document existed.

**What revision 2 changes**, following the reviewer's direction to prioritise the ARC environment, keep programs hidden, and not retrain the generator on flood fill:
- **Primary application:** the hierarchical ARC-Mini curriculum (`TASK9B_DESIGN.md` revision 2), in new §7A.
- **New references:** per-task references (TTT-style per-task fine-tuning, single-puzzle learning in the style of CompressARC), and a **fixed-global-modification** reference R-global with its capture ratio κ_G.
- **New controls:** an explicit **memorisation** protocol (D8) and **global-vs-task-specific** decomposition (D9).
- **Gates:** two new admissibility gates (A8, A9).
- **Flood fill:** demoted to an optional diagnostic of the working hypothesis that flood fill lacks successive headroom (§7). No generator retraining on flood fill follows from it under any outcome.

**The question.** The Task 8 lifetimes plateaued after at most two certified commits (`TASK8_REPORT.md` §6). Before any generator is retrained, establish whether the environment still contains **successive** improvement headroom once earlier improvements have been absorbed. The plateau could reflect:
- **generator failure:** the improvements exist, but the frozen proposer does not find them;
- **environmental saturation:** no meaningful improvement remains for any optimiser;
- **both.**

The diagnostic uses strong conventional optimisers as references. It does **not** assume that training the generator on drifted weights would help.

## 0. Summary

1. **Four quantities, defined separately (§2).** They can move independently, and none is inferred from another:
   - initial reasoning competence C;
   - remaining improvement headroom H;
   - successive reasoning-model improvements (the increment profile h_k, its novelty ν_k, and enablement E);
   - learning-mechanism improvement (Δφ, measured with θ held fixed).
2. **Honest-base rule (§3).** Headroom counts toward RSI only if it remains:
   - after the base has been trained to convergence on its own distribution,
   - with the strongest affordable generic objective,
   - and after a continued-pretraining control.

   The initial model is never weakened to create headroom.
3. **Reference optimisers (§4).** Ten classes: rank-r trust-region edits (the generator's own edit class at its best), the best fixed global modification, per-task adaptation (TTT-style, single-puzzle), up to unconstrained full-parameter training. Each is tuned on development data and given at least the compute of any mechanism it is compared with.
4. **The headroom ladder (§5).** From each starting state, apply successive bounded improvements found by the reference optimiser. Each gain is split into:
   - **more of the same direction** (scale);
   - **new directions** (gain orthogonal to what has already been absorbed).

   Pairwise factorial runs measure **enablement**: whether absorbing improvement A creates gain available to B.
5. **Attribution (§6).** A decision table assigns the plateau to generator failure, edit-class limitation, step-size limitation, environmental saturation, or a combination. It also states the **only** conditions under which retraining the generator on drifted weights is justified.
6. **Applications.**
   - **ARC-Mini (§7A, primary):** the honest base of `TASK9B_DESIGN.md`, on its lifetime-mini and devval partitions.
   - **Admissibility gates A1–A9 (§8):** an environment must pass them **before** any learning-mechanism training or RSI experiment.
   - **Flood fill (§7):** **optional**, a diagnostic of the flood hypothesis on existing checkpoints only (about 50 GPU-min core). It is not a prerequisite for the ARC work.
7. **Controls against memorisation and fixed global modifications (§5 D8–D9).**
   - **Fixed global modifications:** the best *single, task-independent* modification for the whole lifetime distribution (R-global) is a mandatory reference. An environment where it captures most of the headroom (κ_G > 0.5) fails admissibility.
   - **Memorisation:** gains must survive the memorisation controls: new-structure against resampled-instance gaps, shuffled demonstrations, query-only probes, and identity-free inputs.

## 1. Evidence so far (results preserved; not re-interpreted beyond what they show)

| source | measurement | what it says about headroom |
|---|---|---|
| 7-PoC / 7B (val_in) | S0 (loop-8 objective): W 4.54, T_dep 8. C1 (rank 4, τ 0.1): W ≈ 1.9, T_dep 4. **S1 (4,800 full-parameter multi-depth steps): W 0.67, T_dep 2**, acc8 1.000. | **Large total headroom beyond C1** for full-parameter generic efficiency training. S1 lost retention on 3-sided grids (a coverage defect). |
| 7-PoC-D | C1's exact edit is unreachable in 4 steps at the actual scale; the update scale binds. | Some of the gap between the generator and C1 is **step size**, not direction. |
| 7H-C | Rank-4 family edits continued from C1 (250 steps) gained 0.06–0.33 loops over an equal-compute control. SH was still improving. Off-family, specialists were often worse than C1. | Small family-specific headroom **beyond C1, within the edit class**; possible interference between families. One seed; not converged for SH. |
| Task 8 | PSV heads at drift 0.05–0.075: eval W 2.96, T_dep 6 (Task 8 eval set). The generator's gate pass rate fell from 1.00 to 0.005 by drift 0.05. Successive commits have cosine 0.993. | The **proposer** stopped. Whether headroom remained **at the head**, in the edit class, was never measured. |

**What this evidence does not settle:**
- **S0 is not an honest base for efficiency claims.** It was trained to be correct at loop 8, not to be fast. Much of S0's depth headroom is **objective-mismatch headroom**: one generic change of objective (S1) captures it.
- **The Task 8 lifetimes may have measured mostly that generic headroom.** If so, the PSV heads were taking small, parallel steps toward it.
- **Gaps in the measurements:**
  - nobody has measured what remains after S1-type training on lifetime-distribution splits;
  - nobody has measured the composition of the remaining gain (scale vs new directions);
  - W values from 7B val_in and the Task 8 eval set are on **different sets**. §7 re-measures every starting state on one common fresh set.

## 2. Definitions

**Deployment metric.** For a state θ on split s, M_s(θ) is the triple:
- T_dep at the common target α_s (first loop with accuracy ≥ α_s);
- W (wrong-loop area);
- exit loops under the stability-exit policy.

Each is always reported with correctness at exit and retention. An improvement must be **non-inferior on correctness, retention and anchor at margin 0.02** (the PSV margins). α_s is fixed per split from the honest base (§3) on validation, before any reference runs.

| quantity | definition | depends on | does *not* imply |
|---|---|---|---|
| **C: initial reasoning competence** | M_s(θ₀) and acc_s(T) for every split (familiar, held-out compositions, lengths, operands), where θ₀ is an honest base (§3) | the base and its pretraining | anything about headroom |
| **H: remaining improvement headroom** | H_s^X(θ) = M_s(θ) − M_s(R_X*(θ)), where R_X*(θ) is the best state that reference class X (§4) reaches from θ on fresh lifetime-distribution data under the non-inferiority constraints. Reported per class: H^edit, H^dense, H^full; plus H^floor against the best observed or analytic floor. | θ, the reference class, the data, the compute | that any *successive*, *bounded* or *self-discovered* path reaches it |
| **successive reasoning-model improvements** | a sequence θ_{k+1} = θ_k + Δ_k of bounded improvements, each measured relative to θ_k:<br>• increment profile h_k = M(θ_k) − M(θ_{k+1});<br>• novelty ν_k = fraction of h_k obtained with Δ_k restricted to the orthogonal complement of span{Δ_<k} and of previously committed directions;<br>• enablement E(B\|A) = gain_B(θ + Δ_A) − gain_B(θ) | the environment's structure | that a learned mechanism finds the increments |
| **learning-mechanism improvement** | change in the rate at which mechanism φ turns experience into θ-improvement, from a **fixed** θ_ref (the Task 8 §7.2 transplant): gain per experience, per adaptation FLOP and per certified commit, on held-out lifetimes. **Mechanism headroom** = the gap between φ's curve and the reference optimisers' curves at matched experience and compute. | φ | any θ-improvement |

**What counts as genuine successive improvement.** For k ≥ 2, the increments must keep a meaningful **new-direction** gain (ν_k·h_k ≥ θ_inc). An environment where h_k > 0 only along the already-absorbed direction contains **one improvement taken in steps**, not successive improvements. Such an environment does not test RSI, however many commits it yields.

**Thresholds** (fixed before any run; each checked for attainability against measured noise and headroom before its stage, the 8A V0 rule):
- θ_inc = 0.25 loops of W, or one T_dep step at α_s, with CI > 0. This is the 7H-C threshold.
- **Certifiable increment:** an increment whose measured paired mean and variance imply that PSV acceptance at α_i needs at most the decision, retention and anchor units the target environment supplies per window. The estimate uses the e-process growth rate, cross-checked by simulation with the `psv.py` code.

## 3. Honest-base rule: no artificial weakening

1. **Convergence.** The base is trained on its pretraining distribution until a preregistered plateau criterion holds: the validation metric changes by less than a set δ (with CI) over the last 20% of steps. A **continued-pretraining control** must also show that 2× more training gains less than θ_inc.
2. **Strongest affordable generic objective.** If a generic objective is known to capture headroom cheaply (multi-depth supervision; length-proportional step-count supervision), it belongs in the base. Headroom that it removes is **generic headroom**, reported but not counted as RSI headroom. This is the 7A precedent (S1 as the primary base) and the 7B lesson.
3. **No handicaps.** None of the following is allowed relative to a standard pipeline for the same compute:
   - reduced capacity;
   - truncated training;
   - removed coverage;
   - withheld pretraining families;
   - injected noise;
   - a deliberately mismatched objective.

   Coverage defects are fixed, not exploited. S1's 3-sided-grid failure is fixed by adding family B.
4. **Where RSI headroom may legitimately come from:** only from the **lifetime distribution differing from the pretraining distribution**, through:
   - unseen compositions;
   - longer programs;
   - held-out structure classes;
   - new operands;
   - reorderings where shortcuts pay off more.

   That split is fixed before any model is trained, and applies identically to every reference.
5. **Reporting.** The base's learning curve, the plateau test, and the continued-pretraining control are reported with every headroom number.

**Undertraining headroom.** Headroom that R-cont (§4) removes is labelled undertraining headroom. It is excluded from RSI claims.

**Consequence for flood fill.** S0 is not an honest base for efficiency headroom. The honest flood base is S1⁺: the S1 recipe plus family B coverage. Task 8 results are preserved as they are, but their headroom is re-labelled in §7 according to this rule.

## 4. Reference optimisers (strong conventional optimisation)

Every reference:
- trains on **fresh, abundant** lifetime-distribution data, not few-shot supports;
- gets its own learning-rate grid on development data;
- uses at least 2 restarts, keeping the best on development data;
- logs its convergence: if it is still improving at the end, its result is a **lower bound** on headroom;
- gets at least the compute of any mechanism it is compared with.

| id | class | parameterisation | role |
|---|---|---|---|
| R-cont | continued pretraining | same data, objective and optimiser as the base, equal compute to a lifetime | undertraining control (§3) |
| R-gen | generic efficiency training | full parameters, multi-depth + length-proportional objective, coverage-complete | generic-headroom reference |
| R-edit(r, τ) | **the generator's edit class at its maximum** | a rank-r LoRA edit with the trust region measured against **current** norms, optimised directly with dense Adam on the factors. Long schedule; correctness/retention hinge as in C1's objective. | the most any proposer *in this edit class* could deliver (C1 is one instance: r = 4, τ = 0.1, from S0) |
| R-dense(τ) | full-rank edit with trust region τ | dense ΔW, same τ | removes the rank limit, keeps the step-size limit |
| R-full | full-parameter fine-tune | unconstrained except retention monitoring | headroom ceiling for conventional training |
| R-full-long | R-full at 2–4× compute | | checks that the ceiling has converged |
| R-spec | class or family specialists | R-edit restricted to one family or class | specificity; the components for enablement |
| **R-global** | **the best fixed global modification** | One task-independent edit (rank-r, τ-bounded; plus a dense variant) trained on the **whole** lifetime-distribution pool and then frozen. C1 is the flood-fill instance. | The "single fixed modification" bar. Capture ratio κ_G = gain(R-global) / H^full. |
| **R-TTT** | per-task conventional adaptation | On each task: fine-tune (LoRA and dense, K ∈ {4, 16, 64} steps) on its demonstrations, with D4 and colour augmentations and leave-one-out demonstration targets (the test-time-training recipe of arXiv:2411.07279, adapted to our backbone) | Per-task headroom. The strong conventional reference for the learning mechanism. |
| **R-1puz** | single-puzzle learning | CompressARC-style per-task optimisation from the base, with no cross-task learning | The "learning from one task only" reference |

## 5. Diagnostic protocol: the headroom ladder

All measurements use paired, fresh episodes on one common evaluation set per environment. Seeds are the clusters for the bootstrap. Retention and anchor suites cover the base distribution.

**D1. Total headroom.** For each starting state s, measure C (if s is a base), H^edit(s) for r ∈ {4, 8} and τ ∈ {0.05, 0.1}, H^dense(s), H^full(s), and H^floor(s).

**D2. Successive ladder.** From s, for k = 1, …, K (K = 3):
1. Run R-edit(r, τ) from θ_{k−1} with norms refreshed to θ_{k−1}.
2. Accept Δ_k only if it passes non-inferiority on a fresh validation stream with large n (an offline stand-in for PSV).
3. Measure three variants:
   - **(a) free:** Δ_k unconstrained in the edit class;
   - **(b) orthogonal:** Δ_k restricted, for each matrix, to the orthogonal complement of span{Δ_<k} and of directions committed before s, such as C1 or the PSV entries. This is **new-direction headroom**;
   - **(c) scale:** a line search on c·Δ_{k−1}, with c ∈ (0, c_max] under τ. This is **same-direction headroom**.
4. Report h_k^free, h_k^orth, h_k^scale, ν_k = h_k^orth / h_k^free, the cosine between successive increments, drift, and retention.

**D3. Capture ratios.**
- κ₁ = h₁^free / H^full(s): how much a single bounded modification captures.
- κ_{≤k}: the cumulative capture after k increments.
- **Single-modification signature:** κ₁ ≥ 0.7 and h₂^orth < θ_inc.

**D4. Enablement factorial** (in environments with separable sub-skills, families or classes, a and b). Train R-spec on a and on b from θ, then on b from θ + Δ_a and on a from θ + Δ_b.
- E(b|a) = gain_b(θ + Δ_a) − gain_b(θ), and symmetrically.
- E > 0 (CI) means **unlocking**; E < 0 means **interference**; E ≈ 0 means additive.
- On flood fill, the 7H-C cross-family matrix predicts interference. On 9B, the abstraction DAG predicts which pairs should unlock (9B §3). That prediction is tested here, not assumed.

**D5. Attribution at drifted heads.** At each Task 8 PSV head, compare:
- what the frozen generator proposed (the existing gate pass rate and the T1 gain-over-head in `runs8/analysis.json`);
- with h₁^free, h₁^orth and h₁^scale from D2 on the same distribution.

**D6. Depth floors.** For each split, the floor is the best T_dep and W observed across all references, including R-full-long. Floors are analytic where the environment defines them (9B), with the stability exit's minimum of 2 loops as a hard bound. H^floor separates "no optimiser found more" from "no more exists".

**D8. Memorisation controls** (every reported gain must pass them; research-only metadata is used only on the analysis side):
1. **Structure gap.** Gain on *new-structure* episodes (held-out compositions, predicates or parameters) against *resampled instances of trained structures*. A gain confined to resampled instances is labelled **memorisation of structure** and does not count as headroom realised.
2. **Shuffled demonstrations.** Replace an episode's demonstrations with those of another episode (another family). Accuracy must fall to the trivial-heuristic level. Otherwise the gain does not depend on the demonstrations: it is a family-identity or query shortcut.
3. **Query-only probe.** Blank the demonstrations. Group-level accuracy on contrastive groups must be 0.
4. **No identity input.** Verified by the data-path unit test (9B §4). The ARC literature documents puzzle-identity dependence (arXiv:2512.11847).
5. **Fresh-unit isolation.** No episode used for learning is used for evaluation or PSV evidence (the Task 8 evidence registry). Program-equivalence deduplication runs across splits.
6. **Repeated-exposure test.** In lifetimes, compare performance on re-presented experiences with fresh experiences of the same structure. A large gap with no fresh-structure gain is memorisation.

**D9. Global versus task-specific versus successive decomposition.** From a state s:
- **H^global = M(s) − M(R-global(s)):** what one fixed modification captures.
- **H^task = M(R-global(s)) − M(R-TTT applied to R-global(s)):** what per-task adaptation adds beyond the best global fix.
- **Successive:** the D2 ladder run from R-global(s), not from s. It measures improvement still available **after** the best fixed global modification has been absorbed.

The flood-fill result, where C1 beat every per-task policy (7S), is the pattern A9 tests for: H^task ≈ 0 with κ_G ≈ 1.

**D7. Mechanism headroom.** Measure each reference's gain against experience curve under the same few-shot access the mechanism has: LoRA-Adam and dense Adam with K steps on each experience's support. Compare these with the generator's curve at matched experience and adaptation FLOPs. This is the baseline any later Δφ claim must exceed (Task 8 §7.2). It is a reference curve, not an RSI result.

## 6. Attribution decision table

Applied separately at each drifted head (D5) and summarised across heads and seeds.

| observation | attribution | what it implies |
|---|---|---|
| H^full(head) < θ_inc | **environmental saturation** (at this metric and distribution) | No proposer can help. Retire the environment for RSI, or change the lifetime distribution (§3.4); do not retrain the generator. |
| H^full(head) ≥ θ_inc, but h₁ in R-edit and R-dense < θ_inc | **edit-class limitation** (rank, τ, or consolidation) | Retraining the generator inside the same edit class cannot help. The question becomes the edit class, which needs approval. |
| h₁^free ≥ θ_inc, but h₁^orth < θ_inc and h₁^scale ≈ h₁^free | **step-size limitation along the absorbed direction** | A larger certified step (trust-region schedule, consolidation scale) recovers it. Generator retraining is not needed. Also implies one improvement, not successive ones. |
| h₁^orth ≥ θ_inc (certifiable), and the generator's pass rate ≈ 0 | **generator failure** (proposer) | Retraining the proposer is justified **only if** H^orth also persists for k ≥ 2 (successive headroom). Otherwise retraining buys one more commit. |
| h_k^orth ≥ θ_inc for k ≥ 2, and E > 0 for some pairs | **genuine successive headroom** | The environment is suitable for RSI. The plateau is attributable to the proposer to the extent of its shortfall from h_k. |
| mixed: h₁^orth ≥ θ_inc at the head but ≪ H at S0 | **both** | Report the shares: the generator's shortfall (h₁^orth against what it proposed) and the saturation share (H(S0) − H(head) not explained by the committed gain). |

**When retraining the generator on drifted weights is justified** (all four must hold):
1. h_k^orth ≥ θ_inc at drifted states, for k ≥ 2;
2. the frozen proposer fails to produce it;
3. the headroom is not scale-only;
4. the environment passes A1–A9 (§8).

Otherwise the expected outcome of retraining is, at best, one or two further commits along the same direction.

## 7A. Application 1 (primary): the hierarchical ARC-Mini curriculum

**Starting states:**
- the honest base θ₀ of `TASK9B_DESIGN.md` §6.3;
- R-global(θ₀);
- states along the R-edit ladder.

**Data:**
- **Data for the references:** fresh episodes from the v3 lifetime-mini partition (held-out compositions, L3 at large k, held-out L4 combinations, L5 parameter-panel and rule-of-rules families).
- **Development:** devval families for tuning.
- **Retention and anchor:** fresh base-partition episodes.

**Order of measurement** (stop at the first failed gate):
1. Measure C on every split, with and without R-TTT.
2. Run R-cont and R-gen (generic and undertraining headroom).
3. Run R-global; compute κ_G (A3) and H^task (A9).
4. Run the D2 ladder from R-global(θ₀): free, orth and scale, K = 3.
5. Run D4 enablement on the 9B §3.6 predicted pairs (two unlocking pairs, one additive control).
6. Run the D8 memorisation controls on every gain.
7. Compute the D6 floors. The analytic shortcut depths of L3 families are research-only metadata used only for H^floor.
8. Run D7 mechanism-headroom curves: R-TTT and R-1puz against experience. These are the bar for Stage 1d.

**Budget:** part of `TASK9B_DESIGN.md` §10, step 1c (about 60 GPU-min), after the base.

**Programs stay hidden.** References train only on grids, as the model would. Program metadata stratifies the *analysis* only.

## 7. Application 2 (optional): flood fill, a diagnostic of the flood hypothesis on existing assets

This application only tests the working hypothesis that flood fill lacks successive headroom, using existing checkpoints. **No generator is retrained on flood fill under any outcome.** It can be skipped without affecting the ARC programme.

**Starting states** (all existing except S1⁺):

| state | source | purpose |
|---|---|---|
| S0 | `runs5dr/ckpt/flood_original_step5000.pt` | objective-mismatched start (Task 8 start) |
| S0 + C1 | `runs7poc/ckpt/C1.pt` | fixed control |
| PSV head, drift 0.05 | `runs8/lifetimes/interleaved_s0_L800/psv_store` (rebuilt bit-exactly, hash-checked) | the plateau state, one commit |
| PSV head, drift 0.075 | `runs8/lifetimes/interleaved_s2_L800/psv_store` | the plateau state, two commits |
| S1 | `runs7b/ckpt/S1.pt` | generic-efficiency state (with its 3-sided defect) |
| S1⁺ (optional; new training) | S1 recipe + family B coverage, 4,800 steps (about 250 GPU-s) | **the honest flood base** (§3) |

**Data:** fresh flood episodes at new offsets (1,000,000 and above): families R, SH, RM, DN, plus base family B for retention and anchor. One common evaluation set: 64 episodes × 32 queries per family. No sealed set is used (the 7B sealed sets are spent).

**Core set** (about 50 GPU-min; about 0.5 s per step, from the 7H-C timing). D1 and D2 in the core use r = 8 and τ = 0.1 only; the other (r, τ) settings of D1 belong to the extension:

| block | runs | estimate |
|---|---|---|
| D1 + D2 from the PSV head at 0.05: free / orth / scale, K = 3, r = 8, τ = 0.1 | 5 × 400 steps | 18 min |
| D1 + D2 from S0 + C1 | 5 × 400 steps | 18 min |
| D1: R-full and R-dense from the PSV head | 2 × 400 steps | 7 min |
| evaluation (all states, loops 1–8; common set) | | 5 min |

**Extension** (about 70 GPU-min more, only if the core result is ambiguous):
- the 0.075 head and S1: D2;
- R-cont from S0;
- S1⁺, if approved;
- D4 enablement for 2 family pairs (SH × R, RM × DN; 8 runs);
- R-full-long from the 0.05 head.

**Stop rule.** If the core gives H^full(PSV head) < θ_inc, stop and report environmental saturation. The extension does not run.

**Expectations, written down before any run (not assumptions):**
- **What the existing evidence suggests:**
  - large H^full at S0 and at the PSV heads (S1 reached W 0.67);
  - substantial h₁^scale (C1 sits further along a partly shared direction: cosine 0.49 with the commits);
  - small h₂^orth;
  - near-saturation once S1-type training has been absorbed (T_dep 2, against a stability-exit floor of 2).
- **If confirmed:** flood fill is a **single-improvement environment**, and its overnight plateau is mostly saturation plus step size, not a failure the generator could fix.
- **The alternative this run can detect:** if h₂^orth ≥ θ_inc, the generator-failure attribution gains weight.

**What will be re-labelled.** The Task 8 PSV − S0 gains (−1.09 loops) will be reported as **objective-mismatch headroom recovered**, not as RSI evidence, if R-gen captures them.

## 8. Admissibility gates for any RSI environment (including ARC-Mini v3)

An environment is admitted for RSI experiments only if **all** of the following hold. They are measured with §5, at the honest base, before any generator or verifier is trained on the environment.

| gate | criterion |
|---|---|
| **A1 honest competence** | The base meets §3 (plateau and continued-pretraining control). Its competence is non-trivial on the lifetime splits: acc at the length-proportional budget ≥ a preregistered floor, so there is something to improve *from*. |
| **A2 residual headroom** | After R-gen **and** R-cont, H^full ≥ 2θ_inc on the lifetime splits (held-out compositions, lengths, classes). |
| **A3 no single-modification capture** | κ₁(R-edit, r = 8, τ = 0.1) ≤ 0.5 **and** κ_G(R-global) ≤ 0.5 at the base. |
| **A4 successive novelty** | h₂^orth ≥ θ_inc and h₃^orth ≥ θ_inc (CI > 0), with retention non-inferior. |
| **A5 enablement** | At least one pair predicted by the environment's abstraction structure shows E(B\|A) > 0 with CI > 0. The predicted-interference pairs are reported. |
| **A6 certifiability** | Each of the first three ladder increments is certifiable with the units a window will have (§2). |
| **A7 no trivial solution** | Every scripted heuristic of the environment is ≤ 0.2 exact on every test split (the 8A V2 rule). |
| **A8 memorisation controls** | Every gain counted under A2–A5 passes D8: the new-structure gain is ≥ θ_inc with CI > 0; shuffled demonstrations reduce accuracy to the heuristic level; query-only group accuracy is 0. |
| **A9 task-specific headroom beyond the global fix** | H^task ≥ θ_inc (CI > 0) on the lifetime splits, **and** the D2 ladder from R-global(θ₀) meets A4. Improvements must remain available after the best fixed global modification has been absorbed. |

**If A2–A5 fail at the honest base:** report that the environment lacks successive headroom. Do not weaken the base to pass them. The fix is the lifetime distribution or the environment.

## 9. What this design does not do

- It does not retrain or modify the generator, verifier or PSV.
- It does not change the protected core.
- It does not access ARC-AGI-1 or ARC-AGI-2 data. ARC-Mini v3 is built only after approval.
- It does not retrain the generator on flood fill, under any outcome.
- It does not activate recursion.
- It does not claim that a reference optimiser's improvement could be found by a learned mechanism. References bound what exists; finding it is a separate question.
- Flood results stay "not demonstrated under the tested conditions" wherever they are negative.

## 10. Budget request (for review; nothing runs until approved)

| stage | GPU | CPU |
|---|---|---|
| ARC-Mini admissibility, A1–A9 (§7A) | about 60 min (within `TASK9B_DESIGN.md` §10 step 1c) | about 5 min |
| optional: 9A-flood core (§7) | about 50 min | about 5 min |
| optional: 9A-flood extension (conditional) | about 70 min | about 3 min |

All stages run on AC power, with ledgers, stop rules and checkpointing.
