# Phase 6 pilot findings: world streams, seed 0 (2026-12-24)

These are single-seed, exploratory results. The rules are those of `research/rsi_phase6_plan.md`, fixed before training and applied unchanged. The full numbers are in `results/rsi/p6/report.txt` (`report.json`) and the references in `results/rsi/p6/refs.txt`. Validity tests (`results/rsi/p6/tests.txt`) all passed before training.

## 1. What ran

Three arms were trained on world streams, as planned and approved. No arms were added.

| Arm | Model | lr | CPU h | Final val (world, 60 ex) |
|---|---|---|---|---|
| L6 | learned bank, writable adapters (`p4-bankAI-0`) | 0.003 | 2.01 | 0.417 |
| fixL6 | same bank, adapters never written (`p4-bankfixAI-0`) | 0.003 | 1.47 | 0.414 |
| omL6 | conventional online mixture (`p4-omAI-0`) | 0.0003 | 1.65 | 0.467 |

- **Matched training:** each arm used 5000 steps, 12 streams × 480 examples per step, and 28.8 M examples.
- **Evaluation:** the paired cross evaluation used N = 300 streams per held-out class, about 10 CPU-minutes for the three arms. The Phase 5 L model (L5) was evaluated on the same world streams as a reference.
- **Total:** about 5.2 CPU-hours, within the proposed 6.5.

## 2. Decision rules

The primary cell is announced, n_t = 0. Values are early error (n = 1–3) / D, as a 4-class mean over quad, bump, abs and sine-two.

| Rule | L6 | fixL6 | omL6 | L5 |
|---|---|---|---|---|
| **S1** positive transfer (same48 − P0 ≤ −0.02, upper < 0, ≥ 3/4 classes) | **fail** 0/4; +0.136 [+0.095, +0.181] | **fail** 0/4; +0.140 | **fail** 1/4; +0.052 | **fail** 1/4; +0.062 |
| **S2** world inference | not assessed (S1 failed) | not assessed | not assessed | not assessed |
| **S3** writable representations (Δ L6 − Δ fixL6 ≤ −0.02) | **fail**: −0.004 [−0.018, +0.009] | — | — | — |
| **B1** beats conventional subspace learning (g − g_c ≥ 0.02) | **fail**: −0.185 | **fail**: −0.189 | **fail**: −0.102 | **fail**: −0.112 |
| **A1** adapter subspace capture (same − diff ≥ 0.10 and diffU2 − diff ≥ 0.10) | **fail**: +0.068 [+0.063, +0.074] / +0.084 | n/a (no writes) | **fail**: +0.024 / +0.043 | **fail**: −0.014 / −0.006 |
| **A2** components (assessed only if G6 lower bound > 0) | G6 +0.055 [+0.009, +0.096]; no component ≥ 0.5 with an interval excluding 0 except Sig (share 0.73 [0.10, 0.92]) | G6 +0.058; **Sig carries the world effect** (share 0.89 [0.62, 0.96]) | not assessed (G6 lower bound < 0) | G6 +0.031; no component meets the criterion |

**Reference learners**, on the same targets in the same cell:

| Learner | Error |
|---|---|
| fresh GP | 0.739 |
| oracle GP in U | 0.605 (ceiling c = 0.134) |
| hand-coded AGOP online subspace learner, same48 | 0.689 (g_c = +0.050 [+0.043, +0.056], g_c / c = 0.37) |
| AGOP, diff48 | 0.721 |

AGOP's metric recovers the subspace: capture is 0.57–0.62 in the same world against 0.37–0.40 in a different world.

## 3. Reading

1. **Conventional statistical learning gets positive transfer on these streams; the networks do not.** The hand-coded AGOP learner turns 48 tasks of same-world experience into a 0.050 improvement on held-out classes, 37% of the oracle ceiling. Every trained network is worse after same-world experience than with no experience: +0.05 to +0.14.
2. **World training made held-out transfer worse, not better.** The Phase 5 model, never trained on worlds, has +0.062. The world-trained banks have +0.136 / +0.140. The harm is concentrated on abs (+0.35) and bump (+0.13 to +0.16); sine-two is about neutral (−0.015).
   - **Hypothesis, not tested:** the world-trained banks learn strong within-world priors for the *training* families, and apply them to held-out families where they do not fit.
3. **There is a world-specific signal, but it sits in the learned statistics, not the adapters.**
   - Same-world experience is less harmful than different-world experience for every bank: diff48 − same48 is +0.055 for L6 and +0.058 for fixL6.
   - The swap intervention locates this effect in the slot covariances (Sig), for fixL6 by the pre-registered criterion. Swapping the adapters (swapA/resetA) does not carry it; if anything it helps slightly (−0.010).
   - By the plan's reading, Sig is the learned statistical update / learning-rule state, not world knowledge in the mean (Mu, share ≈ 0) or rates (N, share ≈ 0). This is relative to a different world; it does not make the experienced learner better than a fresh one.
4. **The adapters only weakly move toward the hidden subspace.**
   - L6 capture is 0.443 in the same world against 0.375 in a different world (chance about 0.375). The difference is clear but below the 0.10 threshold.
   - The Phase 5 model is at chance.
   - L6 and fixL6 differ by nothing measurable in transfer (S3 −0.004), so the writes the adapters make do not help prediction.
5. **Later in the target task, the harm fades.** In the secondary cells it falls to +0.056 at n_t = 12. Within the first 10 target examples, L6 same48 is slightly better than P0 (n = 10: −0.025). This is not a pre-registered result.

## 4. Status against the goal

Not met. No arm shows positive transfer to unseen problems (S1). None beats a conventional online subspace learner (B1). None writes the hidden subspace into its adapters (A1).

Per the plan, no claim of recursive self-improvement is made, and none would follow even from S1/A1 passes alone. The one positive mechanistic finding is that world-dependent information lives in the learned covariance statistics. That is a single-seed, exploratory finding about a learned statistical update. It is not evidence that the network improves its own learning algorithm.

## 5. What was not done (stops here for review)

No multi-seed replication, no new arms, no architecture or objective changes, no confirmation families. Options for the next step (each needs approval):
- **Diagnostic only, no training:** measure in-distribution world transfer (same-world experience on *training* classes) to test the hypothesis in 3.2. Its outcome would show whether the networks learned to use the world at all, or only to fit training families.
- **Design:** a held-out-class-heavy curriculum within each world, or an objective that rewards early error on a family drawn fresh in the same world, so that subspace discovery is what pays off.

## Addendum 1 (2026-12-24 01:20): diagnostic on the training classes (evaluation only, no training, no decision rules)

`experiments/rsi/p6_diag_train.py` runs the unchanged cross evaluation and references with the target classes set to the five *training* classes. Target streams are new draws, and the seeds are disjoint from the training seeds. The statistics are the same as in the pilot report. Results are in `results/rsi/p6/diag_train/report.txt`. It took 8 minutes of wall-clock time. This tests the hypothesis in section 3.2.

### Transfer on the training classes

Primary cell (announced, n_t = 0), same48 − P0:

| Learner | All 5 classes | relu | tree | sine | line | plane |
|---|---|---|---|---|---|---|
| L6 | **−0.165** [−0.203, −0.129] | −0.035 | +0.018 | +0.090 | **−0.366** | **−0.530** |
| fixL6 | **−0.176** [−0.219, −0.136] | −0.042 | +0.020 | +0.089 | **−0.401** | **−0.549** |
| omL6 | −0.099 [−0.122, −0.076] | −0.000 | −0.017 | −0.008 | −0.193 | −0.275 |
| L5 (no world training) | −0.109 [−0.135, −0.084] | +0.003 | +0.004 | −0.004 | −0.218 | −0.327 |
| AGOP (hand-coded) | −0.050 [−0.057, −0.043] | −0.044 | −0.037 | −0.091 | −0.025 | −0.054 |

The diff48 − same48 world effect is +0.327 for L6 and fixL6 and +0.18 to +0.20 for omL6 and L5. Swapping Sig carries 86–98% of it in every arm. Swapping the adapters carries ≤ 3%. L6 adapter capture (same − diff) is +0.096.

### Reading

1. **The networks do use the world, strongly, but only for the linear families (line, plane).** On those, 48 tasks of same-world experience cut early error by 0.37–0.55, far more than AGOP achieves. On the nonlinear training families (relu, tree, sine), the gain is zero or negative: L6 on sine is +0.090. AGOP, by contrast, gains a small amount on every class.
2. **The mechanism is the learned covariance prior over the bank's output weights (Sig).** That prior is defined on the features φ(x) = [x, tanh((W + A·Bᵀ)x + b)]. A subspace constraint is linear in the raw-input part x, so a covariance on those weights can express "only directions in U matter" for linear families. It cannot express this for families that act on the input through the frozen tanh features. The adapters could rotate those features into U, but they move only slightly (capture +0.07 to +0.10 above chance).
3. **This explains the held-out failure in section 3.** All held-out classes are nonlinear in x. World training made the network commit harder to its world statistics: the world effect on training classes grew from +0.196 (L5) to +0.327 (L6). Those statistics are a linear-family prior. Applied to quad, bump and abs, it hurts.
4. **Writable representations contribute nothing here either.** fixL6 is as good as L6 on every class.

The hypothesis in section 3.2 is therefore refined, not simply confirmed. The networks learned a world-specific prior that works where the subspace is visible as a linear constraint (in distribution, linear families). They did not learn a representation of the subspace that carries over to new nonlinear families. That would be the part that counts as improving the learning mechanism for unseen problems.

This diagnostic changes no rule or outcome of the pilot. The design implication, if wanted:
- either the subspace has to be learnable in the representation (adapter writes that capture U, rewarded by nonlinear families in the same world);
- or the prior has to act on inputs before the nonlinearity.

Either option needs approval.

## Addendum 2 (2026-12-24 01:35): ceiling for subspace use at the input (evaluation only)

`experiments/rsi/p6_diag_proj.py` gives every learner the *true* subspace for free on the held-out target tasks: the target inputs are replaced by P x, with P = U Uᵀ. Labels are unchanged, because targets depend only on P x. The results are in `results/rsi/p6/diag_proj/report.txt`. Primary cell, early error, held-out 4-class mean:

| Learner | P0 | P0 with projected input | Difference [95% CI] | Projected same48 − projected P0 |
|---|---|---|---|---|
| L5 | 0.799 | 0.677 | **−0.122** [−0.145, −0.101] | +0.130 |
| omL6 | 0.780 | 0.712 | −0.068 [−0.087, −0.049] | +0.106 |
| fixL6 | 0.751 | 0.696 | −0.055 [−0.070, −0.040] | +0.193 |
| L6 | 0.762 | 0.719 | −0.043 [−0.059, −0.026] | +0.172 |
| GP oracle − fresh GP | | | −0.134 [−0.148, −0.120] | |

Reading:
1. **Knowing the subspace at the input is worth up to about 0.12** for the learned bank on unseen classes. For L5 that is 91% of the GP oracle gap. This sets the ceiling for a learner that writes the subspace into an input-side transform during its lifetime.
2. **The harm from prior experience is separate from the subspace.** Even with the subspace given, 48 tasks of same-world experience still hurt held-out targets by +0.11 to +0.19. That harm is the function-class prior (Sig) learned on training families, applied to new families.
3. A design that is meant to pass S1 therefore needs both of these:
   - **(a)** a lifetime-written input-side subspace, which the bank does not have;
   - **(b)** no transfer of family-specific weight priors to a new family.

   Neither alone is enough: (a) alone is worth at most −0.12 against a +0.14 harm.
