# Latent RSI, Phase 3: running log

Proposal: `research/rsi_arch_plan.md`, approved 2026-12-20 with: run Stages 0 and 1; go on to Stage 2 automatically only if Stage 1 meets
every criterion; if Stage 1 fails, diagnose cheaply instead of running all ablations; spare time goes to editor swaps and robustness on
fresh families; criteria fixed in advance; at most 5 jobs; hard stop 14 hours after the start (started 00:25 on 2026-12-21, stop 14:25).
Code: `experiments/rsi/p3_model.py`, `p3_pretrain.py`, `fwp.GDelta`, `test_p3.py`. Results: `results/rsi/p3/`.

## How the build differs from the proposal (all decided before any network was trained)

1. **One adapted layer, rank-1 adapter.** The backbone is phi(x) = [x, tanh(Wx + b)] (32 features), then an adapted linear layer and a
   fixed readout. For a scalar output a rank-r LoRA on that layer acts only through one vector v = B A^T r, so the knowledge memory is
   that rank-1 factor (32 floats) plus the family mean mu (32 floats). The proposal had two adapted layers at rank 4.
2. **Strategy memory as full 32 x 32 matrices** (fast and slow, 1,024 floats each) instead of rank-4 factors, to avoid eigen-decompositions
   inside backpropagation. Total lifetime state is about 2,400 floats including the task scratch, as proposed, under DeltaNet's 4,096.
3. **The knowledge write is recursive least squares in feature space** with the strategy memory as the prior covariance, plus learned
   corrections from the editor network (write direction, gain). Each task keeps at most 8 rank-1 scratch columns (the within-task
   covariance), cleared at the next task.
4. **The gate runs two learners inside each task:** "same family" (prior from the strategy memory, mean mu) and "new family" (prior Pi:
   the base preconditioner, mixed with the slow store when that is present). The prediction mixes the two by the gate; the gate's logit
   moves by the difference of their log evidence, times a learned factor.
5. **The gate's prior reads only the switch marks.** A first version also read the task count; that would have let the strategy memory
   change a task's first prediction. Fixed before training, with a test (`test_p3.py`).
6. **The editor is small:** 14,467 trained weights (backbone frozen), against about 136,000 for each Phase 2 network. Its rates start
   constant in every variant; only variants with self-set rates may learn a dependence on the counts.
7. **B6 (hand-coded) is the same code with learning switched off:** raw inputs, prior I, noise 0.01, rates 1/(n+2), exact two-hypothesis
   gate (hazard 0.2, marks trusted), slow store used for linked streams. A test checks it is exact Bayesian regression on a fresh task.

## Stage 1 success criteria, fixed now (before any training)

Measured with `p2_eval.py` (full evaluation, 4,000 streams per test) on the 20,000-step `switch` runs, rules from `p2_rules.py`. The full
model succeeds only if **all four** hold:

1. **Entry check** passes in all 3 seeds (`competent`: fresh settled error below 0.15 on every training kind).
2. **Harm solved:** `transfer_seed` labels every held-out kind "none" in every seed (intervals rule out 5% early harm announced and 0.05
   settled harm unannounced, after 8 old tasks), **and the gain is kept:** for each seed, the within-family gain after 12 tasks averaged over
   `mean`, `line` and `plane` is at least the average of the same number over Phase 2's three Transformer `switch` runs at 20,000 steps.
   (Phase 2 compared with the network's own `stay` runs; none are trained here. Logged in the proposal.)
3. **Keeps improving:** `saturation` gives "keeps improving" (late gain interval entirely above 50% of the training-kinds ideal's, all 3
   seeds) on at least one of `within:plane`, `linked:ellipse`, `linked:mix`.
4. **Beats both simple alternatives (B2 fixed editor, B4 Gated DeltaNet), seed by seed:** on a test where criterion 2 or 3 holds, for every
   seed index i, the full model's 95% interval lies strictly on the better side of both B2's and B4's seed-i intervals. For criterion 3 the
   number compared is the late gain as a share of the training-kinds ideal's; for criterion 2 it is each of the two harm numbers, averaged
   over held-out kinds, and both must be better.

**Readings, as proposed.** B4 removes harm as well: the claim narrows to saturation. B2 matches the full model: stop and report. B6 matches:
the gain is the hand-coded algorithm. Failure of the entry check or unstable training: stop and report, at most one revision.

**If Stage 1 fails:** cheap diagnostics only (evaluation-time interventions on the trained models, B6, and the matched probe), no ablation
training runs.

## Stage 0

- Backbones: 3,000 steps each, seeds 0, 1, 2 and 9 (tuning). Fresh error after 6 examples on single tasks: 0.009, 0.008, 0.010, 0.009.
- Timing, one job alone, seconds per 1,000 steps: full model 215, fixed editor 84, Gated DeltaNet 215, DeltaNet 208. Stage 1 projects
  to about 3 to 4 hours, under the 10-hour stop point.
- Tests: `test_p3.py` 5 passed.
- B1 (plain-gradient LoRA) tuned per seed and mode on the Phase 2 validation streams; the grid was widened twice, before anything else was
  run, because the best rate sat at its edge (final grid 0.0003 to 0.3, steps 5 to 300; 300 steps is still the edge, where gradient descent
  has nearly converged). Fresh settled error with the frozen backbone: 0.054 to 0.069, so the entry check is met. B6: 0.008 to 0.010.
- Rule tests on hand-built learners: `test_p2_rules.py` and `test_p2_run.py` pass (the runner gained an `after=` field so that Stage 1 runs
  unattended in order; tested).
- **Stage 0 passes** every stop point. Stage 1 started at 00:38 on 2026-12-21: job list `experiments/rsi/p3_jobs_stage1.txt` (tuning,
  9 training runs, evaluations of the full model, B1, B2, B4, B6, and learning curves at every 2,500 steps).
- **Stage 1 tuning** (validation loss on training kinds after 5,000 steps, seed 9): 0.0003 / 0.001 / 0.003 = 0.408 / 0.402 / **0.398**. The
  highest rate tried was chosen, as for SRWM and the Transformer in Phase 2; the grid was not extended (equal tuning budget). B2 uses the
  same rate. For comparison, Phase 2's best network after the same 5,000 tuning steps: Transformer 0.498.
- 02:56: B6's evaluation failed at load: its fixed weight file was written (00:37) before the Stage 2 "shared" variant added an unused
  parameter `rho` (00:41) to the model class. The training runs started after that change and their checkpoints contain it (checked).
  The file was regenerated; B6's behaviour does not depend on `rho`. The evaluation is rerun after the Stage 1 list (`p3_jobs_stage1_rerun.txt`).

## Stage 1 result (04:40, 2026-12-21): all four criteria met

Output: `results/rsi/p3/report_main.txt`, `verdicts_main.json`. Criteria code `p3_report.py` was dry-run on Phase 2 data before any
Stage 1 result existed (it reproduced Phase 2's verdicts).

1. Entry: fresh settled error 0.009 in all seeds.
2. Harm: every held-out kind labelled "none" in every seed (announced early harm 0.9 to 1.0%, unannounced settled +0.000); gain kept
   0.62 in each seed against the Transformer reference 0.44.
3. Keeps improving: linked `ellipse` (78-79% of the training-kinds ideal's late gain, intervals [63, 97]) and linked `mix` (67%, [54, 82]).
   `plane` is unresolved (41-43%, intervals straddle 50%).
4. Beats B2 and B4 on both linked tests, every seed. On harm it does not beat B2 (both settle at zero harm; B2 has no strategy memory to
   carry over).
The three seeds gave almost identical numbers. Checked: their weights and evaluation files differ; the learned scalars converged to
nearly the same values (for example the strategy write rate falls with the family count in every seed, and an announced switch drives
the gate prior down by about 7.5 in logit). **Stage 2 started automatically**: `experiments/rsi/p3_jobs_stage2.txt` (L4 gate, the shared
memory, L3 rate, L2 constant rate; 3 seeds each; then evaluations, editor swaps, fresh-family robustness, curves).
- B6 (hand-coded, nothing learned) does about as well as the trained full model overall: better on `plane` (late-gain share 77% vs
  41-43%), `two-lines` (80% vs 37%), `ellipsoid` and `mean`; worse on `line` (71% vs 82% gain), linked `ellipse` (62% vs 78%) and linked
  `mix` (53% vs 67%). The full model's learning curves are nearly flat from the first checkpoint (2,500 steps). Pre-registered reading:
  close to "B6 matches", so the improvement over Phase 2 is mostly the architecture's structure, not learned self-improvement.
- **Attribution diagnostics, chosen now and run after Stage 2 (no training):** the full model, seed 0, evaluated (a) at initialisation
  (pretrained backbone, untrained editor), and with one learned part replaced by its hand-coded value: (b) write rates 1/(n+2), (c) noise
  correction tau = 1, (d) editor corrections off, (e) all three. List: `experiments/rsi/p3_jobs_diag.txt`. Figure: `results/rsi/p3/curves_stage1.png`.

## Stage 2, spare-time work and diagnostics (04:44-08:38)

- Stage 2: 12 training runs (L2, L3, L4, shared; 3 seeds), their evaluations and curves, 9 editor-swap runs, 22 fresh-family runs. No
  failures. Then the 5 diagnostics, no failures. Findings: `research/rsi_phase3_findings.md`.
- A first draft of the findings said learning contributed "little", from the flat curves. The untrained-model diagnostic shows the
  learning happens before the first checkpoint (2,500 steps) and is large; the draft was corrected before reporting.
- Extra (spare time): fresh-family tests on L2, L3, L4 and shared, and editor swaps on L4 (15 jobs, 08:35-08:38, no failures).
