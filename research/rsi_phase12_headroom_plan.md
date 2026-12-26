# Phase 12 preparation: headroom study for experience-dependent regulation (EXPLORATORY)

Status: exploratory, development worlds only, evaluation only (no training, no new architecture). Written and committed 2026-12-26
before any Phase 12 development result was computed. It informs the Phase 12 proposal (research/rsi_phase12_proposal.md); it makes
no confirmatory claim. Phase 11's pre-registered verdicts (research/rsi_phase11_plan.md, results/rsi/p11/report_test.txt) are not
touched. Phase 11's confirmation worlds (p11-drift-conf) are used only by Phase 11's own confirmation step. A future Phase 12
confirmation set, p12-conf, is reserved: it is not generated or evaluated here.

## Question
Is there meaningful **achievable** headroom for regulating Q7's geometry-update rate eta from lifetime experience, beyond the
count-based schedule learned in Phase 11 (Q7-drift)? Before any new architecture is proposed, we bound the attainable gain.

## Fixed parts (identical across every controller)
The frozen Phase 11 drift-trained networks Q7-drift, seeds 0-2: predictor, slot bank, geometry writer (task AGOP through Q), eps, and
native readout. Only eta at each task close is replaced (code: experiments/rsi/p12_head.py; checks: test_p12.py, all pass, 'learned'
reproduces Phase 11 exactly). Every controller uses the network's own first-write eta (about 0.9999).

## Worlds
Seven environments, 72 history tasks, probes every 4 tasks (Phase 11 protocol): stationary, gradual, abrupt, recurring (Phase 11
processes) and three with changing volatility: svs (stable U{16..28} -> volatile U{16..28}, periods U{2..5} -> stable; fresh
worlds), svs-rec (same timing, alternating two worlds), rec3 (stable U{6..24}, each change to one of the other two of three worlds).
Held-out probe classes quad, bump, abs, sine-two. Two development splits with independent seeds: **p12-dev-a (selection)** and
**p12-dev-b (estimation)**, 40 streams per (environment, class) each, 10 schedules x 4.

## Controllers (items 1, 2, 4 of the request)
1. Learned count schedule: the network's own eta ('learned').
2. Constant rates const:C, C in {0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7}; count schedules with a floor, max(F, 1/(N+1)),
   F in {0.05, 0.1, 0.2, 0.3, 0.4}.
3. Oracles: environment-level selection (best constant / floor per environment, chosen on split a); dynamic oracle oreset:F:C (knows
   change points; eta = C at the first task of a new world, else max(F, 1/(k+1))); oracle memory orecall:F:C (oreset + restoring the
   accumulator stored when a world was last left, on return) and lrecall (network's own eta + oracle memory).
4. Causal controllers from completed history tasks only (signals geo, net, err, rel, fs, r; see p12_head.py docstring), three forms
   (soft, boost on the learned schedule, detector-reset), 8 random configurations per (signal, form) from a fixed grid; z-scores
   from a null calibration on stationary streams of split a under the network's own eta.
5. Conventional comparators with Phase 11's dev-tuned configurations (their own writer and readout): R-evid (Phase 11's C*),
   R-forget, R-sched, R-adapt.

## Metric and analysis
Primary metric: native-readout probe error e(1-10) (mean squared error after 1-10 examples, as Phase 11), averaged over probes and
classes. Reported for: Phase 11 environments pooled (gradual, abrupt, recurring), new volatility environments pooled (svs, svs-rec,
rec3), stationary, and all six changing environments pooled.
- Selection: on split a, per seed, the best configuration of each family (constant, floor, oreset, orecall, each causal
  signal x form) by the all-changing pooled metric; environment-level oracle = best constant/floor per environment.
- Estimation: the selected configurations re-run on split b; differences vs 'learned' with 95% cluster-bootstrap intervals over
  schedules (paired streams). Only split-b numbers are quoted as achievable estimates.
- Headroom scale (Phase 11's practical margin): |difference| >= 0.02 meaningful; 0.01-0.02 marginal; < 0.01 negligible.
- Decomposition: learned -> best constant (schedule shape) -> environment-level oracle (environment identification) -> dynamic
  oracle (change-point timing) -> oracle memory (return to known worlds) -> causal controllers (fraction of the oracle gap closed).
- Item 3, evidence of change: per signal, AUC for "this task starts a new world" in abrupt, recurring, svs, svs-rec, rec3 on split a
  under the network's own eta, overall and within task-count strata (to remove what the count alone explains); detection latency
  at a 5% false-alarm rate on stationary streams.
- Item 6, recovery: probes binned by k = tasks of the current world already written (0 = the instant of change; 1; 2-3; 4-7; >= 8),
  separately for new and returning worlds; for detector controllers, also time since the detector fired.
- Item 5: the volatility environments are reported on their own and inside the pooled metric.

## Compute
Profiled before the run; cap for the whole headroom study 8 CPU-h (laptop CPU, at most 3 processes, alongside Phase 11's queues).

## Addendum 1 (2026-12-26 01:12, before any causal-controller or evidence-signal result)
Following the literature review (research/rsi_phase12_literature.md, sections 1 and 5), two additions, so that the strongest
conventional approach is also tested inside the identical network writer: (a) signal `evid` = GP log-evidence of the completed task
under the identity minus under the current geometry (R-evid's statistic); it joins the soft / boost / reset families; (b) a
change-probability controller `nassar:H:KAP:F` (Nassar et al. 2010; BOCPD-style expected run length), 12 random configurations from
H in {1/30, 1/15, 1/8, 1/4}, KAP in {0.3, 1, 3}, F in {0.05, 0.1, 0.2, 0.3}. The 'learned' runs of split a were regenerated to
record `evid` (identical otherwise). Causal configurations: 167. Estimated added cost about 0.6 CPU-h; the 8 CPU-h cap stands.

## Addendum 2 (2026-12-26 01:50): code-review changes, written before any split-a selection, any split-b run, or any result of the analyses below
All original controllers, code (p12_head.py) and results (results/rsi/p12/head/) are kept unchanged. The analyses below are additional
and exploratory. Their code is in p12_head2.py and p12_analyse.py, their outputs in results/rsi/p12/head2/, and their checks in
test_p12.py and test_p12b.py (all pass).
1. **The dynamic oracle is not an upper bound.** oreset / orecall are a restricted privileged family; failure of that family does not
   bound achievable regulation. Richer family: opiece, a piecewise oracle schedule over k (bins 0, 1, 2-3, 4-7, 8-15, >= 16), tuned
   per environment by coordinate descent on split a (seed 0; values {0, .05, .1, .2, .35, .6, 1}; up to 2 sweeps, every evaluated
   point kept). The tuned schedules are then evaluated on split b for all seeds. Remaining uncertainty will be reported: the search
   is local, k-only and environment-specific; a fully dynamic oracle (per-task, per-stream) could do better.
2. **Recall that preserves retrieved memory.** In orecall with C = 1, the retrieved geometry is fully overwritten. New: precall:F:CN:CR:MODE.
   - CR in {0, .05, .1, .2, .3, 1}.
   - The schedule continues from the total time ever spent in the world.
   - MODE i retrieves immediately, at the instant of return. MODE a retrieves after observing the first returning task.
   - lrecall2 applies the same retrieval on top of the network's own eta.
   - These are run on the three environments with returns (recurring, svs-rec, rec3); without returns they equal oreset / learned
     (checked).
3. **Deviation from the plan, documented.** The plan says per-seed selection. The first analysis script selected causal controllers
   on seed 0 only (to save compute) and applied them to all seeds. Both numbers will be reported, labelled:
   - *cross-seed transfer*: seed-0 selection applied to seeds 1-2;
   - *independently tuned*: per-seed selection on split a among a reduced candidate set. The candidate set is the top 3
     configurations of each of the 5 best causal families on seed 0, re-run on seeds 1-2. Its limit (candidates come from seed 0)
     will be stated.
4. **AUC ties.** AUC now uses average ranks (Mann-Whitney). A unit test checks that identical positive and negative scores give
   exactly 0.5. Where the first version (ordinal ranks) differs by > 0.005, both are shown. Continuous signals have no ties; the
   integer task count has many.
5. **Detection latency.** A detection is credited to a change only before the next change starts (unit-tested), so in rapidly
   switching environments a detection of a later change is never credited to an earlier one. The lag-1 AUC now uses only changes
   not followed by another change at the next task.
6. **Separate reporting** of (a) change detection (AUC, latency), (b) recovery speed after a change to a NEW world (error by k, new
   worlds only), and (c) retrieval of previously encountered worlds (returning probes; recall vs no recall, immediate vs after the
   first returning task).
Compute: the 8 CPU-h cap is raised to 10 CPU-h for the headroom study, inside the 100 CPU-h total authorised for Phase 11 work.
Phase 11 is projected at about 83 CPU-h (used so far: about 38), the headroom study at about 9.6.

## Addendum 3 (2026-12-26 01:55): second code review, before any addendum-2 output or split-b run
(1) Addendum-2 output names now include the environment set (`<controller>@<envs>.pt`), so two environments whose tuned piecewise
schedules coincide get separate files. No file had been written under the old names. (2) Split b evaluates the configuration selected
on split a for EACH retrieval mode with its own F, plus matched comparisons: both modes at every selected F across the full CR curve.
(3) `p12_analyse.py verify` lists every expected output per stage and seed, and names each missing configuration. Its coverage table
heads every report. No result is reported as complete unless coverage is full; any gap is stated explicitly.
