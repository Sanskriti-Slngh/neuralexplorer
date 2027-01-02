# Experiments 1–3: results (2027-01-01)

**Protocol:** `reports/LOOPED_RSI_V2_PRIORITY_PLAN.md`, with its amendment.
- Read-only on the preserved 5-pass checkpoint (EMA). No training, no weight change, no GPU.
- All 1,380 ARC-Mini `base_val` tasks: new instances of familiar rules, never unfamiliar-rule evidence.
- **Mac compute:** 1,677 s of the approved 2,700 (smoke 7.7 + Phase A 941 + Phase T 73 + Phase B 655). The anchored cumulative cap (8,248.6 s) was never reached.
- **Data:** `runs_lrsi/v2/eval_full/` (every per-item prediction; `summary.json`).

## Experiment 1: which capabilities are missing
- **Overall:** identity view at the model's own halting step, **0.474** (the 64-item probe said 0.453). Q AUROC 0.926.
- **By level:** L1 0.58, L2 0.40, L3 0.48, L4 0.25, L5 0.29.
- **By family** (identity at the halting step; the preregistered bands: missing < 0.20, partial 0.20–0.60, present ≥ 0.60). Each row gives single view / 8×2 vote / "right anywhere" oracle at 8×16:

| status | family: single / 8×2 vote / oracle |
|---|---|
| **missing (6)** | cond_recolor 0.00 / 0.00 / 0.12; repeat_k 0.00 / 0.00 / 0.03; geom 0.03 / 0.13 / 0.22; select_crop 0.10 / 0.23 / 0.48; seq2 0.13 / 0.18 / 0.18; panel_mirror 0.15 / 0.25 / 0.50 |
| **partial (9)** | exemplar 0.23 / 0.27 / 0.55; sym_complete 0.30 / 0.42 / 0.75; colmap 0.35 / 0.43 / 0.80; legend 0.35 / 0.35 / 0.38; count_bar 0.40 / 0.43 / 0.77; select_pred 0.50 / 0.73 / 0.93; gravity 0.53 / 0.55 / 0.72; objwise 0.55 / 0.67 / 0.80; ray_border 0.57 / 0.70 / 0.72 |
| **present (8)** | propagate_short 0.68 / 0.78 / 0.88; boolean 0.73 / 0.88 / 1.00; objwise2 0.78 / 0.88 / 0.93; outline 0.82 / 1.00 / 1.00; translate 0.83 / 0.93 / 1.00; periodic 0.90 / 1.00 / 1.00; scale 0.95 / 0.98 / 1.00; fill_enclosed 1.00 / 1.00 / 1.00 |

- **Reading:**
  - **Missing as generation:** repeat_k, cond_recolor, seq2 and legend. Even the 8×16 "right anywhere" oracle is at most 0.38 (repeat_k 0.03).
  - **Missing mostly as selection:** select_crop, panel_mirror, exemplar, colmap and count_bar. The model generates a right answer in one of its views for 0.48–0.80 of tasks but rarely picks it.

## Experiment 2: do alternative reasoning paths help? (equal recursive steps, V × L = 16)

| strategy | vote top-1 | vote top-2 | own halting + vote | most-confident view | oracle, final answers | oracle, anything computed | selection gap (final / generate) | wall time vs 1×16 |
|---|---|---|---|---|---|---|---|---|
| 1×16 | 0.470 | 0.470 | 0.474 | 0.470 | 0.470 | 0.508 | 0.00 / 0.04 | 1.00 (0.131 s/task) |
| 2×8 | 0.472 | 0.551 | 0.474 | 0.505 | 0.551 | 0.586 | 0.08 / 0.11 | 0.83 |
| 4×4 | 0.529 | 0.578 | 0.528 | 0.540 | 0.615 | 0.640 | 0.09 / 0.11 | 0.75 |
| **8×2** | **0.557** | **0.612** | 0.553 | 0.550 | 0.655 | 0.674 | 0.10 / 0.12 | **0.75** |
| 8×16 (reference, 8× the steps) | 0.559 | 0.613 | 0.551 | 0.551 | 0.663 | 0.686 | 0.10 / 0.13 | 5.36 |

- **Paired against 1×16 (vote top-1):** 2×8 gained 2 / lost 0 (p = 0.5); **4×4 gained 99 / lost 18 (p < 0.001); 8×2 gained 138 / lost 18 (p < 0.001).** With each view's own halting step: 4×4 90 / 15, 8×2 129 / 20, both p < 0.001.
- **Loops:** the identity view from loop 2 to loop 16 gained 8 / lost 16 (p = 0.15); the 8-view vote from loop 2 to 16 gained 15 / lost 13 (p = 0.85).
- **Against the preregistered reading:** **views help** (+0.087 at 8×2, p < 0.001, above the 0.03 bar). **Loops do not** (no significant change). **8×2 is also the cheapest** in measured wall time (0.75× of 1×16), because views run batched. 8×16 costs 5.4× for no gain over 8×2.
- **Generation against selection:** at 8×2 a correct answer is among the final answers for 0.655 of tasks (0.674 anywhere computed), but the vote picks it for 0.557. **About 10 points of the gap are selection.** Picking the most confident view does no better than the vote (0.550), so the Q-head ranks correctness well *within* a view (AUROC 0.93) but does not identify *which view* is right.

## Experiment 3: demonstration-based refinement on uncertain problems (inference only; K = 20, identity view)
- **Sample:** 271 uncertain tasks (unrounded q ≤ 0; 15 per family where available) and 102 confident controls (5 per family). All 373 selected tasks were completed.

| | uncertain (n = 271) | confident (n = 102) |
|---|---|---|
| query exact, before → after | 0.144 → 0.166 | 0.676 → 0.667 |
| **corrections / regressions** | **22 / 16 (p = 0.42)** | 6 / 7 (p = 1.0) |
| demonstration hold-one-out loss (loop 16), before → after | **0.336 → 0.237** | 0.141 → 0.099 |
| demonstration exact (halting), before → after | 0.246 → 0.321 | 0.592 → 0.660 |
| query loss (loop 16), before → after | 0.334 → 0.327 | 0.182 → 0.132 |
| Spearman (Δ demonstration loss, Δ query loss) | 0.17 | 0.27 |
| query exact change where demonstration exact rose | +0.16 (n = 63) | 0.00 (n = 21) |
| seconds per task (refinement / each evaluation) | 0.64 / 0.55 | 0.64 / 0.56 |

- **Against the preregistered reading:** **not met.** On the uncertain set, net corrections were +6, against the required ≥ 10 with p < 0.05 (p = 0.42). The confident control also lost 7 of 102 (6.9%), against the ≤ 2% allowed.
- **Fit against generalisation:**
  - Refinement **fits the demonstrations clearly:** demonstration loss falls 30% and demonstration exactness rises 7.5 points.
  - It **barely moves the query:** query loss falls 2% on the uncertain set, and the correlation between the two changes is weak (ρ = 0.17).
  - Where demonstration exactness rose, query exactness rose by 0.16 on average, about 10 of 63 tasks net. So some transfer exists, but most of the better fit does not generalise.
  - **By family:** translate 5 corrections / 0 regressions, select_pred 5 / 1, ray_border 2 / 0; count_bar 1 / 5. The effect is family-specific.

## What this means (interpretation; no new experiment started)
1. **The useful extra computation is across views, not across loops.** The model produces different and often correct answers under different transformed views; its loops do not. More loops are wasted compute, and more views are cheap and effective.
2. **The main bottleneck splits into two parts:** about 10 points of *selection*, where a right answer is generated but not picked, and a set of families where the right answer is never *generated* (repeat_k, cond_recolor, seq2, legend).
3. **Demonstration evidence is weak corrective evidence in this form.** Fitting the demonstrations better (refinement) mostly does not transfer to the query, and it costs regressions on confident tasks. This matches S1's Gate B pattern: loss falls while answers stay wrong.
4. **Consequences for the remaining priorities** (for the user's decision):
   - Experiment 4 (structured demonstration memory) targets "never generated" families whose rule may be lost in the single-vector bottleneck. The per-family table gives it concrete targets.
   - A view-selection mechanism is the largest cheap gain available (up to +0.10 at 8×2). It is also a natural first job for a learned selector or verifier that the RSI loop can improve.
   - Loop-based feedback (the FCR proposal) looks less promising than before, given that views, not loops, carry the alternative hypotheses.
