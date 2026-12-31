# H1b-headroom calibration: timing and power (preregistration)

**Written 2026-12-30, before any H1b-headroom GPU work.** Driver: `modelrsi/scripts/h1b_headroom.py` (`calibrate`, `report`). Design: `modelrsi/docs/H1B_HEADROOM_PLAN.md`. The original H1b (`results/modelrsi/h1b`, environment v1) is unchanged.

## What this is, and what it is not
- **Is:** a short run to measure GPU time per cell and the noise of paired differences, so that the compute estimate, statistical power and minimum detectable effect (MDE) can be reported **before** the substantive run.
- **Is not:** a test of Q1–Q6. No question gets an outcome from these streams alone, and no effect estimate is reported from them.

## Gate and budget
- **Gate:** `env_v3/difficulty` must have a passed verdict with its preregistration unchanged (`gate.json`). No override.
- **Budget:** one GPU ledger for all H1b-headroom work (`../gpu_ledger.jsonl`), hard cap **16,500 GPU-s**, the approved maximum.
  - The calibration may use at most **5,000 GPU-s** of that cap.
  - Before each cell the driver checks that 700 GPU-s remain under both caps. If not, it stops. There is no extension.
- **Power:** AC only. Never while another GPU experiment runs.

## Streams
- Environment v3 (`mrsi/tasks3.py`).
- Pool `headroom` (training split, concept seeds 60,000 + 10 × unit + i). No generator, verifier or earlier experiment uses this pool.
- **Calibration units 0 and 1.** Each stream has 3 concepts, one per family: unit 0 is kit, ops, pipe; unit 1 is seq, kit, graph.
- **Disclosure:** these two streams are reused as **streams 1 and 2 of the main run**. The main preregistration will say so. Because the calibration report is blinded (below), the reuse cannot select for a result.

## Cells (all hand-designed, fixed now)
All cells use the base learner (`verify/spec.py` BASE = the H1 learner) and 24 updates per concept, except W×2.

| Cell | System | Reference or control (`mrsi/reference.py`) |
|---|---|---|
| W | BASE | none |
| Base | weights not trained | none |
| R | replay 0.5, 64 kept per concept, `by_concept` | none |
| CR | R's memory | `conditional_replay` (0.25, rising to 0.75 when replayed loss rises by more than 0.1) |
| CU | BASE | `loss_curriculum` (plateau 0.02) |
| LP | BASE | `lr_on_plateau` (×0.5 on plateau 0.02) |
| W-placebo | BASE | `placebo_weights`: each training problem gets another training problem's solution (a derangement) |
| W×2 | BASE | `double_updates`: 12 updates per chunk |
| M | Base + retrieve 8, `similar` | none |
| M-placebo | M | `placebo_retrieval`: the same retrieved problems, each shown with a different stored problem's solution |
| P | Base + arithmetic check | none |
| WM, WP, WMP | W + retrieve 8 / check / both | none |
| RMP | R + retrieve 8 + check | none |
| WG | WM | `gated_retrieval` (0.5, 0.5) |
| WG+CR | R + retrieve 8 | `gated_retrieval+conditional_replay` |
| V | W with majority voting | samples = floor(inference ratio of the dearest of WM, WP, WMP, RMP, WG, WG+CR to W, on these streams), at most 8 and at least 2; recorded in `v_setting.json` |

**Departures from the draft plan, all decided before any result:**
1. The retrieval size is fixed at k = 8, the middle of the draft's {4, 8, 16}. The plan has no tuning streams to choose it on.
2. **M-placebo** keeps the retrieved problems and replaces their solutions. It does not retrieve from another concept. This separates "the solutions help" from "the format helps" more cleanly.
3. **CR and WG+CR use R's stored memory** (64 per concept), because conditional replay needs stored examples. Their in-menu counterpart is R, and WM for the retrieval part.
4. **The evaluator is used directly** on the dedicated pool. `Verifier.compare` is not used: it needs at least 5 streams and draws from the verifier's probation pool. The analysis uses the verifier's own compute ratios (`verify/compute.ratios`) and attribution (`verify/verifier.attribute`).

## Measured
- GPU-s per cell and stream (ledger and `cells.jsonl`).
- Training and inference compute (`cost_train`, `cost_inference`).
- Per-concept measurements, for the spread calculation only.

## Report (`report`, CPU), fixed now
1. **Compute estimate** for 8 and 14 streams:
   - the GPU-s already spent, plus the mean GPU-s of one stream with every cell, times the number of remaining streams;
   - each remaining stream is scaled by its kinds' relative GPU time, taken from the env v3 difficulty ledger;
   - each estimate is compared with the 16,500 cap.
2. **Blinded power** on `learning`, the primary measurement:
   - **Spread.** Take the pooled SD of concept-level paired differences over the six Q6 comparisons: WG vs WM, CR vs R, CU vs W, LP vs W, WG+CR vs WM, WG+CR vs R. Each comparison is centred on its own mean. **No mean difference is computed for the report or printed.**
   - **Stream SD** = concept SD / √3.
   - **Point estimate and one-sided 80% upper bound** (chi-square) are both given.
   - **MDE** = (t₁₋α/(2m), n−1 + t₀.₈₀, n−1) × SD_stream / √n, for n = 8 and 14. Here α = 0.05 two-sided and m = 6 (Holm's first step), for a paired t test with 80% power.
   - SDs for the Q1, Q2, Q3 and Q5 comparisons are listed too.
3. **Decision rule.** The meaningful difference is δ = **0.05** in `learning`. The rule uses the **upper-bound** MDE:

| Upper-bound MDE | Next step |
|---|---|
| MDE₈ ≤ δ | Propose the 8-stream main run |
| Otherwise, MDE₁₄ ≤ δ | Ask for approval for 14 streams; do not run 8 |
| Otherwise | Report that the design cannot detect δ, and ask; run nothing |

   - If the estimate for the chosen n exceeds 16,500 GPU-s, report and ask.
   - In every case the main run needs **its own preregistration, written after this report, and explicit approval** before it starts.

## Blinding
- `cells.jsonl` holds per-stream scores. They are needed later as streams 1–2.
- Until the main preregistration is fixed, nobody looks at mean differences between cells. Only the outputs listed above are read.

## Amendment 1 (2026-12-30): prospective, before any calibration run or any v4 result
**Why:** environment v3 failed its difficulty check, and its verdict is kept. The user approved environment v4 (v3 without DP), and an independent review asked for this gate to reference the newly validated environment through a documented amendment.
**Status when written:** nothing of H1b-headroom has run. The H1b ledger is empty. No v4 GPU result exists.

1. **Gate.** `gate.json` now requires `env_v4/difficulty` (was `env_v3/difficulty`). If v4 fails, the calibration does not run.
2. **Environment.** `mrsi/tasks4.py` (was `tasks3`).
3. **Streams.**
   - Kinds are v4's six (ops, seq, digits, pipe, graph, kit), minus any kind that v4's verdict leaves out: those named by a failed D1 or D3, or over D4's luck-rate limit (field `left out of later decisions` in v4's report).
   - The algo family now alternates between pipe and graph. Calibration units 0 and 1 are then kit / ops / pipe and seq / graph / kit, as before.
4. **Report additions.** Nothing else changes, including cells, budgets, blinding, δ, α, power and the decision rule. The report adds:
   - **Per-kind spread** of the Q6 paired differences.
   - **Power without ceiling kinds.** These are kinds that v4 classes as "ceiling: learning speed and retention only", such as code if it stays above .85. Their final-accuracy differences are not read as headroom. This is the point-estimate and upper-bound MDE computed on the remaining concepts.
   - **v4's per-kind suitability:** headroom or ceiling, learning speed, assisted and unassisted valid. Together with the per-kind spread, this gives the suitability of each kind for measuring learning improvements, reported before any substantive run.
   - The decision rule is still applied to the preregistered all-concept MDE. The no-ceiling MDE is reported beside it, for the main run's preregistration to decide on.
5. **Cost scaling** uses the v4 check's per-kind GPU time (was v3's).
6. **Primary measurement unchanged:** `learning`, with plain execution. Execution-assisted results (the checker) are reported separately.
