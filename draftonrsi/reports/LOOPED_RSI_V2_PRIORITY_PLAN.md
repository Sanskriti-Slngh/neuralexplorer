# Priority plan after the loop pilot (2027-01-01): experiments 1–6, as ordered by the user

**Status:**
- **Experiments 1–3** are preregistered here and implemented as one read-only script (`scripts/lrsi_v2_eval_full.py`). **Not run; they need approval.**
- **Experiments 4–6** are specified for approval later; nothing is built.
- The 5-pass checkpoint (`runs_lrsi/v2/v1/base_v2_c.pt`, EMA) is the fixed model for 1–3 and the starting point for 4–5. It is only read.

**Data:**
- ARC-Mini v3 `base_val`: 1,380 tasks, 23 families × 60, levels 1–5 (600 / 240 / 300 / 120 / 120), 3 demonstrations each. **Every family also appears in `base`**, so all of this measures new instances of familiar rules, never unfamiliar-rule generalisation.
- Family and level labels come from the privileged research metadata. They are used only for the breakdown and never enter the model's input.

## Experiments 1 + 2: one read-only pass (Phase A)
**Setup:** each of the 1,380 tasks runs with its 3 demonstrations as context and the query as target.
- 8 fixed views: augmentations seeded per task by `seed_of("v2-eval-views", uid)`, the first the identity.
- 16 loops; per view and loop, record exact, valid and q, plus each view's halting loop.

**Experiment 1, which capabilities are genuinely missing:**
- Per family and per level, report:
  - identity-view exact at the model's own halting step (primary; deployable; the same measure as the fixed probes);
  - 8-view vote top-1 and top-2 at the halting step;
  - the "any view correct" oracle (reported as an oracle, not as performance);
  - the valid-grid rate.
- **Reading, fixed now:** a family is **missing** if identity-halting exact < 0.20, **partial** if it is 0.20–0.60, and **present** if ≥ 0.60. Families are also ranked by the vote-8 result.

**Experiment 2, whether alternative reasoning paths help.** Paired over the 1,380 tasks, with exact McNemar tests:
- (a) identity loop 16 against loop 2: do more loops help;
- (b) 8-view vote against the identity view, both at the halting step: do alternative views help;
- (c) vote-8 at loop 16 against vote-8 at loop 2.
- **Reading, fixed now:** a path "helps" if its gain is ≥ 0.03 absolute with p < 0.05. The "any view" oracle minus the vote measures headroom a better view selector could still capture.

## Experiment 3: demonstration-based refinement on uncertain problems (Phase B, inference only)
- **Uncertain** = identity-view q ≤ 0 at its halting loop. The model's own estimate decides; no labels are used for selection.
- **Sample:** up to 15 uncertain tasks per family, plus a **confident control** of up to 5 per family (q > 0). Sampled with a fixed seed, at most 460 tasks in total.
- **Refinement:** the existing `v2.refine`, K = 20 AdamW steps on identity-view position-0 deltas, hold-one-out on the 3 demonstrations, with trunk and encoder frozen. Then re-predict.
- **Measured:** corrections (wrong before, right after) and regressions at the halting step, per group and per family, and the added seconds per task.
- **Reading, fixed now:** refinement **enables correction** if, on the uncertain set, corrections − regressions ≥ 10 with p < 0.05, **and** the confident control loses at most 2% of its tasks (≤ 2 regressions).

**Budget for experiments 1–3:**
- Estimate: Phase A about 14 Mac minutes (about 0.6 s per task for 8 views × 16 loops); Phase B about 15 minutes (about 2 s per task).
- Proposed cap: **45 Mac minutes** on the v2 Mac ledger, on AC power, with each phase guarded. The script is resumable.

## Experiment 4: single-vector encoding against structured demonstration memory with cross-attention (for approval later)
- **Today's bottleneck:** the demonstrations are compressed into **one d-vector** (the mean over pairs and cells) at prefix position 0.
- **Alternative, structured memory:**
  - keep the encoder's per-pair, per-cell outputs M ∈ ℝ^{(n_pairs · s²) × d}, with positions and a pair index;
  - add a cross-attention read from the grid tokens to M, **zero-initialised at its output projection**, so training starts from exactly the 5-pass model.
  - **Minimal placement:** once at the input injection (computed once per example, reused across loops, cheap).
  - **Larger placement:** inside each level pass (about 1.3–1.5× compute). It is tested only if the minimal one shows an effect.
- **Training:** from the 5-pass checkpoint on ARC-Mini `base`, for **+2 passes** at the measured 4090 throughput (about 40 minutes, about $0.35).
- **Evaluation:** the Phase A harness on all 1,380 `base_val` tasks, per family, paired against experiment 5.

## Experiment 5: ordinary training continued as the matched control (for approval later, with experiment 4)
- Continue the current architecture and objective from the same checkpoint for the **same +2 passes**, in the same GPU session, with the same seeds, data and evaluation.
- This separates architectural gains from extra exposure. V1 showed exposure alone raised accuracy by about 0.10 per pass, so a control is essential.
- **Experiments 4 + 5 together:** about 1.5 GPU-hours, about $0.70 including setup. This needs rental approval under the same auto-stop procedure.

## Experiment 6: integrate the learned improvement head with V2 (design review needed first)
- **Prerequisite:** the **separate-process verifier service** (`reports/LOOPED_RSI_VERIFIER_SERVICE_DESIGN.md`), already required before S2.
- **Inputs to the head** (from the design, §3.2):
  - per-view and per-loop trajectories (experiment 2's recordings);
  - refinement outcomes and leave-one-out demonstration residuals (experiment 3);
  - its own edit history.
- **Output:** persistent edits to the trunk, encoder or (if experiment 4 wins) the memory read, ledgered and exactly revertible (S0 `VersionStore`).
- **First environment:** ARC-Mini `base` streams, judged on `base_val`. ARC-AGI-1 only later.
- **Measurement:** future-task accuracy and corrections against a frozen base and against matched ordinary training (experiment 5's recipe). Trajectory and no-trajectory head ablations become meaningful only if experiment 2 shows views or loops carry information.
- A separate design document, with compute, comes before anything is built.
