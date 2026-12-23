# Phase 5: branch-selection thresholds for the overnight continuation

Fixed 2026-12-23 at 01:35, **before any pilot evaluation existed**.

What had been seen by then:
- the two pilot trainings' validation losses at step 2,500 (L: 0.528; S at 2,500: 0.495);
- Part 1 evaluations of 5 of the 14 checkpoints. These showed the Phase 4 bank's gain peaking at about 25 tasks and then declining, while the online mixture kept improving.

No pilot adaptation curve had been computed.

## Inputs

These come from `p5_branch.py`, run on the completed pilot evaluations and the Bayes references.

- **Arms:**
  - S = the 5,000-step bankAI on seed 0 with 60-example streams (`diag5k`);
  - L = 480-example streams with the same per-task hazard, the arm the branch is decided on;
  - Lc = 480-example streams with family runs matched to S. Lc is used only to interpret L.
- **Kinds:** relu, sine, relu-wide and sine-two, the first 200 streams of each.
- **U(n)** = (e(0) − e(n)) / (e(0) − B_train(n)), on early error, as in `p5_report.py`.
- **ΔU** = U_L − U_S, averaged over the 4 kinds and n = 25, 50 and 100, with a 95% interval by bootstrap over streams.
- **G(n)** = the L arm's gain, as % of its own fresh early error, averaged over the 4 kinds.
- **Decline** = max over n ∈ {4, 8, 12, 25, 50} of G(n), minus G(100).

## Branches

The conditions are checked in this order.

1. **"Longer-lifetime training improves adaptation substantially."**
   - Conditions: ΔU ≥ +10 points, the interval's lower bound > 0, and decline < 5 points.
   - Run: the 5,000-step truncated-gradient pilot (L-trunc: 480-example streams, gradient stopped every 60 examples, state carried forward; same seed, observation budget and distribution). Then, if the budget allows, the long-lifetime fixed-feature bank (bankfixAI on L).
2. **"Performance improves but eventually declines."**
   - Conditions: decline ≥ 5 points, and G at its peak ≥ G(4) + 5 points. If L never improved, the curve didn't really rise.
   - Run, evaluation-time diagnostics only, on the existing checkpoints (Phase 4 bank seeds 0–2, S, L, Lc):
     - editor count inputs capped at their training range (N ≤ 12, slot counts ≤ 13);
     - freezing, from task 25 on, (a) the adapter writes, (b) the prior (μ, Σ) updates and (c) the slot allocation (no resets);
     - comparison with the online mixture.
3. **"No meaningful improvement."** Any other outcome.
   - Run: one 5,000-step late-weighted objective pilot (L-late: 480-example streams, loss weights ramping linearly from 0 to 2 over each stream's positions, so the mean weight is 1), compared with S and L.

## Rules

- All single-seed results are exploratory.
- No architecture redesign, no full grid, and no final kinds.
- Budget: 5–7 hours wall clock after Part 1 and both pilots finish. I stop at the end of it.
