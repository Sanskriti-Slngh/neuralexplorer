# Task 10 audit: do useful non-weight modifications exist under equal compute? (Amendment 8)

**Run.** Evaluation only: no editor, selector or generator training. Preregistered in Amendment 8 (`f8e1267`, `80bcf87`) before running.

**CPU:**

| Ledger | Used |
|---|---|
| Audit (cap 300) | 174.9 (167.0 preregistered + 7.9 exploratory) |
| Regression tests | 6.9 |
| Task-10 experiment total | **5,698.4 of 8,600** |

**Data:** fresh sets only.
- Audit `t10_audit`: 24 in-family, 12 retention.
- Confirmation `t10_audit_confirm`: 32 in-family, 16 retention.
- Generalisation: 16 held-out-subspace and 16 R3 tasks.

## 1. Preregistered verdict

**No useful compute-efficient non-weight modification exists in this modification space that satisfies the protected criteria.**

**Sweep, 56 configurations** (51 single changes from G1 + 5 pairs), view Ca (equal actual compute):
- Only 5 are feasible (K16 ≥ −0.005, retention ≥ −0.01). The best feasible point gain is +0.0007 (example weighting p = 0.25).
- Per component, the best feasible view-Ca single is:

  | Component | Best feasible gain |
  |---|---|
  | learning | +0.0007 |
  | execution | none feasible |
  | tools | −0.0018 |
  | workspace | −0.0018 |

**Confirmation** (fresh set, Bonferroni over 10): **no** confirmed non-weight configuration has a positive view-Ca gain.

| Configuration | Ca gain | Bonferroni lower bound |
|---|---|---|
| Example weighting p = 0.25 | −0.002 | −0.005 |
| Workspace gradient projection 0.25 | −0.002 | −0.005 |
| Learning-rate decay 0.05 | −0.014 | −0.018 |
| Line search, full | −0.180 | |
| Line search, 16 of 32 examples | −0.154 | |
| Line search, 8 of 32 | −0.093 | |
| Line search, 4 of 32 | −0.096 | |
| Backtracking ×3 | −0.208 | |

**Weight-only references on the same confirmation set (view Ca):**
- Task-10 B heads: **+0.016** (mean of 5);
- PG-cm heads: **+0.009**.

**At equal compute, weight editing is the only confirmed improvement route.**

**At equal generator steps (view Q)**, useful non-weight modifications do exist:

| Line search variant | Confirmed Q gain | Lower bound |
|---|---|---|
| Full | +0.045 | 0.024 |
| 16 of 32 examples | +0.042 | 0.020 |
| 8 of 32 | +0.035 | 0.019 |

They all cost compute that is better spent on additional ordinary steps.

## 2. Exploratory findings (labelled; not criteria)

1. **Workspace initialisation from stored solutions is the only strong non-weight candidate at equal compute, and it costs retention.**
   - **Audit set** (mix 1.0, nearest retrieval, rank 4): view-Ca gain **+0.051** [0.030], K16 +0.008, retention **−0.010**, which fails the −0.01 limit by 0.0002.
   - **Fresh confirmation set** (exploratory, Bonferroni over 2): gain **+0.017** [−0.004], retention **−0.013**.
   - The audit-set value was inflated by selecting the best of 56. The effect is plausible but **unconfirmed**.
   - **Generalisation (Ca):** R3 (under-determined, n_S = 12) **+0.044**; held-out subspaces −0.016.
   - **The editors did propose this lever:** 26 enable-plus-initialisation proposals across the Task-10 lifetimes, with selection gains from −0.08 to +0.03, and 2 committed. Missing it was not a search failure; its gain is small, unstable and retention-limited.
2. **Measurement caveat (compute grid).**
   - The smallest compute budget (B = 3 FE) buys exactly one G1 step. Any per-step overhead therefore gets **zero steps** at B = 3. For example, line search on 4 of 32 examples costs 3.375 FE per step and gets steps 0, 1, 3, 7, 14 against G1's 1, 2, 4, 8, 16. This lowers compute-matched AULC for every modification with overhead.
   - At the largest budget (B = 48), cheap line search is at near parity (K16 −0.0025), not better.
   - Learning-rate decay 0.05 improves the B = 48 point (K16 +0.009, audit set) but worsens AULC: a slower start for a better finish. It was not confirmed in the AULC criterion.
   - So the conclusion does not rest on the grid's first point, but view Ca's AULC magnitude is partly a grid artefact for overhead-bearing modifications.

## 3. Where the limitation lies

| Layer | Evidence | Verdict |
|---|---|---|
| **Environment** (noiseless linear regression, d = 16, exact gradients, G1 already well tuned) | G1's step budget is efficiently used. Extra per-step work (line search, retries) buys less than an extra plain step. The non-weight lever that helps at equal steps (better step sizing) is a compute trade, not a free gain | **Primary limitation for compute-efficient non-weight improvement.** The environment leaves little that a non-weight change can do better than spending the same compute on more steps |
| **Modification space** (typed, predefined settings; no conditional procedures) | No confirmed equal-compute non-weight improvement. The one candidate (workspace initialisation) helps under-determined tasks (R3 +0.044) but hurts retention and held-out subspaces. A *conditional* procedure would be needed to use it only where it helps (for example, retrieve only when the task resembles stored experience), and the space cannot express one | **Binding limitation for the workspace lever.** This motivates compositional / conditional procedures (future work, §5) |
| **Editor learning mechanism** | Editor feedback did not improve candidates (E4; flat candidate-quality trends). But the editors **did** propose every lever the audit found (line search in all 5 E lifetimes; workspace initialisation 26 times) | **Not the binding constraint here.** It is a real weakness, but the audit shows there was little else to find |

## 4. Regression tests

**All 53 tests pass** after every Task-10 change (`runs10/regression_ledger.json`, 6.9 CPU-s):

| File | Tests |
|---|---|
| `test_gsm.py` | 12 |
| `test_gsm_compute.py` | 7 |
| `test_gsm_full.py` | 23 |
| `test_gsm_b1p.py` | 5 |
| `test_gsm_pg.py` | 7 |

The test gap noted in Amendment 7 is closed. They ran on a separate ledger because the implementation ledger was exhausted (95.3 / 100); that ledger sits inside the approved 8,600.

**Still untested** (no automated test):
- `scripts/task10_audit.py` and the analysis scripts `analysis.py` / `analysis_pg.py`, beyond their unit-tested helpers (`hboot`, `holm`, `fe_to_target`, the B1/B1′ rules). They were exercised only by their real runs.
- The regime-O and E5 code paths for F0/F1, meta-decisions and certification, beyond unit tests and smoke runs. They were never run substantively.
- The Stage-4 driver `scripts/task10_stage4.py`, which has no tests.
