# Task 10, Amendment 8: no-training audit of the modification space (committed before running)

**Question.** Do useful **non-weight** modifications exist in this environment under equal compute, independently of the generator's ability to find them?

**What runs.** Evaluation only: no editor, selector or generator training, and no self-modification. Driver: `scripts/task10_audit.py`.

**Budget:** `runs10/audit_ledger.json`, cap **300 CPU-s**, kernel-enforced, inside the approved 8,600 total (3,083.4 remaining before the audit).

**Method:**
1. **Sweep** from G1: **51** single-setting changes covering every non-weight setting over its domain grid. This includes the compute-cheaper variants: line search on 4 / 8 / 16 of 32 support examples, minibatching, early stopping. Then **pairs** of the 6 best feasible singles by view-Ca gain.
   - Views Q, C (reserved) and Ca (actual), on the fresh audit set `t10_audit` (24 in-family tasks, 12 retention tasks, 8 experience supports).
   - **Feasible** means K16 gain ≥ −0.005 and retention gain ≥ −0.01, as point estimates in that view.
2. **Confirmation** on a fresh set, `t10_audit_confirm` (32 in-family, 16 retention). The top 5 feasible configurations by Ca and the top 5 by Q are re-evaluated.
   - Lower bounds are one-sided at 95%, **Bonferroni-corrected** over the confirmed configurations (bootstrap over tasks).
   - **References on the same set:** the weight-only Task-10 heads (B, 5 seeds) and the PG-cm heads (whose gains are weight edits).
   - Generalisation of the confirmed configurations in view Ca: held-out subspaces (16) and R3 (16).

**Interpretation (fixed now):**
- **A useful compute-efficient non-weight modification exists** if at least one confirmed non-weight configuration has a view-Ca gain with Bonferroni lower bound > 0, and its K16 and retention point gains are non-inferior (Ca).
- **If one exists** and no Task-10 lifetime committed it or an equivalent, the limitation is in the **editors / search**.
- **If none exists**, the limitation is in the **modification space**. Whether the space or the environment is responsible is judged with the step-view results: for example, line search helps at equal steps but not at equal compute.

**Run alongside the audit (disclosed):** the outstanding regression tests, all 53 tests in `tests/test_gsm*.py`, on a separate 15 CPU-s ledger (`runs10/regression_ledger.json`). The implementation ledger is exhausted (95.3 / 100). This ledger is also inside the approved total.
