# Phase 7 replication (approved 2026-12-24)

**Superseded as a proposal.** The binding, pre-registered text is the addendum "Addendum (2026-12-24, after the seed-0 pilot, before any replication training)" in `research/rsi_phase7_plan.md`, committed before any replication training started. This file is kept only as a pointer.

Approved: the full replication of Q7, Q7r and N7 on seeds 1 and 2 (six trainings), after six pre-training checks. Their outcomes:

| Check | Outcome |
|---|---|
| 1. Correct the n_t interpretation | **Was wrong, now fixed.** n_t counts target-family *tasks* of 5 examples each, so n_t = 4 and 12 are 20 and 60 examples. Corrected in the plan addendum (A), `rsi_phase7_findings.md`, `p7_report.py` and `p7_cells.py`. No measurement changed. |
| 2. AGOP gets equivalent histories; gains use matched references | **Verified, no change needed.** AGOP is built on the same streams with the same 48-task prefix and the same n_t target tasks, so g and g_c are matched per cell. Two reference limits at n_t > 0 recorded in the addendum (B): AGOP uses target tasks only through its metric, and the oracle GP has no target history, so it is not a ceiling there. |
| 3. Preserve the pilot verdict; preregister corrected criteria | **Done.** The seed-0 verdict stays rung 4; the addendum revises no seed-0 rule or number. Replication criteria R1–R7 and a new verdict ladder are fixed in addendum D and E. |
| 4. Fresh evaluation worlds, paired across models | **Implemented.** `p6_tasks.CROSS_TAG` (`RSI_CROSS_TAG`) namespaces the evaluation-world seeds; the replication uses `cross-rep7` for every arm and seed, with references rebuilt on those streams. `test_p7.py::test_8` checks independence from the pilot worlds and pairing across arms. |
| 5. Absolute error alongside gains, with untrained and different-world controls | **Implemented** in `p7_cells.py`: absolute e(P0), e(same48), e(diff48) per arm, Q7init and L6, the different-world control, and the fresh/oracle/AGOP references at every cell. |
| 6. Distinguish immediate transfer from post-experience improvement | **Done.** They are now two separately pre-registered claims: Claim 1 at n_t = 0 (immediate cross-family transfer, the one the project goal asks for) and Claim 2 at n_t = 4 and 12 (improvement after 20 or 60 examples of the family). Addendum A, D, E. |

Cost: about 14 CPU-h of training in total, laptop CPU only, three jobs at a time.
