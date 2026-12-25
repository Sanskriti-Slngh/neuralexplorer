# Phase 9 log (implementation changes, failures, deviations; times local, 2026-12-25)

- 01:39 Overnight workload authorised. Hard stop 15:39.
- 01:40–02:05 Phase 8b (approved fourth condition + diagnostic) implemented; harness reproduces the stored Phase 8 results exactly (76/76 tensors); pre-registered (`dc8538d`) with the Phase 9 branch rule fixed before any result; 26 evaluation jobs launched 5 at a time.
- 01:41 Test-count bug in test_p8b test 1 (expected >= 90 tensors; correct count is 76, all matching): threshold corrected, all tests pass. No result affected.
- 01:43 Position-count bug found before any run: the probe after the 12th target task is at lifetime position 60, so reset schedules need 61 positions; fixed before testing.
- 02:10 Development-data design check on cross-rep8 (already seen): fresh path alone vs reset bank (recorded in the Phase 9 plan section 0). Determined the Branch A gate design (a per-observation fresh-vs-bank weight).
- 02:20 Phase 9 Branch A code (p9_model, p9_tasks, p9_train, p9_eval, p9_report) and the independent crossed experiment (p9x_cross) written; test_p9 all pass; crossed harness reproduces stored Phase 8 entry (9e-5) and fresh GP (exact) results.
- 02:21 Memory check: swap 5.3 of 6.1 GB used by other applications; trainings capped at 6 concurrent (about 1.25 GB each); evaluations (0.2 GB each) in a separate queue of 3.
- 02:21 Convention fix in p9x_cross before any test run: geometries are scaled to the Frobenius norm of the network's own Macc (otherwise the Q7 geometry at the learned eps would not equal the network's own Q).
- 02:22 p9x_cross takes its world tag as an argument and refuses to tune on anything but the development tag.
- 02:09 DEVIATION (section X): on development worlds several tuned eps values sat at the lower edge of the pre-registered grid (x 1/4), notably for the AGOP geometry with both learners, so AGOP could be under-tuned. Decided before reading any test output: the pre-registered grid stays the primary analysis; a sensitivity run with the grid extended to x 1/16 and x 1/8 (`tune-wide`, `test_wide_*`) is added and reported beside it.
