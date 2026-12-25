# Phase 11 log (local time, 2026-12-25)

- 14:28 Phase 11 approved (conditional). Pre-registration research/rsi_phase11_plan.md committed before any Phase 11 experimental result; only the audit reproduction (results/rsi/p11/audit.txt) exists. CPU used in Phase 11 so far: about 0.05 h.
- 14:31 Code: p11_model (variants, interventions, recording), p11_tasks.batch_drift, p11_train. Checks on scratch data: full = Phase 7 Q7 exactly; count differs; rate gives eta = 1/(N+1) exactly; frozen variants correct; drift streams finite, orthonormal, E[y^2] 3.4-4.1. Profile: 1.63 CPU-s/step, so about 2.3 CPU-h per training. Launched priority 1-2 (9 drift trainings, 3 concurrent).
