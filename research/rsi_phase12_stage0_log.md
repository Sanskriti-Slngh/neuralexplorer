# Phase 12 Stage 0 log (evaluation only; pre-registration research/rsi_phase12_stage0_plan.md)

## 2026-12-26

- 12:59 Wave 1 launched (p12_s0_jobs1.txt, 60 jobs, 3 concurrent): info/refs/B_ideal on a, b, c0; network write sets (bnet); readouts; 0-D on c0; 0-A grid on a; 0-C grid on a.
- 14:59 **Wave 1 done, 0 failed** (7,212 s wall; recorded CPU of outputs 5.92 h).
- 15:00 Per-seed selection on split a only (p12_s0_analyse.py select -> results/rsi/p12/s0/selected.json, committed 44d1407 before any split-b/c0 output was read). Selected causal recognition controller: mem:c:c:e:0.1:geo:1.0:2.0 (seeds 0, 1), mem:c:c:e:0.1:evid:3.0:2.0 (seed 2); the trigger threshold 2.0 is the edge of the pre-registered grid (recorded, not extended). Best simple retrieval control on every seed: det-m (equal-weight mixing after detection). Wave 2 (p12_s0_jobs2.txt, 102 jobs; projected about 1.8 CPU-h, Stage 0 total about 7.8 of the 10 cap) launched.
- The 0-B section of the pre-registered report (p12_s0_report.report_b) was run on b and c0 after selection (it needs only wave-1 outputs). It replicates across seeds and splits; numbers go into the findings. Limitation found: every probe has k_eff >= 4 (world changes align with the 4-task probe blocks), so the pre-registered change-instant comparison (k_eff = 0) has no probes and prints NaN. It is reported as not estimable; no definition is changed.
