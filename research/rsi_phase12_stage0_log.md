# Phase 12 Stage 0 log (evaluation only; pre-registration research/rsi_phase12_stage0_plan.md)

## 2026-12-26

- 12:59 Wave 1 launched (p12_s0_jobs1.txt, 60 jobs, 3 concurrent): info/refs/B_ideal on a, b, c0; network write sets (bnet); readouts; 0-D on c0; 0-A grid on a; 0-C grid on a.
- 14:59 **Wave 1 done, 0 failed** (7,212 s wall; recorded CPU of outputs 5.92 h).
- 15:00 Per-seed selection on split a only (p12_s0_analyse.py select -> results/rsi/p12/s0/selected.json, committed 44d1407 before any split-b/c0 output was read). Selected causal recognition controller: mem:c:c:e:0.1:geo:1.0:2.0 (seeds 0, 1), mem:c:c:e:0.1:evid:3.0:2.0 (seed 2); the trigger threshold 2.0 is the edge of the pre-registered grid (recorded, not extended). Best simple retrieval control on every seed: det-m (equal-weight mixing after detection). Wave 2 (p12_s0_jobs2.txt, 102 jobs; projected about 1.8 CPU-h, Stage 0 total about 7.8 of the 10 cap) launched.
- The 0-B section of the pre-registered report (p12_s0_report.report_b) was run on b and c0 after selection (it needs only wave-1 outputs). It replicates across seeds and splits; numbers go into the findings. Limitation found: every probe has k_eff >= 4 (world changes align with the 4-task probe blocks), so the pre-registered change-instant comparison (k_eff = 0) has no probes and prints NaN. It is reported as not estimable; no definition is changed.
- 15:37 **Wave 2 done, 0 failed** (2,236 s wall). `verify`: 544 of 544 expected outputs present, 3 seeds on every configuration. Recorded Stage 0 CPU 7.57 h (cap 10; no cut needed). Programme total about 80.2 of 100 CPU-h.
- 15:45 Full pre-registered report run (`p12_s0_analyse.py report` -> results/rsi/p12/s0/report.txt, decisions.json). It ran without code changes. Confirmatory decisions on c0:
  - H12.1 supported;
  - H12.2 inconclusive (AUC 0.78);
  - H12.3 falsified (f = 0.06 pooled);
  - H12.3b no contribution (equivalent to equal-weight mixing);
  - H12.4a supported (timing 2-3%);
  - H12.4b supported (write share 96%);
  - H12.5 not supported for the oracle, falsified (flat) for Nassar;
  - Stage 1 gate not passed.
- 16:00 Findings written: research/rsi_phase12_stage0_findings.md, with the comparative recommendation (prioritise better geometry updates over learned retrieval). Stopped before any training or redesign.
- 19:34 **Correction (user review).** The 15:00 entry's claim that every probe has k_eff >= 4 is wrong: the check printed only stationary and gradual. There are 695 (b) and 686 (c0) eligible k_eff = 0 probes in abrupt, recurring, svs, svs-rec and rec3, matching the user's reconstruction. The NaN in the registered row came from averaging without skipping missing values. The registered output is preserved; the corrected analysis is part of Stage 0-E. Stage 0-E (evaluation only, approved) is pre-registered in research/rsi_phase12_stage0e_plan.md.

## 2026-12-26 Stage 0-E (evaluation only)

- 19:34 Wave 1 launched (25 jobs: network trajectories on a/b/c0/e0, split-a write rules and diagnostics).
- 20:52 Wave 1 done: 25/25, 0 failed, 3.89 CPU-h. Split-a selection frozen (selected.json, 8a902bd): R* = grid readout d0.125:0.5 on all seeds; rule* = wpow:2; best write-only = wpow:0.5. Analysis dry run on a passed without code changes.
- 20:53 Wave 2 launched (26 jobs: write rules on e0 and b; diagnostics on b and c0).
- 21:23 Wave 2 done: 26/26, 0 failed, 1.47 CPU-h. Verify: 171/171 expected outputs, all three seeds on every split. Stage 0-E total 5.26 CPU-h (cap 8); Phase 12 about 85.5 of 100.
- 21:24 Report written. Primary on e0 NOT MET (rule* - net with R* = +0.0016/+0.0014/+0.0016; no causal rule beats the network). Privileged headroom at the same 5 inputs 0.044. Findings: research/rsi_phase12_stage0e_findings.md. Stopped before training.
