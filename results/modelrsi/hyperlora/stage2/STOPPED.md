# HyperLoRA Stage 2: stopped by the user (research-direction reset), 2026-12-31 13:02 PST

**Why stopped:** the user reset the research direction to looped recursive self-improvement on ARC ("Stop the current HyperLoRA Stage 2 experiments. Preserve all existing results, checkpoints and code."). All processes were stopped, the results were synced, and the instance was stopped at 13:03:44 PST.

**Spend:** this session about 28 min, about $0.21. The HyperLoRA experiment total is about $0.72 (ceiling $1.20); overall rental about $3.67 of $5.

**Runs:** Option B: 48 training concepts (gen_zoo 300–315) and 6 held-out concepts (gen_select 300–301); scoring at every 4th training concept; one arm at a time.

**Re-ordering:** after launch, the run was about 1.6× slower than the timing run for its first concepts. With the user's agreement, the arm order was changed to persist, reset, AdamW, normalised gradient, then AdamW-13 (`scripts/hyperlora_stage2_follow.sh`).

| arm | status |
|---|---|
| persist | **complete** (54 concepts, 1,296 passes, 144 meta-updates); boundary checkpoint and generator weights kept |
| reset | **interrupted** at concept 13 of 54 (partial `summary.json` and per-pass log kept) |
| AdamW, normalised gradient, AdamW-13 | not run |

**Persist arm, recorded facts** (one seed; no comparison arm completed, so no claims about memory vs previous-update information):
- **Held-out accuracy:**
  - final 0.00, 0.00, 0.00, 0.00, 0.00, 0.03 across the 6 concepts;
  - retention 0.03 on two concepts, 0 on the rest.
- **Training-phase accuracy** (12 scored concepts): 0.25 and 0.19 on two early concepts, 0.06 on one late concept, 0 on the other nine.
- **Interference:**
  - lookahead loss at the start of a new training concept averaged 3.62 over the first 24 and 3.98 over the last 24; at the end of a concept, 2.02;
  - held-out concepts start at 1.0–2.5 and end at 0.28–0.68.
- **Momentum-like behaviour** (training phase):
  - the fit of each update on (−gradient, previous update) has mean coefficient b = 0.81 on the previous update, with cosine to the previous update 0.79;
  - the mean mixing coefficient on each row's own previous-edit row is +0.073, against −0.082 on its gradient row and −0.029 on its parameter row.
- **Memory probes** (24 held-out chunk starts):
  - recomputing the edit with the persistent state reset raises the lookahead loss by +19.7 on average: the state is load-bearing;
  - zeroing the previous-edit input changes it by −0.07.

These numbers come from `persist/summary.json` and `persist/passes.jsonl`. No further analysis was run.
