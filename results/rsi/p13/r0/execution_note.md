# R0 execution note (2026-12-28 14:07-14:16)

To shorten the wait, I started a low-priority pre-evaluation of saved checkpoints for dirA, dirH and dirAH. It was the same `p12_lw.run_eval(0, "a", [kind@step])` call that the runner's eval job makes, and that job skips outputs that already exist. I stopped it after about 8 minutes for two reasons:
1. It added load that slowed the trainings.
2. It made the runner throttle itself.

What remains of it:
- Three valid outputs: `dirA_0.pt`, `dirH_0.pt`, `dirAH_0.pt` (split a, step 0).
- Wasted CPU, all charged to the R0 ledger:
  - three runs at step 250, stopped at about 164 CPU-s each;
  - three earlier runs at step 250, killed with their cap wrappers. These are charged at their 200 s limit as an upper bound (`*_killed` entries).

Methods, data, checkpoints and the gate are unchanged.
