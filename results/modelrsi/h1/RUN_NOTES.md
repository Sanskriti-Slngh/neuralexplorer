# H1 run notes (PREREG.md is unchanged)

Written 2026-12-30, before any model result.

1. **Everything is recorded:** generated answers, updates, per-example losses, adapters at the end of each concept.
2. **Equivalent rules.** `env_equivalence_audit.json` shows that environment v1 has rules with different parameters but identical
   behaviour, and that some fall in different splits:
   - Graph: 60 rules, 52 behaviours, 4 of them in more than one split. Dynamic programming: 144 rules, 134 behaviours, 7 shared.
   - Operations, pipelines, library: listing the same components in another order can change the split. These spaces are very large,
     so an actual repeat is unlikely, but the split does not rule it out.
   - Sequences and digit functions are clean.
   The earlier statement that no rule occurs in two splits holds for the written form of a rule, not for its behaviour. H1 uses
   only `train` and makes no claim across splits, so its criteria are unaffected.
3. **Seeds.** The preregistration does not fix the seeds. Learning-rate seed 1 shares a graph rule with streams 1 and 2, streams 1
   and 2 share one with each other, and so do streams 3 and 4. To keep tuning and confirmation separate:
   - learning-rate seeds are taken in the order 0, 2, 3;
   - stream seeds are taken in the order 0, 1, 3.
   The number of each depends only on measured run time and the 90-minute cap, and is recorded here before the learning-rate stage.
4. **Aborted first timing run (14:49).** MLX's unlimited buffer cache drove the machine to 4% free memory. The run was stopped after 6 updates and is
   not used. Fix: cache capped at 512 MB, plus gradient checkpointing. Replaying the same 6 updates gave bit-identical losses, so learning is
   unchanged. 120 s (estimated) were charged to the H1 budget for the aborted run.
5. **Seed counts, fixed after timing and before any learning-rate result.** A full concept is projected at about 70 s, so within the 90-minute cap:
   learning-rate stage with seed 0 (7 concepts per rate, one per kind), in-context stage with seed 0, and streams with seeds 0, 1 and 3 (21 concepts).
6. **Learning rate:** 0.001 chosen by the preregistered rule (mean AULC 0.130 / 0.221 / 0.180 for 3e-4 / 1e-3 / 3e-3), not at the edge of the grid.
7. **In-context stage ran out of GPU memory** on its first attempt with 48 long prompts per batch, before saving any row. It now uses batches of
   12. Streams keep batches of 48, as in the learning-rate stage.
