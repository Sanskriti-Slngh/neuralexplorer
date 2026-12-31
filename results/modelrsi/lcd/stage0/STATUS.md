# Stage 0: stopped by the user, no verdict

2026-12-30. Calibration finished; 4 of 12 learners finished (one stream of three). 3661 of 7,200 GPU-seconds. **S1 to S4 were not evaluated and no verdict exists.** Everything below is one stream, exploratory. Rules: [PREREG.md](PREREG.md).

| Utility, mean of 3 repeats | No change | Rehearse | Help while answering | Stronger training |
|---|---|---|---|---|
| Lost | .344 | **.839** | .703 | .292 |
| Overridden | .844 | **.911** | .849 | .583 |
| Steps too small | .651 | .599 | .578 | **.677** |
| At its limit | **.578** | .562 | .531 | .526 |

- **Noise:** repeats of the same intervention spread by .093 (standard deviation), about .05 for a mean of three. Only the large gaps stand out: for "lost", rehearsal and help against the other two. The best choices for "steps too small" and "at its limit" are within noise.
- **The first pair was not a look-alike pair here.** "Overridden" still solved 83% of old problems, "lost" none. The recipe (a short burst after replay) missed its calibration target: it overrode the old concept in one stream of two, and only at the longest burst.
- **"Lost" was made artificially.** Long training missed its target (old rule recognised .25 in one stream, .88 in the other), so the adapter was shrunk to a tenth, as the rule foresaw.
- **Calibration suggests a better recipe for "overridden".** After 24 updates on the new concept with no replay, both streams solved no old problems but still recognised the old rule in .88 and 1.00 of cases. The shrunken learners also solved none and recognised .21 and .46. Same visible failure, different cause.
- **"Steps too small" missed its target too** (new problems right .17 and .00 at the lowest rate; the limit was .15).
- **Signals are cheap:** behaviour 3 s, internal 1 s, hypotheses 1 s per learner. **Help while answering is the main cost:** 105 to 313 s per repeat where timed as slowest, against an assumed 45 s, while the computer was short of memory.

Corrupted, arithmetic slips, crowding out and healthy were not part of Stage 0 and are not measured.
