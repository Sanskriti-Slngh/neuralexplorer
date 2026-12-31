# Gate decisions before the pilot (2026-12-31, from `results/modelrsi/step5_cuda/t_*.json`, rerun after the two fixes in TRAINING_NOTES.md)

| Gate | Rule (preregistered, Amendment 1) | Result on the CUDA held-out learners | Decision |
|---|---|---|---|
| G3 bridge | Beat majority, shuffled, text and logreg on every predictive question | Equal to shuffled and to majority on every question ("falls" .815, "solves" .50, "keeps" .50). Logreg on the same statistics beats majority on "solves" (.625) and "where" (.75) | **fail**: the bridge learned the per-question prior, not the numbers |
| G4 weight head | Held-out relative error below the constant edit (training mean) | 0.583 vs 0.452 (on Mac report learners 1.06 vs 2.41: it does not transfer) | **fail** |
| G4 adapter | Held-out preference accuracy above the base model | 0.75 vs 0.80 (20 pairs) | **fail** |

**Not run:** G3 and G4, recorded as not run by the pilot driver.

**Run:** G2, R-only, N-only, B-tpe, B-sh, B-rand, G1, B-default, G2-8, plus the speculative-verification ablation with the G2 generator. The value-model priors come from D2 (features only; no bridge).

**Not weakened or redesigned:** no gate, threshold, environment or benchmark was changed.
