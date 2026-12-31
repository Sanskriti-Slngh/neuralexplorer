# H1b-headroom: how much can hand-designed learning mechanisms achieve, inside and outside the menu? (draft for review)

**Status:** draft, 2026-12-30. **Not preregistered for running**, no approved GPU cap, nothing run.
- The original [H1b preregistration](../../results/modelrsi/h1b/PREREG.md) (environment v1) is kept unchanged. This plan answers the headroom question on a **validated** environment: v3 if its check passes (see `../../results/modelrsi/env_v2/investigation/REPORT.md`), otherwise v2 with documented exclusions, if you decide so.
- **Not while another GPU experiment runs** (H2 is running now).

**Purpose.** Before H4, establish whether meaningful learning improvements exist, and which kinds:
- **in-menu:** hand-configured settings the generator can already choose;
- **out-of-menu:** conditional procedures it cannot express.

That decides whether a compositional interface is worth building on this environment.

## Systems (all hand-designed; no generator)

| Code | System | Training |
|---|---|---|
| Base | No weight training | none |
| **W** | H1 learner | W |
| **R** | W + replay 0.5, 64 kept, `by_concept` | R |
| **M** | Base + retrieval (k chosen on tuning streams from {4, 8, 16}, `similar`) | none |
| **P** | Base + arithmetic check | none |
| WM, WP, WMP | Combinations | W (reused) |
| RMP | Everything in the menu | R (reused) |
| **Out of menu (references, `mrsi/reference.py`)** | | |
| WG | W + **gated retrieval** (retrieve only on a distinctive match; else abstain) | W (reused) |
| CR | W + **conditional replay** (low 0.25, high 0.75 when replayed loss rises) | CR |
| CU | W + **loss-gated curriculum** (short first, hardest after the loss stalls) | CU |
| LP | W + **learning rate halved on loss plateau** | LP |
| WG+CR | Composite | CR (reused) |
| **Controls** | | |
| M-placebo | Retrieval from another concept's examples | none |
| W-placebo | Trained on solutions shuffled between problems | W-shuffled |
| **V** | Base or W + majority voting at the inference compute of the dearest cell (`verify/compute.matched_reference`) | reused |
| W×2 | W with twice the updates (training compute matched to the dearest training cell) | W×2 |

## Measurements (verifier `compare`, its own fresh streams)

**Five measurements, unchanged:**

| Measurement | What it measures |
|---|---|
| learning | Fixed plain answering procedure |
| performance | The system's own answering procedure |
| process | Share of the needed working that is right before the first error |
| transfer | Unseen structure |
| retention | Earlier concepts at the end of the stream |

**Plus attribution** (new):
- **weights-only learning:** plain procedure and no retrieval;
- **retrieval gain;**
- **execution gain.**

Also reported for every pair:
- compute (training / inference / total ratio);
- per kind and per concept, with losses named.

**Two views, both primary:**

| View | Comparison |
|---|---|
| **Equal steps** | Every cell has the same 24 updates and the same data, compared directly |
| **Equal compute** | Any gain from a cell using more than 1.05× the reference's compute is also compared with the compute-matched control: V for inference, W×2 for training. It counts as a learning improvement only if it survives that comparison |

## Questions (outcomes: supported / contradicted / inconclusive, as in the original H1b)

| Q | Claim |
|---|---|
| Q1 | **Weight learning:** W > Base and W > W-placebo |
| Q2 | **Memory, two separate roles:** retention R > W; retrieval M > Base and M > M-placebo. Retrieval is reported as *retrieval gain*, never as weight learning |
| Q3 | **Process:** P > Base. It counts as *execution*, and as learning only if `learning` rises |
| Q4 | **Combination:** each pair's interaction, labelled as in the original H1b |
| **Q5** | **In-menu headroom:** best in-menu cell vs W, per measurement, at equal compute |
| **Q6** | **Out-of-menu headroom:** best reference (WG, CR, CU, LP, WG+CR) vs its in-menu counterpart (WM, R, W, W) and vs the best in-menu cell, at equal compute |

**Decision rule for the next interface (fixed now):**

| Result | Implication |
|---|---|
| **Q6 supported** for at least one reference | A conditional / compositional interface has something to find here |
| Q6 contradicted or inconclusive while Q5 is supported | The menu already captures the available gains; a richer interface needs a richer environment first |
| Neither supported | Headroom for learning improvements is not demonstrated on this environment |

## Size and cost (estimates; a timing smoke replaces them before any run)

**Units and power:**
- streams of 3 concepts, one per family, from the verifier's own pool;
- 14 streams per tier, which detects differences of about ≥ 0.08 at the measured noise (SD about 0.15). Smaller effects will be inconclusive, and that is stated in advance.

**Basis:** about 68 GPU-s per concept for training plus one scoring pass (env-v2 check), and about 15 s per extra answering procedure per concept.

| Tier | Contents | GPU-s |
|---|---|---|
| A, in-menu headroom | 3 distinct trainings (W, R, W×2); 9 answering procedures (Base … RMP, V) | about 16,000 |
| B, out-of-menu references and placebos | 4 trainings (CR, CU, LP, W-placebo); 8 procedures | about 13,000 |
| **Total** | | **about 29,000** (8 GPU-hours) |
| Reduced alternative | 8 streams per tier; only effects of about ≥ 0.12 detectable | about 16,500 |

**Still to implement before running** (CPU, tests):
- the two placebo mechanisms;
- training-compute matching (an evaluator option for more updates);
- the H1b driver, with the GPU ledger, the gate, and resume;
- the tiny-model tests in `tests/test_headroom_tiny.py`, which are written but **not yet run**, because H2 occupies the GPU.
