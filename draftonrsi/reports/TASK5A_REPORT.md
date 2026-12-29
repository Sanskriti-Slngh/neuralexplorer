# Task 5A report: revised dataset pilot (P0), construction and validation

Date: 2026-12-29.
- **Compute:** CPU only, about **35 CPU-s** of the 15 CPU-minute budget (`runs5a/cpu_ledger.json`: build 11.8, audit 3.2, extras 2.6, reproducibility rebuild 12.2, unit tests about 2, plus a few short inspection commands).
- **Not done:** no model training, no GPU use, no access to ARC-AGI-1 or ARC-AGI-2.
- **Preserved:** all earlier datasets, models and results are unchanged.
- **New environment:** `srsi_env/` and `data/env_p0_v1/`, dataset version `srsi-env-p0-v1`.

## Answers

1. **Does the dataset eliminate the shortcuts found in the training audit?**
   - **Family-identity plus query shortcut: yes, by construction.** Every episode comes from the same "family" (the pilot vocabulary), with the operation varying unrevealed. In all 873 contrastive and 500 pairing groups, members share identical demo inputs and query but have different answers, so any deterministic query-only predictor has **0% complete-group accuracy** (verified for every fixed query-only predictor, train and dev).
   - **"Pairing is never needed" shortcut: removed for the pairing groups only.** In all 500 verified pairing groups (20% of episodes), unordered demos give multiple answers (100% of dev and of the train sample). In the other 80% of episodes, unordered demonstrations already determine the answer uniquely (100%). A model that ignores pairing can therefore still solve most of the data. That is legitimate (pairing is not needed there), but it means pairing use must be measured on the pairing groups.
2. **Shortcuts that remain** (§5):
   - output dimensions are largely predictable from the demos;
   - a colour-map heuristic solves exactly the recolouring rules (which is the rule itself);
   - operation-type priors give 16–35% *episode-level* query-only accuracy, but 0 at group level;
   - a weak input cue for SHIFT;
   - pairing groups are recognisable from their orbit-structured demo inputs, though which member is not.
3. **Ready for backbone training?** **Yes, for the dev-only falsification pilot (Task 5 specification, P1–P2)**, with the reporting rules in §7. It is **not** a full curriculum: Levels 3–4, count encodings and composition training are deliberately absent.

## 1. Implementation

| file | content |
|---|---|
| `srsi_env/ops.py` | pilot vocabulary with exact semantics; exact D4 algebra (faithful 2 × 3 probe, minimal word lengths 0/1/1/1/2/2/2/3); the exact set of 2,341 colour maps reachable with ≤ 2 RECOLs |
| `srsi_env/identify.py` | exhaustive, exact bounded identifiability checker; unordered-demo checker; acceptance verdicts |
| `srsi_env/sample.py` | rule-independent input sampler; single, contrastive and pairing-group constructors with degeneracy filters |
| `srsi_env/build.py` | deterministic generator; split assignment by unit; held-out parameters; duplicate protection; v2 storage layout |
| `srsi_env/config_p0.py` | dataset config, so the existing `ARCData` loader and out-of-process evaluator work unchanged |
| `srsi_env/audit.py`, `scripts/env_p0_extras.py` | shortcut audit; reproducibility, enumeration cost and figures |
| `tests/test_env_p0.py` | 11 tests (all pass) |

**Vocabulary** (exact semantics in `ops.py`; G has H rows and W columns, 0 is background):

| op | definition | output size |
|---|---|---|
| ROT90 | O[r, c] = G[H−1−c, r] (clockwise) | W × H |
| FLIPH | O[r, c] = G[r, W−1−c] | H × W |
| FLIPV | O[r, c] = G[H−1−r, c] | H × W |
| SHIFT(right) | O[:, 0] = 0, O[:, c] = G[:, c−1]; the rightmost column is discarded | H × W |
| CROP | bounding box of non-zero cells; undefined if there are none | bbox |
| RECOL(a→b) | a ≠ b in 1–9; every a-cell becomes b | H × W |

Identity (depth 0) is included in the checker and never used as a task.

**No conditional colour map was added.** Genuine pairing dependence is constructed with the existing D4 operations:
- **Construction:** take pA ≠ pB in {ROT90, FLIPH, FLIPV}, with g = pA⁻¹∘pB an involution. This holds for all three pairs; for (H, V), g = 180°. Let the demo inputs be orbits {x, g(x)}. Then pA(g x) = pB(x), so both programs produce the same *unordered* output multiset on identical inputs, while the ordered pairs differ.
- **Consequence:** pairing groups exist only for geometric rules. Colour-conditional pairing groups would need the extension and are left for a later revision.

## 2. Identifiability: what is claimed, and the exact bound

**Claim (and nothing more).** For every accepted episode, **all programs of at most 2 operations over {ROT90, FLIPH, FLIPV, SHIFT(right), CROP, RECOL(a→b) for all 72 ordered colour pairs, and identity}** that are consistent with the demonstrations produce the same query answer. That answer is the generator's, and no consistent program of depth 0 (identity) exists.
- **Not claimed:** anything beyond this vocabulary or beyond depth 2, or any human notion of "the intended rule".
- **Rejections:** episodes with a consistent program that is undefined on the query are rejected, and so are episodes where a consistent program is shorter than the generator.

**Exactness:**
- **Reduction:** colour maps fix 0 and map non-zero colours to non-zero colours, so they commute exactly with ROT90, FLIPH and FLIPV (cell permutations), with SHIFT (which introduces 0) and with CROP (the zero pattern is preserved). The lemma is in `ops.py`, and a randomised test checks it on 200 grids × 31 words.
- **Search space:** every program is therefore φ∘s with |s| + d(φ) ≤ 2. There are 2,341 + 5 × 73 + 25 = **2,731 (word, map) pairs**, covering all **6,007** explicit token sequences of ≤ 2 operations.
- **Evaluation:** each candidate is evaluated on the **actual** demonstrations and query. No behavioural hashing is used anywhere, and D4 equivalences such as RR = HV are exact by evaluation.
- **Cross-check:** `test_checker_matches_explicit_brute_force` enumerates all 6,007 explicit programs on sampled episodes (ROT90, CROP, RECOL, SHIFT, FLIPH) and finds the identical answer sets, including the undefined case.

**Cost** (dev, 659 episodes): **median 0.60 ms per check** (p90 0.74, p99 0.92); 33 consistent (word, map) programs at the median (p99 57). The unordered-pairing check on pairing episodes takes 3.1 ms (p99 7.3).

## 3. Dataset

**Rule-independent inputs** (the same sampler for every rule):
- **Size:** H ~ U{2..8}; W = H with probability 0.5, otherwise W ≠ H.
- **Content:** 1–3 colours; a content sub-rectangle with probability 0.85; density U(0.3, 0.8); at least 2 non-zero cells.
- **Universal filter:** reject any grid fixed by a non-identity D4 element.

**Episode kinds:**
- **single:** one operation, 3–4 demos.
- **contrastive:** groups of 2–3 with identical demo inputs and query: geometric sets, recolour sets RECOL(a→b_j), or mixed (one recolour plus one spatial op).
- **pairing:** groups of 2, with 4 demos made of two orbits.

| split | episodes | single | contrastive (groups) | pairing (groups) | held-out-parameter episodes |
|---|---|---|---|---|---|
| train | 3,672 | 1,422 | 1,552 (674) | 698 (349) | 0 |
| dev | 659 | 274 | 217 (97) | 168 (84) | 55 (7 dev-only pairs) |
| eval (sealed) | 671 | 304 | 233 (102) | 134 (67) | 50 (7 eval-only pairs) |
| **total** | **5,002** | 2,000 | 2,002 (873) | 1,000 (500) | 105 |

**Shapes:**
- **Non-square inputs:** about 50% by construction.
- **Changed output size:** 21–30% of single and geometric-contrastive episodes have output shape ≠ query shape (ROT90 on non-square grids, CROP).

**Construction and rejection:**
- **Throughput:** about 0.24 s of CPU per 100 accepted episodes, including rejections.
- **Acceptance:** single 34%, contrastive 30%, pairing 19%.
- **Rejection reasons** (`manifest.json → generation.rejections`): mostly ambiguity within the bound, for example a recolour query containing an undemonstrated colour, or a pairing group whose orbits also fit another D4 element. The rest are degeneracy: all demo outputs equal to their inputs, or the query answer equal to the query input.
- **Memory:** peak 74 MB.

**Splits:**
- **Assignment:** units (an episode or a whole group) are assigned to splits before sampling, so **no group straddles splits** (verified).
- **Duplicates:** no episode and no query→answer pair occurs in two splits (verified).
- **Held-out recolouring parameters:** 14 of the 72 ordered pairs. 7 appear only in dev and 7 only in eval; training never uses any of them (verified).
- **Sealing:** eval targets sit in `sealed/` (the loader refuses them, and the evaluator requires the unseal phrase). **No model and no predictive baseline scored the eval pool.** Only the structural validity checks of §4 read it.

**Reproducibility:** a full rebuild in a fresh process with a different `PYTHONHASHSEED` is identical in all 9 data files (array-by-array). The unit test also regenerates a small build twice and compares.

## 4. Structural validity (all splits)

| check | train | dev | eval |
|---|---|---|---|
| contrastive groups with identical demo inputs, identical query and pairwise distinct answers | 674/674 | 97/97 | 102/102 |
| pairing groups with identical demo inputs, identical **unordered** demo outputs, different ordered pairing and different answers | 349/349 | 84/84 | 67/67 |
| units, episodes or query→answer pairs in more than one split | 0 | 0 | 0 |
| held-out pairs leaking (train uses any; dev uses eval's; eval uses dev's) | 0 | 0 | 0 |

## 5. Shortcut audit on the accepted distribution (train and dev; `runs5a/shortcut_audit.json`)

Episode-level exact accuracy, dev split; train is similar. "Group" means every member of the group is correct.

| baseline | single (274) | contrastive: geometric (103 / 43 groups) | contrastive: mixed (74 / 37) | contrastive: recolour (40 / 17) | **pairing (168 / 84)** |
|---|---|---|---|---|---|
| Query-only: best fixed op applied to the query (episode) | 0.20 (SHIFT) | 0.24 (SHIFT) | 0.15 | 0.00 | 0.35 (FLIPH) |
| Query-only: complete-group accuracy (any fixed predictor) | – | **0** | **0** | **0** | **0** |
| Copy query input | 0 | 0 | 0 | 0 | 0 |
| Copy last demo output / any demo output | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Colour-map heuristic (cellwise map from demos) | 0.13 (= the RECOL share) | 0 | 0.50 (the RECOL member) | 1.00 (the rule *is* a colour map) | 0 |
| **Unordered demos determine the answer** | 1.00 unique and correct | 1.00 | 1.00 | 1.00 | **0.00: multiple answers in 100%** |
| Shuffled pairings (derangement): result | 100% inconsistent | 100% inconsistent | 100% inconsistent | 100% inconsistent | 87.5% inconsistent; **12.5% give the other member's answer** |
| Dimension rule a (query shape, else last demo output shape) | 0.72 | 0.67 | 0.80 | 1.00 | 0.72 |
| Dimension rule b (a, plus transpose when demos transpose) | 0.85 | 0.86 | 0.89 | 1.00 | 0.94 |

**Demo-input-only rule classifier.** A softmax regression on 40 features of the demo inputs and query only (sizes, colours, density, border occupancy), trained on train singles and tested on dev singles:
- **Overall:** **22.3%** (95% CI 17.2–27.4) against a 19.3% majority rate (chance 16.7%), so not significantly above the majority rate.
- **Per class:** SHIFT 39.6% (n = 53), a residual input cue. The others are 7.5–25%.
- **Within groups:** demo inputs are identical across members, so the classifier gives every member the same prediction (100%). Its all-members-correct rate is 0 for geometric, mixed and pairing groups. For recolour groups it is 0.18–0.20, because all members share the type RECOL and only the parameter differs, which inputs cannot reveal.

**How to read these baselines:**
- **Query-only predictors** are bounded by the operation-type frequency at the episode level, and are exactly 0 at the group level, as required.
- **For single and contrastive episodes, pairing is unnecessary,** so shuffled-pairing harm is not required there. Those shuffled demos become *inconsistent* rather than pointing to another answer.
- **For pairing groups, pairing is necessary and verified:** unordered information never determines the answer.

## 6. Remaining shortcuts and limitations

| item | status |
|---|---|
| Dimension prediction | **Not shortcut-free.** With this vocabulary only CROP makes output size content-dependent. The rule "same size, or transposed if the demos transpose" gets 83–100%, so the specification's ≤ 60% target for the trivial rule is not met (rule a: 64–100%). This lets a model get dimensions right without the rule; it does not give exact answers. |
| Colour-map heuristic | Solves every RECOL episode, because the rule *is* a colour map. This is not a leak, but RECOL accuracy alone says nothing about rule inference beyond reading a map. |
| Operation-type prior | A fixed op applied to the query scores 16–35% per episode. Use group-level metrics on contrastive and pairing groups. |
| SHIFT input cue | Weak (39.6% for the input-only classifier on SHIFT, n = 53), probably from acceptance conditioning. Monitor it. |
| Pairing-group recognisability | Orbit-structured demo inputs reveal *that* an episode is a pairing group and which D4 pair is involved. They never reveal which member it is, and that is what is scored. |
| Pairing coverage | Pairing dependence exists only for geometric rules (20% of episodes). Colour-conditional pairing would need the conditional colour map extension. |
| Identifiability scope | Only within the 6-operation, depth-2 bound. Programs outside it (for example a full transpose primitive, depth 3, conditionals) were not considered. |
| Size | 5,002 episodes. Training should use online generation: about 400 accepted episodes per second on one core, far above the training consumption of about 19 samples per second. |

## 7. Recommendation for the backbone pilot (dev only)

The data is ready for P1–P2 of the Task 5 specification, with these reporting rules:

1. **Primary rule-inference metrics:** complete-group accuracy on contrastive and pairing groups. A query-only predictor scores 0 there.
2. **Pairing use:** evaluate the shuffled-pairing criterion (F3) on the **pairing groups**, since pairing is unnecessary elsewhere. On singles, report shuffled demos as a demonstration-consistency probe.
3. **Exact accuracy, not proxies:** report exact accuracy per operation type, with held-out recolouring parameters separately. Do not use dimension or cell accuracy as evidence of rule inference.
4. **Training data:** generate fresh episodes online with the same builder and seeds disjoint from dev and eval. Score dev only, and leave the sealed eval pool untouched.

## 8. Artifacts

| artifact | path |
|---|---|
| Data | `data/env_p0_v1/` (public, targets, sealed, privileged, manifest with the generation statistics and identifiability bound) |
| Audits | `runs5a/shortcut_audit.json`, `runs5a/extras.json` (enumeration cost, reproducibility), `runs5a/cpu_ledger.json` |
| Visual examples (`runs5a/examples/`) | `L1_{R,H,V,S,C,RECOL}.png`; complete groups `L2_contrastive_geom.png`, `L2_contrastive_recol.png`, `L2_contrastive_mixed.png`, `L2_pairing.png`; `heldout_recol_dev.png` |
