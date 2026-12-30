# ARC-Mini v3, Gate 1: dataset integrity and leakage

Branch `impl/arcmini-v3`. Approved route: ARC-Mini v3 → ARC-AGI-1 autonomous lifetimes → ARC-AGI-2 transfer, stopping at each of 4 gates. This is gate 1 of 4. **Stopped here for review**; gate 2 (backbone profiling and technical validation) has not started.

**Budget.** The ARC implementation and profiling allowance is 20 CPU-min (`runs_arc/cpu_ledger.json`, cap 1,200 CPU-s). Gate 1 used **206.4 CPU-s** across 21 ledgered stage runs; most of that was reruns after the design fixes listed below. GPU used: 0 of 190 GPU-min.

**No ARC data was read.** The leakage audit executes only the 12 arc-dsl solver *functions* for the Stage-2 ARC-AGI-1 tasks; it never opens an ARC task file. No ARC-AGI-2 generator code or data was opened; the ARC-AGI-2 comparison is tag-level only.

## 1. What was built

**Families.** 30 hidden-program families at levels L1–L5 (`srsi_arcmini/families.py`), built on vendored generic arc-dsl primitives (MIT, `635de49`). They cover 39 (family, structure) cells.

**Episodes.** Each episode has 3 demonstrations and 1 query (`srsi_arcmini/episodes.py`). It is generated deterministically from its key and stored in two parts:

- **visible:** `{uid, demos, query}`, grids only;
- **privileged:** `{family, level, struct, tags, prereq, program, slots, meta, target, demos_needed}`.

Generator identifiers, programs, slots and targets never appear in a visible record.

| partition | episodes | contents | who may read targets |
|---|---|---|---|
| base | 23,000 | 23 base families × 1,000 | trainable |
| base_val | 1,380 | 23 × 60 | trainable |
| metatrain | 3,000 | dilate_k, cond_global, odd_one_out | trainable |
| devval | 400 | marker_order | evaluator only |
| lifetime | 4,400 | 10 held-out structures + param_panel, 400 each | evaluator only |
| test (**sealed**) | 1,950 | fresh draws of every lifetime cell (150 each) + rule_of_rules (300, test-only) | evaluator only, and only after unsealing |

**Storage and guards** (`srsi_arcmini/build.py`):

- Files live in `data/arcmini_v3/{visible,privileged,sealed}/*.jsonl.gz`, and `manifest.json` records a sha256 for every file.
- `load_visible("test")` raises unless an `UNSEALED` marker exists.
- `load_training_targets` raises for anything outside base, base_val and metatrain.

**Not committed.** The episode files are not in git. Two independent builds give byte-identical files and hashes (gzip `mtime=0`), so the manifest freezes the dataset and anyone can regenerate it in about 30 CPU-s with `scripts/arcmini_gate1.py build`. This also keeps the sealed partition out of git history.

## 2. Leakage audit against the 12 Stage-2 ARC-AGI-1 tasks

**Tasks.** rsi lifetime: 0520fde7, ce4f8723, 08ed6ac7, 7fe24cdd, d13f3404, 4093f84a, f25fbde4, f9012d9b. inter-transfer: 9dfd6313, d2abd087, e3497940, a61ba2ce.

**Isolation.** The solvers live in `third_party/arc_dsl_audit/solvers.py` and are imported only by `srsi_arcmini/leak_audit.py` (and its gate driver). A test checks the AST of every other ARC-Mini module and script for solver imports, `arc_dsl_audit` strings and `solve_<id>` names.

**The four probes and their results (30 episodes per cell):**

| probe | what it measures | worst result before exclusion |
|---|---|---|
| (a) episode solve rate | the solver reproduces all demos and the query of our episodes | geom/base by 9dfd6313: **0.20** (all other cells 0) |
| (b) random-probe agreement | our program and the solver agree on random grids | geom vs 9dfd6313: 0.25 |
| (c) structural-probe agreement, per slot | agreement on inputs the solver accepts non-trivially, broken down by slot | see below |
| (d) primitive overlap | Jaccard between the solver's primitives and ours | max 0.25 (7fe24cdd: rot90/180/270) |

**Preregistered exclusion rule:** a slot with agreement ≥ 0.5, or a cell with solve rate ≥ 0.5, is excluded from sampling or the family is redesigned. A slot ≥ 0.2 is flagged and disclosed.

| family slot | task | (c) agreement | action |
|---|---|---|---|
| geom `dmirror` | 9dfd6313 (the task *is* dmirror) | 1.00 | **excluded** |
| objwise recolour-all-to-1 | d2abd087 (recolours size-6 objects red, all others blue) | 0.80 | **excluded** (`ObjWise.EXCLUDE`; recolour colour is uniform over the remaining 8) |
| boolean AND, output colour 2, horizontal | 0520fde7 | 0.30 | flagged, kept (below 0.5) |
| all others | | ≤ 0.125 | none |

**After exclusion.** Rerunning all 12 solvers on the *built* dataset (`postleak`: up to 60 episodes per family, structure and partition, all partitions including the sealed test) solves **0 of every cell** (max 0.0).

## 3. Integrity checks (all pass)

| # | check | result |
|---|---|---|
| 1 | visible records contain only `{uid, demos, query}` | pass |
| 2 | deterministic regeneration (content hash) | pass |
| 3 | no duplicate episode within or across partitions | pass (0 duplicates) |
| 4a | **rule-held-out** structures (seq2, objwise2, sym_complete, cond_recolor, select_pred): no base-structure rule of the same family reproduces the episode | pass; max 0.0075 (objwise2 lifetime: 3 of 400), threshold 0.05 |
| 4b/c | **argument-held-out** structures: held-out argument values are disjoint from every value base shows | pass. repeat_k k {1–3} vs {4–9}; gravity fall {1–4} vs {5–9}; propagate ray length {1–4} (propagate_short) vs {5–9}; periodic true period {2,3} vs {4}; exemplar transform {hmirror, vmirror, recolor} vs {rot180} |
| 5 | demonstrations needed (an enumerated alternative fits the query without them) ≥ 0.9 in every cell | pass; min 0.929 (repeat_k held-out), 6 cells below 1.0 |
| 6 | trivial heuristics (copy input, mode-colour fill, last demo output, colour map, most common demo output) ≤ 0.2 exact on lifetime, test and devval | pass; max 0.04 (rule_of_rules copy_input) |
| 7 | coverage of base families by query size band | reported. Exemplar covers only 5–7 (fixed 7×7 layout); translate, objwise, cond_recolor and select_pred are ≥ 90% in the 8–10 band |
| 8 | sealed partition kept separate from visible | pass |

**ARC-AGI-2 overlap at tag level only:** compose, crop, fill_region, frame, move, periodic and ray are shared with the ARC-AGI-2 tag list in `srsi_data/selection_v2.py`.

## 4. Design defects found by the checks and fixed during Gate 1

Every substantive output above comes from the final build. Earlier builds were discarded.

1. **objwise2.** The hollow pairs used 3×3 squares. A hollowed 3×3 square is invariant under hmirror, vmirror and rot180, so the held-out pair (vmirror, hollow) behaved exactly like base (rot180, hollow): 53% of held-out episodes were solvable by a base rule, and the base pair was itself degenerate. **Fix:** a 4×4 square with one corner removed, whose orientations are all distinct. Separation went from 0.53 to 0.0075.
2. **exemplar was reclassified** from rule-held-out to argument-held-out. Its program reads the transform from the in-grid exemplar, so held-out rot180 is the same program with a transform never shown as an exemplar in base (rot180 does appear in base geom). The check is now value disjointness. **This is a weaker novelty claim than a new rule and is disclosed as such.**
3. **gravity and propagate.** A fall or ray of length 5 could occur in base (6×6 grids) as well as in held-out. **Fix:** base is capped at 4.
4. **periodic.** A random length-4 tile can have a smaller true period (for example 2525), so held-out rows could be base-like. **Fix:** instances are rejected unless every row's true minimal period lies in the structure's range, and the period is now recorded.
5. Earlier smoke-test fixes:
   - exemplar and rule_of_rules got a demo-dependent output-format slot, so demonstrations are needed;
   - seq2 and objwise2 hypotheses now span every pair in the structure;
   - periodic held-out uses p = 4 (p = 5 does not fit in width 10);
   - sym_complete is built as an exact involution.
6. Infrastructure: a slot-exclusion hook for objwise; byte-reproducible gzip.

## 5. Open points for the reviewer

1. **Targets in the privileged directory.** Held-out and test targets sit in `privileged/{lifetime,test}.jsonl.gz`, readable only through evaluator code, because `load_training_targets` refuses them. Should the test targets also move under `sealed/`, so the unseal marker governs both?
2. **Exemplar novelty.** Do you accept it as argument-held-out (a new transform inside a known program)? The alternative is a redesign so the exemplar's transform set itself differs by rule.
3. **Flagged leak.** boolean AND, colour 2, horizontal agrees 0.30 with 0520fde7 on structural probes, below the 0.5 rule. Keep it, or exclude it conservatively?
4. **Size coverage.** It is uneven for a few families (check 7). This affects the base reasoner's training mix and could be rebalanced before gate 3.

## 6. Next gate (not started)

Gate 2 is backbone profiling and technical validation: a forward/backward pass on ARC-Mini episodes, memory and time per step on the GPU host, and a plan for spending the 190 GPU-min. It needs your review of this gate, and a GPU host password at the time of execution.

## Reproduce

```
python scripts/arcmini_gate1.py leak        # runs_arc/leak_audit.json
python scripts/arcmini_gate1.py build       # data/arcmini_v3 (applies the exclusions)
python scripts/arcmini_gate1.py integrity   # runs_arc/gate1_integrity.json
python scripts/arcmini_gate1.py postleak    # runs_arc/leak_postbuild.json
python scripts/arcmini_gate1.py tests       # 6 tests
```
