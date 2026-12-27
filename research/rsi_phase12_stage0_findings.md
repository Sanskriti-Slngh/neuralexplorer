# Phase 12 Stage 0: findings (evaluation only)

Date: 2026-12-26. Pre-registration: `research/rsi_phase12_stage0_plan.md` (commits 640ccab, 737e59f; report code written before any
split-b / c0 output was read). Full output: `results/rsi/p12/s0/report.txt`, `decisions.json`, `selected.json`. Log:
`research/rsi_phase12_stage0_log.md`.

Nothing was trained. No architecture was changed beyond the approved evaluation-only geometry memory in the controller. Phase 11
and headroom-study verdicts are unchanged. **No RSI claim is made.**

## Addendum 2026-12-26 (user review): the change-instant claim was wrong

§3 says the change-instant comparison (k_eff = 0) is not estimable because every probe has k_eff ≥ 4. **That is wrong.** The check behind it printed only stationary and gradual, where the world id never changes. An independent reconstruction by the user, confirmed here, finds **695 eligible probes on b and 686 on c0**, in abrupt, recurring, svs, svs-rec and rec3. The registered row printed NaN because the report averaged over all six changing environments and over streams without skipping missing values; gradual and many streams have no eligible probe. The registered output is preserved as printed. The corrected per-environment analysis is in Stage 0-E (research/rsi_phase12_stage0e_plan.md §2). No other Stage 0 result depends on this row.

## 0. Bottom line

1. **Where the remaining ~0.10 error gap comes from (0-B, run first).** The gap is measured on the six changing environments,
   learned network against the true subspace. The decomposition replicates almost exactly across 3 seeds and across b and c0:

   | Source | b | c0 |
   |---|---|---|
   | biased geometry estimation | **64–66%** | **69–70%** |
   | insufficient observations | 28–29% | 28% |
   | recursive accumulation | 3–5% | 0–1% |
   | downstream readout | 2% | 1–2% |

   Biased geometry estimation splits into two parts:
   - the writer's estimation error at the same inputs: about 35%;
   - the AGOP bias that remains even with true gradients: 31–34%.

   What is written accounts for 91–96% of the gap. Timing accounts for 2–6%.
2. **Causal retrieval does not work here (0-A).** It recovers **6%** of the matched privileged retrieval gain, pooled on both b
   and c0. That gain is itself only −0.012 on the returning environments (c0; −0.014 on b). Causal retrieval is **equivalent to
   equal-weight mixing**, a simple control, on all seeds. The **Stage 1 gate is not passed** on any seed. The bottleneck is *when* to retrieve:
   - even with oracle memories and oracle identification, a causal trigger keeps only −0.001 to −0.002 of the −0.012;
   - recognition AUC with perfect memories is 0.78.
3. **The restricted-oracle rate result holds on fresh worlds (0-D).** Every causal rate controller is equivalent to `learned`
   within ±0.01. The restricted oracles gain 0.001–0.004, which is a lower bound on a privileged rate controller's gain, not a
   ceiling.
4. **Volatility does not open a rate headroom (0-C).** The environment-level oracle's gain rises from −0.004 (h = 1/8) to −0.007
   (h = 1/2). That is not the predicted doubling. The gain comes mostly from the *recurring* variants, not from volatility.
5. **Recommendation (§6):** prioritise **learning to produce better geometry updates** over learned retrieval. The retrieval upside
   is small (at most 5–10% of the gap, and only when worlds return) and is limited by a demonstrated evidence bottleneck. The
   write-side gap is about two thirds of the error in every environment, stationary included. The caveat is that this was
   measured with privileged rungs, so how much a causal writer can capture is still open.

## 1. Coverage, selection, compute

- **Coverage:** 544 of 544 expected outputs present (`p12_s0_analyse.py verify`): 3 seeds × splits a, b, c0, for every
  configuration. Nothing is missing.
- **Runs:** wave 1 had 60 jobs and wave 2 had 102. 0 failed in either.
- **Selection** (split a only, per seed; `selected.json`, committed 44d1407 before b/c0 were read):

  | Selection | Seed 0 | Seed 1 | Seed 2 |
  |---|---|---|---|
  | crec (causal retrieval) | `mem:c:c:e:0.1:geo:1.0:2.0` | `mem:c:c:e:0.1:geo:1.0:2.0` | `mem:c:c:e:0.1:evid:3.0:2.0` |
  | best simple control | det-m (equal-weight mixing) | det-m | det-m |
  | 0-C environment-level oracle | floor 0.1 (recurring variants) | same | same |

  - The selected crec trigger threshold of 2.0 is the most conservative value in the pre-registered grid. It is recorded, not
    extended.
  - Seed 2's evid detector rarely fires: it detects 3% of changes within one task, against 57% for geo.
  - The 0-C oracle used floor 0.1 on the recurring variants on every seed, and floor 0.2–0.3 on the fresh variants.
- **Stage 0 compute:** 7.57 CPU-h recorded, against a projected 8 and a cap of 10. No cut was needed. Programme total: about
  72.6 + 7.6 ≈ **80.2 of 100 CPU-h**.

## 2. Confirmatory decisions (c0; b gives the same verdicts except where noted)

| Test | Statistic (c0, seeds 0 / 1 / 2) | Verdict |
|---|---|---|
| H12.1 restricted-oracle rate result | const, floor, Nassar, soft:evid vs learned: all within ±0.0013, adjusted CIs inside ±0.01 | **supported** |
| H12.2 recognition (oracle memory) | AUC 0.778 / 0.779 / 0.781 (supported if ≥ 0.85, falsified if < 0.75) | **inconclusive** (between bounds) |
| H12.3 achievable retrieval | f = 0.09 / 0.03 / 0.05, pooled 0.06 (b: 0.11 / 0.03 / 0.04, pooled 0.06) | **falsified** (f < 0.25) |
| H12.3b recognition beyond retaining alternatives | crec − det-m, all seven: +0.0002 / +0.0008 / −0.0000, equivalent (±0.005) | **not supported**: no contribution |
| H12.4a timing share | L0→L1 closes 3% / 2% / 2% (b: 5–6%) | **supported** (< 20%) |
| H12.4b write share | L2→L7 is 96% / 96% / 96% (b: 91–93%) | **supported** (> 60%) |
| H12.5 volatility dose-response | environment-level oracle −0.0037 → −0.0071 (1.9×); Nassar −0.0026 → −0.0033 | **not supported** (oracle; on b: flat, falsified); **falsified** (Nassar, flat) |
| Stage 1 gate | returning Δ = −0.0011 / −0.0003 / −0.0006 (needs ≤ −0.010) | **not passed** |
| Recorded prediction, no falsifier | L2→L3 < 25% | observed 27–28%: slightly above |

## 3. 0-B: decomposition of the gap (requirement 5)

Six changing environments; probes with k_eff ≥ 1; readouts tuned on split a. Error e(1-10), seeds 0 / 1 / 2.

| Step | b | c0 | Share of the gap (c0) |
|---|---|---|---|
| L0 learned, native | 0.431 / 0.431 / 0.431 | 0.433 / 0.432 / 0.432 | — |
| L1 oracle accumulation of the network's writes | 0.426 / 0.425 / 0.425 | 0.430 / 0.430 / 0.430 | 2–3% (timing / weighting) |
| L2 + tuned readout | 0.424 / 0.422 / 0.423 | 0.428 / 0.428 / 0.428 | 1–2% |
| L3 + 10 examples per task | 0.394 | 0.400 | 27–28% (observations) |
| L4 writes without recursive feedback | 0.396 | 0.402 | **−1 to −2%**: feedback *helps* the writes |
| L5 true gradients at the same 10 inputs | 0.361 | 0.365 | 35–36% (writer's estimation error) |
| L6 true gradients at 64 fresh inputs | 0.361 | 0.365 | 0% (finite points do not matter) |
| L7 true subspace | 0.329 | 0.331 | 34% (AGOP bias) |
| gap L0 − ref | 0.102 | 0.101–0.102 | |

- **Stationary** (c0) shares: estimation 53–54%, observations 25–28%, recursive accumulation 8–12%, readout 10–11%. The gap there
  is 0.074–0.077.
- **Order dependence** (single substitutions from L2, c0):
  - true gradients at the same 5 inputs (T5) alone remove 0.062 (61%);
  - 10 network examples remove 0.028 (28%);
  - the network's own 10-example writes remove 0.023 (22%);
  - non-recursive 5-example writes change nothing (−0.002 to +0.001).
- **Simple causal writers.** A GP-gradient write from 5 examples (GP5) is **worse** than the network's writes: +0.009
  non-recursive, +0.012 recursive. GP10 is better by 0.023–0.025; GP40 by 0.038–0.042. A plain fit-gradient writer beats the
  network only when it is given more examples.
- **Capture** tr(PG)/tr(G), changing environments, single write | world mean:

  | Writer | Single write | World mean |
  |---|---|---|
  | T5 | 0.998 | 0.953 |
  | network, recursive x5 | 0.83–0.84 | 0.76–0.77 |
  | network, non-recursive x5 | 0.68–0.70 | 0.64–0.66 |
  | GP5, non-recursive | 0.62 | 0.59 |
  | GP5, recursive | 0.78 | 0.71 |

  Recursive feedback raises the capture of every writer. The network's 5-example writes put 16–17% of their trace outside the
  true subspace.
- **The L6→L7 step is not a readout problem.** L6 already uses the best of 20 spectral readouts, tuned on split a, and still sits
  0.034 above the true subspace. The AGOP of the true functions weights directions by gradient energy, and no spectral reshaping
  of that matrix recovers the projector.
- **Not estimable:** the pre-registered change-instant comparison (k_eff = 0). Every probe has k_eff ≥ 4, because world changes
  line up with the 4-task probe blocks, so it printed NaN. No definition was changed.

## 4. 0-A: causal retrieval (requirements 1–4)

**Leakage (requirement 1).** The causal controller receives a `Poison` object in place of world identities, change points,
return indicators and future observations, including during memory allocation and writing. Any access raises an error. The
tests (`test_p12s0.py`, all pass) check four things on 7 causal specs on recurring and rec3:
- outputs are identical with scrambled info;
- outputs are invariant to the future from task 40;
- every privileged spec fails when given `Poison`;
- the matched oracle reproduces `lrecall2:a` exactly.

**Absolute and fractional gains (requirement 2), c0, returning pool** (recurring, svs-rec, rec3):

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| matched privileged retrieval (same update rules) | −0.0125 | −0.0116 | −0.0124 |
| causal retrieval | −0.0011 | −0.0003 | −0.0006 |
| fraction of the matched gain recovered | 0.09 | 0.03 | 0.05 |
| immediate oracle (retrieves before seeing the task) | −0.0187 | −0.0174 | −0.0186 |
| non-returning cost of causal retrieval | +0.0012 | +0.0016 | +0.0003 |

Over all seven environments the matched oracle gains only −0.005 (b: −0.006), about 5% of the 0.10 gap. The immediate oracle gains
−0.007 to −0.008 (b: −0.010). On b the returning-pool gains are −0.014 to −0.015 (matched) and −0.022 to −0.023 (immediate).

**Simple controls (requirement 3).**
- The three tuned controls are within ±0.0005 of `learned` on every pool:
  - det-n: retrieve the most recently inactive memory;
  - det-r: retrieve a random memory;
  - det-m: equal-weight mixing.
- Causal recognition minus the best simple control is equivalent on all seeds and both splits. **Intelligent recognition adds
  nothing measurable beyond retaining alternatives, and retaining alternatives adds nothing either.**
- The only per-environment hint is recurring, seeds 0 and 2: −0.001 to −0.005. This is exploratory and not adjusted.

**Separation (requirement 4).** c0 figures for the geo seeds 0 and 1 (seed 2 in brackets):

| Component | Measure | Value |
|---|---|---|
| detection | changes detected within 0 / 1 / 3 tasks | 0.38 / 0.57 / 0.70, false alarms 0.13 per unchanged task [0.03 / 0.04 / 0.06, false alarms 0.006] |
| trigger | returns followed by a *correct* retrieval within 0 / 1 / 3 tasks | 0.10–0.11 / 0.14 / 0.17–0.18 [0.02 / 0.03 / 0.04]; 77–78% of returns are never retrieved |
| identification | retrievals early in a return that pick the true world's memory | 73–77% [71%] |
| recognition AUC | oracle memory / causal memory | 0.78 / 0.70 [0.78 / 0.66]; plain change detection on the same streams 0.64–0.69 |
| downstream | e(1-10) at k = 1 after a return | learned 0.417–0.419, causal 0.411–0.417, matched oracle 0.360–0.362 |

**Factorial** (making each part oracle, averaged over the other two; returning pool, gain against learned; ranges over seeds, b and c0):

| Part made oracle | Main effect |
|---|---|
| trigger | **−0.0064 to −0.0100** |
| allocation | −0.0024 to −0.0061 |
| identification | −0.0003 to −0.0010 |

- With oracle memories and oracle identification, a causal trigger (`mem:o:c:o`) still gains only −0.0012 to −0.0015 on c0
  (−0.0017 to −0.0023 on b), against −0.012 (c0) to −0.015 (b) for the full matched oracle.
- The grid selected the most conservative trigger. At an AUC of about 0.78, a false retrieval costs more than a missed one gains.

## 5. 0-C and 0-D

- **0-C** (144-task lifetimes; c0; seeds averaged; gain over learned):

  | | h = 1/8 | h = 1/4 | h = 1/2 |
  |---|---|---|---|
  | environment-level oracle | −0.004 | −0.011 | −0.007 |
  | Nassar | −0.003 | −0.004 | −0.003 |

  - The oracle's gain is not monotone in volatility.
  - At every hazard it comes mainly from the *recurring* variant, where the oracle chose floor 0.1 (−0.006 to −0.018), not from
    the fresh one (0.000 to −0.005).
  - On b the dose-response is flat by the pre-registered rule: |Δ| ≤ 0.003.
  - Caveat: the learned schedule is extrapolated beyond its 72-task training lifetime.
- **0-D** (c0; original `p12_head` code; split-a selections frozen):

  | Controller | Gain against learned |
  |---|---|
  | const:0.3 | −0.0002 to +0.0002 |
  | floor:0.3 | −0.0005 to −0.0002 |
  | Nassar | −0.0009 to −0.0013 |
  | soft:evid | −0.0008 to +0.0001 |
  | oreset | −0.0015 to −0.0019 |
  | environment-level oracle | −0.0010 to −0.0012 |
  | piecewise oracle | −0.0036 to −0.0041 |

  - All causal controllers are equivalent within ±0.01, so H12.1 is supported.
  - The three oracles are restricted-oracle results: lower bounds on what a privileged rate controller could gain, not a ceiling.

## 6. Comparative recommendation: learned retrieval vs learning to produce better geometry updates

**Learned retrieval.**
- *Upside, bounded by privileged retrieval:*
  - with the same update rules: −0.012 (c0) to −0.015 (b) on returning environments, −0.005 to −0.006 over all seven;
  - retrieving before the task is seen: −0.017 to −0.023 / −0.007 to −0.010;
  - exactly 0 when worlds do not return;
  - in total 5–10% of the gap, in a subset of environments.
- *Achieved by a causal controller:* 6% of the matched gain. That is equivalent to equal-weight mixing and far from the Stage 1
  gate.
- *Why:* the trigger is the bottleneck, not memory or identification. A trigger can only use one task of 5–10 examples, and with
  perfect memories that evidence separates "this world has returned" from "unchanged" with an AUC of only 0.78.
- *What learning could add:* a learned retrieval policy could learn a better statistic from the same evidence. It cannot create
  evidence. At this discriminability the selected policy already retrieves rarely, because errors are costly.
- Learned retrieval is therefore a **narrow, small-upside target with an information bottleneck that has been measured**.

**Learning to produce better geometry updates.**
- *Upside:* 91–96% of the gap is in what is written, and this holds in every environment, stationary included (about 80% of its
  smaller gap). It has two parts:
  - **(a) the writer's estimation error at the same inputs**, about 0.035 (35%). Removing it needs a writer that extracts more
    geometry from the same 5–10 examples.
  - **(b) the AGOP bias**, about 0.034 (34%; 14% in stationary). Even perfect gradients, accumulated as an AGOP, do not give the
    projector, and no spectral readout fixes this. A different *write statistic* would be needed. Part (b) is a deterministic
    property of the update rule, and in principle it is removable without extra data.
- *Caveats:*
  1. Every rung that shows this headroom uses privileged information: true gradients and the true subspace. The rungs show
     *where* the error sits, not that a causal learner can remove it.
  2. At the same 5 examples, the obvious causal alternative, a GP-gradient writer with or without recursive feedback, is
     *worse* than the network by 0.009–0.012. The network's writer is not easily beaten at a fixed observation budget.
  3. The 28% from insufficient observations is beyond any write rule at a fixed budget.
  4. Recursive feedback already helps (L3→L4 is negative), so a new writer must keep it.

**Recommendation.** Prioritise **learning to produce better geometry updates**. Do not propose learned retrieval as Stage 1: the
gate was not passed, a simple control does as well, and the attainable upside is bounded at a few thousandths pooled.

The write side is about two thirds of the error, applies in every environment, and is a direct target for "improving its own
learning algorithm". Part (b), the AGOP bias, is the most concrete first target: its size is known (0.034) and it needs no extra
data.

A sensible first step, if you approve it, would be another *evaluation-only* check before any training: test whether a
non-AGOP write statistic closes L6→L7, first with true gradients and then with the network's own gradients at 5–10 examples, with
a pre-registered go criterion of at least 0.01 at 5 examples against the network's writes. This is a suggestion only; nothing has
been started.

## 7. Stopping point

Stage 0 is complete. Nothing has been trained, Stage 1 has not been started, and nothing has been redesigned. `p12-conf-s1`
remains unused and reserved for any future Stage 1. Remaining authorised compute: about 19.8 CPU-h.
