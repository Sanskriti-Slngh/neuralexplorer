# H1 report: weight-only baseline

2026-12-30. Qwen3-1.7B-Base, LoRA, learning rate 0.001. Verdicts use the preregistered streams only: 3 streams x 7 concepts, 24 updates per
concept. GPU time 3,205 of 5,400 s. Numbers: `report.json`; every answer and update: `traces/`.

## Verdict: H1 fails C1
| | Criterion | Result | |
|---|---|---|---|
| C0 | Concepts not already known: accuracy at most 0.15 | 0.004 | Pass |
| **C1** | **Final familiar-structure accuracy at least 0.70 in 6 of 7 kinds** | **2 of 7** | **Fail** |
| C2 | Headroom: AULC 0.20 to 0.85, final unseen-structure accuracy at most 0.90 | 0.269 and 0.304 | Pass |
| C3 | Retention measured in every stream | Yes | Pass |

The model learns every kind from about zero, but not reliably enough within 24 updates.

## 1. Familiar structure, and 2. unseen structure
Mean of 3 concepts per kind, 24 problems each.

| Kind | Familiar, after 6 / 12 / 18 / 24 updates | Each concept at 24 | Unseen at 24 | Each concept |
|---|---|---|---|---|
| Code library | .15 / .44 / .92 / **.92** | .96 1.0 .79 | **.86** | .79 .96 .83 |
| Dynamic programming | .32 / .57 / .64 / **.71** | .46 .92 .75 | .25 | .04 .58 .12 |
| List pipelines | .17 / .47 / .53 / .61 | .83 .17 .83 | .29 | .75 .08 .04 |
| Math operations | .15 / .29 / .42 / .57 | .75 .62 .33 | .24 | .29 .17 .25 |
| Graph traversal | .36 / .47 / .58 / .49 | .25 .71 .50 | .01 | .04 .00 .00 |
| Digit functions | .24 / .29 / .35 / .44 | .58 .33 .42 | .12 | .29 .00 .08 |
| Sequences | .29 / .33 / .35 / .42 | .29 .46 .50 | .35 | .08 .38 .58 |
| **Mean** | .24 / .41 / .54 / **.59** | | **.30** | |

Concepts of one kind differ widely, so per-kind means of 3 are rough. Only code carries over well to unseen structure.

## Is it still improving at update 24?
Yes, but slowing, and the evidence is modest. Change per 6 updates over 21 concepts, with 95% bootstrap intervals:

| Updates | Familiar | Unseen |
|---|---|---|
| 0-6 | +.234 [.157, .321] | +.101 [.032, .194] |
| 6-12 | +.171 [.091, .252] | +.060 [.024, .095] |
| 12-18 | +.129 [.046, .214] | +.077 [-.010, .173] |
| **18-24** | **+.054 [-.010, .115]** | **+.063 [-.018, .147]** |

- Taken separately, the last step is inconclusive. Averaged over both structures (not preregistered) it is +.059 [.008, .108]. 13 concepts rose, 1 was
  unchanged, 7 fell.
- Loss on examples not trained on before still fell in the last group of examples: .077 to .048, a drop of .029 [.016, .043].
- Each step brings 16 new examples *and* 6 more updates. H1 cannot say which of the two is needed.

## 3. Retention: almost everything is lost
| 18 earlier concepts | When learned | At the end of the stream |
|---|---|---|
| Familiar | .588 | **.009** |
| Unseen | .296 | **.023** |

- It happens after a single later concept (.35 to .00) as well as after six (.50 to .01).
- Checked against the raw answers: it is not a scoring bug. The model answers old problems in the format of the latest concept, for
  example a graph question as a dynamic-programming table.
- Because the format itself is overwritten, H1 cannot tell whether the knowledge underneath is also gone.
- The H1 learner has no replay, so some forgetting was expected. This is close to the maximum possible.

## 4. What goes wrong
First error in each wrong answer after 24 updates, from comparing each line with the reference solution:

| | Familiar (205 of 504 wrong) | Unseen (351 of 504 wrong) |
|---|---|---|
| **Execution**: right rule, carried out wrongly | **73%** | **44%** |
| **Rule**: wrong constant, operation, call or order | 17% | 23% |
| **Structure**: steps missing, extra or wrongly combined | 1% | 25% |
| Other: no or malformed answer | 4% | 2% |
| Unclear | 5% | 5% |

- **Rules are being learned; execution is not improving.** On familiar problems, answers whose first error is a rule error fell from 147 to 35 between
  updates 6 and 24. Those with an execution error stayed level (151 to 150).
- **It differs by kind.**
  - Sequences, digit functions, math operations: almost all familiar errors are arithmetic or copying slips.
  - Dynamic programming: mostly rule errors, chiefly looking back the wrong distance, plus unclear ones.
  - Graph traversal and pipelines: both. "Execution" there means missing a node or misapplying a list operation, which may partly be
    an incompletely learned rule.
- **Unseen structure:** digit functions often stop after the first of two nested steps, and sequences skip steps.
- **Upper bound:** if every first execution error were fixed and nothing else went wrong, all 7 kinds would exceed 0.70 on familiar problems (.72 to
  .99). The true effect would be smaller, because later errors remain.

The categories come from a program that knows the hidden rule. This is our own analysis and must not reach the generator in natural-failure
experiments.

## In-context reference (one concept per kind, no training)
8 worked examples in the prompt gave .47 on familiar and .24 on unseen problems. Training on 64 examples gave .61 and .25 on the same concepts.

## Consequences
1. **H1b is blocked** by its own rule: it does not start if H1 fails C1.
2. **Retention testing in H3 is meaningless against this baseline.** A system that retains 1% cannot lose 5 points, so any change would pass.
   A baseline that retains something, for example through replay or memory, must exist before retention can be certified.
3. **H1b would cost about 16 hours, not 5.4.** Scoring with worked examples in the prompt takes about 50 s a round against about 7 s without. The
   k = 16 and process cells are extrapolated.
