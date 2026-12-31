# Replay baseline: result

2026-12-30. Half of every batch replayed, chosen on one separate stream, then run on H1's three streams. GPU 2,332 of 2,700 s. Numbers: `report.json`,
`valid_report.json` (by working, concept age and compute; added after the audit, descriptive).

## Verdict: usable as a retention baseline. All three requirements pass
| | Requirement | Result | |
|---|---|---|---|
| R1 | Familiar accuracy at the end at least .30 | .470 | Pass |
| R2 | At least 60% of learned accuracy kept | 88% | Pass |
| R3 | New learning at most .10 below H1 | -.071 [-.123, -.022] | Pass, but the interval reaches beyond .10 |

## Is the improvement real?
**Yes, for these three streams.** 18 earlier concepts, familiar problems:

| | H1: learned, then end | Replay: learned, then end | End, replay minus H1 | Each stream |
|---|---|---|---|---|
| Final answer | .588, .009 | .532, .470 | +.461 [.352, .574] | .51, .43, .44 |
| **Valid working** | .521, .000 | .447, .384 | **+.384 [.280, .493]** | .49, .33, .33 |
| Unseen, valid | .144, .002 | .123, .090 | +.088 [.025, .167] | .15, .08, .04 |

Checks that rule out other explanations:
- **Exact pairing.** Same problems in all 21 concepts. Before the first replay, losses and scores are identical to H1's.
- **No leakage.** Replayed items come only from earlier concepts, never from tests.
- **Fresh problems.** Tests were never trained on, so this is more than recall of stored examples.

## Concept age
| Later concepts | Times its examples were replayed | Valid: learned, then end | Final answer: learned, then end |
|---|---|---|---|
| 6 | 243 | .33, .36 | .50, .56 |
| 5 | 134 | .36, .42 | .43, .47 |
| 4 | 94 | .50, .42 | .58, .47 |
| 3 | 55 | .43, .40 | .51, .53 |
| 2 | 34 | .69, .51 | .79, .60 |
| 1 | 16 | .36, .19 | .38, .19 |

- Old concepts show no loss, but they were also rehearsed most. **Age and amount of replay rise together, so this does not show that memories become stable.**
- The largest losses are in the newest concepts, which were replayed least. Each row is only 3 concepts.
- A `by_concept` rule that evens out replay now exists in `mrsi/system.py`. Comparing it with the current rule separates the two; it has not been run.

## Compute and price
- Same number of updates. 8% more training tokens, 13% more training time, 4% more generated tokens. That is too little to explain the gain, but it is not exactly equal.
- Each new concept gets 96 example slots in place of 192. All 64 new examples are still used, but repeated less.
- **New learning gets worse:** valid -.074 [-.132, -.023]. Retention is bought partly with this.
- It stores 64 examples per concept, a cost that grows with the number of concepts.

## Limits
Three streams of seven concepts, on environment v1. The share was picked on one stream. Intervals treat the 18 concepts as independent, though they come from 3 streams.
