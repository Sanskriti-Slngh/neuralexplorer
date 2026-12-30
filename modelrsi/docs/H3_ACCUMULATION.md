# Can evidence be accumulated across experiences and generations?

Status: analysis and CPU simulation with synthetic differences, 2026-12-30. No model data. Code: `mrsi/verify/stats.py`,
`scripts/h3_accumulation.py`; numbers: `results/modelrsi/h3/accumulation.json`.

## Short answer
Yes across independent experiences, for a fixed pair of systems. Across generations, evidence can also be accumulated, but it then supports
a **different claim**. It never carries over to the latest version by itself.

## Three claims

| Claim | Question | Valid evidence | Test |
|---|---|---|---|
| **1. Individual modification** | Is version B better than A? | Fresh concepts scored on that exact pair. May be paused and continued without penalty | `BettingE` |
| **2. Modification sequence** | Did the changes made along the way help *on average*? | One comparison per fresh concept between the current version and its predecessor, over all generations, failures included | `AverageE` |
| **3. Cumulative system** | Is the current system better than the starting system? | Fresh concepts scored on current against starting system, **after** the current version was fixed | `BettingE` |

What does not follow:
- Claim 2 does not imply claim 3. A sequence can help on average and still end on a bad version.
- Claim 3 does not imply claim 1 for any single edit. A good bundle can contain a harmful edit.
- None of the three shows that the *generator* improved. That needs imp@k (M2 and M3 in the architecture document).

## Why it works
A test of this kind keeps a running score. If the claim is false, the chance that the score *ever* reaches 1/α is at most α. The score may
therefore be checked after every concept, stopped, or continued later. This holds as long as:
1. the systems compared were fixed before the concept was drawn;
2. the concept has not influenced the choice of those systems;
3. the null being tested covers every comparison included.

Changing the candidate breaks condition 3 for claims 1 and 3. Claim 2 survives because its null concerns the average over whatever was
compared.

## Simulated false-claim rates
2,000 simulations each. The claim is false in every row and the allowed rate is 5%.

| Way of accumulating | Guaranteed? | False claims |
|---|---|---|
| Same pair, paused and continued over 4 sessions | Yes | 0.6% |
| Last version judged only on its own evidence | Yes | 0.0% |
| 20 edits fixed in advance, tested on the same concepts, error shared | Yes | 0.0% |
| Sequence average with the average test | Yes | 0.0% |
| **Score carried over when the candidate changes** | **No** | **89%** |
| **Best of 100 edits, its screening data reused in its certificate** | **No** | **7.0%** |
| Best of 20 edits, screening data reused | No | 0.9% |
| New full-level test in each of 8 sessions, any success counts | No | 0.1% |
| Ordinary test read as a claim about an average | No | 0.1% |

The last three did not fail here, because the test is conservative at this noise level. They have no guarantee and are not used.

## What this buys

**1. Judging bundles is much cheaper than judging edits.** Pairs needed for an 80% chance of supporting a gain (SD 0.15, level 0.0125):

| Claim | Pairs |
|---|---|
| One edit worth +0.05 | 180 |
| Five such edits together, if their gains add up (+0.25) | 28 |
| Sequence averaging +0.05 per step | 427 |

Testing the bundle directly against its starting point is the most efficient route. The sequence test costs most and says least about
the current system, so it is a secondary measure of how good the *search* is.

**2. Inconclusive certificates can be continued** later on fresh concepts, at no extra error, if both systems are unchanged. This is
implemented.

**3. Several edits can share one batch of concepts** if all were fixed before the batch was drawn, with the error divided among them. Not
implemented yet; it would cut the cost of the reference system.

**4. Long lists of edits** can be reported with a limit on the expected share of false entries (e-BH). In simulation, with 8 real improvements among 40
edits and 120 concepts each, it found 99.8% of them with no false entries. This supports a statement about the list, not a guarantee for each
entry.

## What it does not buy
**Retention stays expensive.** Showing a loss below 0.05 needs about 116 to 175 stream pairs, however large the gain is, and accumulating
over generations does not help because each new version needs its own evidence. Gain is no longer the limiting cost; retention is. Real levers:
- certify rarely, which is the current plan;
- lower noise, through more test problems per concept;
- plan fewer certificates, so each has a larger error share.

Relaxing the margin would also help, but you have fixed it at 0.05 and it is not proposed.

## Assumptions
- Concepts are independent draws from one distribution. A new environment version starts new evidence.
- The generator learns only verdicts. Fresh concepts keep each certificate valid even though later edits depend on earlier verdicts.
- Simulations use bell-shaped noise with SD 0.15 and effect sizes chosen by us. Tests with the noisiest possible differences (+1 or -1)
  also stayed below 5%. H1b supplies real noise at the V-M4 integration point.
