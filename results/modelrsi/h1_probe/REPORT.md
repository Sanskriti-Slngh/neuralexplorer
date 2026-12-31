# Retention probe: does H1's final model still know what it can no longer express?

2026-12-30. Exploratory, not preregistered. No training. 18 earlier concepts of H1's three streams, 16 new familiar problems each. GPU about 5 minutes. Numbers: `report.json`.

## Answer: part of the knowledge survives, most is lost
**Test.** The model scores four worked solutions to the same problem in the same format. One follows the hidden rule, three follow wrong rules of the same kind. Format cannot
help, so only knowing the rule can. Chance is .25.

| Adapter | Picks the correct rule |
|---|---|
| Untrained | .24 [.17, .32] |
| Final adapters of the other two streams: same amount and kinds of training, never saw these rules | .22 [.15, .29] |
| **End of H1's stream** | **.50 [.36, .64]** |
| Right after learning the concept | .95 [.91, .99] |

- End against never saw it: **+.28 [.13, .44]**, positive in all three streams (.37, .22, .26) and without code (+.23 [.08, .37]).
- End against just learned: -.46 [-.59, -.32]. About 38% of the learned advantage remains.
- By kind (3 concepts each, or fewer): strongest in code (.81), then .42 to .56 for most others. Digit functions (.35) are near chance.

## It cannot use what remains
The model was given a neutral start of the first line, such as `term 3:`, and wrote the rest. Code is left out, because this test failed there even right after learning.

| | Right after learning | End of stream |
|---|---|---|
| First line right | .54 [.41, .67] | .04 [.00, .09] |
| Final answer right | .48 [.38, .58] | .03 [.00, .07] |

After the neutral start it usually continues with the latest concept's rule, for example `term 3: max(2, 16) = 16`.

## Meaning
H1's 1% retention overstates the loss of knowledge, but not the loss of ability. Both happen: most of the rule is gone, and what remains is overridden by the newest concept.
A small amount of rehearsal might bring it back quickly. That is a hypothesis; relearning speed was not measured.

## Limits
Recognising a rule among four is easier than using it. Wrong rules were drawn at random, so some differ from the right one by a lot. 18 concepts from 3 streams.
