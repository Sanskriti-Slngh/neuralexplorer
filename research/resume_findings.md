# Can neural networks pause and resume several computations?

Findings, 19 December 2026. Small models, one synthetic task.

## Verdict: pivot

The rule, set before any results and tightened once since (see [changes](#changes-made-along-the-way)): continue only if a model that can run each computation alone collapses when computations are interleaved, **and** no simple fix solves it.

- **The collapse exists, but only in one family.** A GRU with a single carried state falls from 100% to chance as soon as a second computation is interleaved.
- **A simple fix removes it.** A Transformer that writes each state into its own context scores 100% on every test within the training range.
- **Standard and looped Transformers don't have the problem** within the training range. Both score 100% however often the computations are switched.

## What was tested

### The task
- Each token is one operation on one thread. A thread starts with a few random symbols, and each operation shuffles them by a fixed rule (a permutation from S5).
- After each operation the model must give that thread's exact state. Scores below are for the state after 15 operations, with every symbol correct.
- Sequences have 128 tokens and up to 8 threads. Thread IDs come from a pool of 32.
- With the default state of 4 symbols, chance is 0.16%.

### The variables
Each test changes one thing and keeps the target's operations the same.

| Variable | What changes |
|---|---|
| Interruptions | 8 threads run 16, 8, 4, 2 or 1 operations at a time |
| Concurrent computations | 1, 2, 4 or 8 threads, with filler in the unused slots |
| Suspension time | One gap of 0 to 112 tokens in the middle of a thread |
| Unrelated work | The gaps hold filler, easy operations or hard operations |
| State size | 1, 4 or 16 symbols (2.3, 9.3 or 37 bits) |

### The models

| Name here | What it is | Parameters | Training steps |
|---|---|---|---|
| Standard Transformer | 8 layers | 6.3M | 40,000 |
| Looped Transformer | 2 shared layers applied 8 times | 1.6M | 40,000 |
| Step loop | 4 shared layers, one operation per loop | 3.2M | 40,000 |
| Step loop + consistency | Same, plus a loss that keeps waiting and finished states unchanged, adapted from Wang et al. | 3.2M | 40,000 |
| GRU | One state vector of 1,024 numbers | 6.4M | 20,000 |
| GRU + learned slots | 33 memory slots, and the model learns which one to use | 0.4M | 20,000 |
| GRU + assigned slots | Same, but each thread ID is given its own slot | 0.4M | 20,000 |
| State-writing Transformer | 4 layers, writes each state into its context | 3.2M | 20,000 |

Each model was trained with three seeds on mixed schedules, so interleaving was part of training. A separate pilot seed was used to choose settings and is not in the tables.

## Results

Averages over three seeds, with the lowest and highest seed in brackets where they differ.

### Interruptions: same operations, different order

| Model | One thread after another | Switching every operation |
|---|---|---|
| Standard Transformer | 100% | 100% |
| Looped Transformer | 100% | 100% |
| State-writing Transformer | 100% | 100% |
| GRU + assigned slots | 100% | 100% |
| GRU | 100% | **0.2%** |
| GRU + learned slots | 100% | **7% [3–15]** |
| Step loop + consistency | 41% [32–49] | 52% [5–77] |
| Step loop | 0.2% | 0.2% |

The step loop never learned to finish even one thread, so it says nothing about interruption.

### The other variables

| Variable | GRU | GRU + learned slots | Standard, looped and state-writing Transformers |
|---|---|---|---|
| 1 → 2 → 8 threads | 100% → 0.1% → 0.2% | 100% → 27% → 7% | 100% throughout |
| 112-token gap of filler | 100% | 99% | 100% |
| 14-token gap of real work | 0.2% | 7% | 100% |
| 112-token gap of real work | 0.2% | 7% | 99.5–100% |
| Easy vs hard work in the gaps | 0.1% vs 0.2% | 7% vs 7% | 100% vs 100% |

For the GRU, time alone does no harm. What breaks it is any real work on another thread, however easy or short.

### State size
One seed each for 1 and 16 symbols. Cells show one thread after another → switching every operation.

| Model | 1 symbol (chance 20%) | 4 symbols (chance 0.16%) | 16 symbols (chance about 0%) |
|---|---|---|---|
| Standard Transformer | 100% → 100% | 100% → 100% | 99% → 98.5% |
| Looped Transformer | 100% → 100% | 100% → 100% | 100% → 100% |
| State-writing Transformer | 100% → 100% | 100% → 100% | 100% → 100% |
| GRU | 100% → 20% | 100% → 0.2% | 100% → 0% |
| GRU + learned slots | 100% → 25% | 100% → 7% | 13% → 9% |

The GRU falls to chance at every size. At 16 symbols the learned-slot model didn't learn even a single thread (18%), so that cell says nothing about interruption.

## Why the failing models fail

**GRU: probably a learning failure, not a lack of room.** It fails with two threads of one symbol each, which is under 5 bits in a 1,024-number state. I haven't confirmed this by training it on two threads only.

**GRU + learned slots: threads share slots.** The model has 33 slots but sends the 32 thread IDs to only 5, 2 and 2 of them in the three seeds. Threads with a slot to themselves were 100% correct. Threads sharing one were 0.2–0.3% correct.

**Step loop + consistency: states wear out over loops, and long pauses make it worse.** Eight threads need 120 loops, while one thread needs 15.
- *Loops alone do damage.* I ran one finished thread for 105 extra loops with no other work. Its final state went from 100% correct to 34%, 37% and 51% in the three seeds.
- *A long pause does more.* With the same 120 loops, a thread that was switched often finished at 81%, 7% and 73%. A thread paused once for about 105 loops finished at 15%, 1% and 18%.
- *Readable is not the same as usable.* After the long pause, the saved state could still be read correctly 53–62% of the time, but the first operation after resuming was right only 2–17% of the time. Wang et al. report the same kind of gap.
- *Training helps.* The pilot seed, trained for 20,000 steps, scored 0.2% when switching every operation. The 40,000-step seeds scored 5–77%.

## Where the standard Transformer does fail

I also tested beyond the training range: 16 threads and 256 tokens, twice the training maximum for both. The table shows the target's accuracy after 15 operations, with its operations always 16 tokens apart.

| Other threads in the gaps | Standard Transformer (seeds 0, 1, 2) | Looped Transformer |
|---|---|---|
| None, only filler | 91%, 97%, 89% | 100% |
| 7 | 71%, 92%, 78% | 100% |
| 15 | **0%, 34%, 39%** | 100% |

Distance costs the standard Transformer a little and the extra threads cost it much more, so this is mostly real interference. It doesn't change the verdict: it appears only outside the training range, and the looped Transformer doesn't have it. The state-writing Transformer also scored 100% with 16 threads at this length.

## What the literature already covers

- **[Wang et al., 9 December 2026](https://arxiv.org/abs/2612.15632)** is the closest paper. It shows that latent states drift while they wait for other loops, and fixes that for one chain at a time, up to 2,048 steps. The consistency loss tested here is adapted from it.
- **What they leave open:** halting on its own and tasks that aren't a single chain. They don't test interleaving.
- **Novelty:** I found no paper that tests interleaved latent computations directly. That is from 17 searches, so one may exist.

Paper-by-paper notes are in [closest_papers.md](closest_papers.md).

## Changes made along the way

1. **The decision rule was corrected after I had seen pilot results.** "Solved" originally looked only at the drop between the two schedules, so a model failing on both could have passed. A fix must now also reach 95% when interleaved. This is stricter, and the verdict is the same under either version.
2. **Four models got 40,000 steps instead of 20,000**, because they were still improving in the pilot. The GRU and learned-slot models stayed at 20,000 because their interleaved accuracy had been flat since step 4,000.
3. **The out-of-range and loop-count checks were added later**, to explain surprising numbers. They were not planned in advance.

## What this doesn't show

- **Scale or natural language.** These are small models trained from scratch on one synthetic task.
- **Weaker supervision.** Every model was trained on the correct state after every operation. Training only on final answers could look different.
- **A faithful test of Wang et al.** My version is smaller, trained for 40,000 steps instead of their 200,000, and supervised differently. Its failure here is not evidence against their method.
- **State size with confidence.** The 1- and 16-symbol runs have one seed each.

## Where to go next

**Suggested question:** why doesn't training learn to give each computation its own slot? The same network is perfect when the slots are assigned, so the failure is clean and the ceiling is known.

1. **Read first.** Learned memory addressing has a long history, for example Neural Turing Machines and [Recurrent Entity Networks](https://arxiv.org/abs/1612.03969). I haven't checked whether this is already answered.
2. **Then one cheap test.** Train the GRU and learned-slot models on two threads only. If they succeed, the failure comes from how training progresses, not from what the model can represent.

The out-of-range Transformer failure is a second lead, but looping already fixes it here, so it looks weaker.

## Files

- [resume_plan.md](resume_plan.md): the plan, decision rule and change log
- [experiments/resume/](../experiments/resume/): benchmark, models, training, analysis and the follow-up checks (`diagnose.py`)
- [results/resume/](../results/resume/): one results file per run
- Model checkpoints and logs are on the cluster in `~/orcd/pool/exp2/resume/`

To rebuild the result tables and verdict, run this from `exp2`: `python3 experiments/resume/analyze.py results/resume`
