# The five papers: protocols, limits, code

Read 2026-12-19. All five were read from the PDFs: method, main results and the stated limits. The
appendices were searched, not read line by line.

## 1. Garg et al. 2022, "What Can Transformers Learn In-Context?" (arXiv 2208.01066)

**Protocol.** A 9.5M-parameter GPT-2 (12 layers, width 256) reads pairs (x, f(x)) and predicts f for a new
x. Functions: linear in 20 dimensions, 3-sparse linear, depth-4 decision trees, two-layer ReLU networks.
500,000 steps, batch 64, with a curriculum on dimension and prompt length. Tested on 1,280 prompts.

**Works.** Matches least squares on linear functions (error 0.02 at 20 examples, 0.0006 at 40).

**Documented failures.**
- Inputs scaled by 3: error 0.58 at 40 examples. Scaled by 1/3: 0.30.
- Skewed input covariance: the error stops falling after about 10 examples.

**Not tested.** More than one function per prompt, so nothing about sequences of tasks.

**Code.** github.com/dtsip/in-context-learning, with trained weights (619 MB) and saved metrics.
The pinned environment is Python 3.8 and PyTorch 1.11. Training took 7 hours on one RTX 3090.

## 2. Devos and Dandi 2021, "Model-Agnostic Learning to Meta-Learn" (PMLR 148)

**Protocol.** MAML learns a starting point that adapts quickly to a task. MALTML adds a level: the starting
point must first adapt to a new *family* from 5 related tasks, then to one task. Toy problem: sine waves,
family = phase, task = amplitude. Also Omniglot, tiered-ImageNet, 2D navigation, continual sine regression
and half-cheetah.

**Documented failure.** MAML gains little from the meta-update, MALTML gains a lot.

**Limits.**
- It was a pre-registered study; the oracle baselines planned in the protocol were dropped from the main experiments.
- On images the gain from the meta-step is small, and MALTML stays below BOIL, a MAML variant, in all four settings.
- The authors say the gain is sensitive to the meta step size.
- **Their toy figure (2c) shows one test task, not an average.** Its values (5.26, 6.00, 0.25, 2.87) are those
  of the single example in panels (a) and (b): amplitude 2.93, phase 3.14.
- The meta-update cuts the error *before* any example of the goal task from 5.26 to 0.25. That is a better
  starting prediction. The paper does not ask whether adaptation itself improved.

**Code.** The paper says it "will be available online". I found none, in the paper, a web search or a GitHub search.

## 3. Irie et al. 2022, "A Modern Self-Referential Weight Matrix" (SRWM, arXiv 2202.05780)

**Protocol.** One weight matrix produces its own output, keys, queries and learning rates, and uses them to
rewrite all of itself at each step. Only its starting value is trained. Tested on few-shot images, on
Omniglot followed by Mini-ImageNet, and on ProcGen games. The main control is DeltaNet, where the weights that
choose the updates stay fixed.

**Works.** About equal to DeltaNet on single tasks, a little better when the task changes
(53.3% against 50.4% on the second dataset).

**Documented failures and limits.**
- Some seeds and settings stay near chance for the whole run. Batch size was the key setting.
- The paper says measuring self-improvement is future work, so there is no such result to reproduce.

**Code.** github.com/IDSIA/modern-srwm. The layer is a custom CUDA kernel, with no CPU version. The file's self-test
contains a plain PyTorch loop, which I used to check a CPU port. One trained model is included (Mini-ImageNet).

## 4. Irie et al. 2025, "Metalearning Continual Learning Algorithms" (ACL, arXiv 2312.00276)

**Protocol.** An SRWM network reads task A, then task B, then answers questions about both. The ACL loss adds
a term for the old task.

**Documented failures.**
- Without that term, accuracy on task A falls from 97.6% to 22.9% after task B (chance is 20%). With it: 98.2%.
- Longer sequences than trained: models trained on 2 or 3 tasks average 43.9% and 50.9% on 4 tasks.
- Split-Omniglot falls from 92.3% to 67.6% between 5 and 20 tasks.
- Far behind methods built on pretrained vision models, even on a simplified benchmark.

**Not tested.** The authors name "learning acceleration" (does past learning speed up future learning?) as
something one may want to measure, and leave it out. That is our question.

**Code.** github.com/IDSIA/automated-cl, CUDA only. It needs the Omniglot, Mini-ImageNet and FC100 images. The
longest run took about a day on one GPU.

## 5. Surina et al. 2026, "Waiting for Gödel" (arXiv 2612.06167)

**Protocol.** Language-model agents edit their own code. To test whether an agent became a better *improver*, the
original and the evolved agent each edit the same three targets, three times each. Editor advantage is the
difference in the edited targets' scores.

**Finding.** Scores rise for all models, but evolved editors are not reliably better. They mostly use fewer tokens.
An earlier paper's claim of improved editing shrank once the starting prompt told the baseline where the logs were.

**What I take from it.**
- Rising scores mix two things: a better editor and an easier target. Compare editors on a fixed target.
- Use several targets, because an editor may only suit some.
- Give the baseline its best setting first.

**Limits.** Three targets and three repeats per comparison, and language-model costs. I found no released code.
The method needs an editor and a target that can be separated, which a neural network does not offer by default.

## What nobody has measured

None of the five tests whether a small network's *adaptation mechanism* improves over a sequence of tasks, apart from
its knowledge. Papers 3 and 4 both name a version of this and leave it open. I have not searched beyond these
papers, so others may have done it.
