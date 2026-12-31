# RSI-Opt, RSI-Harness, and systems trained to improve models

Conventions. Paraphrases and table values are cited but not quoted. **[S]** = what the source shows (data, method). **[A]** = what the authors claim. Everything under "Inferences" is my own analysis. Text in double quotes is verbatim from the saved plain text in `/private/tmp/claude-501/s/618420275820/scratchpad/papers/<id>.txt` (line breaks and PDF spacing aside). Page numbers are PDF pages. "Not read" is stated where it applies. The nine numbered items in each profile answer: (1) origin of initial improvement intelligence, (2) explicit training and its signal, (3) observations, (4) diagnosis, (5) construction of modifications, (6) use of unsuccessful experiments, (7) invented or predefined strategies, (8) does the improver itself improve, (9) human control.

## Which works do the names "RSI-Opt" and "RSI-Harness" refer to, and do they exist?

### Takeaway
Both exist under exactly those names, so no approximate match was needed. RSI-Opt is an arXiv preprint; RSI-Harness is not on arXiv as far as I could find, only on Zenodo, Preprints.org and an authors' GitHub repository with no code. In both, the language-model weights are frozen and what evolves is text or code.

### Cited Findings
- **RSI-Opt**: "Recursive Self-Improvement Optimizer Agents For Model Training", Binghang Lu, Yige Sun, Guang Lin, arXiv 2610.32026v1, 23 Oct 2026. [Source](https://arxiv.org/abs/2610.32026)
- **RSI-Harness**: "Optimizing the Harness Optimizer via Recursive Self-Improvement", Shuo Yang, Fan Jiang, Jun Wang, Paul Albert, Caren Han, Eduard Hovy, Julien Monteil. Zenodo DOI 10.5281/zenodo.24686629, publication date 1 Dec 2026. No arXiv id found. [Source](https://zenodo.org/records/24686629)
- The RSI-Harness repository (commit 71c2863, 1 Dec 2026) holds a PDF, a web page and citation file; its README says "The implementation will be released in this repository." I read the 29-page PDF from it. [Source](https://github.com/SYang2000/RSI-Harness)
- **2610.11655**: "Harness Evolution Hits a Ceiling: When Weight Training Should Begin", Yuan Tian, Bing Hu, Hao Wang, Binghang Lu, Fang Wu, v1, 8 Oct 2026. It is neither RSI-Opt nor RSI-Harness, but shares an author (Binghang Lu) with RSI-Opt. [Source](https://arxiv.org/abs/2610.11655)
- Similar names that are different things: CosmosMind-ai/RSI-Harness (a GitHub agent-harness project) and RSIV-Harness (arXiv 2610.35316). [Source](https://arxiv.org/abs/2610.35316)

### Inferences
- "RSI" in both titles means that an improver's text/code is revised, not that a neural generator learns by weight updates.

### Gaps
- Preprints.org also lists RSI-Harness (https://www.preprints.org/manuscript/202612.0332), but the page returned a bot challenge and I did not read it. I did not compare its text with the Zenodo version.
- The RSI-Opt text says its harness, policies, transcripts and results are released, but gives no URL and I found no repository.
- RSI-Harness results cannot be checked against code. Neither work is known to me to be peer reviewed.

## RSI-Opt (2610.32026): what does it learn and does it transfer?

### Takeaway
An archive search over a policy (prompt, playbook, code library) used by an LLM agent that edits optimizers during training. The policy helps weaker LLMs, but for the model it was evolved with, held-out performance fell below the starting policy; held-out ML performance peaked after the first generation.

### Cited Findings
- (1) [S] Pretrained Opus 5.5 plus a baseline prompt: "Both the meta-agent and in-run agent use Opus 5.5 during evolution." (p7) [Source](https://arxiv.org/abs/2610.32026)
- (2) [S] Not trained: "The underlying LLM weights, meta-agent instructions, and evaluator remain fixed; the policy used to improve optimizers is the object that evolves" (p2). [Source](https://arxiv.org/abs/2610.32026)
- (3) [S] The in-run agent sees loss history, diagnostics, errors and timing, with the final metric withheld (p3). The meta-agent sees run digests, scores, rationales, final optimizer programs and archive changelogs (p5). [Source](https://arxiv.org/abs/2610.32026)
- (4)(5) [S] The meta-agent reads digests, edits policy files, may run small CPU proxy experiments, and gets at most two repairs after validation. 5 generations x 4 children gave 21 policies including the baseline (p5, p8). [Source](https://arxiv.org/abs/2610.32026)
- (6) [S] Failures stay in the archive: "Every valid child is evaluated on the training suite and added to the archive, including children that score below their parent." (p5) [Source](https://arxiv.org/abs/2610.32026)
- (7) [S] Example discovery: "Adding Muon on hidden convolutions reduced validation loss in every configuration it tested, including 0.188 to 0.174 at 3000 steps." (p9). Muon/orthogonalised decisions rose from 35% to 79% (Table 7). [Source](https://arxiv.org/abs/2610.32026)
- (8) [S] Table 3 (p10), baseline to final policy. Training tasks: Opus +10.48 to +14.33, GPT-5.5 +4.33 to +14.10, GPT-6.1 +9.90 to +14.21. All held-out: Opus **+5.22 to +4.87**, GPT-5.5 -0.36 to +3.11, GPT-6.1 +0.80 to +4.30. [Source](https://arxiv.org/abs/2610.32026)
- (8) [S] "held-out ML performance peaks after the first generation" while the training score rises at every evaluated checkpoint; held-out ML values are +8.71, +9.75, +7.51, +8.23 (p11). [Source](https://arxiv.org/abs/2610.32026)
- (8) [S] The library recipe applied with no agent scores +9.71 on training tasks and -21.80 on held-out ML (Table 5), so in-run adaptation matters for transfer. Removing the library or the playbook changes little (Table 6). [Source](https://arxiv.org/abs/2610.32026)
- (8) [A] The authors do not claim a self-improving improver: "This is recursive improvement of an agent policy, without modification of the meta-agent’s own improvement procedure." (p6). They also state: "We do not isolate the effect of recursive inheritance against a matched-budget search that always proposes from generation 0" (p15). [Source](https://arxiv.org/abs/2610.32026)
- (9) [S] Humans fix the meta-agent instructions, evaluator, tasks (3 training, 3 held-out ML, 3 PDE), score and budgets. One evolution run; final results on 3 seeds. One generation-1 meta-agent read a description of a held-out task, so two policies were excluded (p9, p19). [Source](https://arxiv.org/abs/2610.32026)

### Inferences
- The larger gain for weaker models looks like knowledge transfer from Opus to other LLMs through text, not growth in improvement ability.
- One lineage and three training tasks cannot separate "recursive" gains from selection among 20 candidates.

### Gaps
- No matched-budget non-recursive control (acknowledged). The ablation without the evolved prompt is missing in Table 6.

## RSI-Harness (Zenodo 24686629): does the improver itself get better?

### Takeaway
This is the most direct positive claim that an improver becomes more capable: frozen improver checkpoints gain +1.3, +2.6, +4.1 and +6.2 points from the same start, and the final one transfers. A hand-written improver recovers about half of the gap, some numbers do not reconcile, and there is no code. Treat it as promising but unreplicated.

### Cited Findings
- (1)(2) [S] Pretrained LLM plus a seed improver "that implements a naive zero-shot error diagnosis and patch synthesis routine" (p6). No gradient training. An inner loop edits the task harness; every M=3 steps an outer loop lets the improver edit an archived improver. [Source](https://zenodo.org/records/24686629)
- (3)(6) [S] It reads full trajectories and an append-only history: "Both accepted and rejected attempts are kept" (p4). [Source](https://zenodo.org/records/24686629)
- (4)(5) [S] The learned improver groups failures, reads full trajectories, names a target failure and checks edits. Over the run (Table 5), fail-to-run edits fell 23.5% to 7.4%, near-duplicates 31.0% to 9.8%, naming a target failure rose 8.2% to 86.2%, and gate acceptance 6.1% to 17.3%. [Source](https://zenodo.org/records/24686629)
- (7) [S] Of 185 accepted improver edits, 158 (85%) were procedural and 5 (2.7%) task-specific (Appendix A). [Source](https://zenodo.org/records/24686629)
- (8) [S] Same start, same budget, Qwen3.5-122B, five benchmarks: I0 +1.3, I10 +2.6, I25 +4.1, Ifinal +6.2 (Table 12, p24). Fresh split, empty history, five seeds, SpreadsheetBench: I0 +1.6 ± 0.7, hand-written +5.4 ± 1.0, one-shot revision +3.9 ± 1.2, Ifinal +8.1 ± 1.3 (Table 8, p22). [Source](https://zenodo.org/records/24686629)
- (8) [S] Transfer (Fig. 5): the frozen learned improver gains more than I0 in all six settings (for example +5.8 vs +1.3 on a new model, +4.9 vs +2.4 on a new benchmark, +2.9 vs +1.1 in a new domain). Copying the optimized task harness instead gives -2.3 to +0.9. [Source](https://zenodo.org/records/24686629)
- (8) [S] Final task score, average over five benchmarks: gpt-5.5 55.6 to 62.3, Qwen3.5-122B 30.8 to 39.9, Gemma-4-31B 29.1 to 36.5 (Table 1/10). The 95% interval against the strongest baseline includes zero on every backbone (Table 11). [Source](https://zenodo.org/records/24686629)
- (8) [A] "The gap to Ioffline indicates that the gain comes from recursive revision rather than from reading more history once" (p22). [Source](https://zenodo.org/records/24686629)
- (9) [S] The improver is told: "Do not modify the acceptance gate, the data splits, the scoring code or the total budget." (Appendix K). Humans also list which improver aspects may change. [Source](https://zenodo.org/records/24686629)

### Inferences
- **Numbers that do not reconcile.** "Improver gain" is defined as the frozen improver's gain when restarted from T0. For an improver that never changes, that should match its own run. It does for I0 (32.2 - 30.8 = 1.4 vs +1.3 reported) but not for the hand-written one (36.1 - 30.8 = 5.3 vs +4.2 reported, Table 7). On SpreadsheetBench the same subtraction gives 59.0 - 48.3 = +10.7, above the +8.8 reported for Ifinal in Table 12. If +5.3 is right, the learned improver's advantage over a hand-written one is about 0.9 points, not 2.0. I cannot tell which figure is wrong.
- The full run gains +9.0 on average (Table 1), but its final improver restarted gains only +6.2, so part of the run's gain is not explained by the final improver's ability.
- What was learned is procedural (read evidence, avoid duplicates, spend budget well). This is general and transferable, but it is knowledge about running a search, not about why models fail or learn.
- Component ablations use one benchmark and one backbone; validation sets are small (9 and 10 tasks for two benchmarks), and the paper's own audit finds 14% false accepts (Table 9).

### Gaps
- No code, no seed counts or error bars for Fig. 5 that I could find, no independent replication.

## Do independent tests find that evolved improvers improve at improving?

### Takeaway
Two independent December 2026 studies largely say no for code/prompt harnesses with frozen weights. One reruns the HyperAgents ablation and finds that a single added sentence in the starting prompt recovers much of the reported advantage.

### Cited Findings
- **Waiting for Gödel: Do Self-Improving Agents Improve at Improving?** Anja Surina, Thomas Foster, Louis Kirsch, Edward Hughes, 2612.06167v1, 3 Dec 2026. Initial and evolved editors edit the same 3 targets, 3 edits each, across five models and three benchmarks (p5-6). [Source](https://arxiv.org/abs/2612.06167)
- [S] "evolved editors are not reliably better than the initial one when it comes to improving at improving" (p2), even though selection explicitly rewarded editor advantage. Advantages are positive in most configurations but not uniformly distinguishable from zero; evolved editors mostly use fewer tokens (p6-7). [Source](https://arxiv.org/abs/2612.06167)
- [S] HyperAgents rerun (paper review and robotics reward design, five runs): the original gap reproduces, but adding "The path to previously generated agents and their evaluation results is {eval_path}." "substantially narrows the gap in median performance"; with a prompt that also states the objective, both reach similar medians (p7-8). [Source](https://arxiv.org/abs/2612.06167)
- [A] "stronger base models improve which interventions an editor chooses, whereas evolved harnesses mainly streamline how those interventions are executed" (p9). Weights were fixed, and the authors say broader self-modification, including weights, remains open. [Source](https://arxiv.org/abs/2612.06167)
- **Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?** Yi Lu, Jinglan Yang, Yuyi Ao, 2612.14010v2, 8 Dec 2026. [Source](https://arxiv.org/abs/2612.14010)
- [S] "RHI does not emerge under autonomous co-evolution." (p2). "Evolved creators can outperform the initial creator, but their gains do not accumulate across generations." (p7). [Source](https://arxiv.org/abs/2612.14010)
- [S] Across benchmarks: "Creators thus appear to carry over benchmark-specific strategies rather than a general capability to improve harnesses." (p8). Cause suggested: "even effective creators attribute edits only within individual rounds and miss side effects that accumulate across them" (p11). [Source](https://arxiv.org/abs/2612.14010)

### Inferences
- These conflict with RSI-Harness, but are not the same test. 2612.14010 has no performance gate, 8 rounds and 40 test tasks (one task = 2.5 points). 2612.06167 measures single edits from a well-informed starting editor. RSI-Harness starts from a deliberately naive improver and measures 50-step runs.
- Common reading: a weak starting prompt leaves room for "self-improvement" that amounts to rediscovering a competent prompt. Any project claim needs a strong hand-written improver and an informed prompt as controls.

### Gaps
- Neither study tests improvers whose weights are trained. I did not read all of the 2612.06167 appendix.

## What does 2610.11655 (Harness Evolution Hits a Ceiling) show?

### Takeaway
Harness evolution by an external model raises small-model scores, then stops at failures of planning ability that the loop cannot see or fix. LoRA adds some gain for the 4B model. The proposer never learns.

### Cited Findings
- (1)(2) [S] The proposer is an external pretrained LLM (Kimi K3), not trained and not the model being improved; the target models are Qwen3.5-4B/9B. [Source](https://arxiv.org/abs/2610.11655)
- (3)(4)(5) [S] The proposer gets an evidence package; failures are typed F1 evidence, F2 harness friction, F3 execution control, F4 planning capacity. Two candidates per round, 48 development and 72 held-out tasks. [Source](https://arxiv.org/abs/2610.11655)
- (6) [S] Failed edits are rejected or rolled back. "the judge cannot distinguish an inert edit from a neutral one" (p13). For the 9B model every proposed tool "was rejected because the agent never called it". [Source](https://arxiv.org/abs/2610.11655)
- (7) [S] Edits are free-form within the harness (ledger, lessons file, tools, rules); weight training recipes are chosen by humans. [Source](https://arxiv.org/abs/2610.11655)
- (8) [S] Held-out: 4B 0.164 to 0.297, 9B 0.323 to 0.442 (Table 5). The planning failure class was not reduced: 4B 9.9% to 28.1%, 9B 27.1% to 25.0% (Table 6). Stacking LoRA took the 4B to 0.379 (Table 1). [Source](https://arxiv.org/abs/2610.11655)
- [A] "The evolution loop can only optimise what it is shown, and what it is shown is the evidence package." (p9). The authors limit this to their loop; showing the failure composition to the proposer "did not produce a resolvable gain" in a first attempt. [Source](https://arxiv.org/abs/2610.11655)
- (9) [S] Humans fix the proposer, evidence format, gates and the switch to weight training. No matched-budget test-time search baseline (p10). [Source](https://arxiv.org/abs/2610.11655)

### Inferences
- F4 rising in the 4B share may partly reflect other failure types shrinking; the table reports composition.
- Useful for the project: separate failures fixable by execution/memory changes from those needing weight changes before choosing a modification type.

### Gaps
- Code not released at the time of reading.

## Which systems explicitly train a model to propose improvements to other models' training?

### Takeaway
LM2LM is the closest published answer to the project question: a proposer trained by RL transfers to unseen model sizes, budgets and one unseen model family, and learned family-dependent rules. The result depends on a human mechanism library and a stronger frontier model as reward predictor, and the gain is concentrated in one family. A direct execution-reward attempt (2601.14525) collapsed onto two easy ideas.

### Cited Findings
**LM2LM**: "Language Models Learn to Improve Language Models", Minhua Lin and 9 co-authors, 2610.23344v2, 16 Oct 2026 (v2 2 Nov 2026).
- (1) [S] Pretrained Qwen3.8-27B; mechanism library: "We curate a library of training-recipe mechanisms covering model architecture, optimization, and training objectives." (p18; the PDF hyphenates "optimization") [Source](https://arxiv.org/abs/2610.23344)
- (2) [S] RL with reward = gain predicted by a frozen GPT-6-sol "research world model" given real records, recalibrated by executing some of the current policy's own proposals (200 real runs in total). [Source](https://arxiv.org/abs/2610.23344)
- (3)(4)(5) [S] It sees the current recipe, task and past results, and writes a recipe change that a separate builder model implements. There is no separate diagnosis module. [Source](https://arxiv.org/abs/2610.23344)
- (6) [S] Failures change the reward: for one proposal type, 5 of 7 executed runs degraded, predicted reward fell to -1.66 and its share fell to 8% (p9, p26). [Source](https://arxiv.org/abs/2610.23344)
- (7) [S] Shared, human-defined action space, with new variants allowed. Learned conditional rule: orthogonalised-momentum proposals rose from 7% to 78% on OLMo-3 but dropped to 0% on NanoChat (p26). [Source](https://arxiv.org/abs/2610.23344)
- (8) [S] Held-out autoregressive tasks, Avg@4 in 10^-3 bits per byte (Table 1): untrained -7.94, GPT-6-sol 6.51, SFT -12.19, RFT on real outcomes -22.95, LM2LM **17.06**. Unseen Qwen3 family: LM2LM 53.72 vs 21.63 for GPT-6-sol with in-context records (Table 2). [Source](https://arxiv.org/abs/2610.23344)
- (8) [S] "SFT and RFT-Real fail to consistently improve proposal quality, suggesting that directly fine-tuning on a few hundred past proposals is insufficient to learn effective proposal generation." (p7) [Source](https://arxiv.org/abs/2610.23344)
- (8) [S] Without recalibration the reward model breaks: "the static RWM’s advantage cosine declines from 0.69 at step 16" to -0.42 at step 128 (p9). [Source](https://arxiv.org/abs/2610.23344)
- (9) [S] Humans fix model size, budget, data, tokenizer, evaluation, seeds and library. Reported cost $56.1k (Table 10). [A] Limit: "Our study focuses on proposal-level improvements in LM development rather than end-to-end research campaigns." (p10) [Source](https://arxiv.org/abs/2610.23344)

**Execution-Grounded Automated AI Research**: "Towards Execution-Grounded Automated AI Research", Chenglei Si, Zitong Yang, Yejin Choi, Emmanuel Candès, Diyi Yang, Tatsunori Hashimoto, 2601.14525v1, 20 Jan 2026.
- (1)(2) [S] Qwen3-30B ideator, RL with the actual experiment result as reward, on nanoGPT pretraining and GRPO post-training. No constraint on idea type (p3). [Source](https://arxiv.org/abs/2601.14525)
- (8) [S] Average reward rose (GRPO task 0.253 to 0.343 after 40 epochs) but "the max reward is fluctuating throughout RL training without a clear upward trend" (p8). [Source](https://arxiv.org/abs/2601.14525)
- (7) [S] Collapse: 51 of 128 ideas were one of two simple ideas (LayerNorm swap, weight averaging) at epoch 0 and "119 out of 128 sampled ideas at epoch 68" (p9). Thinking also became shorter. [Source](https://arxiv.org/abs/2601.14525)
- (6) [S] For search, sampled earlier ideas and rewards enter the prompt, while exploitation uses only ideas above the baseline (Algorithm 1). For RL, adding earlier trajectories, a length reward or a similarity penalty gave no clear early gain (p9). [Source](https://arxiv.org/abs/2601.14525)
- (8) [S] Search with frozen frontier models worked better: 69.4% vs 48.0% on post-training; 19.7 vs 35.9 minutes on pretraining, against a best human 2.1 minutes (Table 1). [Source](https://arxiv.org/abs/2601.14525)
- (9) [A] Limits: "our current procedure does not test the generalizability of the generated ideas" (p10). Environments and trajectories are public. [Source](https://github.com/NoviScl/Automated-AI-Researcher)

**AutoLLMResearch**: 2605.11518v2, Taicheng Guo, Nitesh V. Chawla, Olaf Wiest, Xiangliang Zhang, 12 May 2026.
- (1)(2)(3)(5) [S] Qwen3-1.7B/4B trained by policy distillation and multi-turn GRPO with a cumulative-regret reward on lookup tables of precomputed runs; it picks configurations over 1-5 trials. [Source](https://arxiv.org/abs/2605.11518)
- (6) [S] Regret "scores behavior across all" turns, so bad trials lower reward (method section). (7) Configuration spaces are predefined (Table 2). [Source](https://arxiv.org/abs/2605.11518)
- (8) [S] Average regret: base 0.247, distillation 0.144, RL only 0.190, both 0.035 (Table 3, 3 runs), moving from cheap to expensive settings. A learned rule: "higher parameters lead to lower lr to avoid divergence; more tokens allow slightly higher lr" (p13). [Source](https://arxiv.org/abs/2605.11518)

### Inferences
- LM2LM's overall lead rests mostly on Qwen3: Table 7 gives 67.58 there, 7.39 on OLMo-3, -1.89 on NanoChat and 15.15 on Marin (vs 16.56 for GPT-6-sol with records). Transfer is real but uneven, over 12 held-out states and 2 tasks for the unseen family.
- LM2LM's 200 executed runs and 2601.14525's direct reward differ in task diversity (40 training tasks vs 1 per run) and in reward type. A plausible hypothesis, not shown by either paper, is that diversity across tasks prevents collapse onto one safe idea.
- LM2LM learns conditional rules ("this change helps this family"), the nearest thing here to principles of model improvement. The principles themselves were largely in the human library or the frontier model.
- AutoLLMResearch trains and tests on the same four task types, so it shows scale transfer, not transfer to new kinds of problem.
- None of the three applies the trained proposer to its own training.

### Gaps
- No LM2LM code found. I found no repeated RL training seeds for LM2LM. AutoLLMResearch: repository exists (https://github.com/taichengguo/AutoLLMResearch), only its file list was viewed, and the paper's appendix was not fully read.

## Which systems train a model to improve machine-learning programs, harnesses or solutions from execution feedback?

### Takeaway
Four trained systems beat their untrained bases on held-out tasks. In both papers that compare the objectives, outcome-based RL beats supervised imitation. All transfer within a broad domain; none shows the improver improving itself.

### Cited Findings
**Frontis-MA1 / OpenMLE**: "Frontis-MA1: Training an AI4AI Model towards Recursive Self-Improvement in Machine Learning Engineering", Junlin Yang, Che Jiang and 22 co-authors, 2607.28568v1, 30 Jul 2026.
- (1)(2) [S] Qwen3.6-35B-A3B; 26,259 SFT examples from stronger teachers (mainly GLM-4.7), then RL from task scores over 5,758 executable tasks (p7, p12, B.1). [Source](https://arxiv.org/abs/2607.28568)
- (3)(4)(5) [S] It sees the task, parent programs, logs and errors, and applies one of four human-defined operators: Draft, Improve, Debug, Crossover (p6). [Source](https://arxiv.org/abs/2607.28568)
- (6) [S] SFT keeps high scorers and useful repair steps. RL maps scores below an adaptive lower bound to zero. At search time, memory records failures and timeouts (p13-17, C.5). Reward hacking (shuffling the sample submission) was seen and penalised at -0.5 (B.6). [Source](https://arxiv.org/abs/2607.28568)
- (8) [S] Same search harness, MLE-Bench Lite, 22 tasks, 3 evaluation runs: Medal Average 39.39% ± 5.67 to 60.61% ± 7.73 (Table 9). NatureBench Lite, 10 tasks: Match-SOTA 5/10 to 7/10, Surpass-SOTA 2/10 to 3/10 (Table 2). [Source](https://arxiv.org/abs/2607.28568)
- (8)(9) [A] "evolution operates primarily over candidate solutions, while the evolutionary system itself remains largely fixed" (p31), and "the system is better equipped to optimize solutions than to judge which ideas deserve to be pursued" (p30). [Source](https://arxiv.org/abs/2607.28568)
- Code repository exists with ERL, Evo and Gym folders; its README reports acceptance at ICLR 2027 (not independently checked). [Source](https://github.com/FrontisAI/OpenRSI)

**MetaEvolve**: "Teaching LLMs to Self-Evolve: Cultivating Core Meta-Skills with Reinforcement Learning", Shujin Wu, Cheng Qian, Xiusi Chen, Heng Ji, 2607.21971v2, 24 Jul 2026 (COLM 2026).
- (1)(2) [S] Qwen3-14B, GRPO; reward is the score improvement over the given program, or -1 if there is none (Eq. 4, p4). It improves programs, not models. [Source](https://arxiv.org/abs/2607.21971)
- (3)(4)(5)(6) [S] The prompt holds the current program, its score and 1-3 earlier attempts, including failures. Diagnosis is free reasoning; the model rewrites the program (p4). [Source](https://arxiv.org/abs/2607.21971)
- (8) [S] Unseen coding benchmarks vs the same search with the untrained model: 57.70% vs 27.01%, 68.87% vs 39.88%, 49.03% vs 36.36% (Table 2). AlgoTune, a different domain: 2.045x vs 1.392x over 8 tasks (Table 4). [Source](https://arxiv.org/abs/2607.21971)
- (8) [S] Causal ablations (Table 7, TACO column): full 16.92%, no history 11.98%, mismatched history 8.86%, SFT on the same data 9.20%, ordinary code RL 10.04%, untrained 11.37%. [A] "The verifiable reward, not the trajectories, is what teaches the skill." (p9) [Source](https://arxiv.org/abs/2607.21971)
- (6) [S] Training only on incorrect starting programs gave no recovery gain; an 80:20 correct-to-incorrect mix was best on 5 of 7 benchmarks (Tables 5-6). [Source](https://arxiv.org/abs/2607.21971)
- (9) [S] Humans fix the task, score, history format and search algorithm (OpenEvolve). [Source](https://arxiv.org/abs/2607.21971)

**Harness-R1**: "Harness-R1: Learning to Edit Executable Runtime Harnesses from Agent Failure Trajectories", Shuai Shao and 9 co-authors, 2608.02276v1, 3 Aug 2026.
- (1)(2) [S] Separate Qwen3.5-9B editor: SFT on about 1,000 GPT-5.5 examples, then GRPO on about 1,500 failure packets; reward is the frozen target's change in task success. [Source](https://arxiv.org/abs/2608.02276)
- (3)(5)(7) [S] It sees failed trajectories and writes Python hooks at four fixed lifecycle points, in one shot. [Source](https://arxiv.org/abs/2608.02276)
- (6) [S] Harmful patches receive "a negative value when it causes regressions" (App. C), but there is no "persistent patch memory across batches" (p5). [Source](https://arxiv.org/abs/2608.02276)
- (8) [S] Average success 44.3 to 53.6; SFT-only editor 46.4; best frontier editor 48.8 (Table 1). "Across twenty unseen target configurations, the benchmark-averaged gain is 7.06 percentage points" (the PDF hyphenates "configurations"). [Source](https://arxiv.org/abs/2608.02276)
- (9) [A] The reward "ties the signal to the tasks used to mine failures" (p9). Code and configs are released and match the paper's stated hyperparameters where I compared them. [Source](https://github.com/DeepExperience/Harness-R1)

**ML-AutoResearch**: "ML-AutoResearch: Training Machine Learning Research Agents with Automatically Generated Environments", Ziyang Cai, Amir Saeidi, Harkirat Behl, 2603.17216v2, 17 Mar 2026.
- (1)(2) [S] Qwen3 4B/8B/14B imitate GPT-5 trajectories on 555 generated tasks; SFT only (p2, p4). [Source](https://arxiv.org/abs/2603.17216)
- (6) [S] Only trajectories beating the baseline are kept; this filter scored 1.083 vs 0.934 unfiltered (Fig. 5a). [Source](https://arxiv.org/abs/2603.17216)
- (8) [S] MLGym over 3 evaluation seeds: +5.7%, +9.1%, +5.9% (Table 2). MLAgentBench 14B: 0.126 ± 0.127 to 0.420 ± 0.193 (Table 3). [Source](https://arxiv.org/abs/2603.17216)
- [A] "ML-AR teaches feedback-driven execution and refinement rather than explicitly optimizing exploration or scientific novelty" (p10). [Source](https://arxiv.org/abs/2603.17216)

### Inferences
- MetaEvolve is the cleanest evidence that using past attempts, including failures, can be *learned*: corrupting the history hurts. Its ablations use only 10 problems per benchmark, with no error bars.
- Frontis-MA1's evidence for transfer is two more tasks out of ten in one configuration. The paper does not separate SFT from RL in the final table that I could find, so RL's share is unclear.
- Harness-R1's main table evaluates patches on the batch that produced the failures. Its three environments are the same in training and testing.
- ML-AutoResearch intervals at 8B and 14B are wide; the AutoResearch result is a small demonstration.

### Gaps
- No public MetaEvolve code found by one guessed URL; not searched thoroughly. Frontis repository not inspected beyond its README and top-level folders.

## Can improvement knowledge be learned from research papers, or by a model updating its own weights?

### Takeaway
PESTO shows that rubric-based RL on papers improves proposal quality and gives modest execution gains, while plain pretraining or SFT on the same papers does not help. SEAL trains a model to write its own fine-tuning data and settings, but does so only for two rounds, in two narrow settings.

### Cited Findings
**PESTO**: "Training LLMs to Guide Research by Studying AI Research Papers", Yuxiao Qu, David Acuna, Jan Kautz, Ruslan Salakhutdinov, Aviral Kumar, 2612.15445v1, 9 Dec 2026.
- (1)(2) [S] Qwen3.6-27B; "our training corpus contains 336,840 question-rubric records from 10,596 papers". Reward is the share of rubric items passed, judged by a model; no experiments run in training. [Source](https://arxiv.org/abs/2612.15445)
- (8) [S] Held-out ICLR 2026 rubric score: base 41.02, continued pretraining 40.30, SFT 34.16, full method 54.02 (Table 3). [Source](https://arxiv.org/abs/2612.15445)
- (8) [S] Executed proposals: nanoGPT mean loss 3.4431 to 3.2691, best 3.2532 to 3.2373; GRPO mean 38.23% to 45.80%, best 47.6 to 48.4 (p12, 8 proposals each). [Source](https://arxiv.org/abs/2612.15445)
- (3)-(7)(9) [S] It answers one research question at a time, does not see its own experiment results in training, and so does not learn from failed experiments. Humans define corpus, rubric process and judge. [A] The samples "do not establish a population-level diversity gain or novelty relative to the literature" (p13). [Source](https://arxiv.org/abs/2612.15445)

**SEAL**: "Self-Adapting Language Models", Adam Zweiger, Jyothish Pari, Han Guo, Ekin Akyürek, Yoon Kim, Pulkit Agrawal, 2506.10943v2, 12 Jun 2025 (NeurIPS 2025).
- (1)(2) [S] Pretrained Qwen2.5-7B / Llama-3.2-1B; trained by filtered behaviour cloning using "the downstream performance of the updated model as the reward signal" (p1). GRPO and PPO were unstable (p4). [Source](https://arxiv.org/abs/2506.10943)
- (3)(4) [S] It sees only the passage or examples, not its own weights: "the policy’s observation is limited to C (placing θ directly in context is infeasible)" (p4). There is no failure diagnosis. [Source](https://arxiv.org/abs/2506.10943)
- (5)(7) [S] It writes training text, or for ARC picks from switches: "You are configuring a model training pipeline by selecting from predefined tools." (p19). [Source](https://arxiv.org/abs/2506.10943)
- (6) [S] Failures are dropped: "sequences with r= 0 can be ignored" (p4). [Source](https://arxiv.org/abs/2506.10943)
- (8) [S] SQuAD without the passage: 39.7% to 47.0%, GPT-4.1 data 46.3%; with 2,067 documents SEAL 46.4 vs GPT-4.1 49.2 (Table 2). ARC: 20% to 72.5%, on 11 training and 8 test tasks pre-filtered to be solvable; a fixed human configuration scores 100% (Table 1). [Source](https://arxiv.org/abs/2506.10943)
- (8) [S] A GPT-4.1 rubric reward reached 45.6% in about 5 minutes, vs 47.0% in about 6 hours with the real weight-update reward (Table 9). [Source](https://arxiv.org/abs/2506.10943)
- [S] Sequential self-edits cause forgetting (Fig. 6), and "subsequent iterations yield diminishing returns" (p7). [Source](https://arxiv.org/abs/2506.10943)
- (9) [S] Humans supply the tasks, reference answers, prompt format, tool list and inner-loop training. Code is public. [Source](https://github.com/Continual-Intelligence/SEAL)

### Inferences
- PESTO: reading papers helps only when the model must produce judged answers. Mean proposals improved far more than best proposals, the same mean-not-maximum pattern as 2601.14525.
- SEAL trains one model as both improver and target, so it is the closest here to self-modification of weights. It does not test whether an updated model writes better self-edits on new kinds of task.
- SEAL's ARC result is close to learning one good fixed setting; the paper itself notes that one configuration suits all the tasks.

### Gaps
- SEAL code was listed, not reviewed line by line. PESTO appendix not read in full.

## Across these systems, how is transferable improvement knowledge acquired, and what remains unsolved?

### Takeaway
The best-supported route is RL on measured improvement, over many varied tasks, with past attempts visible and reward estimates kept calibrated by real runs. In this set, no system shows a trained neural improver that then raises its own ability to discover new improvement principles.

### Cited Findings
- RL on outcomes beats imitation in LM2LM (17.06 vs -12.19). [Source](https://arxiv.org/abs/2610.23344)
- The same ordering holds in MetaEvolve (16.92% vs 9.20% on TACO). [Source](https://arxiv.org/abs/2607.21971)
- And in Harness-R1 (53.6 vs 46.4). [Source](https://arxiv.org/abs/2608.02276)
- Exception: SFT alone gave gains in ML-AutoResearch, with about 17K filtered teacher trajectories. [Source](https://arxiv.org/abs/2603.17216)
- Raw execution reward on a single problem raised the average, not the best, idea. [Source](https://arxiv.org/abs/2601.14525)
- Evolved text/code improvers: positive in RSI-Harness. [Source](https://zenodo.org/records/24686629)
- Not reliably better in the controlled editor swap. [Source](https://arxiv.org/abs/2612.06167)

### Inferences
Coverage of the five modification capabilities by the systems read here:

| Capability | Covered by | How open the space is |
|---|---|---|
| Weights and optimization | LM2LM, AutoLLMResearch, RSI-Opt, SEAL | Recipes, settings, data or optimizer code; none edits weights directly |
| Memory and representation | RSI-Harness, 2610.11655 (files, history); LM2LM (architecture cards) | Mostly text memory |
| Execution and inference | Harness-R1, RSI-Harness, 2610.11655 | Free code inside fixed interfaces |
| Learning procedures | LM2LM, SEAL, 2601.14525 | Human library, switches, or open ideas (which collapsed) |
| Own improvement mechanism | RSI-Harness only; tested in 2612.06167 and 2612.14010 | Code and prompts; weights frozen |

- **Trained improvers do not recurse, and recursive improvers are not trained.** That is the clearest gap in this set.
- Initial knowledge always comes from a pretrained LLM. No paper here trains an improver from scratch, so none shows what minimum prior knowledge is needed.
- Failures help in three ways: visible in context (MetaEvolve), as negative reward (Harness-R1, LM2LM), and as recalibration of a reward model (LM2LM). Simply archiving them (RSI-Opt) has no isolated evidence of benefit.
- Transfer is shown to new sizes, budgets, target models, benchmarks and one model family. It is not shown to a new *type* of modification outside the human-defined space.
- Controls a credible claim needs: the same frozen improver checkpoints on the same targets; several generations, not first against last; a strong hand-written improver; an informed starting prompt; matched-budget non-recursive search; held-out tasks unseen by the improver.

### Gaps
- This is a selection, not a full survey; absence of a system here is not proof that none exists. Other 2026 papers cited by these works (for example Harness2, SandMLE, AceGRPO) were not read.
- The comparison with the project's own failed experiments is outside this file.
