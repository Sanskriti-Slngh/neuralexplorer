# Coordinator's independent checks and additions

These were looked up directly in the saved paper texts. They take precedence over the other notes where they differ.

## Added paper: ThetaEvolve (arXiv 2511.23473), main text read by search in Sec. 1, 4.3 and App. D, not in full
- Proposer weights ARE trained, by RL, on the outcomes of its OWN proposals at test time, on ONE problem at a time.
- Transfer to problems not trained on: "we evaluate this CirclePacking-trained checkpoint on unseen tasks, as shown in Fig. 3 , middle and right. We find that, compared to the base model, this checkpoint significantly improves average performance, often matching or even surpassing the w/ RL runs on those tasks, and slightly improves the best performance as well." (Sec. 4.3.1)
- Authors' own strength of claim: RL "may enable the model to acquire an evolution capability that transfers across tasks, providing a positive signal" (Sec. 4.3.1).
- Controls reported: untrained model as pure inference; "such improvements cannot be obtained by using only a format reward or by performing RL in a static environment" (Sec. 1).
- Limits (coordinator's analysis): shown for one small model (ProRL-1.5B-v2) in Fig. 3; training on one problem, two unseen problems in the figure; the domain is mathematical optimisation programs, not improving neural models; no second generation in which the better proposer trains a still better one.

## Confirmed against the source text
- EFT (2606.29082): 355 training tasks; "surpass their base counterparts by 10.7% to 20.8% on average" across 22 held-out tasks; scaling training tasks from 15 to 355 "improves Finch's held-out performance by 14.1% on average"; the training targets are produced by a teacher, Qwen3.5-397B-A17B; adding no-change and regressing steps to SFT: Erdos 0.381236 -> 0.492126 (lower is better, Table 2). Note: the text says training excludes "16 held-out tasks" while evaluation uses 22.
- LM2LM (2610.23344): AR Avg@4 Base -7.94, SFT -12.19, RFT-Real -22.95, GPT-6-sol 6.51, LM2LM 17.06; unseen family 53.72 vs GPT-6-sol-ICL 21.63, LM2LM wins vs it on 62.5% of states. Real-outcome-only fine-tuning (RFT-Real) was WORSE than no training: keep this visible. Uses a human-curated mechanism library.
- Execution-grounded RL (2601.14525): 51 of 128 ideas were one of two common ideas at epoch 0, 119 of 128 at epoch 68.
- RSI-Opt (2610.32026): training suite +10.48, +11.49, +13.91, +14.33 while held-out ML +8.71, +9.75, +7.51, +8.23; "without modification of the meta-agent's own improvement procedure"; matched-budget control stated as missing. But with two OTHER models all-held-out rose: GPT-5.5 -0.36 -> +3.11, GPT-6.1 +0.80 -> +4.30. Report both sides.
- RSI-Harness: HImp@50 +1.3, +2.6, +4.1, +6.2. Table 7 defines improver gain as average improvement over T0, but the fixed strong improver's own row averages 36.1 against T0 30.8 (= +5.3) and is printed as +4.2. Mention as an unresolved inconsistency, our analysis. Preprint, no code.
- 2612.06167: evolved editors "are not reliably better than the initial one when it comes to improving at improving"; one added sentence about the path to earlier evaluations "substantially narrows the gap".
- 2612.14010: gains "do not accumulate across generations"; some evolved creators do beat the initial one.
- MetaRSI (2609.06396): human fixed composition +7.3, static router +7.3, random composition +4.5, MetaRSI +10.9 (Table 3).
- SpecRSI (2610.16491): +1.20 pp [1.112, 1.288], five seeds.
- World models (2610.12235): cross-environment rank correlation 0.628 -> 0.729.
- 2509.21403: "replacing true outcomes with randomly permuted labels has no impact on performance".
- DiscoRL: 57 grid worlds gave "significantly worse performance"; this was on Atari.
- MLToolBench (2609.36679): masking diagnosis lowers success 1.6 points (outcome-only RL) and 14.8 (SPICE).
- AutoResearchEval (2608.14905): 660 of 800 analyses (82.5%) found a critical problem and still reported the unrevised conclusion.

## Status of our own running experiment
results/modelrsi/h2/diagnosis is unfinished. Say only that it exists and what it asks. No outcomes.

## HyperAgents: checked in code and paper by the coordinator
- `meta_agent.py` (repo commit 59a68f6, 14 Apr 2026): `forward(self, repo_path, eval_path, iterations_left=None)`, but the only instruction is `Modify any part of the codebase at `{repo_path}`.` eval_path is never used.
- Paper v2: "The meta agent receives the location of the agent's repository, the location of previous evaluation results, and the number of remaining experiment iterations".
- Table 4 (5 runs each, median imp@50): neither 0.000, task agent only 0.100, meta agent only 0.620, both 0.630. 0.640 (0.550-0.720) vs 0.610 (0.510-0.680) after 200 iterations, not significant.
- The log counts (0 of 300; 241 of 250) were made by the reader from released logs and were not recounted here. The explanation "much of the measured gain is restored feedback" is our analysis: strongly suggested, not proven, for the maths transfer test; supported independently by 2612.06167 for the main ablation.

## MetaRSI (2609.06396v2): Sec. 1, 4.4 (part), 5.1-5.4 and Table 1 read by the coordinator; note 04 under-describes it
- Three operators write training data, scaffold (prompt, memory, tools, skills, MCP) and model weights; upper levels rewrite proposal policies and the schedule. "every model-driven role in the loop is played by the target model". Experiments: "Model-RSI instantiates the LoRA point of the Table 1 surface".
- Same-start test, sealed splits, same budget: +7.2 vs +4.9. Five terms: +26.2 vs +20.7. "What the meta-update changed is the size of the step, not where the improver looks." "the loop cannot bootstrap knowledge it does not contain". No interval printed in Sec. 5.4. "every reported number is the mean over five independent outer seeds" (Sec. 5.1).
- Same four benchmarks throughout: no held-out problem families for the improver.

## ThetaEvolve: method (Sec. 3-4.3) read
- Prompt has the parent program, optionally earlier ones; negative scores -0.4/-0.3/-0.2/-0.1 by error type; repeats penalised; reward bounds set by hand; five mathematical problems.
