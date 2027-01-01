# V1 continuation: preregistration (2027-01-01, written before any continuation run)

**Approved by the user:**
- one continuation from the V1 checkpoint (`runs_lrsi/v2/v1/last.pt`: step 6,000, 110,696 examples drawn, 1.20 passes);
- optimiser state, EMA, carry slots, sampler and RNG state all restored, with the architecture, objective and hyperparameters unchanged (batch 256, bf16, lr 1e-4, S1-initialised trunk plus encoder trained jointly);
- target: **5.0 cumulative passes** over ARC-Mini `base`'s 92,000 pairs;
- at most **90 additional GPU minutes** and **$1 additional rental**;
- not to run: architecture comparisons, diagnostics, or ARC-AGI-1 training;
- the instance is stopped promptly after completion.

**V1 is reported separately:** V1 failed its own preregistered rule (the kill rule at 1.20 passes; final familiar 0.156 and base_val 0.141). That verdict stands and is not revised by this run.

## Fixed evaluation probes
- The same fixed items at every checkpoint: the 64 familiar items (ARC-Mini `base` tasks' last pair, from their other pairs) and the 64 `base_val` queries of V1's final probe (`runs_lrsi/v2/v1/probe_items.json`, seeds 20270101 and 20270102). These are 64 per probe, not 28.
- They are scored with EMA weights, identity augmentation, at the model's own halting step. Each probe also reports per-loop exact accuracy, valid-grid rate and loss, the pairing controls and the loop benefit.
- **Baseline:** the resumed checkpoint is probed before training continues. It should reproduce V1's final probe (0.156 / 0.141).
- **Plateau vs noise:** each probe is compared item by item with the baseline and with the previous probe. The count of items gained and lost, with an exact McNemar p-value, is reported; a change is read as real only with p < 0.05. No multiplicity correction is applied, and every comparison is reported.
- **Schedule:** probes and checkpoints at global steps 8,000, 12,000, 16,000, 20,000 and 24,000 (about every 13 minutes), plus the final. At the measured 83 examples/s, the expected exposure is about 1.55, 2.26, 2.96, 3.66 and 4.37 passes, reaching 5.0 at about step 27,600.

## Stopping rule (replaces V1's one-pass kill rule for this run)
- **Training ends** when cumulative exposure reaches 5.0 passes (460,000 examples drawn), or at the wall cap (5,300 s of stage time, inside the 90-minute GPU cap), whichever comes first.
- **Early stop, "substantially below 30% after sufficient exposure":** at a probe with cumulative passes ≥ 3.0, stop if **both** probes are below **0.20** exact at the halting step. The first probe where this can apply is step 20,000.
- **Success targets, unchanged:** familiar ≥ 0.80 and `base_val` ≥ 0.50 on the final fixed probe.
  - **Functional:** both targets met, with pairing dependence (each control at least 0.10 below) and loop 16 ≥ loop 2.
  - **Partially functional:** both at or above 0.30 with a target unmet.
  - **Not functional:** otherwise.
- **If the result is below 30% at 5 passes, or stopped early:** no further training extension is requested. A targeted design change is proposed instead.

## Budget and rental
- **GPU ledger** `runs_lrsi/v2/gpu_ledger.jsonl`: 1,664.4 s already used by V1. The cumulative cap for this run is 1,664.4 + 5,400 = **7,064 s**.
- **Stage:** `--seconds 5300`, of which 220 s are reserved for the final probe and export.
- **Rental:** the Mac monitor syncs at each probe and stops the instance when training ends, or at 2.15 h of instance time (about $0.96), whichever comes first. No new instance, and no automatic billing.

## Launch notes (2027-01-01, 14:16 PST onward)
- **Rental started at 14:16:09 PST.** The checkpoint on the instance matched the Mac copy by hash (28a0cc8a…). The v2 tests passed on the instance (21 passed, 1 skipped; 7.1 s charged).
- **The first launch failed at resume.** Loading the checkpoint straight onto the GPU moved the saved CPU random-number states there (`TypeError: RNG state must be a torch.ByteTensor`). The guard charged it as crashed (9.3 s); no training happened.
- **Fix in `V2Trainer.load`:** load on the CPU, keep the RNG states on the CPU, and move the EMA to the training device. It was verified on the GPU by loading and taking one step on a throwaway copy that was not saved (8.8 s charged).
- **Relaunched;** it resumed at step 6,000 with 110,696 examples drawn. The ledger stood at 1,689.6 s before the relaunch, inside the cumulative cap of 7,064 s.
