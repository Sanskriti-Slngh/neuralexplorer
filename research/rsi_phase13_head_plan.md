# Phase 13 headroom check (evaluation only): where does the identity-to-oracle headroom go?

Frozen 2026-12-28, before any number below was computed. Approved by the user on 2026-12-28 ("Headroom check first"), about 2–3
CPU-h, evaluation only. Enforced cap: 3 CPU-h (10,800 CPU-s), ledger `results/rsi/p13/cpu_ledger_head.json`. No training. The
writer-extension question was answered at the same time: **no extension** (curves flat; decision recorded after seeing them).

## Why

T16a (D = 16): the learned writer beats the network by 0.008–0.009 NMSE, but this is only HF ≈ 0.026 of the identity-to-oracle
distance e_I − e_P ≈ 0.333. Before spending about 25–55 CPU-h on T16b, we need to know how much of that distance any write
correction *could* reach. If most of it is unreachable from 5 examples per task through this accumulation schedule, HF is the wrong
yardstick and P1's size threshold is the binding question. If a large part is reachable, the writer's architecture or objective
is the limit, and T16b should test that.

## Quantities (split b, every environment and held-out class, GP R\* readout d0.125:0.5, e(1-10), seeds 0–2)

Every geometry goes through the **same frozen network, the same η schedule and the same readout**. Only the per-task write Gw
differs.

| symbol | write Gw per task | information |
|---|---|---|
| e_I | none (identity geometry) | — |
| e_net | the network's AGOP write (stored T16a evaluation) | causal |
| e_dir | the learned writer at its selected step (stored T16a evaluation) | causal |
| e_t5 | AGOP of the **true** function gradients at the task's 5 stored inputs | privileged (Stage 0-E `wtrue`) |
| e_t40 | AGOP of the true gradients at 40 inputs of the task (the 5 stored + 35 extra) | privileged, more data |
| e_tP | the true per-task subspace projector | privileged, perfect write (Stage 0-E `wtrueP`) |
| e_P | the true subspace at the probe, no accumulation (T16a reference) | oracle |

Decomposition of e_I − e_P into consecutive terms: learning (I → net), the writer's gain (net → dir), the remaining gradient-estimation
headroom (dir → t5), the sample term (t5 → t40), the AGOP-versus-subspace term (t40 → tP), and the accumulation/schedule term
(tP → P). Terms can be negative. Each is reported as a fraction of e_I − e_P, with 95% paired cluster-bootstrap CIs (`A.boot_ratio`) for
net − t5, dir − t5, t5 − t40, t40 − tP and tP − P.

**The same at D = 4** with the existing Phase 12 checkpoints (net and dir@2000 evaluations on split b are stored; I, P, t5, t40 and
tP are computed here), so the two dimensions are compared on the same decomposition.

Derived:
- H_priv5 = e_net − e_t5: what perfect gradients at the same 5 inputs would gain.
- capture = (e_net − e_dir) / H_priv5. At D = 4, Stage 0-E's H_priv was 0.044 on e0 and the writer gained 0.007–0.008.

## Frozen readings

- **R1 (write-side opportunity).** If H_priv5 < 0.02 at D = 16 on all seeds, the gradient-correction opportunity at 5 examples is small,
  and the writer's measured gain is bounded mainly by it. That would make P1's −0.010 size ambitious by construction. If H_priv5 ≥ 0.05,
  a large reachable gap remains, and the writer's capture fraction is the limit.
- **R2 (bottleneck).** The largest of the terms t5 → t40, t40 → tP and tP → P (pooled over seeds; CI excludes 0) is named the dominant
  unreachable part. If tP → P is largest, the accumulation schedule, not the write, limits the geometry. If t5 → t40 is largest,
  the sample size per task does.
- **R3 (dimension).** Compare H_priv5, capture, and every term between D = 4 and D = 16. This is descriptive and is not S1.
- dir may beat t5 (it uses history and the current geometry, which t5 does not). If so, report it. Then H_priv5 is not an upper
  bound for the writer.

## CE1 (network undertraining; plan section 9)

D = 16, split a, network alone (writer = identity map) from `step_002500.pt` vs the final checkpoint. **Undertraining is plausible if
e(2,500) − e(5,000) ≥ 0.003 on any seed** (at least a third of the writer's gain still arriving in the second half of training).
Otherwise CE1 is ruled out for the purpose of T16b. If plausible, a compute-matched continuation would be proposed (not run here).

## Integrity checks (fail the run if violated)

- The privileged streams (`p12_s0.streamsx`) have exactly the same xp, yp, xq and yq as the evaluation streams (`p12_lw.eval_streams`).
- The identity-map writer reproduces the stored network evaluation (max |Δ| ≤ 1e-5) on every stratum.
- Alignment of the privileged write index: the cosine between the network's write and the t5 write of the same task is higher than
  with the neighbouring tasks (j ± 1), on the first stratum.

## Compute

Per (D, seed): 3 privileged writes × 28 strata, plus 28 strata of the identity-map check. Privileged stream generation (true gradients,
Stein estimates for piecewise families) is profiled first, and the run stops if the projection exceeds the cap.

## Deviation (2026-12-28, after the first run; no decomposition number had been computed or seen)

The identity-map check failed: max per-probe |e − stored net| = 4.2e-4 at D = 16 and 4.0e-5 at D = 4. Cause: the stored network
evaluation (`p12_lw.run_eval`, arm `net`) runs the network's native close (`task_agop`), while the learned writer, and so the identity
map and every privileged write here, runs the writer path, which recomputes the write from per-example input gradients. The two
differ by floating-point summation order. The 1e-5 threshold assumed one code path. It was wrong for the stored network file. No
output was saved (the check runs before saving); 1,466 CPU-s were used.

Change: **e_net in the decomposition is the network recomputed through the writer path (identity map)**, the path shared by dir and the
privileged writes. The integrity check becomes: (a) at D = 16 the identity map reproduces T16a's stored fixed-suppression λ = 0 run (same
code) to ≤ 1e-6; (b) the max and mean |difference| to the stored native evaluation are reported, not used as a failure condition. The
readings, quantities and thresholds are unchanged.
