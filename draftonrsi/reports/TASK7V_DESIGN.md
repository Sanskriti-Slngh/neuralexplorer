# Task 7V: a training-free statistical verifier for speculative self-improvement

**Status:** design, branch `design/stat-verifier`. It is an alternative to the learned verifier of Task 7S, which is **preserved as a comparison baseline**.
- **Literature:** `reports/TASK7V_LITERATURE.md` (verified).
- **Diagnostics:** `reports/TASK7V_REPORT.md`.
- **Not done:** nothing was trained, and no trust-region change was made.

**Objective:** one standardised acceptance algorithm. It contains **no trained parameters**, applies unchanged as the reasoning model θ and the learning mechanism φ change, and controls erroneous acceptance with stated guarantees.

**Structure:**
- the neural generator proposes;
- a **statistical procedure on actual paired measurements** decides;
- historical evidence may only make it cheaper, never more permissive.

---

## 1. Lessons from the results that shape the design

| finding | source | design consequence |
|---|---|---|
| On a 4-instance check, exhaustive selection overstated its winner's gain by 0.27 W; the learned verifier beat exhaustive | 7SF; 7V §1 | do not select on raw small-n maxima; correct estimates for selection (shrinkage) and test acceptance separately |
| EB shrinkage fixes the estimate (apparent ≈ realised) but improves selection only slightly (+0.03–0.05 W, significant only with historical labels) | 7V §1 | history is an **ordering prior**, a weak one |
| Continuous loss selects better at small n (+0.03–0.08 W) but correlates less overall | 7V §2.2 | continuous loss for **elimination / ordering**; exact W for **acceptance** |
| Label-free confidence is a poor selector when harmful candidates exist | 7V §2.2 | label-free scores never decide; at most a validated control variate (PPI++) |
| Large gains are certifiable with about 20 instances; small gains (~0.15 W) need about 620; non-inferiority at a 2% margin needs about 240 (a hard limit, about log(K/α)/ε) | 7V §2.3 | **tiers:** task-local decisions cannot carry fine guarantees; persistent commits pool evidence across experiences |
| The acceptance check against no-update never failed on efficiency or retention in 448 cases | 7S analysis | acceptance against a weak incumbent is not informative; real decisions are against the current model (persistent) or a strong control (C1) |
| C1 beats every selection policy and the oracle best-of-8 | 7SF, 7V | C1 is always a fixed-edit baseline, and under persistence a candidate incumbent (θ = S0 + C1) |

## 2. Formal setting

For one **decision**:
- an incumbent c₀ (the current model θ_v, or for a task-local decision θ_v without an edit);
- candidates c₁ … c_K, fixed before any decision data are seen;
- a stream of **decision instances** x₁, x₂, … drawn i.i.d. from the decision's target distribution D, given the past. The instances are fresh: not used to generate the candidates, and not used by any earlier decision.

Every candidate is evaluated on the **same** instances, so the measurements are paired.

**Per-instance paired outcomes**, for candidate k on instance i:

| outcome | definition | role |
|---|---|---|
| efficiency and correctness | d^W_{k,i} = W(c₀, x_i) − W(c_k, x_i) ∈ [−8, 8], where W = Σ_{t≤8} 1[wrong at loop t] | the **decision metric**; larger is better |
| correctness at deployment depth | d^A_{k,i} = A(c_k, x_i) − A(c₀, x_i) ∈ [−1, 1], exact at loop T_dep (8 in the diagnostics) | |
| retention | d^R_{k,j} = A(c_k, r_j) − A(c₀, r_j) on an **independent** retention stream r_j (anchor suites, Task 8 §3.3) | |
| elimination score (optional) | d^L_{k,i}: the continuous loss-area difference | ordering and elimination only; never acceptance |

**Acceptance hypothesis for candidate k:** the union null
H₀^k = {E d^W ≤ δ} ∪ {E d^A ≤ −ε_A} ∪ {E d^R ≤ −ε_R}.
Accepting k means rejecting H₀^k.

## 3. The algorithm: Paired Sequential Verification (PSV)

```
input: incumbent c0, candidates C = {c1..cK} (fixed), level alpha_d for this decision, budget n_max,
       optional prior pi (historical evidence; only orders and allocates), looks schedule (any; anytime-valid)
for each candidate k: three betting e-processes  E_k^W, E_k^A, E_k^R  at level alpha_d / K (Bonferroni)
alive <- C ordered by pi (or arbitrary)
repeat on the next batch of decision instances (shared by all alive candidates and c0):
    measure W, A for c0 and every alive k on the batch; R on the next retention batch
    update every e-process (predictable betting fractions; pi may set their initial fractions)
    ACCEPT k*  if  E_k^W, E_k^A, E_k^R all >= K / alpha_d          (intersection-union: all three components)
               (if several qualify: the one with the largest lower confidence bound on E d^W)
    ELIMINATE k if its anytime-valid upper bound on E d^W < delta, or (heuristic) it is dominated on d^L
until accepted, alive is empty, or n_max reached  ->  otherwise keep c0 (no change)
report: decision, instances used, e-values, confidence sequences for the accepted candidate (e-BY-style selective reporting)
```

### Components and their justification

- **Test** (Waudby-Smith & Ramdas, 2024): wealth K_n = Π (1 + λ_i (x_i − m)) on the rescaled outcome, rejecting when K_n ≥ 1/α.
  - It is valid **for any predictable λ**, at any stopping time, by Ville's inequality.
  - Implemented in `scripts/task7v.py: bet_reject`. Simulated type-I error at the null boundary is 0.006–0.025 for α = 0.05.
- **IUT** (Berger, 1982): the three components are combined with no α split, because acceptance requires *all* of them.
- **Bonferroni over the K candidates:** the guarantee holds even though the accepted candidate is selected on the same data.
- **Elimination** (successive elimination / racing; Even-Dar et al. 2006, Maron & Moore 1997):
  - with anytime-valid bounds, it never invalidates acceptance (it only stops spending);
  - with the continuous score d^L it is a **heuristic** for budget;
  - since acceptance uses separate valid tests over the full initial candidate set, heuristic elimination can only lose power, never validity.
- **Paired design:** sample complexity depends on the variance of the paired differences (Saad, Blanchard & Verzelen, 2023), and uniform allocation across arms is near-optimal for small numbers of arms (Kaufmann et al., 2016).

### The semi-safe variant (labelled as such)

A paired t-test or group-sequential boundary (Pocock; Lan–DeMets) replaces the betting test. Its validity is asymptotic, which is HCPI's "semi-safe" category.

In the diagnostics it accepted in 9–27% of cases where the safe test accepted none, with no observed error against the reference. The cost is the lack of a finite-sample guarantee.

It may be used **only** in the task-local tier (§4), and must be reported as semi-safe.

## 4. Decision tiers (the data, not compute, set what can be guaranteed)

| tier | what is decided | decision data | achievable guarantee | flood-fill evidence |
|---|---|---|---|---|
| **T1, task-local edit** | which edit answers this experience's queries; transient | this experience's check instances (flood: 4; ARC: leave-one-out over 2–5 demonstrations) | only large effects, e.g. versus no-update, and only with about 20 or more instances. With 4 instances: **no finite-sample guarantee**, so selection is heuristic (EB-ordered, LW-eliminated, measured check rule (a)–(c)) | 7V §2.3: certifying W gain over no-update needs about 20 instances; non-inferiority about 70–240 |
| **T2, persistent commit** (Task 8) | whether θ_v → θ_v+1 for all future experiences | a **fresh** update-validation window pooled over many experiences (flood: new stream offsets; ARC: the v2 `update_val` partition, score-only) | the full PSV guarantee (§5, G1), at level α_i drawn from a lifetime budget | small gains (~0.15 W) need about 600 paired instances; 2% non-inferiority about 240 or more, so a commit window needs hundreds of instances |
| **T3, mechanism modification** (Task 8 §5) | whether φ_u → φ_u+1 | fresh **held-out lifetimes** (or lifetime segments), paired by common random numbers | the PSV guarantee at the **lifetime** level (§7) | none yet |

**The T1 compromise is explicit.** Task-local edits are transient, so a wrong T1 choice costs at most one experience's queries, and the c₀ fallback always exists. T1 runs PSV with whatever instances exist: an anytime-valid acceptance is used when it happens, and otherwise the heuristic selection result applies, **marked unverified**. Unverified T1 edits never become persistent; only T2 creates persistence.

## 5. Guarantees and heuristics

| claim | status | assumptions |
|---|---|---|
| **G1.** For one decision, P(accept a candidate with E d^W ≤ δ, or E d^A ≤ −ε_A, or E d^R ≤ −ε_R) ≤ α_d | **mathematical, finite-sample, anytime** | decision instances i.i.d. (or a martingale-difference condition) from D given the past; fresh (not used for generation or earlier decisions); outcomes bounded; candidates fixed before the decision data |
| **G2.** Over a lifetime of T2 decisions, P(any erroneous persistent acceptance) ≤ α_total, with α_i = α_total · 6/(π² i²) | **mathematical** (union bound) | G1 for each decision; fresh data per decision |
| **G2′.** Alternatively, the online FDR of erroneous commits ≤ q | **mathematical** with e-LOND (arbitrary dependence; Xu & Ramdas, 2024). LORD needs independence (Javanmard & Montanari, 2018) | as G2 |
| **G3.** The guarantee is about the decision's distribution D: the update-validation mixture of recent families plus the anchor retention suite | **scope statement** | it says **nothing** about families outside D. Transfer must be measured (ARC-AGI-2 stage) |
| ordering by the historical prior; elimination by d^L; EB posterior selection among accepted candidates | **heuristic**: affects cost and which valid candidate is chosen, never G1 | none needed for validity |
| using history to set the initial betting fractions λ | **valid**: any predictable λ preserves G1; history affects power only | λ fixed before the decision's data arrive, or updated predictably |
| pooling evidence **across model versions into acceptance** | **not valid by default**. Valid only under an explicit drift bound: if \|E_v d − E_v′ d\| ≤ V(v, v′) for a stated V (a variation-budget assumption; Besbes et al., 2014), widen by V | the bound must be stated before use, and is itself an untestable assumption about future versions |
| semi-safe acceptance (t / group-sequential) | **asymptotic only** | approximate normality at n ≤ 40 is doubtful for 0/1 and [−8, 8] outcomes |
| label-free surrogates (confidence, stability) | **heuristic**, and unsafe as selectors (7V §2.2) | PPI++ can make them valid as control variates; untested here |
| adaptive trust region (§8) | **heuristic** controller; safety still comes from G1 | none |

**Data reuse.** The `update_val` data are finite (ARC v2: 10 instances per generator per lifetime). G1 and G2 require **fresh** instances per decision. If a window must be reused, the number of adaptive reuses must be budgeted (Thresholdout; Dwork et al., 2015) or the guarantee is void. **This is the binding constraint for the ARC-AGI-1 stage.** With about 10 instances per family per lifetime, only large commit effects can be certified within a lifetime. Smaller effects require pooling over families within the lifetime, which changes D (G3).

## 6. Historical evidence and changing versions

**Evidence record** (stored for every measurement):
- (θ id, φ id, ψ id, decision tier, data role, instance id, candidate id, outcomes);
- candidate identity: the generator slot plus the hash of the edit.

**Prior** (ordering only): an empirical-Bayes normal–normal model per (generator slot, tier), as in 7V §1.
- **Hyperparameters:** from check data only (σ² from the replicate identity); no fresh labels are needed.
- **Discounting:** weight γ^{Δ} per record, with Δ = the number of commits plus mechanism changes since the record (default γ = 0.7). An optional drift-based weight uses ‖θ_v − θ_record‖ (Garivier & Moulines-style discounting). This is a heuristic.
- **Change detection:** an e-process tests "the prior's ordering is calibrated" using T1 outcomes. When it exceeds 1/α_cd, the prior is reset (ADSWITCH-style re-exploration; Auer et al., 2019). A heuristic for power only.
- **After a mechanism change:** slot statistics are reset, because slot k is now a different hypothesis.

**Acceptance uses only:** evidence collected (i) under the current θ_v, (ii) for exactly the candidate being tested, (iii) after the decision started. Version handling therefore cannot weaken G1; it can only make PSV slower or cheaper.

## 7. One acceptance principle for both levels

PSV is defined for any incumbent/candidate pair with paired, bounded, fresh outcomes, so the same code verifies both kinds of change.

| | reasoning-weight modification (T1/T2) | learning-mechanism modification (T3) |
|---|---|---|
| unit | an instance (T1) or an instance in an update-validation window (T2) | a held-out lifetime, or a fixed-length lifetime segment |
| pairing | the same instances for all candidates | the same lifetimes and data streams (common random numbers) under φ_inc and φ_k |
| decision metric | d^W = W_inc − W_k | d^J = J(φ_k; L) − J(φ_inc; L): the learning-curve outcome (Task 8 §6.1), clipped to a stated range |
| constraint components (IUT) | correctness and retention non-inferiority | anchored-retention non-inferiority of the θ the lifetime produces; **learner compute non-increase** (d^C ≥ −ε_C) |
| cost per unit | one forward pass (flood: 0.5 GFLOP per instance at 8 loops) | a whole lifetime (thousands of forward and backward passes) |
| elimination | continuous loss (heuristic) | Successive Halving on **short segments first** (Jamieson & Talwalkar, 2016). Heuristic, because learning curves need not be monotone; acceptance uses full-length segments only |
| precedent | Hoeffding races; safe policy improvement | HCPI (Thomas et al., 2015): select on one split, test once on another; Seldonian algorithms return "no solution" |
| G1 holds? | yes | yes, with lifetimes as the unit, i.i.d. from a stated lifetime distribution |

**Consequence for recursion.** T3 samples are very expensive, so with realistic budgets only **large** mechanism improvements can be certified. The same sample-size arithmetic applies: small effects need hundreds of paired lifetimes.

A mechanism change that merely *helps PSV accept more* (for example, by proposing larger edits) cannot loosen G1 at T2. The protected core (Task 8 §5.3) keeps α_total, the margins and the fresh-data rule outside the learner's reach.

**What remains open:** whether a self-modifying learner can certify its *own* improvements at a useful rate within a finite data budget. The arithmetic above says that is possible only for large improvements; small, compounding improvements would stay unverified.

## 8. Adaptive trust region (a separate size controller; the cap stays at τ = 0.1)

- **Per layer group** g (attention qkv/proj; MLP ff1/ff2; block 0 / block 1): τ_g ∈ [τ_min = 0.01, τ_cap = 0.1]. The cap is not raised.
- **Arms:** each proposed edit is offered at scales s ∈ {0.5, 1}·τ_g as separate PSV arms. Their outcomes are measured, so the size choice comes from evidence.
- **Update after each T2 decision**, with ρ = (realised probation gain) / (accepted lower confidence bound):
  - **shrink** τ_g by half if ρ < 0.25, if the retention component's e-value was the last to cross, or if a probation rollback occurs;
  - **grow** by 1.5×, up to the cap, if ρ > 0.75 and retention passed with margin.

  The rule follows trust-region practice (Conn, Gould & Toint; not re-verified here) and is a heuristic.
- **Separation:** the controller never changes the acceptance thresholds. It changes only which candidates exist.

## 9. Independent retention constraints

- **Separate data:** retention is measured on a stream that never serves as decision data: the anchor suites R_base and R_past (Task 8 §3.3).
- **Tested independently:** it is its own IUT component, with margin ε_R relative to the incumbent.
- **Absolute anchor (T2):** a second retention test against **S0** and the best version so far. This prevents the ratchet of Task 8 B4.
- **Sample-size consequence:** at ε_R = 0.02 the hard limit is about 240 retention instances per decision. Retention instances are cheap to generate (base distribution, unlimited), but every one costs a forward pass per candidate (§10).
- **Optional Fisher screen:** may only *trigger* extra retention sampling (Task 8 discussion). It never accepts or rejects.

## 10. Total lifetime compute

**Per decision:** C = Σ_k n_k · (c_inst + c_ret) + c_shared, where:
- c_inst is about 0.5 GFLOP per instance per candidate (flood, 8 loops; 7SF profile);
- c_ret is the same per retention instance;
- c_shared is the support pass + trunk + decode (about 59 GFLOPs, paid once).

Latency is dominated by overhead (1, 4 and 16 instances took 9.0, 9.9 and 12.4 ms), and candidates can be batched, so wall-clock grows much more slowly than FLOPs.

**Flood-fill estimates from the diagnostics** (8 candidates, before elimination):

| decision | instances per candidate | GFLOPs |
|---|---|---|
| T1 against no-update | about 20 | about 80 + 59 shared |
| T2 small-effect commit | about 600 + 240 retention | about 3,400 (about 3.4 TFLOP) |
| T3 | lifetimes × lifetime cost | dominated by the lifetimes |

These are small next to training (7SF: 1.1 × 10⁶ GFLOPs), but **data-limited** on ARC (§5).

The lifetime ledger (Task 8 §8) records every decision's instances, the e-values at stopping, α spent, and compute. It also reports break-even against S0 + C1 (fixed edit, zero adaptation compute) and against H1.

## 11. Baselines (always reported on the same episodes)

- **Fixed edits:** no-update; H1 alone; **C1 alone**.
- **Direct evaluation:** exhaustive fixed-n checking (n = 4, and n = all available).
- **Selection rules:** random-m; Taylor-m; slot prior; the **learned verifier** (7SF: ordering prior plus the measured check rule).
- **Upper bound:** the oracle best-of-N on fresh queries, never a policy.

For each: realised gain, instances and compute used, and acceptance and erroneous-acceptance rates against a held-out reference.

## 12. Interfaces (implementation is a separate, approved step)

```python
class BettingEProcess:                     # one-sided H0: E x <= m, x in [0,1]; predictable lambda; Ville
    def __init__(self, m: float, lam0: float | None = None): ...
    def update(self, x: float) -> float: ...           # returns current wealth (e-value)

@dataclass
class Component:  name: str; rescale: Callable; null_m: float          # W gain, acc non-inferiority, retention

class PairedSequentialVerifier:            # PSV, section 3; no trained parameters
    def __init__(self, components: list[Component], alpha: float, n_max: int, prior: "OrderingPrior | None"): ...
    def decide(self, incumbent, candidates, instance_stream, retention_stream, measure) -> "Decision": ...

class OrderingPrior:                       # EB per slot, version-discounted, change-detecting; ordering only (section 6)
    def order(self, candidates, version) -> list: ...
    def update(self, record: "EvidenceRecord") -> None: ...

class LifetimeAlpha:                       # alpha_i = alpha_total * 6/(pi^2 i^2), or an e-LOND wrapper
    def next_level(self) -> float: ...
```

`scripts/task7v.py: bet_reject` is the reference implementation of the betting test used in the diagnostics.

Tests to write first:
- type-I error simulations at the null boundary for each component;
- the IUT never accepts when any component's null holds (simulated);
- the Bonferroni guarantee under adaptive selection (simulated);
- prior-ordering changes cost but not the acceptance set's validity.

## 13. Recommendation and open decisions

1. **Adopt PSV as the acceptance authority at T2 and T3.** At T1, use PSV opportunistically plus the heuristic selection, with continuous-loss elimination and EB ordering; T1 edits are marked unverified and are never persisted.
2. **Keep the learned verifier as a baseline.** It can also serve as an *ordering prior*: like any prior, it may affect only order.
3. **For your decision:**
   - the margins δ, ε_A and ε_R, which set the sample size (about log(K/α)/ε for 0/1 components);
   - α_total for the lifetime, and FWER vs FDR;
   - whether the semi-safe variant may be used at T1;
   - how to obtain enough fresh update-validation data on ARC-AGI-1, the binding constraint for certifiable commits.
