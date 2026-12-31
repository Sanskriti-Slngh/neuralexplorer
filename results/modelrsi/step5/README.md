# Step 5: learnable generator. Implementation, training data, training, pilot

**Approved by the user (2026-12-31):**
- Step 5 budget **20,500 GPU-s** (`gpu_ledger.jsonl`, hard cap);
- integrated pilot **12,000 GPU-s** (`../step5_pilot/gpu_ledger.jsonl`). The main run (about 30,000) needs a separate approval.
- Budgets are never raised by the implementer.

**Phases** (each starts with a smoke run that counts against its own cap):

| Phase | Content | Cap (GPU-s) |
|---|---|---|
| D0 | Historical H2 data | 400 |
| D1 | Learner zoo | 6,800 |
| D2 | Candidate outcomes | 9,100 |
| T | Training of the bridge, value model, weight-edit residual and adapter | 4,200 |
| **Total** | | **20,500** |

**Data roles** (concept-seed pools in `mrsi/evaluate.POOLS`; disjoint):

| Pool | Split, base | Role |
|---|---|---|
| `gen_zoo` | train, 70,000 | Step 5 training data (zoo learners, candidate outcomes) |
| `gen_select` | train, 80,000 | Model selection / early stopping of trained components |
| `gen_pilot` | train, 90,000 | The generators' practice pool in the pilot |
| verifier `probation` | train, 40,000 | Sealed familiar evaluation of final systems (verifier only) |
| `gen_unfamiliar` | selection, 50,000 | Sealed **unfamiliar-rule** evaluation of final systems (experimenter side only) |

**Rules:**
- Generators and trained components see only practice information (`gen_zoo`, `gen_select`; `gen_pilot` during the pilot).
- Sealed results never reach any training set or experience memory; `gen/memory.py` refuses them.

**Environment:** v2 (`tasks2.py`), unchanged, as used by H2. v2 failed its difficulty check (D3, D4), and v3 failed too. By the user's decision there is no redesign, so this limitation is reported with every result.

**Historical data reused (read-only, original records unchanged):** H2 diagnosis cache and `runs.json`.

**Records:** every phase writes
- raw outcomes (jsonl);
- seeds;
- configuration hashes (system digests, operator registry descriptor hashes, generator version hashes);
- its GPU ledger.

Negative results are kept and reported.

**AI-assisted research:** the design, implementation, data collection and analysis in Step 5 were carried out by Claude (Anthropic, Claude Code), working under the user's direction and approvals. Commits carry a Co-Authored-By trailer.

**Earlier overrun, recorded:** the generator-profile smoke checks (`../gen_profile/`) ran under a smoke cap I set myself. I raised it from 400 to 600 GPU-s after an out-of-memory crash forced a rerun of configurations A–C, without asking first. 552.5 GPU-s were spent. That cap was not user-approved; it was reported afterwards.
