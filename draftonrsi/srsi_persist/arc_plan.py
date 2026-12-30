"""ARC-AGI-1 fresh-data allocation for PSV (protocol logic only; reads no ARC data). v2 lifetime protocol
(srsi_data/selection_v2.py): lifetime_prefix (targets) -> adapt (targets after each prediction) -> update_val
(score only) -> eval (no feedback); final_transfer (ARC-AGI-2) is sealed.

Rules (enforced by `allocate`):
  * never used for any learner decision: partitions 'eval', 'heldout_instances'; any split in SEALED
  * unit = one episode uid (its queries are aggregated into one bounded outcome); cells and queries are never units
  * decision units: 'update_val' uids, and 'adapt' uids used PREQUENTIALLY (paired incumbent/candidate predictions
    submitted as named variants of one submission BEFORE the target is revealed; eligible only for windows whose
    candidates were frozen before the uid arrived, and never if the uid helped construct that candidate)
  * retention and anchor units: a deterministic hash split of 'lifetime_prefix' uids (disjoint streams)
  * if the available fresh units cannot reach the PSV minimum, certification is DEFERRED (never weakened)
"""
from __future__ import annotations

import hashlib

from srsi_persist.psv import min_units_noninferiority

NEVER = {"eval", "heldout_instances"}
SEALED = {"final_transfer"}


def _h(uid):
    return int(hashlib.sha256(uid.encode()).hexdigest(), 16)


def allocate(split: str, partitions: dict) -> dict:
    if split in SEALED:
        raise PermissionError(f"split {split} is sealed: no learner allocation")
    roles = {"decision_update_val": [], "decision_adapt_prequential": [], "retention": [], "anchor": [], "excluded": []}
    for uid, p in sorted(partitions.items()):
        if p in NEVER:
            roles["excluded"].append(uid)
        elif p == "update_val":
            roles["decision_update_val"].append(uid)
        elif p == "adapt":
            roles["decision_adapt_prequential"].append(uid)
        elif p == "lifetime_prefix":
            roles["retention" if _h(uid) % 2 == 0 else "anchor"].append(uid)
        else:
            roles["excluded"].append(uid)
    return roles


def feasibility(n_decision: int, n_retention: int, n_anchor: int, alpha_window: float, eps: float = 0.02, K: int = 1) -> dict:
    """Minimum units for the three non-inferiority components (hard bound; zero observed differences)."""
    need = min_units_noninferiority(eps, alpha_window, K)
    ok = {"decision": n_decision >= need, "retention": n_retention >= need, "anchor": n_anchor >= need}
    return {"min_units_per_stream": need, "available": {"decision": n_decision, "retention": n_retention, "anchor": n_anchor},
            "certifiable": all(ok.values()), "action": "run window" if all(ok.values()) else "DEFER certification (insufficient fresh units)"}
