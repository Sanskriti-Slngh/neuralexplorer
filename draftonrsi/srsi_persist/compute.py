"""Lifetime compute accounting (Task 8 §8). FLOPs from FlopCounter-calibrated per-component constants and measured
wall-clock, per category. Net computational improvement = inference compute saved against a reference policy on the
same queries minus every learning / verification / adaptation FLOP the learner paid."""
from __future__ import annotations

from collections import defaultdict

CATEGORIES = ("inference", "adaptation", "verification", "learning", "consolidation", "rollback")


class ComputeLedger:
    def __init__(self):
        self.flops = defaultdict(float); self.seconds = defaultdict(float); self.counts = defaultdict(int)

    def charge(self, category: str, flops: float, seconds: float = 0.0, n: int = 1):
        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category}")
        self.flops[category] += flops; self.seconds[category] += seconds; self.counts[category] += n

    def total(self, exclude=()):
        return sum(v for k, v in self.flops.items() if k not in exclude)

    def overhead(self):
        return self.total(exclude=("inference",))

    def state(self):
        return {"flops": dict(self.flops), "seconds": dict(self.seconds), "counts": dict(self.counts)}

    def load(self, s):
        self.flops.update(s["flops"]); self.seconds.update(s["seconds"]); self.counts.update(s["counts"])


def net_improvement(ledger: ComputeLedger, ref_inference_flops: float) -> float:
    """(reference inference FLOPs on the same queries) - (own inference FLOPs) - (own overhead FLOPs)."""
    return ref_inference_flops - ledger.flops["inference"] - ledger.overhead()


def net_compute_margin(verification_loops_max: float, horizon_queries: float) -> float:
    """Per-query loop saving needed before a commit's one-time verification cost is repaid within the horizon."""
    return verification_loops_max / horizon_queries
