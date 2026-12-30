"""Evidence provenance and fresh-data isolation for PSV.

Every measurement is an EvidenceRecord tagged with the incumbent version, the candidate version(s), the mechanism
(generator) version, the window, the stream role, the unit id and the step at which the unit was created. An
EvidenceWindow accepts a record only if
  * its incumbent and candidates are exactly the window's (no pooling across changed candidates or versions);
  * its unit id was never used by ANY acceptance window before (global registry), nor used to construct a candidate;
  * the unit was created at or after the step at which the window's candidates were frozen;
  * the unit is one independent task instance (an episode of the stream), never a cell or a correlated sub-part
    (one unit id per instance; multiple queries of one instance must be aggregated before submission).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


class EvidenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvidenceRecord:
    window: str
    incumbent: str
    candidates: tuple
    mechanism: str
    stream: str
    unit_id: str
    unit_created_step: int
    step: int
    values: dict                    # {candidate: {component: d}} plus optional diagnostics under "_diag"


@dataclass
class EvidenceWindow:
    window: str
    incumbent: str
    candidates: tuple
    mechanism: str
    frozen_step: int
    construction_units: frozenset = frozenset()
    records: list = field(default_factory=list)


class EvidenceRegistry:
    """Global (per lifetime) registry of units consumed by acceptance windows, plus an append-only provenance log."""

    def __init__(self, log_path: str | Path | None = None):
        self.used: dict[str, str] = {}            # unit_id -> window
        self.windows: dict[str, EvidenceWindow] = {}
        self.log_path = Path(log_path) if log_path else None

    def open(self, window: str, incumbent: str, candidates, mechanism: str, frozen_step: int, construction_units=()):
        if window in self.windows:
            raise EvidenceError(f"window {window} exists")
        w = EvidenceWindow(window, incumbent, tuple(candidates), mechanism, frozen_step, frozenset(construction_units))
        self.windows[window] = w
        return w

    def add(self, rec: EvidenceRecord):
        w = self.windows.get(rec.window)
        if w is None:
            raise EvidenceError(f"unknown window {rec.window}")
        if rec.incumbent != w.incumbent or tuple(rec.candidates) != w.candidates or rec.mechanism != w.mechanism:
            raise EvidenceError("record does not match the window's fixed incumbent / candidates / mechanism (no pooling)")
        if rec.unit_id in self.used:
            raise EvidenceError(f"unit {rec.unit_id} already used by window {self.used[rec.unit_id]} (no evidence reuse)")
        if rec.unit_id in w.construction_units:
            raise EvidenceError(f"unit {rec.unit_id} was used to construct a candidate (not fresh)")
        if rec.unit_created_step < w.frozen_step:
            raise EvidenceError(f"unit {rec.unit_id} predates the candidate freeze (step {rec.unit_created_step} < {w.frozen_step})")
        if set(rec.values) - {"_diag"} != set(w.candidates):
            raise EvidenceError("a paired record must contain every candidate of the window")
        self.used[rec.unit_id] = rec.window; w.records.append(rec)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(asdict(rec), default=float) + "\n")

    def state(self):
        return {"used": dict(self.used), "windows": {k: {"incumbent": w.incumbent, "candidates": list(w.candidates), "mechanism": w.mechanism,
                                                         "frozen_step": w.frozen_step, "construction_units": sorted(w.construction_units),
                                                         "n_records": len(w.records)} for k, w in self.windows.items()}}

    @classmethod
    def from_state(cls, s, log_path=None):
        r = cls(log_path); r.used = dict(s["used"])
        for k, w in s["windows"].items():
            r.windows[k] = EvidenceWindow(k, w["incumbent"], tuple(w["candidates"]), w["mechanism"], w["frozen_step"], frozenset(w["construction_units"]))
        return r
