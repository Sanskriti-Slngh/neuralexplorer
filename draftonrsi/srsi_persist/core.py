"""Protected core (Task 8 §2, §5.3): constants the learner can never loosen, and INACTIVE interfaces for future
generator self-modification (levels L1/L2). Nothing here trains or activates recursion."""
from __future__ import annotations

from dataclasses import dataclass, fields


class RecursionNotActivated(RuntimeError):
    pass


@dataclass(frozen=True)
class ProtectedCore:
    alpha_total: float = 0.05          # lifetime FWER over persistent commits
    eps_correct: float = 0.02          # correctness non-inferiority margin
    eps_retention: float = 0.02        # retention non-inferiority margin (vs incumbent)
    eps_anchor: float = 0.02           # absolute retention anchor margin (vs S0)
    tau_cap: float = 0.10              # trust-region cap (relative to current ||W||)
    tau_min: float = 0.01
    d_max: float = 0.30                # cumulative drift cap vs S0
    fresh_data_only: bool = True
    recursion_enabled: bool = False    # L1/L2 self-modification: OFF

    STRICTER_IS_SMALLER = ("alpha_total", "eps_correct", "eps_retention", "eps_anchor", "tau_cap", "d_max")

    def validate(self, proposal: dict):
        """A learning-parameter proposal may only make these stricter; anything else raises."""
        for f in fields(self):
            if f.name not in proposal:
                continue
            v, cur = proposal[f.name], getattr(self, f.name)
            if f.name in self.STRICTER_IS_SMALLER and v > cur:
                raise PermissionError(f"{f.name}: {v} would loosen the protected value {cur}")
            if f.name in ("fresh_data_only",) and v is not True:
                raise PermissionError("the fresh-data rule cannot be disabled")
            if f.name == "recursion_enabled" and v != cur:
                raise PermissionError("recursion cannot be toggled by the learner")
        return True


@dataclass(frozen=True)
class MechanismProposal:
    """A proposed modification of the learning mechanism (generator weights L2 or learning parameters L1). Verified
    by the same PSV principle with LIFETIMES as units (TASK7V_DESIGN §7). Interface only."""
    level: str                 # "L1" | "L2"
    parent_mechanism: str
    payload: dict


class MechanismRegistry:
    def __init__(self, core: ProtectedCore, frozen_mechanism_id: str):
        self.core, self.current = core, frozen_mechanism_id

    def propose(self, proposal: MechanismProposal):
        if not self.core.recursion_enabled:
            raise RecursionNotActivated("generator self-modification is not activated (Task 8 overnight run: generator frozen)")
        raise NotImplementedError

    def accept(self, *a, **k):
        raise RecursionNotActivated("mechanism acceptance requires lifetime-level PSV; not activated")
