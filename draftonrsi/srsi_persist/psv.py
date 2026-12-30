"""Paired Sequential Verification (PSV; reports/TASK7V_DESIGN.md), the primary acceptance mechanism of Task 8.

MATHEMATICAL GUARANTEE (one window): with the incumbent and candidates FIXED for the window, decision observations
d_i in [lo, hi] whose conditional means E[d_i | past] satisfy the component null for every i, the probability that
the window ACCEPTS a candidate violating any component null is <= alpha_window (Ville's inequality for each betting
e-process; intersection-union over components; Bonferroni over the window's candidates). Requires fresh units
(enforced by EvidenceWindow), i.e. units not used to construct the candidates, created after the candidates were
frozen, and never used by another acceptance window. Anything that only changes ORDER, ALLOCATION or the betting
fraction (e.g. a historical prior) cannot affect this guarantee.

NOT guaranteed: elimination / futility only stop spending; task-local (T1) selections are heuristic and always
labelled UNVERIFIED; evidence from other candidates or other incumbent versions is never pooled.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class BettingEProcess:
    """One-sided test of H0: E[x_i | past] <= m for x_i in [0, 1]. Wealth K_n = prod (1 + lambda_i (x_i - m)) with a
    PREDICTABLE lambda_i in [0, 0.9/m] (Kelly-type plug-in from past observations; any predictable choice is valid),
    so K_n is a nonnegative supermartingale under H0 and P(sup_n K_n >= 1/a) <= a (Ville)."""

    def __init__(self, m: float, lam_cap: float = 0.9):
        if not 0 < m < 1:
            raise ValueError("null mean must lie in (0, 1)")
        self.m, self.cap = float(m), lam_cap / m
        self.log_wealth, self.n, self._mean, self._M2, self._k = 0.0, 0, 0.5, 0.25, 1

    def lam(self) -> float:
        var = max(self._M2 / self._k, 1e-3)
        return min(max((self._mean - self.m) / var, 0.0), self.cap)

    def update(self, x: float) -> float:
        if not 0.0 <= x <= 1.0 + 1e-12:
            raise ValueError(f"observation {x} outside [0, 1]")
        self.log_wealth += math.log1p(self.lam() * (x - self.m))
        self.n += 1; self._k += 1; dlt = x - self._mean; self._mean += dlt / self._k; self._M2 += dlt * (x - self._mean)
        return self.wealth

    @property
    def wealth(self) -> float:
        return math.exp(min(self.log_wealth, 700.0))

    def state(self):
        return dict(m=self.m, cap=self.cap, log_wealth=self.log_wealth, n=self.n, mean=self._mean, M2=self._M2, k=self._k)

    @classmethod
    def from_state(cls, s):
        e = cls.__new__(cls); e.m, e.cap, e.log_wealth, e.n, e._mean, e._M2, e._k = s["m"], s["cap"], s["log_wealth"], s["n"], s["mean"], s["M2"], s["k"]
        return e


@dataclass(frozen=True)
class Component:
    """A paired-difference component d in [lo, hi] with null E d <= null (acceptance requires rejecting it).
    stream: which evidence stream supplies d ('decision', 'retention', 'anchor')."""
    name: str
    stream: str
    lo: float
    hi: float
    null: float

    def x(self, d: float) -> float:
        return (min(max(d, self.lo), self.hi) - self.lo) / (self.hi - self.lo)

    @property
    def m(self) -> float:
        return (self.null - self.lo) / (self.hi - self.lo)


def min_units_noninferiority(eps: float, alpha: float, K: int = 1, span: float = 2.0) -> int:
    """Hard lower bound on units for a betting non-inferiority test at margin eps (d in a range of width `span`),
    reached only if every observed difference is exactly 0: log(K/alpha) / log(1 + (eps/span)/m), m = 1/2 - eps/span."""
    m = 0.5 - eps / span
    return int(math.ceil(math.log(K / alpha) / math.log1p((eps / span) / m)))


class LifetimeAlpha:
    """FWER over a lifetime of acceptance windows: alpha_i = alpha_total * 6/(pi^2 i^2), so sum_i alpha_i <= alpha_total
    for an UNBOUNDED number of windows (union bound). Alpha is spent when a window OPENS, whatever its outcome."""

    def __init__(self, alpha_total: float = 0.05, spent: int = 0):
        self.alpha_total, self.i = alpha_total, spent

    def next_level(self) -> float:
        self.i += 1
        return self.alpha_total * 6.0 / (math.pi ** 2 * self.i ** 2)

    def spent_total(self) -> float:
        return sum(self.alpha_total * 6.0 / (math.pi ** 2 * j ** 2) for j in range(1, self.i + 1))


@dataclass
class WindowResult:
    status: str                      # open | accepted | futile | deferred | superseded
    accepted: str | None = None
    detail: dict = field(default_factory=dict)


class PSVWindow:
    """One formal acceptance window: incumbent and candidates fixed; components combined by intersection-union;
    Bonferroni over candidates. Futility (anytime-valid upper test on the primary component, own level alpha_futility)
    only removes candidates. The evidence itself is held by an EvidenceWindow (fresh-data isolation)."""

    def __init__(self, window_id: str, incumbent: str, candidates: list[str], components: list[Component], alpha: float,
                 n_max: dict, alpha_futility: float = 0.05, primary: str | None = None):
        if not candidates:
            raise ValueError("a window needs at least one candidate")
        self.id, self.incumbent, self.candidates = window_id, incumbent, list(candidates)
        self.components, self.alpha, self.n_max, self.af = list(components), float(alpha), dict(n_max), alpha_futility
        self.primary = primary or components[0].name
        K = len(candidates); self.threshold = K / self.alpha; self.fut_threshold = K / self.af
        self.e = {(c, comp.name): BettingEProcess(comp.m) for c in candidates for comp in components}
        pc = next(c for c in components if c.name == self.primary)
        self.fut = {c: BettingEProcess(1 - pc.m) for c in candidates}               # H0: E d >= null (upper side)
        self.alive = list(candidates); self.status = "open"; self.n = {s: 0 for s in {c.stream for c in components}}
        self.sums = {(c, comp.name): 0.0 for c in candidates for comp in components}

    def observe(self, stream: str, d_by_candidate: dict) -> WindowResult:
        """One paired unit of `stream`: d_by_candidate[c][component name] for every alive candidate."""
        if self.status != "open":
            raise RuntimeError(f"window {self.id} is {self.status}")
        self.n[stream] += 1
        for c in list(self.alive):
            for comp in self.components:
                if comp.stream != stream:
                    continue
                d = d_by_candidate[c][comp.name]
                self.e[(c, comp.name)].update(comp.x(d)); self.sums[(c, comp.name)] += d
                if comp.name == self.primary:
                    self.fut[c].update(1 - comp.x(d))
            if self.fut[c].wealth >= self.fut_threshold:
                self.alive.remove(c)
        return self.check()

    def passed(self, c):
        return {comp.name: self.e[(c, comp.name)].wealth >= self.threshold for comp in self.components}

    def check(self) -> WindowResult:
        ok = [c for c in self.alive if all(self.passed(c).values())]
        if ok:
            pc = self.primary
            best = max(ok, key=lambda c: self.sums[(c, pc)] / max(self.e[(c, pc)].n, 1))
            self.status = "accepted"; return WindowResult("accepted", best, self.summary())
        if not self.alive:
            self.status = "futile"; return WindowResult("futile", None, self.summary())
        if any(self.n.get(s, 0) >= n for s, n in self.n_max.items()):
            self.status = "deferred"; return WindowResult("deferred", None, self.summary())
        return WindowResult("open", None, self.summary())

    def supersede(self):
        self.status = "superseded"

    def summary(self):
        return {"window": self.id, "incumbent": self.incumbent, "alpha": self.alpha, "n": dict(self.n),
                "e_values": {f"{c}|{comp.name}": self.e[(c, comp.name)].wealth for c in self.candidates for comp in self.components},
                "means": {f"{c}|{comp.name}": self.sums[(c, comp.name)] / max(self.e[(c, comp.name)].n, 1) for c in self.candidates for comp in self.components},
                "alive": list(self.alive), "threshold": self.threshold}


def harm_monitor(margin: float = 0.02, lo: float = -1.0, hi: float = 1.0) -> tuple[BettingEProcess, Component]:
    """Probation monitor after a commit: tests H0: E(parent - new) <= margin on fresh anchor/retention units; rejecting
    it is anytime-valid evidence that the new head is WORSE than its parent by more than the margin -> rollback."""
    comp = Component("harm", "anchor", lo, hi, margin)
    return BettingEProcess(comp.m), comp


@dataclass
class Selection:
    """A task-local (T1) choice. Never statistically verified; the label travels with it."""
    index: int
    label: str = "UNVERIFIED task-local selection (semi-safe heuristic: measured 4-instance check, continuous-loss ranking)"
    verified: bool = False
