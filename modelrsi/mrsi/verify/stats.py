"""Anytime-valid tests for paired differences.

An e-process is a running score whose chance of EVER reaching 1/alpha is at most alpha when the null is true. So a
test may stop, pause or continue at any time without a correction, provided each new observation is fresh.

BettingE  null: every conditional mean E[d_t | past] <= m.  Powerful; for ONE frozen pair of systems.
AverageE  null: the AVERAGE of the conditional means so far <= m.  Still valid when the systems being compared
          change along the way; for claims about a sequence.
"""
import math


class BettingE:
    """Same rule as draftonrsi/srsi_persist/psv.py (checked in tests). d in [lo, hi]."""

    def __init__(self, null, lo=-1.0, hi=1.0, sign=1):
        """sign=+1 tests H0: mean <= null; sign=-1 tests H0: mean >= null."""
        if sign < 0:
            null, lo, hi = -null, -hi, -lo
        if not lo < null < hi:
            raise ValueError("null must lie inside the range")
        self.sign, self.lo, self.hi = sign, lo, hi
        self.m = (null - lo) / (hi - lo)
        self.cap = 0.9 / self.m
        self.log_e, self.peak, self.n = 0.0, 0.0, 0
        self.mean, self.M2, self.k = 0.5, 0.25, 1

    def update(self, d):
        x = (self.sign * d - self.lo) / (self.hi - self.lo)
        if not -1e-9 <= x <= 1 + 1e-9:
            raise ValueError(f"difference {d} outside its range")
        lam = min(max((self.mean - self.m) / max(self.M2 / self.k, 1e-3), 0.0), self.cap)
        self.log_e += math.log1p(lam * (x - self.m))
        self.peak = max(self.peak, self.log_e)
        self.n += 1
        self.k += 1
        dx = x - self.mean
        self.mean += dx / self.k
        self.M2 += dx * (x - self.mean)

    def rejects(self, alpha):
        return self.peak >= math.log(1 / alpha)


class AverageE:
    """Empirical-Bernstein e-process, averaged over a fixed grid of bets. For fixed lam in [0, 1), x in [0, 1] and any
    predictable guess g_t, exp(sum lam (x_t - mu_t) - psi(lam) (x_t - g_t)^2) with psi(lam) = -log(1-lam) - lam is a
    supermartingale (Howard et al. 2021). lam is constant, so only the SUM of the means enters: the null concerns
    their average, and the individual means may change arbitrarily."""
    GRID = (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95)

    def __init__(self, null, lo=-1.0, hi=1.0):
        self.lo, self.hi, self.m = lo, hi, (null - lo) / (hi - lo)
        self.S = self.V = 0.0
        self.sum, self.n, self.peak = 0.5, 0, 0.0

    def update(self, d):
        x = (d - self.lo) / (self.hi - self.lo)
        if not -1e-9 <= x <= 1 + 1e-9:
            raise ValueError(f"difference {d} outside its range")
        g = self.sum / (self.n + 1)
        self.S += x - self.m
        self.V += (x - g) ** 2
        self.sum += x
        self.n += 1
        t = [l * self.S - (-math.log1p(-l) - l) * self.V for l in self.GRID]
        top = max(t)
        self.log_e = top + math.log(sum(math.exp(a - top) for a in t) / len(t))
        self.peak = max(self.peak, self.log_e)

    def rejects(self, alpha):
        return self.peak >= math.log(1 / alpha)


def e_bh(log_e, q):
    """e-BH: indices of claims kept so that the expected share of false ones is at most q, whatever the dependence.
    Takes the e-process values at the time each test stopped (not their peaks)."""
    order = sorted(range(len(log_e)), key=lambda i: -log_e[i])
    K, keep = len(order), 0
    for r, i in enumerate(order, 1):
        if log_e[i] >= math.log(K / (q * r)):
            keep = r
    return sorted(order[:keep])


SUPPORTED, REFUTED, INCONCLUSIVE = "supported", "refuted", "inconclusive"


class Requirement:
    """One requirement on a paired difference, with three outcomes that are never merged:
      supported     strong evidence that the mean exceeds `null`
      refuted       strong evidence that the mean is below `refute_at`
      inconclusive  neither. This is absence of evidence, not a negative result."""

    def __init__(self, name, null, refute_at, alpha):
        self.name, self.null, self.refute_at, self.alpha = name, null, refute_at, alpha
        self.pro, self.con = BettingE(null), BettingE(refute_at, sign=-1)
        self.total = 0.0

    def update(self, d):
        self.pro.update(d)
        self.con.update(d)
        self.total += d

    @property
    def outcome(self):
        if self.pro.rejects(self.alpha):
            return SUPPORTED
        return REFUTED if self.con.rejects(self.alpha) else INCONCLUSIVE

    def summary(self):
        return {"outcome": self.outcome, "n": self.pro.n, "mean": self.total / max(self.pro.n, 1), "null": self.null,
                "refute_at": self.refute_at, "alpha": self.alpha, "log_e_for": self.pro.peak, "log_e_against": self.con.peak}
