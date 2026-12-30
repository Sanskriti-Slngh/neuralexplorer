"""Formal certification window for the cumulative recursive change (Amendment 2 section 5, Amendment 3 section 2).

Intersection-union of three one-sided betting e-processes (srsi_persist.psv.BettingEProcess), each at alpha = 0.05 / 3
(experiment-wide FWER 0.05 over at most three windows):
  superiority  H0: E d_imp <= 0.01    d_imp = clipS(g_cand) - clipS(g_inc), clipS = symmetric clip to [-0.75, 0.75]
  K16          H0: E d_k16 <= -0.02   d_k16 = clip05(r_inc) - clip05(r_cand), clip05 = per-task min(r, 0.5), r >= 0
  retention    same as K16 on retention residuals
Clipping is symmetric for differences and IDENTICAL for both members of a pair. The certified estimand is the CLIPPED
outcome; unclipped means and bootstrap intervals are always reported beside it, and no unclipped non-inferiority claim
is ever made from this window. Labels are produced only by label(); asking for a claim at the provisional margins
(0.005 / 0.01) or about unclipped non-inferiority raises.
"""
from __future__ import annotations

import math

import numpy as np

from srsi_persist.psv import BettingEProcess

ALPHA_WINDOW = 0.05 / 3
DELTA, EPS = 0.01, 0.02
GAIN_CLIP = 0.75
RES_CLIP = 0.5
N_MAX, FUTILITY_AT = 300, 150
PROVISIONAL_MARGINS = {"k16": 0.005, "retention": 0.01}


class CertificationClaimError(ValueError):
    pass


def clip_gain(g):
    return float(min(max(g, -GAIN_CLIP), GAIN_CLIP))


class Window:
    def __init__(self, alpha=ALPHA_WINDOW):
        self.alpha = alpha
        lo, hi = -2 * GAIN_CLIP, 2 * GAIN_CLIP
        self.sup = (BettingEProcess((DELTA - lo) / (hi - lo)), lo, hi)
        self.ni = {k: (BettingEProcess((-EPS + RES_CLIP) / (2 * RES_CLIP)), -RES_CLIP, RES_CLIP) for k in ("k16", "retention")}
        self.crossed = {"superiority": False, "k16": False, "retention": False}
        self.n, self.status, self.raw = 0, "open", []

    def observe(self, inc, cand):
        """inc / cand: imp3 outcome dicts of the SAME episode (common random numbers)."""
        if self.status != "open":
            return self.status
        d_sup = clip_gain(cand["aulc_gain"]) - clip_gain(inc["aulc_gain"])
        d_k = inc["k16_res_c05"] - cand["k16_res_c05"]; d_r = inc["ret_res_c05"] - cand["ret_res_c05"]
        self.raw.append({"d_sup_clipped": d_sup, "d_sup_unclipped": cand["aulc_gain"] - inc["aulc_gain"],
                         "d_k16_clipped": d_k, "d_k16_unclipped": inc["k16_res"] - cand["k16_res"],
                         "d_ret_clipped": d_r, "d_ret_unclipped": inc["ret_res"] - cand["ret_res"]})
        for name, (e, lo, hi), x in (("superiority", self.sup, d_sup), ("k16", self.ni["k16"], d_k), ("retention", self.ni["retention"], d_r)):
            if not self.crossed[name] and e.update((x - lo) / (hi - lo)) >= 1.0 / self.alpha:
                self.crossed[name] = True
        self.n += 1
        if all(self.crossed.values()):
            self.status = "certified"
        elif self.n >= FUTILITY_AT and self.sup[0].log_wealth <= 0 and not self.crossed["superiority"]:   # no net evidence
            self.status = "futility_stop"
        elif self.n >= N_MAX:
            self.status = "not_certified_nmax"
        return self.status

    def summary(self):
        R = self.raw
        def stat(k):
            x = np.array([r[k] for r in R]) if R else np.zeros(1)
            if len(x) < 2:
                return {"mean": float(x.mean()), "lo95": None, "hi95": None}
            rng = np.random.default_rng(0); bs = [rng.choice(x, len(x)).mean() for _ in range(5000)]
            return {"mean": float(x.mean()), "lo95": float(np.quantile(bs, 0.025)), "hi95": float(np.quantile(bs, 0.975))}
        return {"status": self.status, "n": self.n, "alpha": self.alpha, "crossed": dict(self.crossed),
                "log_wealth": {"superiority": self.sup[0].log_wealth, **{k: e.log_wealth for k, (e, _, _) in self.ni.items()}},
                "clipped_estimand": {k: stat(k) for k in ("d_sup_clipped", "d_k16_clipped", "d_ret_clipped")},
                "unclipped_reported_not_certified": {k: stat(k) for k in ("d_sup_unclipped", "d_k16_unclipped", "d_ret_unclipped")},
                "label": label(self)}


def label(window, margins=None, unclipped=False):
    """The only allowed wording of a certification result."""
    if unclipped:
        raise CertificationClaimError("the window certifies CLIPPED outcomes only; no unclipped non-inferiority claim")
    if margins is not None and (margins.get("k16") != EPS or margins.get("retention") != EPS):
        raise CertificationClaimError(f"certification margins are {EPS} (K16, retention); provisional margins {PROVISIONAL_MARGINS} were never tested formally")
    if window.status == "certified":
        return (f"certified: imp@3 AULC gain (symmetrically clipped at +/-{GAIN_CLIP}) exceeds {DELTA}, and K16 and retention "
                f"residuals (clipped at {RES_CLIP}) are non-inferior at margin {EPS}; alpha = {window.alpha:.6f} (0.05 / 3, "
                f"experiment-wide); clipped estimand only")
    return f"not certified ({window.status}, n = {window.n}); provisional / replicated results reported separately"


def run_window(pairs, alpha=ALPHA_WINDOW):
    """pairs: iterable of (inc_outcome, cand_outcome); stops at certification, futility or N_MAX."""
    w = Window(alpha)
    for inc, cand in pairs:
        if w.observe(inc, cand) != "open":
            break
    return w
