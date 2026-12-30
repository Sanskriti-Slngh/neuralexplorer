"""Adaptive trust region (Task 7V §8): a modification-SIZE controller, separate from acceptance (heuristic; safety
comes from PSV). Per layer group g, tau_g in [tau_min, tau_cap]; the cap (0.1, ProtectedCore) is never exceeded.
Sizes are relative to the CURRENT weights' norms (VersionStore.refresh_norms)."""
from __future__ import annotations

import torch

GROUPS = {"attn": ("qkv", "proj"), "mlp": ("ff1", "ff2")}


def group_of(name: str) -> str:
    return next(g for g, keys in GROUPS.items() if any(name.endswith(k) for k in keys))


class TrustRegion:
    def __init__(self, names, tau0=0.05, tau_min=0.01, tau_cap=0.10, shrink=0.5, grow=1.5):
        if not tau_min <= tau0 <= tau_cap:
            raise ValueError("tau0 outside [tau_min, tau_cap]")
        self.names = list(names); self.tau = {g: tau0 for g in GROUPS}
        self.tau_min, self.tau_cap, self.shrink_f, self.grow_f = tau_min, tau_cap, shrink, grow
        self.history = []

    def per_matrix(self):
        return [self.tau[group_of(n)] for n in self.names]

    def scale(self, dense, wnorm, s=1.0):
        """Trust-region PROJECTION then size factor: D_l <- s * D_l * min(1, tau_g ||W_l|| / ||D_l||) with ||W_l|| the
        CURRENT norms; s <= 1, so ||D_l|| <= s tau_g ||W_l|| <= tau_cap ||W_l||; directions are preserved."""
        if not 0 < s <= 1.0:
            raise ValueError("scale factor must lie in (0, 1]: above 1 would exceed the trust region")
        out = []
        for D, w, t in zip(dense, wnorm, self.per_matrix()):
            n = float(D.norm())
            out.append(D * (s * min(1.0, t * w / n)) if n > 0 else D)
        return out

    def update(self, event: str, rho: float | None = None, step: int = 0):
        """event: 'accepted' (with rho = realised / estimated gain), 'rollback', 'futile', 'deferred'."""
        for g in self.tau:
            if event == "rollback" or event == "futile" or (event == "accepted" and rho is not None and rho < 0.25):
                self.tau[g] = max(self.tau_min, self.tau[g] * self.shrink_f)
            elif event == "accepted" and rho is not None and rho > 0.75:
                self.tau[g] = min(self.tau_cap, self.tau[g] * self.grow_f)
        self.history.append({"step": step, "event": event, "rho": rho, "tau": dict(self.tau)})

    def state(self):
        return {"tau": dict(self.tau), "history": list(self.history)}

    def load(self, s):
        self.tau = dict(s["tau"]); self.history = list(s["history"])
