"""Persistent-edit ledger for TRM-lite: srsi_persist.versioning.VersionStore over the 9 editable matrices (8 trunk + phi0).

W_v = W_0 + sum B A is rebuilt in float64 and every version stores the sha256 of its weights, so commit, reject and rollback are
exact. Edits are proposed as children of the committed head. Provisional versions can be deployed (materialised) during
probation, while the head stays committed.
"""
from __future__ import annotations

from srsi_persist.versioning import VersionStore


class Space:
    def __init__(self, model):
        self.mods = model.editable()
        self.wnorm = [float(m.base.weight.detach().norm()) for _, m in self.mods]
        self.wnorm0 = list(self.wnorm)


class LedgerStore(VersionStore):
    """VersionStore whose drift tolerates a zero-norm initial matrix (phi0 starts at exactly zero, as in TRM):
    a zero-norm matrix's drift is its absolute edit norm. The reused srsi_persist code is unchanged."""

    def drift(self, vid):
        D = self.dense_delta(vid)
        per = [float(d.norm()) / (n if n > 0 else 1.0) for d, n in zip(D, self.w0norm)]
        return {"mean": sum(per) / len(per), "per_matrix": per}


def make_ledger(model, root, d_max=0.30):
    return LedgerStore(model, Space(model), root, d_max=d_max)


def accept_binding(ledger, vid):
    """The decision dict VersionStore.commit requires (incumbent = head, candidate = vid)."""
    return {"status": "accepted", "accepted": vid, "incumbent": ledger.head}
