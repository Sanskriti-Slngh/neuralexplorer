"""Versioned persistent reasoning weights (Task 8 §3): S0 + an ordered ledger of low-rank edits.

States (exactly three categories):
  committed     the incumbent chain; `head` is the current committed incumbent (all earlier committed versions remain
                in the history and are valid rollback targets)
  provisional   an experimental child of the CURRENT head that accumulates evidence; never described as verified;
                it may be used (shadow or experimental deployment) across experiences
  rejected / rolled_back
                rejected: a provisional that failed (reason: futility, constraint, deferred_insufficient_evidence,
                incumbent_changed, ...); rolled_back: a version that was committed and then reverted
W_v = W_0 + sum_{e in chain(v)} B_e A_e is rebuilt in float64 from S0 (never modified) and cast once, so the live
weights are bit-identical to the ledger; every version stores the sha256 of its weights.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

import torch

STATUSES = ("committed", "provisional", "rejected", "rolled_back")


def low_rank(dense: list, rank: int):
    """Best rank-r factors (A [r, in], B [out, r]) of each dense matrix (truncated SVD, float64)."""
    A, B = [], []
    for D in dense:
        U, S, Vh = torch.linalg.svd(D.detach().cpu().double(), full_matrices=False)
        r = min(rank, len(S))
        B.append((U[:, :r] * S[:r].sqrt()).float()); A.append((S[:r].sqrt()[:, None] * Vh[:r]).float())
    return A, B


class VersionStore:
    def __init__(self, model, space, root: str | Path, d_max: float = 0.30):
        self.model, self.space, self.root = model, space, Path(root)
        self.root.mkdir(parents=True, exist_ok=True); (self.root / "entries").mkdir(exist_ok=True)
        self.W0 = [m.base.weight.detach().cpu().double().clone() for _, m in space.mods]
        self.w0norm = [float(w.norm()) for w in self.W0]
        self.d_max = d_max
        self.versions = {"S0": {"vid": "S0", "parent": None, "entry": None, "status": "committed", "reason": "base", "step": 0,
                                "hash": None, "meta": {}}}
        self.head = "S0"; self._entries = {}; self.live = None
        self.materialise("S0"); self.versions["S0"]["hash"] = self.weight_hash()

    # ------------------------------------------------------------ weights
    def chain(self, vid):
        out = []
        while vid is not None:
            v = self.versions[vid]
            if v["entry"] is not None:
                out.append(v["entry"])
            vid = v["parent"]
        return out[::-1]

    def entry(self, eid):
        if eid not in self._entries:
            self._entries[eid] = torch.load(self.root / "entries" / f"{eid}.pt", weights_only=False)
        return self._entries[eid]

    def dense_delta(self, vid):
        D = [torch.zeros_like(w) for w in self.W0]
        for eid in self.chain(vid):
            e = self.entry(eid)
            for l, (A, B) in enumerate(zip(e["A"], e["B"])):
                D[l] += B.double() @ A.double()
        return D

    def materialise(self, vid):
        D = self.dense_delta(vid)
        with torch.no_grad():
            for (_, m), w0, d in zip(self.space.mods, self.W0, D):
                m.base.weight.copy_((w0 + d).to(m.base.weight.dtype).to(m.base.weight.device))
        self.live = vid
        self.refresh_norms()
        h = self.versions[vid].get("hash")
        if h is not None and h != self.weight_hash():
            raise RuntimeError(f"weight hash mismatch for {vid}")

    def refresh_norms(self):
        """Per-step trust regions and features use the CURRENT weights' norms (Task 8 B1); S0 norms kept separately."""
        self.space.wnorm = [float(m.base.weight.detach().norm()) for _, m in self.space.mods]
        self.space.wnorm0 = list(self.w0norm)

    def weight_hash(self):
        h = hashlib.sha256()
        for _, m in self.space.mods:
            h.update(m.base.weight.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    @contextlib.contextmanager
    def session(self, vid):
        """Materialise vid; assert its hash before and after the block (no silent mutation)."""
        if self.live != vid:
            self.materialise(vid)
        h0 = self.versions[vid]["hash"]
        if self.weight_hash() != h0:
            raise RuntimeError(f"{vid}: live weights differ from the ledger before the session")
        yield
        if self.weight_hash() != h0:
            raise RuntimeError(f"{vid}: live weights were mutated during the session")

    def drift(self, vid):
        D = self.dense_delta(vid)
        per = [float(d.norm()) / n for d, n in zip(D, self.w0norm)]
        return {"mean": sum(per) / len(per), "per_matrix": per}

    # ------------------------------------------------------------ state transitions
    def propose(self, A, B, step, meta=None, parent=None) -> str:
        parent = parent or self.head
        if parent != self.head:
            raise RuntimeError("provisional versions must be children of the current committed head")
        h = hashlib.sha256((parent + "|" + str(step) + "|" + json.dumps(meta or {}, sort_keys=True, default=str)).encode())
        for t in A + B:
            h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
        eid = h.hexdigest()[:16]; vid = "v" + eid
        torch.save({"A": [a.detach().float().cpu() for a in A], "B": [b.detach().float().cpu() for b in B]}, self.root / "entries" / f"{eid}.pt")
        self.versions[vid] = {"vid": vid, "parent": parent, "entry": eid, "status": "provisional", "reason": "", "step": step,
                              "hash": None, "meta": meta or {}}
        prev = self.live; self.materialise(vid); self.versions[vid]["hash"] = self.weight_hash()
        self.versions[vid]["drift"] = self.drift(vid)["mean"]
        if self.versions[vid]["drift"] > self.d_max:
            self.reject(vid, "constraint: drift > D_max", step)
        self.materialise(prev)
        return vid

    def commit(self, vid, decision: dict, step: int):
        v = self.versions[vid]
        if v["status"] != "provisional" or v["parent"] != self.head:
            raise RuntimeError(f"only a provisional child of the head can be committed ({vid}: {v['status']})")
        if not (decision.get("status") == "accepted" and decision.get("accepted") == vid and decision.get("incumbent") == self.head):
            raise RuntimeError("commit requires an accepted PSV decision binding (incumbent=head, candidate=vid)")
        old = self.head
        v.update(status="committed", reason="PSV accepted", commit_step=step, decision=decision); self.head = vid
        for o in self.versions.values():                       # stale provisionals: evidence cannot be pooled
            if o["status"] == "provisional" and o["parent"] == old:
                o.update(status="rejected", reason="incumbent_changed", end_step=step)
        self.materialise(vid)

    def reject(self, vid, reason, step):
        v = self.versions[vid]
        if v["status"] != "provisional":
            raise RuntimeError(f"only provisional versions can be rejected ({vid}: {v['status']})")
        v.update(status="rejected", reason=reason, end_step=step)

    def rollback(self, reason, step):
        """Revert the head to its parent committed version (exact rebuild)."""
        cur = self.versions[self.head]
        if cur["parent"] is None:
            raise RuntimeError("cannot roll back S0")
        cur.update(status="rolled_back", reason=reason, end_step=step)
        for o in self.versions.values():
            if o["status"] == "provisional" and o["parent"] == self.head:
                o.update(status="rejected", reason="incumbent_rolled_back", end_step=step)
        self.head = cur["parent"]; self.materialise(self.head)

    def counts(self):
        out = {s: 0 for s in STATUSES}
        for v in self.versions.values():
            out[v["status"]] += 1
        return out

    # ------------------------------------------------------------ persistence (atomic)
    def save(self):
        tmp = self.root / "index.json.tmp"
        tmp.write_text(json.dumps({"versions": self.versions, "head": self.head, "d_max": self.d_max}, default=str))
        os.replace(tmp, self.root / "index.json")

    @classmethod
    def load(cls, model, space, root):
        """Rebuild from a saved index. The caller's model must hold S0 weights (verified by the S0 hash)."""
        st = cls(model, space, root)
        idx = json.loads((Path(root) / "index.json").read_text())
        if idx["versions"]["S0"]["hash"] != st.versions["S0"]["hash"]:
            raise RuntimeError("the model passed to load() does not hold S0")
        st.versions, st.head, st.d_max = idx["versions"], idx["head"], idx["d_max"]
        st.materialise(st.head)
        return st
