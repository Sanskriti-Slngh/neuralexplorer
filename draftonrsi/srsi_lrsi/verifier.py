"""Rule-based verifier (role V) and head evaluator (role E) (design §3.3, §4; S0 plan §3.2).

Only these classes hold vault capabilities, so only they can read a reserved demonstration h(sigma). They use it solely as a
held-out target:
- adapt the fast state on LearnerTask.demos, where h is excluded;
- score h.
They return only scalars and decisions to the stream runner.

In-process (S0/S1): the role checks below are enforced by construction, not by a sandbox. From S2 on, these services move to a
separate process that receives candidate snapshots and returns only approved discrete decisions
(reports/LOOPED_RSI_VERIFIER_SERVICE_DESIGN.md).

Every scored task is role-checked:
- the verifier scores only role-V tasks other than the proposer;
- the head evaluator scores only role-E tasks.
Each evidence unit is logged as (purpose, uid, role).

Alignment probes (R1, M1): for every paired comparison the test predictions of BOTH versions are sent to the evaluator as
checkpoint receipts. The true gain is joined after close, in the analysis only.
"""
from __future__ import annotations

import numpy as np
import torch

from srsi_lrsi import fast_state as FS
from srsi_lrsi.fast_state import _batch, adapt, ds_loss, seed_of


class _Scorer:
    role = None

    def __init__(self, model, ledger, vault, cap, port, cfg, device):
        assert cap.role == self.role
        self.model, self.ledger, self.vault, self._cap, self.port, self.cfg, self.device = model, ledger, vault, cap, port, cfg, device
        self.evidence = []

    def _check(self, task, proposer=None):
        if self.vault.role(task.uid) != self.role:
            raise PermissionError(f"{type(self).__name__} may only use role-{self.role} tasks ({task.uid} is {self.vault.role(task.uid)})")
        if proposer is not None and task.uid == proposer:
            raise PermissionError("a proposal's own task is proposal data, never evidence")

    def score(self, task, vid, purpose, probe_tag=None):
        """Held-out-demonstration score of `task` under ledger version vid: (loss, exact)."""
        self.ledger.materialise(vid)
        pair = self.vault.open(self._cap, task.uid, purpose)
        seed = seed_of("heldout", task.uid)
        e, _ = adapt(self.model, task.demos, K=self.cfg["K"], batch=self.cfg["batch"], seed=seed, device=self.device)
        x, y = _batch(self.model, [pair], self.device)
        with torch.no_grad():
            loss, recs = ds_loss(self.model, e, x, y)
            pred = FS.decode_grid(recs[-1].logits.argmax(-1)[0].cpu().numpy(), self.model.c.side)
        exact = pred is not None and pred.shape == pair[1].shape and np.array_equal(pred, pair[1])
        if probe_tag is not None and self.port is not None:                # M1: test predictions of this version (no h involved)
            att = FS.solve(self.model, e, task.test_inputs, n_aug=self.cfg["n_aug"], seed=seed, device=self.device)
            self.port.checkpoint(probe_tag, task.uid, att)
        self.evidence.append((purpose, task.uid, self.role))
        return float(loss), bool(exact)

    def paired(self, task, base_vid, cand_vid, purpose, tag):
        lb, eb = self.score(task, base_vid, purpose, f"M1|{tag}|base")
        lc, ec = self.score(task, cand_vid, purpose, f"M1|{tag}|cand")
        return {"uid": task.uid, "loss_base": lb, "loss_cand": lc, "gain": lb - lc, "exact_base": eb, "exact_cand": ec}


class Verifier(_Scorer):
    """V1: buffer of past V tasks (paired, with vs without the candidate). V2: probation on the next k V tasks."""
    role = "V"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.buffer = []                     # LearnerTasks of past role-V tasks (most recent last)

    def add(self, task):
        self._check(task)
        self.buffer = (self.buffer + [task])[-self.cfg["buffer"]:]

    def v1(self, cand_vid, proposer_uid, tag):
        tasks = [t for t in self.buffer if t.uid != proposer_uid]
        if not tasks:
            return {"decision": "reject", "reason": "no V evidence yet", "units": []}
        units = []
        for t in tasks:
            self._check(t, proposer_uid)
            units.append(self.paired(t, self.ledger.head, cand_vid, f"V1:{tag}", f"{tag}|V1"))
        gains = [u["gain"] for u in units]
        lost = sum(u["exact_base"] and not u["exact_cand"] for u in units)
        ok = min(gains) >= -self.cfg["delta_r"] and float(np.mean(gains)) > 0 and lost == 0
        return {"decision": "provisional" if ok else "reject", "mean_gain": float(np.mean(gains)), "min_gain": min(gains),
                "exact_lost": lost, "reason": "" if ok else "V1 retention/gain rule", "units": units}

    def v2(self, task, prov_vid, proposer_uid, tag):
        self._check(task, proposer_uid)
        return self.paired(task, self.ledger.head, prov_vid, f"V2:{tag}", f"{tag}|V2")


class HeadEvaluator(_Scorer):
    """Role-E evidence: the paired gain of the head's latest proposal on E tasks, and the J_dep cotangent for its update."""
    role = "E"

    def evaluate(self, task, prop_vid, tag):
        self._check(task)
        return self.paired(task, self.ledger.head, prop_vid, f"E:{tag}", f"{tag}|E")

    def cotangent(self, task, prop_vid):
        """dL^hd/dW for each editable matrix at the proposal's weights (first order; the e-adaptation is not differentiated)."""
        self._check(task)
        self.ledger.materialise(prop_vid)
        pair = self.vault.open(self._cap, task.uid, "E:cotangent")
        e, _ = adapt(self.model, task.demos, K=self.cfg["K"], batch=self.cfg["batch"], seed=seed_of("heldout", task.uid), device=self.device)
        x, y = _batch(self.model, [pair], self.device)
        mats = self.model.editable()
        W = [m.base.weight for _, m in mats[:-1]]
        req = [w.requires_grad for w in W]
        for w in W:
            w.requires_grad_(True)
        e = e.clone().requires_grad_(True)
        try:
            loss, _ = ds_loss(self.model, e, x, y)
            g = torch.autograd.grad(loss, W + [e])
        finally:
            for w, r in zip(W, req):
                w.requires_grad_(r)
        self.evidence.append(("E:cotangent", task.uid, self.role))
        return [t.detach() for t in g]
