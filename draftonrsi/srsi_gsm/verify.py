"""Data roles, sealing, the independent system verifier, and the system version store (TASK10_DESIGN.md section 3.5).

SystemVerifier subclasses the 9D-9G FrozenVerifier: identical metric definitions, clipping, provisional rule and PSV
certification; only the curve is computed through system_adapt (bit-identical for the default system). Acceptance and
retention tasks live in Sealed containers readable only inside verifier_context(). SystemVersionStore subclasses
GenVersionStore: identical commit / reject / rollback semantics, payload = a whole System.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from srsi_gsm import system as SY
from srsi_meta import linear as L, selfmod as S

_VERIFIER = [False]


@contextlib.contextmanager
def verifier_context():
    prev = _VERIFIER[0]; _VERIFIER[0] = True
    try:
        yield
    finally:
        _VERIFIER[0] = prev


class Sealed:
    """Verifier-only data. Generator-side code (diagnosis, selector, editors, selection) cannot read it."""

    def __init__(self, obj, role):
        self._obj, self.role = obj, role

    def get(self):
        if not _VERIFIER[0]:
            raise PermissionError(f"'{self.role}' data is verifier-only")
        return self._obj

    def __len__(self):
        return len(self._obj)


def support_only(task):
    """What diagnosis may see of a task: its support set and identifiers (no evaluation or hidden data)."""
    return {"i": task["i"], "split": task["split"], "support": task["support"]}


def roles(ctx, seed, gen, sizes, prefix="t10"):
    """Disjoint fresh namespaces per generation. Generator side: construct, diag (support-only view of construct),
    experience, select. Verifier only: accept, retain (Sealed)."""
    from scripts import task9d as T9D
    smp = ctx.sampler; env = ctx.env
    mk = lambda role, n: [smp(env, (f"{prefix}_{role}", seed, gen), i) for i in range(n)]
    construct = mk("construct", sizes["construct"])
    return {"construct": construct, "diag": [support_only(t) for t in construct[:sizes["diag"]]],
            "experience": [support_only(t) for t in mk("experience", sizes["experience"])],
            "select": mk("select", sizes["select"]),
            "accept": Sealed(mk("accept", sizes["accept"]), "accept"),
            "retain": Sealed([T9D.orig_task(env, (f"{prefix}_retain", seed, gen), i) for i in range(sizes["retain"])], "retain")}


def generator_view(data):
    """The only data object passed to diagnosis / selector / editors."""
    return {k: data[k] for k in ("construct", "diag", "experience", "select")}


class SystemVerifier(S.FrozenVerifier):
    def curve_sys(self, ctx, system, tasks, memory=None, acct=None):
        out = []
        for t in tasks:
            row = {}
            for K in self.cfg.Ks:
                dW, _, _ = SY.system_adapt(ctx, system, t["support"], K, memory, acct)
                row[K] = min(max(L.edit_metrics(ctx.env, t, dW)["normalised_residual"], 0.0), self.cfg.clip_hi)
            out.append(row)
        return out

    def metrics_sys(self, ctx, system, tasks, memory=None, acct=None):
        return [{"aulc": self.aulc(c), "k8": c[8], "k16": c[16], "k1": c[1]} for c in self.curve_sys(ctx, system, tasks, memory, acct)]

    def retention_sys(self, ctx, system, tasks, memory=None):
        out = []
        for t in tasks:
            dW, _, _ = SY.system_adapt(ctx, system, t["support"], 8, memory)
            out.append(min(max(L.edit_metrics(ctx.env, t, dW)["normalised_residual"], 0.0), self.cfg.clip_hi))
        return out

    # ---------------------------------------------------------------- view C: compute-matched (Amendment 2 section 2)
    def calibrate_kappa(self, ctx, system, supports, memory=None, K=16):
        """Actual-compute view: mean FE actually spent per planned step, measured on SUPPORT data only (no labels)."""
        from srsi_gsm import compute as C
        tot, steps = 0.0, 0
        fe_before = SY.COST["by"].get(SY.COST["cat"], {}).get("fe", 0.0) if SY.COST["cat"] else 0.0
        for sup in supports[:4]:
            a = SY.new_acct(); SY.system_adapt(ctx, system, sup, K, memory, a); tot += C.realised_fe(a, system.cfg, sup["X"].shape[0]); steps += a["gen_steps"]
        if SY.COST["cat"]:
            SY.cost_add("calibration_fe", 0.0) if "calibration_fe" in SY.COST["by"][SY.COST["cat"]] else SY.COST["by"][SY.COST["cat"]].update(calibration_fe=0.0)
            SY.cost_add("calibration_fe", SY.COST["by"][SY.COST["cat"]]["fe"] - fe_before)
        return tot / max(1, steps)

    def _residual_at_budget(self, ctx, system, t, B, memory, spend=None, mode="reserved", kappa=None):
        from srsi_gsm import compute as C
        cfg = system.cfg; n = t["support"]["X"].shape[0]; c_max = C.step_cost_max(cfg, n)
        K = C.allocate_steps(B, c_max) if mode == "reserved" else C.plan_steps_actual(B, kappa, c_max)
        if K == 0:
            dW, spent = torch.zeros_like(ctx.env.W0), 0.0                # no step fits: the unadapted model
        else:
            acct = SY.new_acct()
            dW, _, acct = SY.system_adapt(ctx, system, t["support"], K, memory, acct, fe_budget=(B if mode == "actual" else None))
            spent = C.realised_fe(acct, cfg, n)
        C.check_budget(spent, B)                                         # raises on any overspend
        if spend is not None:
            spend.append({"B": B, "K": K, "fe": spent})
        return min(max(L.edit_metrics(ctx.env, t, dW)["normalised_residual"], 0.0), self.cfg.clip_hi)

    def curve_fe(self, ctx, system, tasks, memory=None, spend=None, mode="reserved", kappa=None):
        from srsi_gsm import compute as C
        if mode == "actual" and kappa is None:
            kappa = self.calibrate_kappa(ctx, system, [t["support"] for t in tasks], memory)
        return [{B: self._residual_at_budget(ctx, system, t, B, memory, spend, mode, kappa) for B in C.BUDGETS} for t in tasks]

    def aulc_fe(self, c):
        from srsi_gsm import compute as C
        xs = np.log2(C.BUDGETS); ys = [c[b] for b in C.BUDGETS]
        return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))

    def metrics_fe(self, ctx, system, tasks, memory=None, spend=None, mode="reserved", kappa=None):
        return [{"aulc": self.aulc_fe(c), "k8": c[24], "k16": c[48], "k1": c[3]} for c in self.curve_fe(ctx, system, tasks, memory, spend, mode, kappa)]

    def retention_fe(self, ctx, system, tasks, memory=None, mode="reserved", kappa=None):
        if mode == "actual" and kappa is None:
            kappa = self.calibrate_kappa(ctx, system, [t["support"] for t in tasks], memory)
        return [self._residual_at_budget(ctx, system, t, 24, memory, None, mode, kappa) for t in tasks]

    def metrics_view(self, view, ctx, system, tasks, memory=None):
        """Q: equal generator steps. C: compute-matched, steps RESERVED at worst-case cost. Ca: compute-matched, ACTUAL
        compute (horizon from support-only calibration, hard in-loop budget). All never exceed their budget."""
        if view == "C":
            return self.metrics_fe(ctx, system, tasks, memory)
        if view == "Ca":
            return self.metrics_fe(ctx, system, tasks, memory, mode="actual")
        return self.metrics_sys(ctx, system, tasks, memory)

    def retention_view(self, view, ctx, system, tasks, memory=None):
        if view == "C":
            return self.retention_fe(ctx, system, tasks, memory)
        if view == "Ca":
            return self.retention_fe(ctx, system, tasks, memory, mode="actual")
        return self.retention_sys(ctx, system, tasks, memory)

    def decide(self, ctx, incumbent, candidate, accept, retain, experience, certify_window=None, view="Q"):
        """Independent decision on SEALED acceptance / retention data. Each system is evaluated with the memory its own
        mechanism builds from the same experience set. Returns the provisional decision (+ optional PSV certification)."""
        with verifier_context():
            A, R = accept.get(), retain.get()
            mi, mc = SY.build_memory(ctx, incumbent, experience), SY.build_memory(ctx, candidate, experience)
            m_inc, m_cand = self.metrics_view(view, ctx, incumbent, A, mi), self.metrics_view(view, ctx, candidate, A, mc)
            r_inc, r_cand = self.retention_view(view, ctx, incumbent, R, mi), self.retention_view(view, ctx, candidate, R, mc)
            dec = self.provisional(m_inc, m_cand, r_inc, r_cand)
            if certify_window is not None:
                wid, alpha = certify_window
                dec["certification"] = self.certify(wid, incumbent.hash()[:12], candidate.hash()[:12], alpha, m_inc, m_cand, r_inc, r_cand)
        return dec


def mean_gain(m_inc, m_cand, key="aulc"):
    return float(np.mean([a[key] - b[key] for a, b in zip(m_inc, m_cand)]))


class SystemVersionStore(S.GenVersionStore):
    """GenVersionStore semantics (committed / provisional / rejected / rolled_back; commit needs the verifier's decision
    naming the version) with a whole System as payload, sha256-guarded by System.hash()."""

    def __init__(self, system0, root=None):
        self.root = Path(root) if root else None
        vid = "S0"; self.versions = {vid: {"parent": None, "status": "committed", "hash": system0.hash(), "gen": 0, "meta": {}}}
        self._sys = {vid: system0}; self.head = vid

    def system(self, vid):
        s = self._sys[vid]
        assert s.hash() == self.versions[vid]["hash"], f"hash mismatch for {vid}"
        return s

    def theta(self, vid):
        return [t.clone() for t in self.system(vid).theta]

    def propose(self, system, gen, meta=None):
        h = system.hash(); vid = f"v{gen}_{h[:12]}"
        self.versions[vid] = {"parent": self.head, "status": "provisional", "hash": h, "gen": gen, "meta": meta or {}}
        self._sys[vid] = system
        return vid

    def rollback(self, reason):
        if self.head == "S0":
            raise ValueError("cannot roll back the root")
        v = self.versions[self.head]; v.update(status="rolled_back", reason=reason); self.head = v["parent"]

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for vid, s in self._sys.items():
            p = self.root / f"{vid}.pt"
            if not p.exists():
                torch.save({"config": list(s.config), "theta": [t.cpu() for t in s.theta]}, p)
        tmp = self.root / "index.json.tmp"; tmp.write_text(json.dumps({"versions": self.versions, "head": self.head}, indent=1, default=str))
        os.replace(tmp, self.root / "index.json")

    @classmethod
    def load(cls, root):
        root = Path(root); idx = json.loads((root / "index.json").read_text())
        s = cls.__new__(cls); s.root, s.versions, s.head = root, idx["versions"], idx["head"]; s._sys = {}
        for vid in s.versions:
            d = torch.load(root / f"{vid}.pt", weights_only=False)
            s._sys[vid] = SY.System(tuple((p, v) for p, v in d["config"]), tuple(d["theta"]))
            s.system(vid)
        return s
