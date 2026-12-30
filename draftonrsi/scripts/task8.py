"""Task 8 overnight: persistent self-improvement lifetimes on flood fill (integration environment, not an optimisation
target). Generator FROZEN (7SF H1 + decoders); recursion OFF. Budgets (hard, automatic): 6 h elapsed from
runs8/START_EPOCH, 4 GPU-h (runs8/gpu_ledger.json), 60 CPU-min (runs8/cpu_ledger.json; CPU-only stages). AC power.

Arms on MATCHED experience streams (same experiences, same order; prequential: each experience's queries are
answered BEFORE anything is learned from it):
  S0        frozen S0
  C1        fixed C1 (S0 + C1, no adaptation)
  EPI       episodic generator: task-local edit from the support at S0, reset after every experience
  CONV      persistent conventional: K=4 dense-Adam steps (7-PoC lr 1e-3) on the support at the CURRENT weights,
            projected to tau = 0.1 of the current norms, used for the queries, then kept (ungated)
  GENU      persistent generator, UNGATED (diagnostic ablation): task-local edit at the current weights, kept
  PSV       persistent generator with PSV: the committed head + task-local edit (UNVERIFIED) answers the queries;
            task-local edits are buffered and consolidated into PROVISIONAL candidates (rank 8, trust-region sized,
            scales 1 and 0.5), which are formally tested by PSV on FRESH i.i.d. decision / retention / anchor streams
            with incumbent and candidates fixed per window; accepted -> committed (+ probation with rollback)
PSV components (intersection-union; Bonferroni over the window's 2 candidates; alpha_i = 0.05 * 6/(pi^2 i^2)):
  net_compute   d = exit_loops(incumbent) - exit_loops(candidate) in [-6, 6], null <= delta_C (verification cost
                amortised over a stated horizon of 1e6 queries)
  correctness   d = correct(candidate) - correct(incumbent) at the exit loop, null <= -0.02
  retention     same on the base-distribution retention stream, null <= -0.02
  anchor        d = correct(candidate) - correct(S0) on a separate base-distribution anchor stream, null <= -0.02
"""
import argparse
import gc
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7hb as HB  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from scripts import task7s as S7  # noqa: E402
from scripts import task7sf as SF  # noqa: E402
from srsi_env import flood_families as FF  # noqa: E402
from srsi_meta import speculative as SP  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402
from srsi_persist import flood as FL  # noqa: E402
from srsi_persist.compute import ComputeLedger  # noqa: E402
from srsi_persist.core import ProtectedCore  # noqa: E402
from srsi_persist.evidence import EvidenceRecord, EvidenceRegistry  # noqa: E402
from srsi_persist.psv import BettingEProcess, Component, LifetimeAlpha, PSVWindow, harm_monitor  # noqa: E402
from srsi_persist.trust import TrustRegion  # noqa: E402
from srsi_persist.versioning import VersionStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs8"
GPU_CAP, CPU_CAP, ELAPSED_CAP = 4 * 3600, 3600, 6 * 3600
CORE = ProtectedCore()
P = {"n_q": 16, "V": 6, "R": 12, "A": 12, "B": 16, "rank": 8, "tau_task": 0.1, "n_max_decision": 900, "horizon_queries": 1e6,
     "probation": 60, "eval_every": 50, "ckpt_every": 100, "exp_offset": 600_000, "unit_offset": 700_000, "conv_lr": 1e-3, "conv_K": 4}
F = {"loop": 0.0630e9, "support_inst": 46.66e9 / 12, "trunk": 12.65e9, "decode7": 0.138e9}   # 7SF FlopCounter profile
FAMS = FF.TRAIN_FAMILIES


def elapsed():
    return time.time() - float((OUT / "START_EPOCH").read_text())


def power_ok():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in b, b.strip().splitlines()[0] if b.strip() else ""


def mem_free_pct():
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[-1].split(":")[-1].strip().rstrip("%"))
    except Exception:
        return -1


# ---------------------------------------------------------------- matched streams (index-deterministic)
def order_map(order, L):
    per = L // 4
    if order == "blocked":
        return [(FAMS[t // per], t % per) for t in range(per * 4)]
    return [(FAMS[t % 4], t // 4) for t in range(per * 4)]


def experience(seed, fam, j, ex):
    ep = FF.train_episode(fam, P["exp_offset"] + seed * 50_000 + j, 16, P["n_q"], ex)
    return {"id": f"exp/{seed}/{fam}/{j}", "family": fam, "support": ep.support, "queries": ep.query}


def decision_units(seed, t, ex):
    out = []
    for i in range(P["V"]):
        r = FF.rng("8dec", seed, t, i); fam = FAMS[int(r.integers(4))]
        ep = FF.make_episode(("8dec", seed, t, i), fam, 1, 0, exclude=ex)
        out.append((f"dec/{seed}/{t}/{i}", ep.support[0]))
    return out


def base_units(tag, seed, t, n, ex):
    r = FF.rng("8" + tag, seed, t)
    return [(f"{tag}/{seed}/{t}/{i}", FF.base_instance(r, i % 5, exclude=ex)[:2]) for i in range(n)]


def report_sets(seed, ex):
    """Fixed fresh evaluation set (persistent-state quality; 8 instances from each of 24 fresh episodes) and fixed
    retention suite (128 base-distribution instances). Never used by any learner decision."""
    ev = []
    for f in FAMS:
        for j in range(6):
            ev += FF.train_episode(f, 900_000 + seed * 1000 + j, 1, 8, ex).query
    r = FF.rng("8report_ret", seed)
    return ev, [FF.base_instance(r, i % 5, exclude=ex)[:2] for i in range(128)]


# ---------------------------------------------------------------- shared helpers
def qmetrics(o):
    return {"exit": float(o["exit"].mean()), "correct": float(o["correct"].mean()), "acc8": float(o["exact"][:, -1].mean()),
            "W": float(o["W"].mean()), "acc_by_loop": o["exact"].mean(0).round(4).tolist()}


class Gen:
    def __init__(self, d):
        self.d = d; _, sp, self.H, self.hyp = SF.setup(d, ROOT / "runs7sf/ckpt/hyp_final.pt")
        for p in self.hyp.parameters():
            p.requires_grad_(False)                                   # frozen generator


def new_model(d):
    m, sp = HB.base(d); return m, sp


def charge_t1(led, n_cands=8, n_check=4):
    led.charge("adaptation", 12 * F["support_inst"] + F["trunk"] + F["decode7"] + n_cands * n_check * 8 * F["loop"])


# ---------------------------------------------------------------- arms
class ArmS0:
    name = "S0"

    def __init__(self, d, gen, c1):
        self.d = d; self.m, self.sp = new_model(d); self.st = None; self.led = ComputeLedger()

    def deploy(self, e, t):
        o = FL.outcomes(self.m, self.sp, self.st, e["queries"], self.d); self.led.charge("inference", o["exit"].sum() * F["loop"])
        return qmetrics(o)

    def learn(self, e, t):
        pass

    def persistent_eval(self, ev, ret):
        return qmetrics(FL.outcomes(self.m, self.sp, self.st, ev, self.d)), qmetrics(FL.outcomes(self.m, self.sp, self.st, ret, self.d))

    def drift(self):
        return 0.0

    def state(self):
        return {"led": self.led.state()}

    def load(self, s):
        self.led.load(s["led"])


class ArmC1(ArmS0):
    name = "C1"

    def __init__(self, d, gen, c1):
        super().__init__(d, gen, c1); self.st = c1

    def drift(self):
        return float(np.mean([float(x.norm()) / w for x, w in zip(self.sp.dense(self.st), self.sp.wnorm)]))


class ArmEPI(ArmS0):
    name = "EPI"

    def __init__(self, d, gen, c1):
        super().__init__(d, gen, c1); self.gen = gen; self.unverified = 0

    def deploy(self, e, t):
        cands, _ = FL.propose(self.m, self.sp, self.gen.H, self.gen.hyp, e["support"][:12], self.d, P["tau_task"])
        sel, _ = FL.task_local_select(self.m, self.sp, cands, e["support"][12:16], self.d); charge_t1(self.led)
        self.unverified += int(sel.index != 0)
        o = FL.outcomes(self.m, self.sp, cands[sel.index], e["queries"], self.d); self.led.charge("inference", o["exit"].sum() * F["loop"])
        r = qmetrics(o); r["t1_index"] = sel.index; return r


class ArmPersistDense(ArmS0):
    """Shared by CONV and GENU: persistent live weights, ungated."""

    def __init__(self, d, gen, c1):
        super().__init__(d, gen, c1); self.gen = gen
        self.W0 = [m.base.weight.detach().cpu().double().clone() for _, m in self.sp.mods]; self.w0n = [float(w.norm()) for w in self.W0]
        self.pending = None

    def refresh(self):
        self.sp.wnorm = [float(m.base.weight.detach().norm()) for _, m in self.sp.mods]

    def deploy(self, e, t):
        self.refresh(); st, k = self.edit(e)
        o = FL.outcomes(self.m, self.sp, st, e["queries"], self.d); self.led.charge("inference", o["exit"].sum() * F["loop"])
        self.pending = st; r = qmetrics(o); r["edit_index"] = k; return r

    def learn(self, e, t):
        if self.pending is not None:
            with torch.no_grad():
                for (_, m), D in zip(self.sp.mods, self.sp.dense(self.pending)):
                    m.base.weight.add_(D.to(m.base.weight.dtype))
        self.pending = None

    def drift(self):
        return float(np.mean([float((m.base.weight.detach().cpu().double() - w0).norm()) / n for (_, m), w0, n in zip(self.sp.mods, self.W0, self.w0n)]))

    def state(self):
        return {"led": self.led.state(), "W": [m.base.weight.detach().cpu().clone() for _, m in self.sp.mods]}

    def load(self, s):
        self.led.load(s["led"])
        with torch.no_grad():
            for (_, m), w in zip(self.sp.mods, s["W"]):
                m.base.weight.copy_(w.to(m.base.weight.device))


class ArmCONV(ArmPersistDense):
    name = "CONV"

    def edit(self, e):
        st, lg = FL.conventional_edit(self.m, self.sp, e["support"], self.d, P["conv_lr"], P["conv_K"], P["tau_task"])
        self.led.charge("adaptation", P["conv_K"] * 16 * F["support_inst"]); return st, -1


class ArmGENU(ArmPersistDense):
    name = "GENU"

    def edit(self, e):
        cands, _ = FL.propose(self.m, self.sp, self.gen.H, self.gen.hyp, e["support"][:12], self.d, P["tau_task"])
        sel, _ = FL.task_local_select(self.m, self.sp, cands, e["support"][12:16], self.d); charge_t1(self.led)
        st = cands[sel.index]
        return (None if st is None else {k: [x.detach() for x in v] for k, v in st.items()}), sel.index


class ArmPSV(ArmS0):
    name = "PSV"

    def __init__(self, d, gen, c1, root, ex, seed):
        super().__init__(d, gen, c1); self.gen, self.ex, self.seed = gen, ex, seed
        self.s0m, self.s0sp = new_model(d)                                           # anchor reference (never edited)
        self.store = VersionStore(self.m, self.sp, root, CORE.d_max)
        self.reg = EvidenceRegistry(Path(root) / "evidence.jsonl"); self.alpha = LifetimeAlpha(CORE.alpha_total)
        self.trust = TrustRegion(self.store.space.names, 0.05, CORE.tau_min, CORE.tau_cap)
        self.win = None; self.wmeta = None; self.buf = []; self.buf_ids = []; self.prob = None
        self.cnt = {"proposed": 0, "provisional": 0, "accepted": 0, "rejected_futility": 0, "rejected_deferred": 0, "rejected_constraint": 0,
                    "rejected_incumbent_changed": 0, "rolled_back": 0, "windows": 0, "t1_unverified": 0}
        self.events = []; self.delta_C = None

    def drift(self):
        return self.store.drift(self.store.head)["mean"]

    # deployment = committed head + UNVERIFIED task-local edit
    def deploy(self, e, t):
        head = self.store.head
        with self.store.session(head):
            cands, _ = FL.propose(self.m, self.sp, self.gen.H, self.gen.hyp, e["support"][:12], self.d, P["tau_task"])
            sel, _ = FL.task_local_select(self.m, self.sp, cands, e["support"][12:16], self.d); charge_t1(self.led)
            o = FL.outcomes(self.m, self.sp, cands[sel.index], e["queries"], self.d)
        self.led.charge("inference", o["exit"].sum() * F["loop"])
        r = qmetrics(o); r["t1_index"] = sel.index; r["head"] = head
        if sel.index != 0:
            self.cnt["t1_unverified"] += 1
            self.buf.append([x.detach().cpu().double() for x in self.sp.dense(cands[sel.index])]); self.buf_ids.append(e["id"])
        if self.win is not None:                                                    # diagnostic: provisional on the incoming queries
            r["provisional_on_queries"] = {}
            for c in self.win.candidates:
                with self.store.session(c):
                    r["provisional_on_queries"][c] = qmetrics(FL.outcomes(self.m, self.sp, None, e["queries"], self.d))
                self.led.charge("verification", P["n_q"] * 8 * F["loop"])
            with self.store.session(head):
                r["incumbent_alone_on_queries"] = qmetrics(FL.outcomes(self.m, self.sp, None, e["queries"], self.d))
        return r

    def _measure(self, vid, pairs):
        with self.store.session(vid):
            o = FL.outcomes(self.m, self.sp, None, pairs, self.d)
        self.led.charge("verification", len(pairs) * 8 * F["loop"]); return o

    def _s0(self, pairs):
        self.led.charge("verification", len(pairs) * 8 * F["loop"]); return FL.outcomes(self.s0m, self.s0sp, None, pairs, self.d)

    def learn(self, e, t):
        head = self.store.head; ev = None
        if self.win is not None or self.prob is not None:
            dec = decision_units(self.seed, t, self.ex); ret = base_units("ret", self.seed, t, P["R"], self.ex); anc = base_units("anc", self.seed, t, P["A"], self.ex)
        if self.win is not None:
            ev = self._window_step(t, dec, ret, anc)
            if self.win is not None and t % 25 == 0:
                self.events.append({"t": t, "event": "window_progress", "window": self.win.id, "n": dict(self.win.n),
                                    "log_e": {f"{c}|{k}": round(self.win.e[(c, k)].log_wealth, 3) for c in self.win.candidates for k in [x.name for x in self.win.components]},
                                    "log_threshold": float(np.log(self.win.threshold))})
        if self.prob is not None and ev != "committed":
            self._probation_step(t, dec, ret, anc)
        if self.win is None and len(self.buf) >= P["B"]:
            self._open_window(t)

    def _open_window(self, t):
        cands = FL.consolidate(self.buf, P["rank"], self.trust, self.sp.wnorm if self.store.live == self.store.head else self._head_norms())
        vids = []
        for A, B in cands:
            vid = self.store.propose(A, B, t, {"source_experiences": list(self.buf_ids), "mechanism": "7SF-frozen", "tau": dict(self.trust.tau)})
            self.cnt["proposed"] += 1
            if self.store.versions[vid]["status"] == "rejected":
                self.cnt["rejected_constraint"] += 1
            else:
                vids.append(vid)
        self.buf, self.buf_ids = [], []
        if not vids:
            return
        a = self.alpha.next_level(); self.cnt["windows"] += 1; self.cnt["provisional"] += len(vids)
        n_conf = 1 + len(vids)
        verify_loops = P["n_max_decision"] * (n_conf * 8 + (n_conf * 8) * P["R"] / P["V"] + (len(vids) * 8 + 8) * P["A"] / P["V"])
        self.delta_C = verify_loops / P["horizon_queries"]
        comps = [Component("net_compute", "decision", -6.0, 6.0, self.delta_C), Component("correctness", "decision", -1.0, 1.0, -CORE.eps_correct),
                 Component("retention", "retention", -1.0, 1.0, -CORE.eps_retention), Component("anchor", "anchor", -1.0, 1.0, -CORE.eps_anchor)]
        wid = f"w{self.cnt['windows']}"
        self.win = PSVWindow(wid, self.store.head, vids, comps, a, {"decision": P["n_max_decision"]})
        self.reg.open(wid, self.store.head, vids, "7SF-frozen", t + 1, self.store.versions[vids[0]]["meta"]["source_experiences"])
        self.wmeta = {"opened": t, "alpha": a, "delta_C": self.delta_C}
        self.events.append({"t": t, "event": "window_open", "window": wid, "candidates": vids, "alpha": a, "tau": dict(self.trust.tau),
                            "drift": [self.store.versions[v]["drift"] for v in vids]})

    def _head_norms(self):
        self.store.materialise(self.store.head); return self.sp.wnorm

    def _window_step(self, t, dec, ret, anc):
        w = self.win; inc = w.incumbent; cs = list(w.alive)
        outs = {v: {"dec": self._measure(v, [p for _, p in dec]), "ret": self._measure(v, [p for _, p in ret]), "anc": self._measure(v, [p for _, p in anc])} for v in [inc] + cs}
        s0a = self._s0([p for _, p in anc])
        res = None
        for stream, units, key in (("decision", dec, "dec"), ("retention", ret, "ret"), ("anchor", anc, "anc")):
            for i, (uid, _) in enumerate(units):
                vals = {}
                for c in w.candidates:
                    if c not in cs:
                        vals[c] = {}; continue
                    oc, oi = outs[c][key], outs[inc][key]
                    if stream == "decision":
                        vals[c] = {"net_compute": float(oi["exit"][i] - oc["exit"][i]), "correctness": float(oc["correct"][i] - oi["correct"][i])}
                    elif stream == "retention":
                        vals[c] = {"retention": float(oc["correct"][i] - oi["correct"][i])}
                    else:
                        vals[c] = {"anchor": float(oc["correct"][i] - s0a["correct"][i])}
                self.reg.add(EvidenceRecord(w.id, inc, tuple(w.candidates), "7SF-frozen", stream, uid, t, t, vals))
                if w.status == "open":
                    res = w.observe(stream, {c: vals[c] for c in w.alive})
        if res is None or res.status == "open":
            return None
        return self._close(t, res)

    def _close(self, t, res):
        w = self.win; ev = {"t": t, "event": f"window_{res.status}", "window": w.id, "summary": res.detail}
        if res.status == "accepted":
            parent = self.store.head
            dec = {"status": "accepted", "accepted": res.accepted, "incumbent": w.incumbent, "window": w.id, "alpha": w.alpha}
            est = res.detail["means"][f"{res.accepted}|net_compute"]
            self.store.commit(res.accepted, dec, t); self.cnt["accepted"] += 1
            for c in w.candidates:
                if c != res.accepted:
                    self.cnt["rejected_incumbent_changed"] += 1
            e, comp = harm_monitor(CORE.eps_anchor)
            self.prob = {"parent": parent, "new": res.accepted, "start": t, "e": e, "comp": comp, "gain": [], "est": est}
            self.buf, self.buf_ids = [], []
        elif res.status == "futile":
            for c in w.candidates:
                self.store.reject(c, "futility (anytime-valid)", t); self.cnt["rejected_futility"] += 1
            self.trust.update("futile", step=t)
        else:
            for c in w.candidates:
                if self.store.versions[c]["status"] == "provisional":
                    self.store.reject(c, "deferred_insufficient_evidence", t); self.cnt["rejected_deferred"] += 1
            self.trust.update("deferred", step=t)
        self.events.append(ev); self.win = None
        return "committed" if res.status == "accepted" else res.status

    def _probation_step(self, t, dec, ret, anc):
        pb = self.prob
        if self.store.head != pb["new"]:
            self.prob = None; return
        op, on = (self._measure(pb["parent"], [p for _, p in anc + ret]), self._measure(pb["new"], [p for _, p in anc + ret]))
        for i in range(len(anc) + len(ret)):
            pb["e"].update(pb["comp"].x(float(op["correct"][i] - on["correct"][i])))
        dp, dn = self._measure(pb["parent"], [p for _, p in dec]), self._measure(pb["new"], [p for _, p in dec])
        pb["gain"] += list((dp["exit"] - dn["exit"]).astype(float))
        if pb["e"].wealth >= 1 / 0.05:
            self.store.rollback("probation: anytime-valid evidence of retention/anchor harm", t); self.cnt["rolled_back"] += 1
            if self.win is not None and self.win.incumbent == pb["new"]:
                self.win.supersede(); self.events.append({"t": t, "event": "window_superseded", "window": self.win.id}); self.win = None
            self.trust.update("rollback", step=t); self.events.append({"t": t, "event": "rollback", "version": pb["new"]}); self.prob = None
        elif t - pb["start"] >= P["probation"]:
            rho = float(np.mean(pb["gain"])) / pb["est"] if pb["est"] > 0 else None
            self.trust.update("accepted", rho, t); self.events.append({"t": t, "event": "probation_passed", "version": pb["new"], "rho": rho,
                                                                         "probation_gain_loops": float(np.mean(pb["gain"]))}); self.prob = None

    def persistent_eval(self, ev, ret):
        with self.store.session(self.store.head):
            return super().persistent_eval(ev, ret)

    def state(self):
        self.store.save()
        return {"led": self.led.state(), "cnt": dict(self.cnt), "events": list(self.events), "alpha_i": self.alpha.i, "trust": self.trust.state(),
                "reg": self.reg.state(), "buf": self.buf, "buf_ids": self.buf_ids, "delta_C": self.delta_C,
                "win": None if self.win is None else {"id": self.win.id, "inc": self.win.incumbent, "cands": self.win.candidates, "comps": self.win.components,
                                                      "alpha": self.win.alpha, "n": self.win.n, "alive": self.win.alive, "sums": self.win.sums,
                                                      "e": {k: v.state() for k, v in self.win.e.items()}, "fut": {k: v.state() for k, v in self.win.fut.items()}},
                "wmeta": self.wmeta, "prob": None if self.prob is None else {**{k: v for k, v in self.prob.items() if k not in ("e",)}, "e": self.prob["e"].state()}}

    def load(self, s):
        self.led.load(s["led"]); self.cnt = s["cnt"]; self.events = s["events"]; self.alpha.i = s["alpha_i"]; self.trust.load(s["trust"])
        self.store = VersionStore.load(self.m, self.sp, self.store.root); self.reg = EvidenceRegistry.from_state(s["reg"], self.store.root / "evidence.jsonl")
        self.buf, self.buf_ids, self.delta_C, self.wmeta = s["buf"], s["buf_ids"], s["delta_C"], s["wmeta"]
        if s["win"] is not None:
            W = s["win"]; self.win = PSVWindow(W["id"], W["inc"], W["cands"], W["comps"], W["alpha"], {"decision": P["n_max_decision"]})
            self.win.n, self.win.alive, self.win.sums = W["n"], W["alive"], W["sums"]
            self.win.e = {k: BettingEProcess.from_state(v) for k, v in W["e"].items()}; self.win.fut = {k: BettingEProcess.from_state(v) for k, v in W["fut"].items()}
        if s["prob"] is not None:
            pb = dict(s["prob"]); pb["e"] = BettingEProcess.from_state(pb["e"]); self.prob = pb


# ---------------------------------------------------------------- one lifetime (checkpointed, resumable, guarded)
def run_lifetime(seed, order, L, d, out_dir, arms_sel=("S0", "C1", "EPI", "CONV", "GENU", "PSV"), elapsed_stop=None, stop_after=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); ex = PC.excl()
    gen = Gen(d); c1 = SF.c1_edit(d)
    arms = {}
    for a in arms_sel:
        if a == "PSV":
            arms[a] = ArmPSV(d, gen, c1, out_dir / "psv_store", ex, seed)
        else:
            arms[a] = {"S0": ArmS0, "C1": ArmC1, "EPI": ArmEPI, "CONV": ArmCONV, "GENU": ArmGENU}[a](d, gen, c1)
    seq = order_map(order, L); ev_set, ret_set = report_sets(seed, ex)
    ck = out_dir / "checkpoint.pkl"; t0 = 0; rec = {a: [] for a in arms}; evals = {a: [] for a in arms}; timing = {a: 0.0 for a in arms}
    if ck.exists():
        s = pickle.loads(ck.read_bytes()); t0, rec, evals, timing = s["t"], s["rec"], s["evals"], s["timing"]
        for a in arms:
            arms[a].load(s["arms"][a])
        print(f"resumed {out_dir.name} at t={t0}", flush=True)

    def checkpoint(t):
        blob = pickle.dumps({"t": t, "rec": rec, "evals": evals, "timing": timing, "arms": {a: arms[a].state() for a in arms}})
        tmp = ck.with_suffix(".tmp"); tmp.write_bytes(blob); os.replace(tmp, ck)

    status = "completed"; t = t0 - 1
    for t in range(t0, len(seq)):
        if stop_after is not None and t >= stop_after:                       # test hook: simulated interruption
            status = "interrupted_for_test"; t -= 1; break
        if t % P["eval_every"] == 0:
            for a in arms:
                pe, pr = arms[a].persistent_eval(ev_set, ret_set); evals[a].append({"t": t, "eval": pe, "retention": pr, "drift": arms[a].drift()})
        fam, j = seq[t]; e = experience(seed, fam, j, ex)
        for a in arms:
            ts = time.time(); r = arms[a].deploy(e, t); arms[a].learn(e, t)
            if d.type == "mps":
                torch.mps.synchronize()
            timing[a] += time.time() - ts; r["family"] = fam; rec[a].append(r)
        if (t + 1) % P["ckpt_every"] == 0:
            checkpoint(t + 1); ok, line = power_ok(); mf = mem_free_pct()
            with open(out_dir / "monitor.jsonl", "a") as f:
                f.write(json.dumps({"t": t + 1, "elapsed": elapsed(), "power": line, "mem_free_pct": mf, "timing": timing}) + "\n")
            if not ok:
                status = "paused_power"; break
            if 0 <= mf < 10:
                status = "paused_memory"; break
            if elapsed_stop and elapsed() > elapsed_stop:
                status = "stopped_elapsed_budget"; break
        gc.collect()
    else:
        for a in arms:
            pe, pr = arms[a].persistent_eval(ev_set, ret_set); evals[a].append({"t": len(seq), "eval": pe, "retention": pr, "drift": arms[a].drift()})
    checkpoint(t + 1)
    summary = {"seed": seed, "order": order, "L": len(seq), "t_done": t + 1, "status": status, "timing_s": timing,
               "ledgers": {a: arms[a].led.state() for a in arms}}
    if "PSV" in arms:
        p = arms["PSV"]; summary["psv"] = {"counts": p.cnt, "events": p.events, "versions": p.store.counts(), "head": p.store.head,
                                           "alpha_spent": p.alpha.spent_total(), "trust": p.trust.state()}
    (out_dir / "result.json").write_text(json.dumps({"summary": summary, "rec": rec, "evals": evals}, default=float))
    return summary


def stage_gpu(fn, name):
    ok, line = power_ok()
    if not ok:
        raise SystemExit(f"STOP: AC power required ({line})")
    if elapsed() > ELAPSED_CAP - 600:
        raise SystemExit("STOP: elapsed budget")
    with open(OUT / "power_log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": name, "power": line, "mem_free_pct": mem_free_pct()}) + "\n")
    with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task8:{name}"):
        return fn()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--order", default="interleaved")
    ap.add_argument("--L", type=int, default=600); ap.add_argument("--tag", default=""); ap.add_argument("--elapsed_stop", type=float, default=ELAPSED_CAP - 2400)
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    if a.stage == "tests":
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, "task8:tests"):
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_persist.py", "tests/test_task7s.py", "tests/test_task7sf.py"], cwd=ROOT, capture_output=True, text=True)
            print(r.stdout[-4000:], r.stderr[-2000:]); (OUT / "tests.txt").write_text(r.stdout)
            if r.returncode != 0:
                raise SystemExit("STOP: critical correctness tests failed")
    elif a.stage == "latency":
        def lat():
            from srsi_meta import flood_adapt as FA
            res = {}
            for dev_name in ("mps", "cpu"):
                d = torch.device(dev_name); m, sp = new_model(d); ex = PC.excl()
                pairs = FF.train_episode("R", 990_000, 1, 16, ex).query
                for bs in (1, 16):
                    b = FA.batch_of([g for g, _ in pairs[:bs]], [y for _, y in pairs[:bs]], d)
                    for T_ in range(1, 9):
                        ts = []
                        for k in range(12):
                            if d.type == "mps":
                                torch.mps.synchronize()
                            t1 = time.time()
                            with torch.no_grad():
                                FA.run_loops(m, b, T_, [T_])
                            if d.type == "mps":
                                torch.mps.synchronize()
                            ts.append(time.time() - t1)
                        res[f"{dev_name}_batch{bs}_T{T_}_ms_per_query"] = float(np.median(ts[2:])) * 1e3 / bs
            (OUT / "latency.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
        stage_gpu(lat, "latency")
    elif a.stage == "lifetime":
        d = SF.dev(); tag = a.tag or f"{a.order}_s{a.seed}_L{a.L}"
        s = stage_gpu(lambda: run_lifetime(a.seed, a.order, a.L, d, OUT / "lifetimes" / tag, elapsed_stop=a.elapsed_stop), f"lifetime:{tag}")
        print(json.dumps({k: v for k, v in s.items() if k not in ("ledgers",)}, default=float)[:3000])
