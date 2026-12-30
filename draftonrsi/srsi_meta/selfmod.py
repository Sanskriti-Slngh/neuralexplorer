"""Task 9D: recursive generator self-modification (isolated experimental mechanism; reports/TASK9D_DESIGN.md).

The learned update rule of the generator G (srsi_meta.generator.UpdateGenerator.step, UNCHANGED) is applied to G's own
70-parameter editable subset E = {log_alpha [2], log_sigma [2], coord_out.weight [2, 32], coord_out.bias [2]} through a
parameter ADAPTER (SelfSpace) that supplies, for these tensors, every quantity the rule normally receives for the solver's
low-rank edit factors. No new learned parameters, no higher-level learned optimiser, no AdamW inside the self-proposal.

One self-modification proposal (updater U, object O, accepted editable values theta_t):
    Delta_0 = 0;  state_0 = U.init(Delta)
    for k = 1..K_self:
        g_k      = d/d theta  (1/|C|) sum_{tau in C} J(O[theta_t + Delta_{k-1}], tau)          (performance gradient)
        feats_k  = adapter features (sketch = g_k, neutral activations, post-adaptation eval residuals of C, their stats)
        Delta_k  = U.step(Delta_{k-1}, g_k, state, feats_k, k, K_self)        (no_grad: U is not trained here)
    proposal = Delta_{K_self}
J is the 6C-T meta-objective (srsi_meta.linear.linear_objective: eval MSE after K = 8 inner updates / frozen MSE
+ 0.25 x the K = 1 term + magnitude and smoothness penalties), its gradient FIRST-ORDER (inner-loop features detached),
exactly as G1 was meta-trained. C = construction tasks only.
Candidates: no-change, and Proj_ball(c x proposal_b) for predetermined scales c and construction batches b.
Recursion: arm D sets U := latest ACCEPTED generator; arm C keeps U := G1. U is fixed while it builds a proposal, so each
proposal is an ordinary function of fixed parameters (no simultaneous self-reference).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from srsi_meta import linear as L
from srsi_persist.evidence import EvidenceRecord, EvidenceRegistry
from srsi_persist.psv import Component, LifetimeAlpha, PSVWindow

SELF_TENSORS = (("log_alpha", (2, 1)), ("log_sigma", (2, 1)), ("coord_out.weight", (2, 32)), ("coord_out.bias", (2, 1)))
IFACES = {"I0": SELF_TENSORS}   # Task 9F: interface registry; entries are (name, 2-D shape[, reference-norm parameter name])
SELF_SLOT = 1            # every self tensor uses G1's B-factor slot: a self-edit Delta starts at 0, exactly as a B factor does
SELF_FAC = "B"


# ---------------------------------------------------------------- editable-parameter access
def params_by_name(gen):
    return dict(gen.named_parameters())


def get_editable(gen, iface=SELF_TENSORS):
    """Current editable values as the adapter's 2-D tensors (detached float64 copies), in interface order."""
    P = params_by_name(gen)
    return [P[e[0]].detach().clone().reshape(e[1]) for e in iface]


def set_editable(gen, vals, iface=SELF_TENSORS):
    P = params_by_name(gen)
    with torch.no_grad():
        for e, v in zip(iface, vals):
            P[e[0]].copy_(v.reshape(P[e[0]].shape))


def flat(vals):
    return torch.cat([v.reshape(-1) for v in vals])


def unflat(vec, iface=SELF_TENSORS):
    out, i = [], 0
    for e in iface:
        n = int(np.prod(e[1])); out.append(vec[i:i + n].reshape(e[1]).clone()); i += n
    return out


def iface_ref_norms(gen, iface=SELF_TENSORS):
    """Reference norm per interface tensor for the 'rel' context feature: the tensor's own norm in `gen`, or, for
    entries naming a reference parameter (LoRA B factors start at 0), that parameter's norm."""
    P = params_by_name(gen)
    return [max(float(P[e[2] if len(e) > 2 and e[2] else e[0]].detach().norm()), 1e-8) for e in iface]


def editable_hash(vals):
    return hashlib.sha256(flat(vals).detach().cpu().numpy().astype("<f8").tobytes()).hexdigest()


def clone_gen(gen, factory):
    g = factory(); g.load_state_dict(gen.state_dict()); return g


# ---------------------------------------------------------------- the adapter
class SelfSpace:
    """Presents the editable subset to UpdateGenerator.step as if it were a list of edit factors.
    layout: one entry per self tensor, all in slot SELF_SLOT with factor type 'B' (p0 = 0: a self-edit starts at zero).
    rel_norms(st): relative self-edit size per tensor, ||Delta_l|| / ||theta_l(G1)||, the analogue of the solver's
    relative edit norm (context feature 'rel'). A0 is never read for 'B' factors."""

    def __init__(self, theta_ref, iface=SELF_TENSORS, ref_norms=None):
        self.iface = iface
        self.ref_norm = list(ref_norms) if ref_norms is not None else [max(float(t.norm()), 1e-8) for t in theta_ref]
        self.A0 = None
        self.n = len(iface)

    def layout(self):
        return [(SELF_SLOT, l, SELF_FAC, e[1]) for l, e in enumerate(self.iface)]

    def rel_norms(self, st):
        return [d.norm() / w for d, w in zip(st, self.ref_norm)]


def neutral_act(iface=SELF_TENSORS):
    """Activation statistics are not defined for generator parameters: a fixed neutral constant (normalised to ones)."""
    return [(torch.ones(e[1][1], dtype=torch.float64), torch.ones(e[1][0], dtype=torch.float64)) for e in iface]


# ---------------------------------------------------------------- performance gradient of the object generator
def performance_gradient(env, model, space, obj, theta, tasks, K=8, iface=SELF_TENSORS):
    """First-order meta-gradient of the mean 6C-T objective over `tasks` w.r.t. the object's editable parameters, at
    editable values `theta`. Returns (grads [adapter shapes], context dict, mean objective). Only editable parameters
    receive gradient; every other generator parameter keeps requires_grad False during the call."""
    set_editable(obj, theta, iface)
    P = params_by_name(obj); names = {e[0] for e in iface}
    for n, p in P.items():
        p.requires_grad_(n in names); p.grad = None
    tot, R, X, Y = 0.0, [], [], []
    for t in tasks:
        st, lg = L.adapt_linear(model, space, obj, t["support"], K, torch.device("cpu"), tau=env.cfg.tau)
        o, parts = L.linear_objective(env, space, st, lg["trace"][1], t, lg["trace"])
        (o / len(tasks)).backward(); tot += parts["eval_norm_mse"] / len(tasks)
        Q = t["eval"].get(); dW = space.dense(st)[0].detach()
        R.append(Q["X"] @ (env.W0 + dW).T - Q["Y"]); X.append(Q["X"]); Y.append(Q["Y"])
    grads = [(P[e[0]].grad.detach().clone() if P[e[0]].grad is not None else torch.zeros_like(P[e[0]])).reshape(e[1]) for e in iface]
    for p in P.values():
        p.requires_grad_(True); p.grad = None
    ctx = {"r": torch.cat(R).detach(), "X": torch.cat(X).detach(), "Y": torch.cat(Y).detach()}
    return grads, ctx, tot


# ---------------------------------------------------------------- proposal operators
def _cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1), eps=1e-30)[0])


def propose_learned(env, model, space, updater, obj, theta_t, tasks, K_self, selfspace, inner_scale=None, first=None):
    """Self-modification proposal by the learned rule of `updater` (arms C and D). Everything inside U.step is detached.
    inner_scale None: POST-trajectory scaling (the caller scales the final Delta). inner_scale c: IN-trajectory scaling,
    Delta_k = Delta_{k-1} + c (U.step(...) - Delta_{k-1}), so the next gradient is taken at the scaled position; the
    previous-update state 'du' is overwritten with the increment actually applied; Adam moments and sketch EMAs depend on
    the gradients only and are unaffected (Amendment 1, section 1)."""
    delta = [torch.zeros_like(t) for t in theta_t]
    state = updater.init(delta); prev = None; steps = []; g_first = None
    layout = selfspace.layout()
    for k in range(1, K_self + 1):
        cur = [a + b for a, b in zip(theta_t, delta)]
        if k == 1 and first is not None:                                   # Task 9E: identical, cached starting gradient
            g, ctx, j = [x.clone() for x in first[0]], first[1], first[2]
        else:
            g, ctx, j = performance_gradient(env, model, space, obj, cur, tasks, iface=selfspace.iface)
        if g_first is None:
            g_first = flat(g)
        stats, prev = L.regression_stats(ctx, prev, keep_graph=False)
        feats = {"sketch": [x.clone() for x in g], "act": neutral_act(selfspace.iface), "rule_vecs": ctx["r"], "task_stats": stats.detach()}
        with torch.no_grad():
            new, state = updater.step(delta, g, state, feats=feats, k=k, K=K_self, space=selfspace, st=delta, layout=layout, fo=True)
        new = [n.detach().clone() for n in new]
        if inner_scale is None:
            delta = new
        else:
            inc = [inner_scale * (n - d) for n, d in zip(new, delta)]
            delta = [d + i for d, i in zip(delta, inc)]
            state["du"] = [i.clone() for i in inc]
        steps.append({"k": k, "objective": j, "grad_norm": float(flat(g).norm()), "delta_norm": float(flat(delta).norm())})
    return delta, {"steps": steps, "grad_task_evals": K_self * len(tasks), "inner_scale": inner_scale,
                   "cos_with_first_neg_grad": _cos(flat(delta), -g_first), "proposal_vec": flat(delta).tolist()}


def propose_gd(env, model, space, obj, theta_t, tasks, K_self, lr, first=None, iface=SELF_TENSORS):
    """CONTROL (Task 9E): plain gradient descent on the performance gradient, K_self steps."""
    delta = [torch.zeros_like(t) for t in theta_t]; g_first = None
    for k in range(1, K_self + 1):
        cur = [a + b for a, b in zip(theta_t, delta)]
        g = [x.clone() for x in first[0]] if (k == 1 and first is not None) else performance_gradient(env, model, space, obj, cur, tasks, iface=iface)[0]
        if g_first is None:
            g_first = flat(g)
        delta = [d - lr * gi for d, gi in zip(delta, g)]
    return delta, {"grad_task_evals": K_self * len(tasks), "cos_with_first_neg_grad": _cos(flat(delta), -g_first), "proposal_vec": flat(delta).tolist()}


def propose_adamw(env, model, space, obj, theta_t, tasks, K_self, lr, first=None, iface=SELF_TENSORS):
    """EXTERNAL baseline (arm B only, explicitly labelled): K_self AdamW steps on the same gradients and tasks."""
    delta = [torch.zeros_like(t).requires_grad_(True) for t in theta_t]
    opt = torch.optim.AdamW(delta, lr=lr, betas=(0.9, 0.95), weight_decay=0.0); steps = []; g_first = None
    for k in range(1, K_self + 1):
        cur = [(a + b).detach() for a, b in zip(theta_t, delta)]
        if k == 1 and first is not None:
            g, j = [x.clone() for x in first[0]], first[2]
        else:
            g, _, j = performance_gradient(env, model, space, obj, cur, tasks, iface=iface)
        if g_first is None:
            g_first = flat(g)
        for d, gi in zip(delta, g):
            d.grad = gi.clone()
        opt.step()
        steps.append({"k": k, "objective": j, "grad_norm": float(flat(g).norm()), "delta_norm": float(flat([d.detach() for d in delta]).norm())})
    out = [d.detach().clone() for d in delta]
    return out, {"steps": steps, "grad_task_evals": K_self * len(tasks), "lr": lr, "cos_with_first_neg_grad": _cos(flat(out), -g_first),
                 "proposal_vec": flat(out).tolist()}


def project_ball(delta, radius):
    n = float(flat(delta).norm())
    return [d * (radius / n) for d in delta] if n > radius else [d.clone() for d in delta]


# ---------------------------------------------------------------- frozen independent verifier
@dataclass(frozen=True)
class VerifierConfig:
    Ks: tuple = (1, 2, 4, 8, 16)
    clip_hi: float = 1.5                # normalised residuals clipped to [0, 1.5]: paired differences bounded in [-1.5, 1.5]
    eps_k16: float = 0.005              # eventual-quality (K = 16) non-inferiority margin
    eps_ret: float = 0.01               # original-distribution retention non-inferiority margin (K = 8)
    alpha_total: float = 0.05           # lifetime FWER for FORMAL certification windows (reported, not used for progression)

    def key(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


class FrozenVerifier:
    """Independent of every generator: fixed metric definitions and thresholds; reads candidates only through evaluation."""

    def __init__(self, cfg: VerifierConfig = VerifierConfig()):
        self.cfg = cfg

    def curve(self, env, model, space, gen, tasks):
        rows = L.evaluate_linear(env, model, space, lambda: gen, tasks, list(self.cfg.Ks), torch.device("cpu"), env.cfg.tau)
        out = {}
        for r in rows:
            out.setdefault(r["task"], {})[r["K"]] = min(max(r["normalised_residual"], 0.0), self.cfg.clip_hi)
        return [out[t["i"]] for t in tasks]

    def aulc(self, c):
        xs = np.log2(self.cfg.Ks); ys = [c[k] for k in self.cfg.Ks]
        return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))

    def metrics(self, env, model, space, gen, tasks):
        return [{"aulc": self.aulc(c), "k8": c[8], "k16": c[16], "k1": c[1]} for c in self.curve(env, model, space, gen, tasks)]

    def retention(self, env, model, space, gen, tasks):
        rows = L.evaluate_linear(env, model, space, lambda: gen, tasks, [8], torch.device("cpu"), env.cfg.tau)
        return [min(max(r["normalised_residual"], 0.0), self.cfg.clip_hi) for r in rows]

    def provisional(self, m_inc, m_cand, r_inc, r_cand):
        """PROVISIONAL experimental acceptance (no statistical guarantee): mean paired AULC gain > 0, K = 8 not worse,
        K = 16 not worse by more than eps_k16, retention not worse by more than eps_ret (point estimates)."""
        d = lambda key: float(np.mean([a[key] - b[key] for a, b in zip(m_inc, m_cand)]))       # positive = candidate better
        dr = float(np.mean(np.array(r_inc) - np.array(r_cand)))
        dec = {"aulc_gain": d("aulc"), "k8_gain": d("k8"), "k16_gain": d("k16"), "retention_gain": dr}
        dec["accept"] = bool(dec["aulc_gain"] > 0 and dec["k8_gain"] >= 0 and dec["k16_gain"] >= -self.cfg.eps_k16 and dr >= -self.cfg.eps_ret)
        return dec

    def certify(self, window_id, inc_id, cand_id, alpha, m_inc, m_cand, r_inc, r_cand):
        """FORMAL check (reported separately): PSV window, intersection-union of AULC superiority, K = 16 and retention
        non-inferiority, on the clipped (hence bounded) paired differences of fresh acceptance units. Valid only under
        the stated assumptions (TASK9D_DESIGN.md section 6): units i.i.d. from the acceptance distribution and drawn
        after the candidate was frozen; the guarantee concerns per-task means for THIS generation, not lifetimes."""
        h = self.cfg.clip_hi
        comps = [Component("aulc", "decision", -h, h, 0.0), Component("k16", "decision", -h, h, -self.cfg.eps_k16),
                 Component("retention", "retention", -h, h, -self.cfg.eps_ret)]
        w = PSVWindow(window_id, inc_id, [cand_id], comps, alpha, {"decision": 10 ** 9})
        res = None
        for a, b in zip(m_inc, m_cand):
            res = w.observe("decision", {cand_id: {"aulc": a["aulc"] - b["aulc"], "k16": a["k16"] - b["k16"]}})
        for a, b in zip(r_inc, r_cand):
            if w.status == "open":
                res = w.observe("retention", {cand_id: {"retention": a - b}})
        return {"status": w.status, "certified": w.status == "accepted", "summary": w.summary()}


# ---------------------------------------------------------------- generator version store (exact rollback)
class GenVersionStore:
    """Versions of the editable subset: committed / provisional / rejected / rolled_back, sha256-guarded, float64-exact.
    (srsi_persist.versioning.VersionStore is specific to low-rank SOLVER edits of AdaptableLinear layers, so the same
    semantics are re-implemented here for generator parameters.)"""

    def __init__(self, theta0, root=None):
        self.root = Path(root) if root else None
        vid = "G1"; self.versions = {vid: {"parent": None, "status": "committed", "hash": editable_hash(theta0), "gen": 0, "meta": {}}}
        self._theta = {vid: [t.clone() for t in theta0]}; self.head = vid

    def theta(self, vid):
        th = [t.clone() for t in self._theta[vid]]
        assert editable_hash(th) == self.versions[vid]["hash"], f"hash mismatch for {vid}"
        return th

    def propose(self, theta, gen, meta=None):
        h = editable_hash(theta); vid = f"v{gen}_{h[:12]}"
        self.versions[vid] = {"parent": self.head, "status": "provisional", "hash": h, "gen": gen, "meta": meta or {}}
        self._theta[vid] = [t.clone() for t in theta]
        return vid

    def commit(self, vid, decision):
        v = self.versions[vid]
        if v["status"] != "provisional" or v["parent"] != self.head or decision.get("accepted") != vid:
            raise ValueError("commit needs a provisional child of the head and a matching acceptance decision")
        v["status"] = "committed"; v["decision"] = decision; self.head = vid

    def reject(self, vid, reason):
        if self.versions[vid]["status"] != "provisional":
            raise ValueError("only provisional versions can be rejected")
        self.versions[vid].update(status="rejected", reason=reason)

    def rollback(self, reason):
        if self.head == "G1":
            raise ValueError("cannot roll back the root")
        v = self.versions[self.head]; v.update(status="rolled_back", reason=reason); self.head = v["parent"]

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for vid, th in self._theta.items():
            p = self.root / f"{vid}.pt"
            if not p.exists():
                torch.save([t.cpu() for t in th], p)
        tmp = self.root / "index.json.tmp"; tmp.write_text(json.dumps({"versions": self.versions, "head": self.head}, indent=1)); os.replace(tmp, self.root / "index.json")

    @classmethod
    def load(cls, root):
        root = Path(root); idx = json.loads((root / "index.json").read_text())
        s = cls.__new__(cls); s.root, s.versions, s.head = root, idx["versions"], idx["head"]
        s._theta = {vid: torch.load(root / f"{vid}.pt", weights_only=False) for vid in s.versions}
        for vid in s.versions:
            s.theta(vid)                                                            # verifies every hash
        return s


# ---------------------------------------------------------------- one generation (shared by arms B, C, D)
@dataclass
class GenConfig:
    # PROPOSED protocol values (pending review), from the disclosed pre-experiment calibration in runs9d/proposal_diag.json
    # (separate namespaces 9d_diag / 9d_diag_heldout, never used by the experiment): K_self = 4 with scales 0.25-1.0
    # overshoots (objective rises); K_self = 2 with small scales is the only setting that improved both diagnostic sets.
    K_self: int = 2
    n_batches: int = 2                 # independent construction batches -> independent proposals
    n_construct: int = 16              # tasks per construction batch
    scales: tuple = (0.01, 0.03, 0.1)  # predetermined multipliers of each proposal (then projected)
    radius_rel: float = 0.10           # ball radius around the current editable values, x ||theta_E(G1)||
    scale_mode: str = "post"           # "post" or "in" (Amendment 1: frozen from calibration before substantive runs)
    n_select: int = 24
    n_accept: int = 64
    n_retain: int = 32
    n_report: int = 48                 # per-generation reporting tasks (fixed per seed; never used for selection/acceptance)
    n_report_ret: int = 24
    adamw_lr: float = 3e-3             # used by profiling only
    adamw_lrs: tuple = (1e-3, 3e-3, 1e-2)   # arm B candidates: one AdamW proposal per (batch, lr), unscaled (same candidate count as C/D)
    iface: str = "I0"                  # Task 9F: editable interface (srsi_meta.selfmod.IFACES)
    gd_lrs: tuple = ()                 # Task 9F: arm G (calibrated gradient descent) learning rates, set from calibration


def generation_tasks(env, seed, gen, cfg, mixed_task, orig_task, prefix="9d"):
    """Disjoint, arm-independent data roles for generation `gen` (identical for arms B, C, D). prefix: task namespace."""
    return {"construct": [[mixed_task(env, (f"{prefix}_construct", seed, gen, b), i) for i in range(cfg.n_construct)] for b in range(cfg.n_batches)],
            "select": [mixed_task(env, (f"{prefix}_select", seed, gen), i) for i in range(cfg.n_select)],
            "accept": [mixed_task(env, (f"{prefix}_accept", seed, gen), i) for i in range(cfg.n_accept)],
            "retain": [orig_task(env, (f"{prefix}_retain", seed, gen), i) for i in range(cfg.n_retain)]}


def unit_id(t):
    return f"{t['split']}#{t['i']}"


def run_generation(arm, gen, env, model, space, store, updater_of, obj, verifier, cfg, data, registry, alpha_seq, theta_g1, ref_norms=None):
    """Build candidates from the head, select on 'select', verify on 'accept'/'retain', commit or reject."""
    import time
    t0 = time.process_time()
    iface = IFACES[getattr(cfg, "iface", "I0")]
    theta_t = store.theta(store.head); selfspace = SelfSpace(theta_g1, iface, ref_norms)
    radius = cfg.radius_rel * float(flat(theta_g1).norm())
    cands = {"no_change": [torch.zeros_like(t) for t in theta_t]}; plog = {}
    for b, tasks in enumerate(data["construct"]):
        if arm == "B":                                                   # explicitly labelled external baseline
            for lr in cfg.adamw_lrs:
                prop, lg = propose_adamw(env, model, space, obj, theta_t, tasks, cfg.K_self, lr, iface=iface)
                plog[f"b{b}_lr{lr}"] = {"log": lg, "proposal_norm": float(flat(prop).norm())}
                cands[f"b{b}_lr{lr}"] = project_ball(prop, radius)
            continue
        if arm == "G":                                                   # Task 9F: calibrated gradient-descent control
            for lr in cfg.gd_lrs:
                prop, lg = propose_gd(env, model, space, obj, theta_t, tasks, cfg.K_self, lr, iface=iface)
                plog[f"b{b}_gd{lr}"] = {"log": lg, "proposal_norm": float(flat(prop).norm())}
                cands[f"b{b}_gd{lr}"] = project_ball(prop, radius)
            continue
        if cfg.scale_mode == "post":
            prop, lg = propose_learned(env, model, space, updater_of(store), obj, theta_t, tasks, cfg.K_self, selfspace)
            plog[f"b{b}"] = {"log": lg, "proposal_norm": float(flat(prop).norm())}
            for c in cfg.scales:
                cands[f"b{b}_x{c}"] = project_ball([c * p for p in prop], radius)
        else:
            for c in cfg.scales:
                prop, lg = propose_learned(env, model, space, updater_of(store), obj, theta_t, tasks, cfg.K_self, selfspace, inner_scale=c)
                plog[f"b{b}_in{c}"] = {"log": lg, "proposal_norm": float(flat(prop).norm())}
                cands[f"b{b}_in{c}"] = project_ball(prop, radius)
    t_prop = time.process_time() - t0
    grad_evals = sum(v["log"]["grad_task_evals"] for v in plog.values())
    # selection on fresh 'select' tasks (never used to construct)
    construction_units = {unit_id(t) for ts in data["construct"] for t in ts}
    assert not construction_units & {unit_id(t) for t in data["select"] + data["accept"] + data["retain"]}
    sel = {}
    for name, d in cands.items():
        set_editable(obj, [a + b for a, b in zip(theta_t, d)], iface)
        sel[name] = float(np.mean([m["aulc"] for m in verifier.metrics(env, model, space, obj, data["select"])]))
    best = min(sel, key=lambda n: (sel[n], n != "no_change"))           # ties keep no-change
    t_sel = time.process_time() - t0 - t_prop
    out = {"arm": arm, "gen": gen, "head_before": store.head, "selection_aulc": sel, "selected": best, "proposals": plog,
           "cpu_s_proposals": t_prop, "cpu_s_selection": t_sel, "n_candidates": len(cands), "grad_task_evals": grad_evals,
           "curve_task_evals_selection": len(cands) * len(data["select"]), "curve_task_evals_acceptance": 0, "retention_task_evals": 0,
           "selected_vec": flat(cands[best]).tolist()}
    if best == "no_change":
        set_editable(obj, theta_t, iface)                                  # restore the object to the head (selection moved it)
        out.update(decision="no_change_selected", head_after=store.head); out["cpu_s"] = time.process_time() - t0
        return out
    cand_theta = [a + b for a, b in zip(theta_t, cands[best])]
    vid = store.propose(cand_theta, gen, {"arm": arm, "candidate": best})
    wid = f"{arm}_g{gen}"
    registry.open(wid, store.head, [vid], f"selfmod-{arm}", frozen_step=gen, construction_units=construction_units)
    set_editable(obj, theta_t, iface); m_inc = verifier.metrics(env, model, space, obj, data["accept"]); r_inc = verifier.retention(env, model, space, obj, data["retain"])
    set_editable(obj, cand_theta, iface); m_c = verifier.metrics(env, model, space, obj, data["accept"]); r_c = verifier.retention(env, model, space, obj, data["retain"])
    for t, a, b in zip(data["accept"], m_inc, m_c):
        registry.add(EvidenceRecord(wid, store.head, (vid,), f"selfmod-{arm}", "decision", unit_id(t), gen, gen, {vid: {"aulc": a["aulc"] - b["aulc"]}}))
    for t, a, b in zip(data["retain"], r_inc, r_c):
        registry.add(EvidenceRecord(wid, store.head, (vid,), f"selfmod-{arm}", "retention", unit_id(t), gen, gen, {vid: {"retention": a - b}}))
    out["curve_task_evals_acceptance"] = 2 * len(data["accept"]); out["retention_task_evals"] = 2 * len(data["retain"])
    out["acceptance_metrics"] = {"incumbent": m_inc, "candidate": m_c, "ret_incumbent": r_inc, "ret_candidate": r_c}
    prov = verifier.provisional(m_inc, m_c, r_inc, r_c)
    cert = verifier.certify(wid, store.head, vid, alpha_seq.next_level(), m_inc, m_c, r_inc, r_c)
    out.update(provisional=prov, certification=cert, candidate_vid=vid)
    if prov["accept"]:
        store.commit(vid, {"accepted": vid, "incumbent": out["head_before"], "kind": "provisional_experimental",
                           "certified": cert["certified"], "verifier": verifier.cfg.key()})
        out["decision"] = "accepted_provisional" + ("_and_certified" if cert["certified"] else "_not_certified")
    else:
        store.reject(vid, "provisional verification failed"); out["decision"] = "rejected"
    set_editable(obj, store.theta(store.head), iface)
    out["head_after"] = store.head; out["cpu_s"] = time.process_time() - t0
    return out
