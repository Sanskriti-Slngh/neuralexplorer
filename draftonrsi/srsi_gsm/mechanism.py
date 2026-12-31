"""The discovery mechanism and its recursive modification (Amendment 1 section 4, Amendment 2 sections 4-5, Amendment 3).

Mechanism = strategy selector + editors (learned state) + MetaConfig (their LEARNING MECHANISM: ridge prior, Thompson
scale, feature groups, editor-policy learning rate, step size, move mix). Meta-modifications change MetaConfig only,
through the same Modification records (components meta.selector / meta.editor); they can never reach the verifier,
data roles, thresholds, trust region or budgets (no such setting exists in any schema; apply() refuses unknown paths).

imp@3 (one shot, fixed start, no commit): diagnose -> 3 slots, each its own selector draw and one proposal -> best on the
episode's selection tasks -> scored once on the episode's SEALED evaluation tasks. Common random numbers: every draw comes
from rng(episode key, slot), independent of the mechanism.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass

import numpy as np

from srsi_gsm import diagnose as DG, editors as ED, modification as M, selector as SEL, system as SY, verify as V

META_SCHEMA = {
    "meta.selector.log10_lam": ("float", (-1.0, 2.0)),
    "meta.selector.nu": ("float", (0.05, 2.0)),
    "meta.selector.thompson": ("cat", (False, True)),
    "meta.selector.use_trajectory": ("cat", (False, True)),
    "meta.selector.use_probes": ("cat", (False, True)),
    "meta.editor.lr": ("float", (0.05, 2.0)),
    "meta.editor.sigma": ("float", (0.05, 0.6)),
    "meta.editor.mix_local": ("float", (0.0, 1.0)),
    "meta.editor.mix_edge": ("float", (0.0, 1.0)),
}
META_DEFAULTS = {"meta.selector.log10_lam": 0.0, "meta.selector.nu": 0.5, "meta.selector.thompson": True,
                 "meta.selector.use_trajectory": True, "meta.selector.use_probes": True,
                 "meta.editor.lr": 0.5, "meta.editor.sigma": 0.35, "meta.editor.mix_local": 1 / 3, "meta.editor.mix_edge": 1 / 3}
TRAJ_IDX = [DG.FEATURES.index(k) for k in DG.BEHAVIOUR]
PROBE_IDX = [DG.FEATURES.index(k) for k in DG.PROBES]
CLIP_GAIN = 1.5                                        # imp@3 gains are reported on the verifier's native bounds [-1.5, 1.5]


@dataclass(frozen=True)
class MetaConfig:
    config: tuple

    @classmethod
    def make(cls, config=None):
        c = dict(META_DEFAULTS); c.update(config or {})
        for p, v in c.items():
            SY.validate_value(p, v, META_SCHEMA)
        return cls(tuple(sorted(c.items())))

    @property
    def cfg(self):
        return dict(self.config)

    @property
    def theta(self):
        return ()

    def hash(self):
        return hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()

    def with_changes(self, changes, theta=None):
        if theta is not None:
            raise M.UnauthorisedModification("a MetaConfig has no weights")
        c = self.cfg
        for p, v in changes.items():
            SY.validate_value(p, v, META_SCHEMA); c[p] = v
        return MetaConfig(tuple(sorted(c.items())))


def meta_editors(n_feat=1):
    """The learning-mechanism editor applied at the meta level: typed proposals over MetaConfig."""
    return {c: ED.ConfigEditor(c, n_feat, schema=META_SCHEMA) for c in ("meta.selector", "meta.editor")}


class Mechanism:
    def __init__(self, ctx, meta=None, feature_kind="behaviour", frozen_editors=False, editors=None):
        self.ctx, self.feature_kind = ctx, feature_kind
        self.n_feat = {"behaviour": len(DG.FEATURES), "full": len(DG.FULL_NAMES), "scores_only": 1}[feature_kind]
        self.meta = meta or MetaConfig.make()
        self.selector = SEL.LearnedSelector(self.n_feat)
        self.editors = editors if editors is not None else ED.make_editors(ctx, self.n_feat, frozen=frozen_editors)
        self._apply_meta(first=True)

    def _apply_meta(self, first=False):
        c = self.meta.cfg
        self.selector.set_lam(10.0 ** c["meta.selector.log10_lam"])
        self.selector.hyper["nu"], self.selector.hyper["thompson"] = c["meta.selector.nu"], c["meta.selector.thompson"]
        for s, e in self.editors.items():
            if isinstance(e, ED.ConfigEditor):
                e.policy["lr"], e.policy["sigma"] = c["meta.editor.lr"], c["meta.editor.sigma"]
                e.policy["move_mix"] = (c["meta.editor.mix_local"], 1 / 3, c["meta.editor.mix_edge"])

    def vec(self, rep):
        return DG.vector(rep, self.feature_kind)

    def _mask(self, f):
        if self.feature_kind != "behaviour":
            return f
        f = np.array(f, dtype=float); c = self.meta.cfg
        if not c["meta.selector.use_trajectory"]:
            f[TRAJ_IDX] = self.selector.mu[TRAJ_IDX]                # standardised value 0: feature group removed
        if not c["meta.selector.use_probes"]:
            f[PROBE_IDX] = self.selector.mu[PROBE_IDX]
        return f

    def choose(self, f, rng=None):
        return self.selector.choose(self._mask(f), rng)

    def choose_among(self, f, allowed, rng=None):
        return self.selector.choose_among(self._mask(f), allowed, rng)

    def update(self, f, s, y):
        self.selector.update(self._mask(f), s, y)

    def fit_pool(self, F, Y, lam=None):
        if lam is not None:
            self.meta = self.meta.with_changes({"meta.selector.log10_lam": float(np.log10(lam))}); self._apply_meta()
        self.selector.set_standardisation(F)
        for f, y in zip(F, Y):
            for j, s in enumerate(SEL.STRATS):
                self.update(f, s, float(y[j]))

    # ---- exact state (versioning / rollback)
    def state(self):
        return {"meta": list(self.meta.config), "selector": self.selector.state(),
                "editors": {s: e.state() for s, e in self.editors.items() if isinstance(e, ED.ConfigEditor)},
                "frozen": {s: getattr(e, "frozen", False) for s, e in self.editors.items()}}

    def load_state(self, st):
        self.meta = MetaConfig(tuple((p, v) for p, v in st["meta"]))
        sel = st["selector"]; self.selector.hyper = copy.deepcopy(sel["hyper"])
        self.selector.A = {k: v.copy() for k, v in sel["A"].items()}; self.selector.b = {k: v.copy() for k, v in sel["b"].items()}
        self.selector.mu, self.selector.sd = sel["mu"].copy(), sel["sd"].copy()
        for s, pol in st["editors"].items():
            self.editors[s].policy = copy.deepcopy(pol)

    def hash(self):
        st = self.state(); h = hashlib.sha256(json.dumps(st["meta"], sort_keys=True).encode())
        for s in SEL.STRATS:
            h.update(np.ascontiguousarray(st["selector"]["A"][s]).tobytes()); h.update(np.ascontiguousarray(st["selector"]["b"][s]).tobytes())
        h.update(st["selector"]["mu"].tobytes()); h.update(st["selector"]["sd"].tobytes())
        for s in sorted(st["editors"]):
            pol = st["editors"][s]
            for k in ("pref", "W", "b"):
                h.update(np.ascontiguousarray(pol[k]).tobytes())
            h.update(json.dumps({k: pol[k] for k in ("sigma", "lr", "move_mix", "n_change")}, sort_keys=True, default=str).encode())
        return h.hexdigest()

    def clone(self, meta=None):
        m = Mechanism.__new__(Mechanism); m.ctx, m.feature_kind, m.n_feat = self.ctx, self.feature_kind, self.n_feat
        m.selector = SEL.LearnedSelector(self.n_feat); m.editors = {}
        for s, e in self.editors.items():
            if isinstance(e, ED.ConfigEditor):
                e2 = ED.ConfigEditor(e.component, e.policy["W"].shape[1], frozen=e.frozen); m.editors[s] = e2
            else:
                m.editors[s] = e                                    # the weight editor has no learned policy state
        m.meta = self.meta; m.load_state(self.state())
        if meta is not None:
            m.meta = meta; m._apply_meta()
        return m


class MechVersionStore:
    """Exact mechanism versions; commit requires the verifier's decision naming the version (as GenVersionStore)."""

    def __init__(self, mech):
        self.versions = {"M0": {"parent": None, "status": "committed", "hash": mech.hash()}}; self._st = {"M0": copy.deepcopy(mech.state())}
        self.head = "M0"; self.n = 0

    def propose(self, mech, meta=None):
        self.n += 1; vid = f"m{self.n}_{mech.hash()[:10]}"
        self.versions[vid] = {"parent": self.head, "status": "provisional", "hash": mech.hash(), "meta": meta or {}}
        self._st[vid] = copy.deepcopy(mech.state()); return vid

    def commit(self, vid, decision):
        v = self.versions[vid]
        if v["status"] != "provisional" or v["parent"] != self.head or decision.get("accepted") != vid:
            raise ValueError("commit needs a provisional child of the head and a matching acceptance decision")
        v["status"] = "committed"; v["decision"] = decision; self.head = vid

    def reject(self, vid, reason):
        self.versions[vid].update(status="rejected", reason=reason)

    def rollback(self, reason):
        if self.head == "M0":
            raise ValueError("cannot roll back the root")
        v = self.versions[self.head]; v.update(status="rolled_back", reason=reason); self.head = v["parent"]

    def state(self, vid):
        return copy.deepcopy(self._st[vid])


# ---------------------------------------------------------------- one-shot imp@3 with common random numbers
_DIAG, _START = {}, {}


def _key_int(key):
    return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "little")


def episode_diag(ctx, ep):
    k = (ep["id"], ep["start"].hash())
    if k not in _DIAG:
        gv = V.generator_view(ep["data"]); _DIAG[k] = DG.diagnose(ctx, ep["start"], gv["diag"], gv["experience"])
    return _DIAG[k]


def _start_metrics(ctx, v, ep, view):
    k = (ep["id"], ep["start"].hash(), view)
    if k not in _START:
        gv = V.generator_view(ep["data"]); mem = SY.build_memory(ctx, ep["start"], gv["experience"])
        sel = v.metrics_view(view, ctx, ep["start"], gv["select"], mem)
        with V.verifier_context():
            A, R = ep["data"]["accept"].get(), ep["data"]["retain"].get()
            ev = v.metrics_view(view, ctx, ep["start"], A, mem); rt = v.retention_view(view, ctx, ep["start"], R, mem)
        _START[k] = (sel, ev, rt)
    return _START[k]


def _summ(ev, rt, ev0, rt0):
    """Per-episode outcomes of the chosen system vs the start: gains on native bounds, plus the residual means used by the
    certification window (unclipped = verifier clip 1.5, and clipped at 0.5 identically for every system)."""
    return {"aulc_gain": float(np.mean([a["aulc"] - b["aulc"] for a, b in zip(ev0, ev)])),
            "k16_gain": float(np.mean([a["k16"] - b["k16"] for a, b in zip(ev0, ev)])),
            "ret_gain": float(np.mean(np.array(rt0) - np.array(rt))),
            "k16_res": float(np.mean([b["k16"] for b in ev])), "ret_res": float(np.mean(rt)),
            "k16_res_c05": float(np.mean([min(b["k16"], 0.5) for b in ev])), "ret_res_c05": float(np.mean([min(x, 0.5) for x in rt]))}


def imp3(ctx, v, mech, ep, key, learn=False, view="Q", allowed=None, n_slots=3):
    """learn=True (training episodes only): the selector and editors update from SELECTION-set gains (generator side)."""
    gv = V.generator_view(ep["data"]); start = ep["start"]
    rep = episode_diag(ctx, ep); f = mech.vec(rep)
    sel0, ev0, rt0 = _start_metrics(ctx, v, ep, view)
    slots, best = [], None
    for j in range(n_slots):
        rng = np.random.default_rng([_key_int(key), j])
        s = mech.choose(f, rng) if allowed is None else mech.choose_among(f, allowed, rng)
        if s == "none":
            slots.append({"strategy": "none"}); continue
        mods = mech.editors[s].propose(gv, start, f, rng, 1)
        if not mods:
            slots.append({"strategy": s, "mod": None}); continue
        cand = M.apply(start, mods[0])
        g = V.mean_gain(sel0, v.metrics_view(view, ctx, cand, gv["select"], SY.build_memory(ctx, cand, gv["experience"])))
        slots.append({"strategy": s, "describe": mods[0].describe(), "select_gain": g})
        if learn:
            mech.update(f, s, g); mech.editors[s].learn([(f, mods[0], g)])
        if g > 0 and (best is None or g > best[1]):
            best = (cand, g, s)
    if best is None:
        out = _summ(ev0, rt0, ev0, rt0)
    else:
        mem = SY.build_memory(ctx, best[0], gv["experience"])
        with V.verifier_context():
            A, R = ep["data"]["accept"].get(), ep["data"]["retain"].get()
            out = _summ(v.metrics_view(view, ctx, best[0], A, mem), v.retention_view(view, ctx, best[0], R, mem), ev0, rt0)
    out.update(slots=slots, chosen=best[2] if best else "none", episode=ep["id"])
    return out


# ---------------------------------------------------------------- paired provisional rule (Amendment 1 section 4.4)
def provisional_meta_rule(inc_runs, cand_runs, selection_win):
    d = np.array([c["aulc_gain"] - i["aulc_gain"] for i, c in zip(inc_runs, cand_runs)])
    dk = np.array([c["k16_gain"] - i["k16_gain"] for i, c in zip(inc_runs, cand_runs)])
    dr = np.array([c["ret_gain"] - i["ret_gain"] for i, c in zip(inc_runs, cand_runs)])
    inc_mean = float(np.mean([i["aulc_gain"] for i in inc_runs]))
    delta_min = max(0.01, 0.05 * inc_mean)
    n_pos = int(np.sum(d > 0)); need = int(np.ceil(10 * len(d) / 16))
    dec = {"mean_d": float(d.mean()), "delta_min": delta_min, "n_positive": n_pos, "n": int(len(d)), "need_positive": need,
           "k16_diff": float(dk.mean()), "ret_diff": float(dr.mean()), "selection_win": bool(selection_win)}
    dec["accept"] = bool(dec["mean_d"] >= delta_min and n_pos >= need and dec["k16_diff"] >= -0.005 and dec["ret_diff"] >= -0.01 and selection_win)
    return dec


def decide_meta(ctx, v, inc, cand, acceptance, key, selection_win):
    """acceptance: a Sealed list of meta-acceptance episodes (fresh per decision). Paired, common random numbers."""
    with V.verifier_context():
        eps = acceptance.get()
    inc_runs = [imp3(ctx, v, inc, ep, (key, ep["id"])) for ep in eps]
    cand_runs = [imp3(ctx, v, cand, ep, (key, ep["id"])) for ep in eps]
    dec = provisional_meta_rule(inc_runs, cand_runs, selection_win)
    dec["runs"] = {"inc": [{k: r[k] for k in ("aulc_gain", "k16_gain", "ret_gain", "chosen")} for r in inc_runs],
                   "cand": [{k: r[k] for k in ("aulc_gain", "k16_gain", "ret_gain", "chosen")} for r in cand_runs]}
    return dec


def paired_imp(ctx, v, a, b, eps, key):
    ra = [imp3(ctx, v, a, ep, (key, ep["id"])) for ep in eps]; rb = [imp3(ctx, v, b, ep, (key, ep["id"])) for ep in eps]
    return ra, rb
