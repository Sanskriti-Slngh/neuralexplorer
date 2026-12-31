"""Typed editors with a shared contract (TASK10_DESIGN.md section 3.3).

  propose(view, system, diag_vec, rng, n) -> [Modification]   (parented on `system`; authorised scope only)
  learn(records)                                              (from its OWN past outcomes: (diag_vec, modification, reward))
  policy                                                       (its proposal parameters: versioned state, modifiable)

ConfigEditor serves learning / execution / tools / workspace: a learned proposal policy over the component's typed
settings. It starts UNINFORMED (zero feature weights, uniform parameter preferences, broad step size); no failure-to-fix
table exists. WeightEditor is the existing 9D-9G learned self-modification of the generator (recursive: the current
system's generator proposes; frozen: the root generator proposes).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from srsi_gsm import modification as M, system as SY
from srsi_meta import selfmod as S


class ConfigEditor:
    def __init__(self, component, n_feat, sigma=0.35, n_change=(1, 2), schema=None, frozen=False):
        self.component, self.name = component, f"{component}_editor"
        self.schema = SY.SCHEMA if schema is None else schema
        self.frozen = frozen                                           # frozen-editor control: policy never learns
        self.params = sorted(p for p in self.schema if p.startswith(component + "."))
        self.policy = {"pref": np.zeros(len(self.params)),            # parameter-choice logits
                       "W": np.zeros((len(self.params), n_feat)),     # feature-conditioned mean step (unit scale)
                       "b": np.zeros(len(self.params)),
                       "sigma": float(sigma), "n_change": tuple(n_change), "lr": 0.5,
                       "move_mix": (1 / 3, 1 / 3, 1 / 3)}

    def _choose_params(self, rng):
        p = np.exp(self.policy["pref"] - self.policy["pref"].max()); p /= p.sum()
        k = int(rng.integers(self.policy["n_change"][0], self.policy["n_change"][1] + 1))
        return list(rng.choice(len(self.params), size=min(k, len(self.params)), replace=False, p=p))

    def _new_value(self, j, cur, f, rng):
        path = self.params[j]; kind, dom = self.schema[path]
        if kind == "cat":
            others = [v for v in dom if v != cur]
            return others[int(rng.integers(len(others)))]
        lo, hi = dom; u = (float(cur) - lo) / (hi - lo)
        mu = float(self.policy["W"][j] @ f + self.policy["b"][j])
        mix = self.policy.get("move_mix", (1 / 3, 1 / 3, 1 / 3))             # local step / uniform resample / domain edge
        for _ in range(8):
            mode = rng.choice(3, p=np.array(mix) / sum(mix))
            if mode == 0:
                u2 = float(np.clip(u + mu + self.policy["sigma"] * rng.standard_normal(), 0.0, 1.0))
            elif mode == 1:
                u2 = float(rng.uniform())
            else:
                u2 = float(rng.integers(2))
            v = lo + u2 * (hi - lo)
            v = int(round(v)) if kind == "int" else float(v)
            if v != cur:
                return v
        return cur

    def propose(self, view, system, f, rng, n):
        cfg = system.cfg; out = []
        informed = bool(np.any(self.policy["W"]) or np.any(self.policy["b"]))
        for _ in range(n):
            ch = {}
            for j in self._choose_params(rng):
                v = self._new_value(j, cfg[self.params[j]], f, rng)
                if v != cfg[self.params[j]]:
                    ch[self.params[j]] = v
            if not ch:
                continue
            top = np.argsort(-np.abs(f))[:3]
            why = ("policy step conditioned on diagnosis features " + ", ".join(map(str, top))) if informed else "exploratory proposal (uninformed policy)"
            out.append(M.config_mod(system, self.component, self.name, ch, rationale=why, evidence={"diag": f.tolist()}))
        return out

    def learn(self, records):
        """records: [(f, mod, reward)]. Parameter preferences: reward-centred update for the parameters a proposal changed.
        Mean step: reward-weighted ridge regression of the unit-scale change on the features (positive rewards only)."""
        if not records or self.frozen:
            return
        base = float(np.mean([r for _, _, r in records]))
        for f, mod, r in records:
            for p in mod.paths():
                self.policy["pref"][self.params.index(p)] += self.policy["lr"] * (r - base) / (abs(base) + 1e-3)
        for j, path in enumerate(self.params):
            kind, dom = self.schema[path]
            if kind == "cat":
                continue
            rows = [(f, (float(new) - float(old)) / (dom[1] - dom[0]), r) for f, mod, r in records for (p, old, new) in mod.changes if p == path and r > 0]
            if len(rows) < 2:
                continue
            F = np.array([np.append(x[0], 1.0) for x in rows]); y = np.array([x[1] for x in rows]); w = np.array([x[2] for x in rows]); w = w / w.sum()
            A = F.T @ (F * w[:, None]) + 1e-2 * np.eye(F.shape[1]); beta = np.linalg.solve(A, F.T @ (w * y))
            self.policy["W"][j], self.policy["b"][j] = beta[:-1], beta[-1]

    def state(self):
        return copy.deepcopy(self.policy)


class WeightEditor:
    """Generator self-modification (Task 9D-9G mechanism, unchanged): learned proposal from K_self = 2 steps of the
    updater's own rule on construction tasks, post-trajectory scales {0.01, 0.03, 0.1}, trust radius 0.10 |theta_root|."""
    component, name = "weights", "weights_editor"
    SCALES = (0.01, 0.03, 0.1)

    def __init__(self, ctx, recursive=True, k_self=2, radius_rel=0.10):
        from scripts import task9f as TF
        self.ctx, self.recursive, self.k_self = ctx, recursive, k_self
        self.upd, self.obj = TF.gen_for(ctx.space, "I1"), TF.gen_for(ctx.space, "I1")
        g1 = TF.gen_for(ctx.space, "I1")
        self.ss = S.SelfSpace(list(ctx.theta_root), ctx.iface, S.iface_ref_norms(g1, ctx.iface))
        self.radius = radius_rel * float(S.flat(list(ctx.theta_root)).norm())
        self.policy = {"scales": self.SCALES, "recursive": recursive}

    def propose(self, view, system, f, rng, n):
        ctx = self.ctx; th = [t.clone() for t in system.theta]
        S.set_editable(self.upd, th if self.recursive else list(ctx.theta_root), ctx.iface)
        tasks = view["construct"]; sc = list(self.policy["scales"])
        n_b = max(1, -(-n // len(sc)))                                # 9D rule: batches x scales (6 proposals = 2 x 3)
        n_b = min(n_b, len(tasks))
        batches = [tasks[i::n_b] for i in range(n_b)]
        out = []
        for bi, bt in enumerate(batches):
            S.set_editable(self.upd, th if self.recursive else list(ctx.theta_root), ctx.iface)
            d, lg = S.propose_learned(ctx.env, ctx.model, ctx.space, self.upd, self.obj, th, bt, self.k_self, self.ss)
            # analytic FE of the meta-gradients (not measured by system_adapt): K_self gradients x tasks x K = 8 steps x
            # (forward + backward = 3 FE) x 2 (first-order meta-backward through the trajectory)
            SY.cost_add("analytic_fe", float(self.k_self * len(bt) * 8 * 3 * 2))
            chosen = sc if n >= len(sc) else [sc[i] for i in sorted(rng.choice(len(sc), size=n, replace=False))]
            for s in chosen:
                dd = S.project_ball([s * x for x in d], self.radius)
                out.append(M.weight_mod(system, self.name, [a + b for a, b in zip(th, dd)],
                                        rationale=f"learned self-modification step x{s}, batch {bi} ({'recursive' if self.recursive else 'frozen root'} updater)",
                                        evidence={"cos_neg_grad": lg["cos_with_first_neg_grad"], "scale": s, "batch": bi}))
        return out[:max(n, 1)] if n < len(out) else out

    def learn(self, records):
        return None                                                # its policy IS the generator: changed only by weight edits

    def state(self):
        return dict(self.policy)


def make_editors(ctx, n_feat, recursive_weights=True, frozen=False):
    eds = {c: ConfigEditor(c, n_feat, frozen=frozen) for c in ("learning", "execution", "tools", "workspace")}
    eds["weights"] = WeightEditor(ctx, recursive=recursive_weights)
    return eds
