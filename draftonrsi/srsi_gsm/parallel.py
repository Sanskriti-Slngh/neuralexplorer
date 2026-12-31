"""Parallel hypothesis generation with independent verification (TASK10_PREREG_AMENDMENT6.md).

One generation, from the SAME head:
  1 Generate  every editor proposes n_per_editor modifications (weights, learning, execution, tools, workspace)
  2 Predict   each editor records its predicted selection gain (mean, sd) for its proposal: recorded, never used to choose
  3 Verify    every candidate is measured on the generation's SELECTION tasks (comparable data, generator side); the leading
              candidate (choice rule below) is tested once on independent ACCEPTANCE + retention data (verifier only, sealed)
  4 Commit    at most one modification; none if the leader fails the provisional rule or no candidate improved on selection
  5 Learn     every editor learns from ITS OWN candidates' selection gains; the accept bit of the leader is logged
Choice rules: 'measured' (best selection gain; the default), 'random' (uniform among candidates with gain > 0),
'fixed:<editor>' (that editor's candidate), 'composite' (all positive candidates composed: multiple simultaneous changes).
"""
from __future__ import annotations

import time

import numpy as np

from srsi_gsm import diagnose as DG, modification as M, selector as SEL, system as SY, verify as V


class EditorPredictor:
    """Per-editor Bayesian ridge of its proposals' selection gain on the diagnosis vector: prediction = (mean, sd)."""

    def __init__(self, n_feat, lam=10.0, noise=0.05):
        self.A, self.b, self.noise, self.n = lam * np.eye(n_feat + 1), np.zeros(n_feat + 1), noise, 0

    def predict(self, f):
        z = np.append(np.tanh(np.asarray(f, float)), 1.0); Ai = np.linalg.inv(self.A)
        return float(Ai @ self.b @ z), float(np.sqrt(self.noise ** 2 + self.noise ** 2 * z @ Ai @ z))

    def update(self, f, y):
        z = np.append(np.tanh(np.asarray(f, float)), 1.0); self.A += np.outer(z, z); self.b += y * z; self.n += 1


def _compose_positive(head, cands):
    """Compose every positive candidate (one per editor, in fixed editor order); a weight change is applied last."""
    cfg_specs, weight = [], None
    for c in cands:
        if c["mod"].component == "weights":
            weight = c["mod"]
        else:
            cfg_specs.append((c["mod"].component, c["mod"].editor, {p: n for p, _, n in c["mod"].changes}))
    sysm, mods = head, []
    if cfg_specs:
        comp, sysm = M.compose(head, cfg_specs); mods = list(comp.mods)
    if weight is not None:
        wm = M.weight_mod(sysm, "weights_editor", weight.changes[0][2]); sysm = M.apply(sysm, wm); mods.append(wm)
    return sysm, M.Composite(tuple(mods))


def run_generation_parallel(ctx, store, editors, predictors, verifier, data, gen, rng, log, choice="measured", view="Q",
                            n_per_editor=1, feature_kind="full"):
    t0 = time.process_time(); c0 = SY.cost_snapshot()
    gv = V.generator_view(data); head = store.system(store.head)
    with SY.cost("diagnosis"):
        rep = DG.diagnose(ctx, head, gv["diag"], gv["experience"], version=2)
    f = DG.vector(rep, feature_kind, head)
    with SY.cost("candidate_evaluation"):
        mem_h = SY.build_memory(ctx, head, gv["experience"]); m_head = verifier.metrics_view(view, ctx, head, gv["select"], mem_h)
    cands, row = [], {"gen": gen, "head": store.head, "choice_rule": choice, "view": view, "candidates": [], "outcome": None}
    for s in SEL.STRATS:                                                  # 1 Generate (same head for every editor)
        with SY.cost("proposal"):
            mods = editors[s].propose(gv, head, f, rng, n_per_editor)
        for mod in mods[:n_per_editor]:
            pred_mu, pred_sd = predictors[s].predict(f)                    # 2 Predict (recorded only)
            cand = M.apply(head, mod)
            with SY.cost("candidate_evaluation"):
                mc = verifier.metrics_view(view, ctx, cand, gv["select"], SY.build_memory(ctx, cand, gv["experience"]))
            g, gk = V.mean_gain(m_head, mc), V.mean_gain(m_head, mc, "k16")
            cands.append({"editor": s, "mod": mod, "cand": cand, "gain": g, "k16_gain": gk, "pred": (pred_mu, pred_sd)})
            row["candidates"].append({"editor": s, "describe": mod.describe(), "select_gain": g, "select_k16_gain": gk,
                                      "predicted_mean": pred_mu, "predicted_sd": pred_sd})
    for c in cands:                                                       # 5 Learn (own selection outcomes only)
        editors[c["editor"]].learn([(f, c["mod"], c["gain"])]); predictors[c["editor"]].update(f, c["gain"])
    ok = [c for c in cands if c["gain"] > 0 and c["k16_gain"] >= -0.005]
    leader = None                                                          # 3 Verify: choose the leader by MEASUREMENT
    if choice == "measured" and ok:
        c = max(ok, key=lambda c: c["gain"]); leader = (c["mod"], c["cand"], c["editor"], c["gain"])
    elif choice == "random" and ok:
        c = ok[int(rng.integers(len(ok)))]; leader = (c["mod"], c["cand"], c["editor"], c["gain"])
    elif choice.startswith("fixed:"):
        c = next((c for c in ok if c["editor"] == choice.split(":", 1)[1]), None)
        leader = (c["mod"], c["cand"], c["editor"], c["gain"]) if c else None
    elif choice == "composite" and ok:
        if len(ok) == 1:
            c = ok[0]; leader = (c["mod"], c["cand"], c["editor"], c["gain"])
        else:
            cs, comp = _compose_positive(head, sorted(ok, key=lambda c: SEL.STRATS.index(c["editor"])))
            with SY.cost("candidate_evaluation"):
                mc = verifier.metrics_view(view, ctx, cs, gv["select"], SY.build_memory(ctx, cs, gv["experience"]))
            gc = V.mean_gain(m_head, mc); row["composite"] = {"members": [c["editor"] for c in ok], "select_gain": gc}
            if gc > 0:
                leader = (comp, cs, "+".join(c["editor"] for c in ok), gc)
    row["process_select_evals"] = (len(cands) + (1 if "composite" in row else 0) + 1) * len(gv["select"])
    if leader is None:
        row.update(outcome="no_candidate", cpu_s=time.process_time() - t0, discovery_cost=SY.cost_diff(c0, SY.cost_snapshot())); log.add(row); return row
    mod, cand, who, g = leader
    desc = mod.describe() if hasattr(mod, "describe") else " + ".join(m.describe() for m in mod.mods)
    vid = store.propose(cand, gen, meta={"component": who, "describe": desc})
    with SY.cost("verification"):
        dec = verifier.decide(ctx, head, cand, data["accept"], data["retain"], gv["experience"], view=view)   # independent acceptance
    if dec["accept"]:                                                     # 4 Commit (at most one)
        store.commit(vid, {"accepted": vid, **dec})
    else:
        store.reject(vid, "verifier: provisional criteria not met")
    row.update(outcome="committed" if dec["accept"] else "rejected", leader=who, leader_select_gain=g, decision=dec,
               process_accept_evals=2 * (len(data["accept"]) + len(data["retain"])), cpu_s=time.process_time() - t0,
               discovery_cost=SY.cost_diff(c0, SY.cost_snapshot()))
    log.add(row)
    return row
