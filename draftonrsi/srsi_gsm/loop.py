"""One improvement generation (TASK10_DESIGN.md section 3): diagnose -> select strategy -> propose -> choose on selection
data (generator side) -> independent verification on sealed data -> commit / reject -> record -> learn.

Every generator-side step receives only verify.generator_view(data). The verifier's decision object is the only thing
that can commit a version (GenVersionStore.commit requires decision['accepted'] == vid).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from srsi_gsm import diagnose as DG, modification as M, system as SY, verify as V


class ExperienceLog:
    """Append-only record of every generation: diagnosis, choice, proposals, measurements, decision."""

    def __init__(self, path=None):
        self.rows, self.path = [], Path(path) if path else None

    def add(self, row):
        self.rows.append(row)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")


def run_generation(ctx, store, selector, editors, verifier, data, gen, rng, log, n_props=3, feature_kind="behaviour",
                   certify_window=None, view="Q", allowed=None, compose=False):
    t0 = time.process_time()
    gv = V.generator_view(data); vw = view
    head = store.system(store.head)
    rep = DG.diagnose(ctx, head, gv["diag"], gv["experience"], version=2 if feature_kind in ("full", "behaviour_v2") else 1)
    f = DG.vector(rep, feature_kind, head)
    s = selector.choose(f, rng) if allowed is None else selector.choose_among(f, allowed, rng)
    row = {"gen": gen, "head": store.head, "diagnosis": rep, "strategy": s, "proposals": [], "decision": None}
    if s == "none":
        row["outcome"] = "no_change"; log.add(row); return row
    mods = editors[s].propose(gv, head, f, rng, n_props)
    mem_h = SY.build_memory(ctx, head, gv["experience"])
    m_head = verifier.metrics_view(vw, ctx, head, gv["select"], mem_h)
    best, best_gain, recs = None, 0.0, []
    for mod in mods:
        cand = M.apply(head, mod)
        mc = verifier.metrics_view(vw, ctx, cand, gv["select"], SY.build_memory(ctx, cand, gv["experience"]))
        g = V.mean_gain(m_head, mc)
        recs.append((f, mod, g)); row["proposals"].append({"describe": mod.describe(), "rationale": mod.rationale, "select_gain": g})
        if g > best_gain:
            best, best_gain = (mod, cand), g
    editors[s].learn(recs)
    selector.update(f, s, best_gain if best else max([r for _, _, r in recs], default=0.0))
    if compose and best is not None and s != "weights":                 # E+comp: best single of a second strategy, composed
        rest = tuple(x for x in (allowed or ("weights", "learning", "execution", "tools", "workspace")) if x not in (s, "weights"))
        s2 = selector.choose_among(f, rest, rng) if hasattr(selector, "choose_among") else "none"
        if s2 != "none":
            recs2, b2 = [], None
            for mod2 in editors[s2].propose(gv, head, f, rng, n_props):
                c2 = M.apply(head, mod2); g2 = V.mean_gain(m_head, verifier.metrics_view(vw, ctx, c2, gv["select"], SY.build_memory(ctx, c2, gv["experience"])))
                recs2.append((f, mod2, g2))
                if g2 > 0 and (b2 is None or g2 > b2[1]):
                    b2 = (mod2, g2)
            editors[s2].learn(recs2)
            if b2 is not None and set(best[0].paths()).isdisjoint(b2[0].paths()):
                comp, cc = M.compose(head, [(best[0].component, best[0].editor, {p: n for p, _, n in best[0].changes}),
                                            (b2[0].component, b2[0].editor, {p: n for p, _, n in b2[0].changes})])
                gc = V.mean_gain(m_head, verifier.metrics_view(vw, ctx, cc, gv["select"], SY.build_memory(ctx, cc, gv["experience"])))
                row["composite"] = {"members": [best[0].describe(), b2[0].describe()], "select_gain": gc, "singles": [best_gain, b2[1]]}
                if gc > best_gain:
                    best, best_gain = (comp, cc), gc
    if best is None:
        row["outcome"] = "no_candidate_improved_on_selection"; log.add(row); return row
    mod, cand = best
    desc = mod.describe() if hasattr(mod, "describe") else " + ".join(m_.describe() for m_ in mod.mods)
    vid = store.propose(cand, gen, meta={"component": mod.component, "editor": getattr(mod, "editor", "composite"), "describe": desc,
                                         "rationale": getattr(mod, "rationale", "composite of two editors' best single proposals")})
    dec = verifier.decide(ctx, head, cand, data["accept"], data["retain"], gv["experience"], certify_window, view=vw)
    if dec["accept"]:
        store.commit(vid, {"accepted": vid, **{k: v for k, v in dec.items() if k != "certification"}})
    else:
        store.reject(vid, "verifier: provisional criteria not met")
    row.update(outcome="committed" if dec["accept"] else "rejected", version=vid, decision=dec, select_gain=best_gain,
               cpu_s=time.process_time() - t0)
    log.add(row)
    return row
