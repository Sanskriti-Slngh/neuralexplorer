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
                   certify_window=None):
    t0 = time.process_time()
    view = V.generator_view(data)
    head = store.system(store.head)
    rep = DG.diagnose(ctx, head, view["diag"], view["experience"])
    f = DG.vector(rep, feature_kind, head)
    s = selector.choose(f, rng)
    row = {"gen": gen, "head": store.head, "diagnosis": rep, "strategy": s, "proposals": [], "decision": None}
    if s == "none":
        row["outcome"] = "no_change"; log.add(row); return row
    mods = editors[s].propose(view, head, f, rng, n_props)
    mem_h = SY.build_memory(ctx, head, view["experience"])
    m_head = verifier.metrics_sys(ctx, head, view["select"], mem_h)
    best, best_gain, recs = None, 0.0, []
    for mod in mods:
        cand = M.apply(head, mod)
        mc = verifier.metrics_sys(ctx, cand, view["select"], SY.build_memory(ctx, cand, view["experience"]))
        g = V.mean_gain(m_head, mc)
        recs.append((f, mod, g)); row["proposals"].append({"describe": mod.describe(), "rationale": mod.rationale, "select_gain": g})
        if g > best_gain:
            best, best_gain = (mod, cand), g
    editors[s].learn(recs)
    selector.update(f, s, best_gain if best else max([r for _, _, r in recs], default=0.0))
    if best is None:
        row["outcome"] = "no_candidate_improved_on_selection"; log.add(row); return row
    mod, cand = best
    vid = store.propose(cand, gen, meta={"component": mod.component, "editor": mod.editor, "describe": mod.describe(), "rationale": mod.rationale})
    dec = verifier.decide(ctx, head, cand, data["accept"], data["retain"], view["experience"], certify_window)
    if dec["accept"]:
        store.commit(vid, {"accepted": vid, **{k: v for k, v in dec.items() if k != "certification"}})
    else:
        store.reject(vid, "verifier: provisional criteria not met")
    row.update(outcome="committed" if dec["accept"] else "rejected", version=vid, decision=dec, select_gain=best_gain,
               cpu_s=time.process_time() - t0)
    log.add(row)
    return row
