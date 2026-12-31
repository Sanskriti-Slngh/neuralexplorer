"""Experience memory (docs/UNIFIED_GENERATOR_DESIGN.md §4.6): append-only records of (state features, proposal, practice outcome).
Only PRACTICE outcomes are accepted (role must be "practice"); a sealed verifier verdict is refused, so the generator cannot learn
what passes the verifier. Retrieval: the most similar past states (cosine on state features) with what was tried and what happened."""
import json
import os

import numpy as np


class MemoryError_(ValueError):
    pass


class ExperienceMemory:
    def __init__(self, path=None):
        self.path, self.rows = path, []
        if path and os.path.exists(path):
            self.rows = [json.loads(l) for l in open(path)]

    def add(self, features, changes, outcome, role, note=""):
        if role != "practice":
            raise MemoryError_("only practice outcomes may be learned from")
        r = {"features": [float(x) for x in features], "changes": [[k, a] for k, a in changes], "outcome": float(outcome), "role": role, "note": note[:300]}
        self.rows.append(r)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(r) + "\n")
        return r

    def similar(self, features, k=4):
        if not self.rows:
            return []
        F = np.array([r["features"] for r in self.rows], np.float64)
        q = np.asarray(features, np.float64)
        sim = F @ q / (np.linalg.norm(F, axis=1) * np.linalg.norm(q) + 1e-9)
        return [self.rows[i] | {"similarity": float(sim[i])} for i in np.argsort(-sim)[:k]]

    def best_change(self, min_count=2):
        """The change with the best mean practice outcome across all states (seen at least min_count times): the data-driven fixed default."""
        agg = {}
        for r in self.rows:
            if r["changes"]:
                agg.setdefault(json.dumps(r["changes"], sort_keys=True), []).append(r["outcome"])
        good = [(np.mean(v), k) for k, v in agg.items() if len(v) >= min_count and np.mean(v) > 0]
        return [tuple(c) for c in json.loads(max(good)[1])] if good else None

    def render(self, rows):
        if not rows:
            return ""
        L = ["Earlier practice results in similar situations (similarity; changes; effect on the practice score):"]
        for r in rows:
            ch = "; ".join(f"{k} {json.dumps(a)}" for k, a in r["changes"]) or "no change"
            L.append(f"- {r['similarity']:.2f}; {ch}; {100 * r['outcome']:+.1f} points")
        return "\n".join(L)
