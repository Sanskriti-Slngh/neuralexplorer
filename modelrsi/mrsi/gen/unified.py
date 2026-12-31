"""The unified generator (docs/UNIFIED_GENERATOR_DESIGN.md §4-§9). Same interface as generator.ModelGenerator: propose(system, runs,
log, seed) -> dict, plus learn(record) for practice outcomes.

One generation:
  1. state       rich evidence and numbers from the generator's own practice runs (gen/state.py)
  2. prompt      evidence + the operator library rendered from the registry view + similar past practice outcomes + this run's history
  3. propose     think once, then K candidate replies decoded in one batch from one shared prefilled cache (llm.py propose mode)
  4. parse       strict, registry-generated grammar (gen/grammar.py); every candidate is applied through the registry, so only legal
                 systems survive; level 2/3 items are refused and gaps recorded
  5. candidates  + no change, + the data-driven fixed default (best change across past practice states), duplicates removed;
                 functional duplicates merged when a probe is available (behaviour vectors, not parameter differences)
  6. rank        value model (gen/value.py): lower confidence bound; Thompson sample only to explore
  7. return      the ranked list; the caller measures the top `checks` on practice units and calls learn() with each outcome.
Nothing here can reach the verifier, its data, the admission policy or budgets: it holds a registry for apply/view only."""
import hashlib
import json

import numpy as np

from ..ops.registry import edit_for
from ..verify.spec import digest
from .grammar import FORMAT, parse, render_library
from .memory import ExperienceMemory
from .state import build_state
from .value import BayesRidge, candidate_features, features, hidden_projection

INTRO = ("A small language model learns a series of new concepts from worked examples. You improve HOW it learns and answers, by "
         "choosing changes from an operator library. First find the cause of the most important failure in the evidence; then propose "
         "changes that address that cause.")
def _seed(*parts):
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest(), 16) % 2 ** 31


MS_GEN = 2.1   # the evaluator's fixed price per generated token (evaluate.MS_GEN), so generator compute is in the same units


class UnifiedGenerator:
    def __init__(self, llm, registry, memory=None, value=None, K=6, temperature=0.8, thinking=True, think_tokens=768, answer_tokens=384,
                 explore=0.25, probe=None, merge_corr=0.98, use_hidden=False, history=8):
        self.llm, self.R, self.K, self.T = llm, registry, K, temperature
        self.thinking, self.think_tokens, self.answer_tokens = thinking, think_tokens, answer_tokens
        self.memory = memory or ExperienceMemory()
        self.value = value or BayesRidge()
        self.explore, self.probe, self.merge_corr, self.use_hidden, self.history = explore, probe, merge_corr, use_hidden, history
        self._proj = None
        self.last = None

    # ---- prompt
    def prompt(self, state, log):
        L = [INTRO, "", "EVIDENCE", state.text, "", "OPERATOR LIBRARY (the only changes you may propose)", render_library(self.R.view())]
        past = self.memory.render(self.memory.similar(state.features))
        if past:
            L += ["", past]
        mine = [x for x in log if x.get("ops")][-self.history:]
        if mine:
            L += ["", "Changes tried on this learner so far and their measured practice effect:"]
            L += [f"- {'; '.join(f'{k} {json.dumps(a)}' for k, a in x['ops'])}: {100 * x.get('change', 0):+.1f} points" for x in mine]
        L += ["", f"Give {min(3, self.K)} different proposals, most promising first. If no operator can address a failure, say so under \"gaps\".", FORMAT]
        return "\n".join(L)

    # ---- one generation
    def propose(self, system, runs, log, seed, probes=None):
        rng = np.random.default_rng(_seed("rank", seed))
        state = build_state(runs, system)
        q = self.prompt(state, log)
        out = self.llm.propose(q, self.K, self.T, _seed("llm", seed), self.thinking, self.think_tokens, self.answer_tokens)
        props, refused, gaps = [], [], []
        for t in out["texts"]:
            p, r, g = parse(t, self.R, system)
            props += p; refused += r; gaps += g
        cands, seen = [], set()
        default = self.memory.best_change()
        pool = [{"changes": [], "rationale": "no change", "source": "none"}] + \
               ([{"changes": default, "rationale": "best change across earlier practice", "source": "default"}] if default else []) + \
               [{**p, "source": "model"} for p in props]
        for c in pool:
            sig = json.dumps(sorted(c["changes"], key=lambda x: x[0]), sort_keys=True)
            if sig in seen:
                continue
            seen.add(sig)
            if c["changes"]:
                try:
                    e = edit_for(system, c["changes"])
                    c["system"] = self.R.apply(system, e)
                    c["edit"] = e.as_dict()
                except Exception as x:        # illegal in combination (registry checks): not a candidate
                    refused.append({"proposal": c, "reason": f"registry: {x}"})
                    continue
            else:
                c["system"] = system
            cands.append(c)
        diversity = self._merge_functional(cands, system)
        hid = None
        if self.use_hidden and len(cands) > 1:
            hid = self.llm.embed(q, [json.dumps(c["changes"]) for c in cands])
            self._proj = self._proj if self._proj is not None else hidden_projection(len(hid[0]))
        for i, c in enumerate(cands):
            c["x"] = features(state.features, candidate_features(c["changes"], self.R, system), hid[i] if hid else None, self._proj)
            c["mean"], c["sd"] = self.value.predict(c["x"])
            c["lcb"] = c["mean"] - c["sd"]
            c["state_features"] = state.features.tolist()
        explore = rng.random() < self.explore
        key = (lambda c: self.value.thompson(c["x"], rng)) if explore else (lambda c: c["lcb"])
        ranked = sorted(cands, key=key, reverse=True)
        gen_tokens = out["tokens"]["thought"] + out["tokens"]["answers"]
        top = next((c for c in ranked if c["changes"]), None)
        self.last = {"state": state, "prompt": q}
        r = {"prompt": q, "thought": out.get("thought", ""), "replies": out["texts"], "valid_drafts": len(props), "refused": refused, "gaps": gaps,
             "diversity": diversity, "explored": explore, "generator_tokens": out["tokens"], "generator_cost": MS_GEN * gen_tokens / 1000,
             "ranked": [{k: v for k, v in c.items() if k != "x"} | {"features": c["x"].tolist()} for c in ranked],
             "state_features": state.features.tolist(), "category_offered": None}
        if top:
            r.update(changes=top["changes"], system=top["system"], edit=top["edit"], weakness=top.get("rationale", ""),
                     path="+".join(k for k, _ in top["changes"]), value=[a for _, a in top["changes"]])
        return r

    def _merge_functional(self, cands, system):
        """Merge candidates whose BEHAVIOUR (probe vector: per-example loss or score change) correlates above merge_corr with an earlier
        one. Without a probe, only identical changes are merged and diversity is reported as unmeasured."""
        if not self.probe:
            return {"measured": False, "candidates": len(cands)}
        keep, vecs, answers = [], [], []
        same = lambda v, w: (np.std(v) == 0 and np.std(w) == 0 and np.allclose(v, w)) or (np.std(v) > 0 and np.std(w) > 0 and np.corrcoef(v, w)[0, 1] > self.merge_corr)
        for c in cands:
            b = self.probe(c["system"], system)
            v, a = (np.asarray(b["losses"], np.float64), b.get("answers")) if isinstance(b, dict) else (np.asarray(b, np.float64), None)
            dup = next((j for j, w in enumerate(vecs) if same(v, w) and answers[j] == a), None)
            if dup is None:
                keep.append(c); vecs.append(v); answers.append(a)
            else:
                keep[dup].setdefault("merged", []).append(c["changes"])
        n = len(keep)
        cands[:] = keep
        corr = [np.corrcoef(a, b)[0, 1] for i, a in enumerate(vecs) for b in vecs[i + 1:] if np.std(a) > 0 and np.std(b) > 0]
        return {"measured": True, "candidates": n, "mean_pairwise_corr": float(np.mean(corr)) if corr else None}

    # ---- learning from PRACTICE outcomes only
    def learn(self, candidate, outcome, role):
        """candidate: an entry of propose()['ranked']; outcome: practice gain. Sealed verifier verdicts are refused by the memory."""
        self.memory.add(candidate["state_features"], candidate["changes"], outcome, role, candidate.get("rationale", ""))
        self.value.update(np.asarray(candidate["features"]), outcome)
