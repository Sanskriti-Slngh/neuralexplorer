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
import time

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
MS_FWD = 1.05 / 3   # a forward-only token (prefill, hidden-state embedding): a third of the evaluator's training price (forward + backward)


class UnifiedGenerator:
    def __init__(self, llm, registry, memory=None, value=None, K=6, temperature=0.8, thinking=True, think_tokens=768, answer_tokens=384,
                 explore=0.25, probe=None, merge_corr=0.98, use_hidden=False, history=8, per_reply=1, llm_mode="propose", diverse=True,
                 numeric_tokens=False, rank="value", value_proj=None):
        """numeric_tokens: pass the learner's last numeric snapshot to the server's bridge (soft tokens before the evidence).
        rank: "value" (value model, lower bound) or "model" (the language model's own order: the reasoning-only control).
        value_proj: a fitted projection of hidden states for the value model (Step 5 T3), used when use_hidden."""
        self.llm, self.R, self.K, self.T = llm, registry, K, temperature
        self.thinking, self.think_tokens, self.answer_tokens = thinking, think_tokens, answer_tokens
        self.memory = memory or ExperienceMemory()
        self.value = value or BayesRidge()
        self.explore, self.probe, self.merge_corr, self.use_hidden, self.history = explore, probe, merge_corr, use_hidden, history
        self.per_reply, self.llm_mode, self.diverse = per_reply, llm_mode, diverse
        self.numeric_tokens, self.rank = numeric_tokens, rank
        self._proj = value_proj                      # the projection the value model was trained with (None: none trained yet)
        self.last = None

    # ---- prompt
    def current(self, system):
        """Current value of every setting operator, and the components in use: what the model needs to propose real changes."""
        L = []
        for d in self.R.view():
            if d.kind == "setting":
                _, impl = self.R.runtime(d.key)
                L.append(f"{d.key} = {json.dumps(system[impl['family']][impl['setting']])}")
        comps = system.get("components", [])
        L.append("components: " + ("; ".join(f"{c['op']} {json.dumps(c['args'])}" for c in comps) if comps else "none"))
        return "\n".join(L)

    def starts(self):
        """Per-candidate beginning of the answer: one candidate is free, the others each focus on a different TAG of the registry's
        operators (tags come from the descriptors, so no category is written here). Diversity is structural, after one shared thought."""
        tags = sorted({t for d in self.R.view() for t in d.tags})
        focus = [None] + tags
        return ['{"proposals": [{"rationale": "' if f is None else f'{{"focus": "{f}", "proposals": [{{"rationale": "' for f in (focus * self.K)[:self.K]]

    def prompt(self, state, log, system):
        """Static parts first (instructions, operator library, reply format), so consecutive prompts share their beginning and the
        model server reuses its prefill (llm.PrefixCache); then the evidence and history of this generation."""
        L = [INTRO, "", "OPERATOR LIBRARY (the only changes you may propose)", render_library(self.R.view()), "", FORMAT, "",
             "CURRENT SYSTEM (a change must differ from these values)", self.current(system), ""]
        if self.numeric_tokens:
            from ..llm import MARK
            L += ["Learned encoding of the learner's gradients and optimiser state (read it together with the evidence): " + MARK, ""]
        L += ["EVIDENCE", state.text]
        past = self.memory.render(self.memory.similar(state.features))
        if past:
            L += ["", past]
        mine = [x for x in log if x.get("ops")][-self.history:]
        if mine:
            L += ["", "Changes tried on this learner so far and their measured practice effect:"]
            L += [f"- {'; '.join(f'{k} {json.dumps(a)}' for k, a in x['ops'])}: {100 * x.get('change', 0):+.1f} points" for x in mine]
        n = "one proposal" if self.per_reply == 1 else f"{self.per_reply} different proposals, most promising first"
        L += ["", f"Give {n}. If no operator can address a failure, say so under \"gaps\"."]
        return "\n".join(L)

    # ---- one generation
    def propose(self, system, runs, log, seed, probes=None, extra=None):
        """extra: further candidates ([changes]) scored in the SAME way (registry check, embedding, value model), e.g. for the
        speculative-verification ablation; they keep source "extra" and come after the model's own in generator order."""
        rng, tm, t0 = np.random.default_rng(_seed("rank", seed)), {}, time.perf_counter()
        state = build_state(runs, system)
        tm["state_s"], t0 = time.perf_counter() - t0, time.perf_counter()
        q = self.prompt(state, log, system)
        tm["prompt_s"], t0 = time.perf_counter() - t0, time.perf_counter()
        kw = {"mode": self.llm_mode} if self.llm_mode != "propose" else {"starts": self.starts()} if self.diverse else {}
        num = None
        if self.numeric_tokens and state.numeric is not None:
            num = {"sketch": state.numeric["sketch"][-1].tolist(), "stats": state.numeric["stats"][-1].tolist()}
            kw["numeric"] = num
        out = self.llm.propose(q, self.K, self.T, _seed("llm", seed), self.thinking, self.think_tokens, self.answer_tokens, **kw)
        tm["llm_s"], t0 = time.perf_counter() - t0, time.perf_counter()
        props, refused, gaps = [], [], []
        for t in out["texts"]:
            p, r, g = parse(t, self.R, system)
            props += p; refused += r; gaps += g
        tm["parse_s"], t0 = time.perf_counter() - t0, time.perf_counter()
        cands, seen = [], set()
        default = self.memory.best_change()
        pool = [{"changes": [], "rationale": "no change", "source": "none"}] + \
               ([{"changes": default, "rationale": "best change across earlier practice", "source": "default"}] if default else []) + \
               [{**p, "source": "model", "gen_index": k} for k, p in enumerate(props)] + \
               [{"changes": [tuple(x) for x in ch], "rationale": "", "source": "extra", "gen_index": 1000 + k} for k, ch in enumerate(extra or [])]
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
        tm["registry_s"], t0 = time.perf_counter() - t0, time.perf_counter()
        diversity = self._merge_functional(cands, system)
        tm["probe_s"], t0 = time.perf_counter() - t0, time.perf_counter()
        hid, emb_tokens = None, 0
        if self.use_hidden and len(cands) > 1:
            hid, emb_tokens = self.llm.embed(q, [json.dumps(c["changes"]) for c in cands], with_tokens=True, **({"numeric": num} if num else {}))
            if self._proj is None:
                if self.value.n > 0:                # a trained value model must get the representation it was trained on
                    raise ValueError("use_hidden with a trained value model needs its fitted value_proj; refusing a random substitute")
                self._proj = hidden_projection(len(hid[0]))
        for i, c in enumerate(cands):
            c["x"] = features(state.features, candidate_features(c["changes"], self.R, system), hid[i] if hid else None, self._proj)
            c["mean"], c["sd"] = self.value.predict(c["x"])
            c["lcb"] = c["mean"] - c["sd"]
            c["state_features"] = state.features.tolist()
        tm["embed_and_score_s"], t0 = time.perf_counter() - t0, time.perf_counter()
        explore = rng.random() < self.explore
        if self.rank == "model":                     # reasoning-only: keep the language model's order, no-change last
            ranked = [c for c in cands if c["changes"]] + [c for c in cands if not c["changes"]]
        else:
            w = self.value.sample(rng) if explore else None                 # one posterior draw per decision
            key = (lambda c: self.value.thompson(c["x"], rng, w)) if explore else (lambda c: c["lcb"])
            ranked = sorted(cands, key=key, reverse=True)
        gen_tokens = out["tokens"]["thought"] + out["tokens"]["answers"]
        fwd_tokens = out["tokens"].get("prefill", 0) + emb_tokens            # computed prefill (reused prefix tokens cost nothing) + embeddings
        top = next((c for c in ranked if c["changes"]), None)
        self.last = {"state": state, "prompt": q}
        tm["rank_s"] = time.perf_counter() - t0
        r = {"timing": tm, "llm_timing": out.get("timing", {}), "prompt": q, "thought": out.get("thought", ""), "replies": out["texts"], "valid_drafts": len(props), "refused": refused, "gaps": gaps,
             "diversity": diversity, "explored": explore, "generator_tokens": {**out["tokens"], "embedding": emb_tokens}, "generator_cost": (MS_GEN * gen_tokens + MS_FWD * fwd_tokens) / 1000,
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
        """candidate: an entry of propose()['ranked']; outcome: practice gain. Sealed verifier verdicts are refused by the memory.
        The reasoning-only control (rank="model") keeps no value model and no memory, by construction."""
        if self.rank == "model":
            if role != "practice":
                raise ValueError("only practice outcomes may be learned from")
            return
        self.memory.add(candidate["state_features"], candidate["changes"], outcome, role, candidate.get("rationale", ""))
        self.value.update(np.asarray(candidate["features"]), outcome)
