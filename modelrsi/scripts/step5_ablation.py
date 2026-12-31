"""Speculative-verification ablation (results/modelrsi/step5_pilot/PREREG.md, Amendment 1). Charged to the pilot ledger (12,000 GPU-s).

For each state (a learner's starting system on its practice unit), ONE candidate set: the gated generator's proposals (G3 if its gate
passed, else G2) + 2 random + 2 weight-operator candidates. Every candidate is probed (short run) AND fully checked on the practice unit,
so every ranker is judged on identical candidates with known outcomes:
  learned    value model, lower confidence bound (hidden states + features; prior from D2)     scoring cost: embedding tokens
  generator  the language model's own order                                                     scoring cost: none beyond generation
  probe      short-run probe score                                                              scoring cost: every probe
  random     mean over 200 random orders                                                        scoring cost: none
  exhaustive check everything (= the oracle best, at the full cost)
Output per ranker and budget b = 1..n checks: best verified gain among the top b (0 if none is positive) and the total verification cost
(b full checks + the ranker's scoring cost), in the evaluator's units. Raw per-candidate rows are kept."""
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from step5_pilot import CAP, ROOT, TransientLLM, gates, value_prior  # noqa: E402
from mrsi.ledger import Ledger, OverBudget, append, rows  # noqa: E402
from mrsi.verify.spec import digest  # noqa: E402

STATES = (100, 101, 102)


def curves(cands, probe_costs, emb_cost, check_cost):
    n, out = len(cands), {}
    true = [c["gain"] for c in cands]
    orders = {"learned": sorted(range(n), key=lambda i: -cands[i]["lcb"]), "generator": sorted(range(n), key=lambda i: cands[i]["gen_rank"]),
              "probe": sorted(range(n), key=lambda i: -cands[i]["probe_score"])}
    score_cost = {"learned": emb_cost, "generator": 0.0, "probe": sum(probe_costs)}
    for k, o in orders.items():
        out[k] = [{"b": b, "gain": max(0.0, max(true[i] for i in o[:b])), "cost": b * check_cost + score_cost[k]} for b in range(1, n + 1)]
    rng = random.Random(0)
    perms = [rng.sample(range(n), n) for _ in range(200)]
    out["random"] = [{"b": b, "gain": float(np.mean([max(0.0, max(true[i] for i in p[:b])) for p in perms])), "cost": b * check_cost} for b in range(1, n + 1)]
    out["exhaustive"] = [{"b": n, "gain": max(0.0, max(true)), "cost": n * check_cost}]
    return out


def run():
    from mrsi import tasks2
    from mrsi.evaluate import Evaluator
    from mrsi.gen.policies import _legal, random_candidates
    from mrsi.gen.probe import CostedProbe, ShortRunProbe
    from mrsi.gen.unified import UnifiedGenerator
    from mrsi.gen.zoo import healthy, zoo_learner
    from mrsi.improve import utility
    from mrsi.model import Reasoner
    from mrsi.ops.builtin import default_registry
    led, path, G = Ledger(f"{ROOT}/gpu_ledger.jsonl", CAP), f"{ROOT}/ablation.jsonl", gates()
    done = {r["state"] for r in rows(path)}
    R = default_registry()
    ev = Evaluator(Reasoner(), f"{ROOT}/cache", keep=60)
    probe = CostedProbe(ShortRunProbe(ev.R, tasks2))
    use3 = G["G3"]
    v, proj = value_prior("hidden" if use3 else "features")
    for u, i in enumerate(STATES):
        if i in done:
            continue
        try:
            led.check(1500)
        except OverBudget as e:
            print("stopped at the cap:", e); return
        t = time.perf_counter()
        try:
            start, _ = zoo_learner(i, R, base=None if i % 2 == 0 else healthy(R))
            base = ev.run(start, "gen_pilot", 10 + u)                    # units 10+ : not the pilot arms' units
            rng = random.Random(f"ablation/{i}")
            extra = [c["changes"] for c in random_candidates(R, start, rng, 2)]       # 2 random + 2 weight-operator candidates
            llm = TransientLLM(**({"bridge": G["bridge"]} if use3 else {}))
            # the learned ranker is the gated generator's own value model: G3's (hidden states + projection) if G3 passed, else G2's (features)
            gen = UnifiedGenerator(llm, R, K=6, explore=0.0, numeric_tokens=use3, use_hidden=use3, value=v, value_proj=proj)
            x = gen.propose(start, [base], [], seed=f"ablation/{i}", extra=extra)  # every candidate scored the same way
            llm.release()
            cands = [{"changes": c["changes"], "source": c["source"], "gen_rank": c.get("gen_index", 2000), "lcb": c["lcb"]} for c in x["ranked"] if c["changes"]]
            pc = []
            for c in cands:
                s = _legal(R, start, c["changes"])
                p = probe(s, start)
                pc.append(p["cost"])
                got = ev.run(s, "gen_pilot", 10 + u)
                c.update(probe_score=p["score"], gain=utility(got["scores"]) - utility(base["scores"]), check_cost=got["cost"], digest=digest(s))
            emb_cost = (1.05 / 3) * x["generator_tokens"].get("embedding", 0) / 1000
            rec = {"state": i, "unit": 10 + u, "generator": "G3" if use3 else "G2", "candidates": cands, "generator_cost": x["generator_cost"],
                   "curves": curves(cands, pc, emb_cost, float(np.mean([c["check_cost"] for c in cands]))), "gpu_s": round(time.perf_counter() - t, 1)}
            append(path, rec)
            print("state", i, len(cands), "best", round(max(c["gain"] for c in cands), 3), round(time.perf_counter() - t), "s", flush=True)
        finally:
            led.charge(f"ablation/{i}", time.perf_counter() - t)


if __name__ == "__main__":
    run()
