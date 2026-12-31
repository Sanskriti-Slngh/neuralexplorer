"""The loop and its recursion on a synthetic learner whose best settings are known to the test, never to the generator."""
import copy
import json
import random
import statistics as st

from mrsi.generator import ModelGenerator, RandomGenerator
from mrsi.improve import changed, evolve, imp_at_k, improve, utility
from mrsi.verify.spec import BASE

WEAK = changed(changed(BASE, "weights.lr", 1e-4), "memory.per_concept", 64)
CFG = BASE["generator"]


def run(s, unit):
    """Two planted weaknesses: learning rate and missing replay. Noise is shared between systems on the same unit."""
    e = random.Random(f"{unit}").gauss(0, .03) + random.Random(f"{unit}/{json.dumps(s, sort_keys=True)}").gauss(0, .01)
    good = .5 if s["weights"]["lr"] in (1e-3, 2e-3) else .1
    keep = good * (.8 if s["memory"]["replay"] >= .5 else .05)
    v = {"learning": good, "performance": good, "process": good, "transfer": good / 3, "retention": keep}
    g = {"answer": True, "valid": True, "steps": 1.0}
    return {"scores": {k: min(1, max(0, x + e)) for k, x in v.items()}, "by_concept": [{"performance": .1}], "losses": [[1.0, .5]], "concepts": [{"kind": "ops", "outputs": ["Answer: 1"], "after": [g], "end": [g]}]}


class Expert:
    """Reads the report the way a competent proposer would, so the loop itself is what is tested."""
    def propose(self, system, runs, log, seed, probes=None):
        s = {k: st.mean(r["scores"][k] for r in runs) for k in runs[0]["scores"]}
        return {"path": "weights.lr", "value": 1e-3} if s["performance"] < .3 else {"path": "memory.replay", "value": .5} if s["retention"] < .2 else {"path": "weights.b1", "value": .5}


def test_loop_fixes_both_weaknesses_and_rejects_useless_changes():
    s, log = improve(WEAK, Expert(), run, range(3), 4, 0)
    assert s == changed(changed(WEAK, "weights.lr", 1e-3), "memory.replay", .5)
    assert [x["kept"] for x in log] == [True, True, False, False] and WEAK["weights"]["lr"] == 1e-4


def test_unusable_replies_cost_a_round_but_break_nothing():
    s, log = improve(WEAK, ModelGenerator(lambda p, t, seed: ["I cannot say"] * len(p)), run, range(2), 3, 0)
    assert s == WEAK and len(log) == 3 and all(x["path"] is None for x in log)


def test_imp_at_k_ranks_proposers_and_gives_no_credit_for_luck():
    L = {"a": WEAK, "b": changed(WEAK, "weights.lr", 1e-3)}
    good, rand = imp_at_k(Expert(), CFG, L, run, range(3), 3, range(10)), imp_at_k(RandomGenerator(), CFG, L, run, range(3), 3, range(10))
    assert st.mean(good) > st.mean(rand) + .05
    vals = []  # nothing helps: the value must average zero over many independent worlds, although the best of 4 looks good in each
    for w in range(150):
        flat = lambda s, u: {"scores": {k: .3 + random.Random(f"{w}/{u}{json.dumps(s, sort_keys=True)}").gauss(0, .05) for k in ("performance", "transfer", "retention", "learning", "process")}}
        vals += [st.mean(imp_at_k(RandomGenerator(), CFG, L, flat, range(4), 4, range(4)))]
    assert abs(st.mean(vals)) < 3 * st.stdev(vals) / len(vals) ** .5 and st.stdev(vals) / len(vals) ** .5 < .002


def test_evolution_keeps_only_better_generators():
    def score(c):
        return [.1 + .05 * (c["history"] == 4) - .05 * (c["candidates"] == 5)] * 3
    plan = iter([("generator.candidates", 5), ("generator.history", 4), (None, None)])
    line, log = evolve(copy.deepcopy(CFG), lambda c, l, s: dict(zip(("path", "value"), next(plan))), score, 3, 0)
    assert [x["kept"] for x in log] == [False, True, False] and [round(x["imp"], 2) for x in line] == [.1, .1, .15, .15]
    assert line[-1]["cfg"]["history"] == 4 and line[-1]["cfg"]["candidates"] == 1


def test_utility_ignores_diagnostics():
    s = {"performance": .3, "transfer": .3, "retention": .3}
    assert utility({**s, "learning": 0, "process": 0}) == utility({**s, "learning": 1, "process": 1})
