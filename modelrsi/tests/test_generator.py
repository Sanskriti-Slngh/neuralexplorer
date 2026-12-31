"""Generator mechanics with a scripted model. No language model is loaded."""
import copy
import json
import random

import pytest

from mrsi.generator import MENU, SELF_MENU, ModelGenerator, RandomGenerator, options, parse, prompt, report
from mrsi.system import BUILT
from mrsi.verify.spec import BASE, SCHEMA


def run(ok=True, out="x: 2 + 2 = 5\nAnswer: 5"):
    g = {"answer": True, "valid": ok, "steps": .5}
    return {"scores": {k: .4 for k in ("learning", "performance", "process", "transfer", "retention")}, "by_concept": [{"performance": -.1}], "losses": [[1.0, .1, .1, .1, .1]],
            "concepts": [{"kind": "ops", "outputs": [out, "cut off"], "after": [g, g], "end": [g]}]}


def system(**kw):
    s = copy.deepcopy(BASE)
    s["generator"].update(kw)
    return s


def test_menu_is_legal_built_and_contains_the_defaults():
    for p, vs in {**MENU, **SELF_MENU}.items():
        f, k = p.split(".")
        assert k in BUILT[f] and all(SCHEMA[f][k](v) for v in vs) and BASE[f][k] in vs, p


def test_parse_accepts_only_menu_options():
    ok = lambda t: parse(t, BASE, MENU)
    assert ok('Sure: {"weakness": "a", "setting": "weights.lr", "value": 0.002}')[:2] == ("weights.lr", 0.002)
    assert ok('{"setting": "memory.replay_rule", "value": "by_concept"}')[:2] == ("memory.replay_rule", "by_concept")
    assert ok('{"setting": "weights.keep_optimizer", "value": "true"}')[:2] == ("weights.keep_optimizer", True)
    for bad in ('{"setting": "weights.lr", "value": 0.0015}', '{"setting": "weights.lr", "value": 0.001}', '{"setting": "verifier.margin", "value": 1}',
                '{"setting": "generator.history", "value": 4}', '{"setting": "weights.keep_optimizer", "value": 1}', "no json", '{"setting": ["x"], "value": 1}'[:-1]):
        assert ok(bad) is None, bad


def test_report_detail_and_no_hidden_information():
    a, b, c = (report([run()], d, {"arithmetic corrected": .12}) for d in ("scores", "signals", "signals_and_probes"))
    assert "arithmetic" not in a and "did not improve or got worse: 100%" in b and "false arithmetic: 50%" in b and "cut off before the end: 50%" in b and "+12 points" in c and "test:" not in b
    q = prompt(system(), c, [], None, MENU)
    assert not any(w in q for w in ("rule/", "held_pairs", "fingerprint", "ops", "digits"))


def test_exploration_history_notes_and_voting():
    seen = []

    def llm(ps, t, seed):
        seen.append(ps)
        return ['{"setting": "memory.replay", "value": 0.5}', '{"setting": "weights.lr", "value": 0.002}', '{"setting": "memory.replay", "value": 0.5}'][:len(ps)]
    log = [{"path": "memory.replay", "value": .25, "change": .1, "base": "same"}, {"path": "weights.lr", "value": .002, "change": -.1, "base": "old"}]
    r = ModelGenerator(llm).propose(system(candidates=3, history=4, notes="replay helps"), [run()], log, 0)
    assert (r["path"], r["value"]) == ("memory.replay", .5) and "replay helps" in seen[0][0] and "memory.replay = 0.25: +10.0" in seen[0][0]
    assert "options: 0.5, 0.75" in seen[0][0]  # 0.25 was tried on this very system
    r = ModelGenerator(llm).propose(system(explore="balanced"), [run()], log, 0)
    assert r["category_offered"] in ("execution", "learning") and "path" not in r  # the scripted reply is outside the offered category


def test_random_control_reaches_everything():
    hits = {RandomGenerator().propose(BASE, None, [], s)["path"] for s in range(600)}
    assert hits == set(MENU) and all(v != BASE[p.split(".")[0]][p.split(".")[1]] for p, v in options(BASE))
