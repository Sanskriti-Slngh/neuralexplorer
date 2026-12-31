import json
import random
import sys
from pathlib import Path

import mlx.core as mx
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import lcd_stage0 as Z  # noqa: E402

from mrsi import lookalike as K  # noqa: E402


@pytest.fixture(scope="module")
def s():
    return K.stream("seq", "pipe", "graph", 91)


def test_streams_are_reproducible_and_problem_sets_never_overlap(s):
    for spec in Z.CALIBRATION + Z.STREAMS:
        t = K.stream(*spec)
        for k in ("old", "new", "hard"):
            sets = [{e.check["key"] for e in t[k][p]} for p in ("train", "diag", "out")]
            assert [len(x) for x in sets] == [64, K.N_DIAG, K.N_OUT] and not sets[0] & sets[1] and not sets[1] & sets[2] and not sets[0] & sets[2]
        assert len({t[k]["c"].fingerprint() for k in ("old", "new", "hard")}) == 3
    a = K.stream("seq", "pipe", "graph", 91)
    assert [e.prompt for e in a["new"]["train"]] == [e.prompt for e in s["new"]["train"]]


@pytest.mark.parametrize("kind", ["seq", "digits", "ops", "pipe"])
def test_foils_differ_from_the_right_working(kind):
    c = K.concept(kind, 920, ())
    for p, ts in K.foils(c, 6, 0):
        assert len(set(ts)) == 4 and all("Answer:" in t for t in ts) and p.startswith(c["train"][0].prompt[:5])


def test_training_restoring_and_signals(tiny, s):
    tiny.reset(0)
    s0 = K.snapshot(tiny)
    old, new = s["old"]["train"], s["new"]["train"]
    a = K.train(tiny, new, old, 3, 1e-3, .5, 0)
    after = K.snapshot(tiny)
    K.restore(tiny, s0)
    assert K.train(tiny, new, old, 3, 1e-3, .5, 0) == a and all((after[k] == v).all().item() for k, v in K.snapshot(tiny).items())
    K.restore(tiny, s0)
    h0 = K.hidden(tiny, old[:9])
    same = K.internal(tiny, old[:9], new[:9], h0, s0)
    assert abs(same["old examples moved, late"]) < 1e-3 and same["adapter change since learned"] == 0
    K.restore(tiny, after)
    i, b = K.internal(tiny, old[:9], new[:9], h0, s0), K.behaviour(tiny, old[:9], new[:9], 1.0, ["x"] * 3, s["new"]["c"].names)
    assert len(i) == len(b) == 8 and i["adapter change since learned"] > 0 and -1.001 <= b["agreement of old and new gradients"] <= 1.001
    h = K.hypotheses(tiny, "- x: 1%")
    assert len(h) == 8 and all(len(r) == 4 for r in h)
    assert 0 <= K.recognises(tiny, K.foils(s["old"], 4, 1)) <= 1


def learner(m, u, means, n=32):
    rnd = random.Random(f"{m}{u}")
    return {"mechanism": m, "stream": u, "outcomes": {i: [[[int(rnd.random() < p) for _ in range(n)] for _ in range(2)] for _ in range(3)] for i, p in means.items()}}


def test_ties_stay_ties_and_real_differences_are_found():
    N, H, E, G = K.INTERVENTIONS
    L = [learner("lost", u, {N: .3, H: .8, E: .3, G: .3}) for u in range(3)]
    assert Z.worse(Z.boot(L, H, N, random.Random(0), 500)) and not Z.worse(Z.boot(L, G, N, random.Random(0), 500))


def test_dose_rule():
    ok = lambda d, **k: [[{"dose": d, **k}]] * 2
    C = {"overridden": ok(6, old=0, recognised=.9), "lost": ok(24, old=0, recognised=.7), "shrink": ok(.5, old=0, recognised=.3), "steps too small": ok(3e-4, new=.5)}
    d = Z.choose(C)
    assert d["lost by"] == "shrink" and d["overridden"]["met"] and not d["steps too small"]["met"]


def test_whole_pipeline_on_a_tiny_model(tiny, tmp_path, monkeypatch):
    """calibrate -> run (stopped once and resumed) -> report, with every step charged"""
    import mrsi.gate
    import mrsi.model
    real = K.answer
    monkeypatch.setattr(K, "answer", lambda r, p, sy, st, seed: real(r, p, {**sy, "execution": {**sy["execution"], "max_tokens": 4, "max_fixes": 1}}, st, seed))
    monkeypatch.setattr(K, "N_DIAG", 3), monkeypatch.setattr(K, "N_OUT", 3)
    monkeypatch.setattr(K, "UPDATES", 1), monkeypatch.setattr(K, "CONTINUE", 1)
    foils = K.foils
    monkeypatch.setattr(K, "foils", lambda c, n, seed: foils(c, 2, seed))
    monkeypatch.setattr(Z, "OUT", str(tmp_path))
    monkeypatch.setattr(mrsi.gate, "open_experiment", lambda n: None)
    seen = {}
    monkeypatch.setattr(mrsi.gate, "record_verdict", lambda n, c: seen.update(c))
    monkeypatch.setattr(mrsi.model, "Reasoner", lambda: tiny)
    monkeypatch.setattr(Ledger := Z.Ledger, "check", lambda self, need=0: None)
    log, tr, ak = [], K.train, K.ask
    monkeypatch.setattr(K, "train", lambda R, new, old, n, lr, rp, seed: (log.append(("train", lr, rp if old else 0)), tr(R, new, old, n, lr, rp, seed))[1])
    monkeypatch.setattr(K, "ask", lambda R, c, p, h=False, st=(), seed=0: (log.append(("ask", h, len(st) if h else 0)), ak(R, c, p, h, st, seed))[1])
    Z.calibrate()
    log.clear()
    Z.run()
    # one repeat of the first learner ("lost"): no change, help on the SAME weights, rehearsal, stronger training
    i = log.index(("ask", True, 128))
    assert log[i - 3:i + 8] == [("train", 1e-3, 0), ("ask", False, 0), ("ask", False, 0), ("ask", True, 128), ("ask", True, 128),
                                ("train", 1e-3, .75), ("ask", False, 0), ("ask", False, 0), ("train", 2e-3, 0), ("ask", False, 0), ("ask", False, 0)]
    f = tmp_path / "learners.jsonl"
    lines = f.read_text().splitlines()
    assert len(lines) == 12 and all(list(json.loads(l)["outcomes"]) == [K.INTERVENTIONS[i] for i in (0, 2, 1, 3)] and all(len(v) == 3 for v in json.loads(l)["outcomes"].values()) for l in lines)
    f.write_text("\n".join(lines[:5]) + "\n")
    Z.run()
    again = [json.loads(l) for l in f.read_text().splitlines()]
    drop = lambda r: {k: v for k, v in r.items() if k != "seconds"}
    assert [drop(r) for r in again] == [drop(json.loads(l)) for l in lines]
    Z.analyse()
    r = json.loads((tmp_path / "report.json").read_text())
    assert set(seen) == {"S1", "S2", "S3", "S4"} and set(r["utility"]) == set(Z.MECHANISMS) and r["gpu seconds"] >= 0
