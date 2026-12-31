"""Unified generator (mrsi/gen): grammar, value model, experience memory, state, one full generation with a stub language model, and
the improve loop with practice-only learning. CPU only (no model)."""
import copy
import json
import random

import numpy as np
import pytest

from mrsi.evaluate import N
from mrsi.gen.grammar import parse
from mrsi.gen.memory import ExperienceMemory, MemoryError_
from mrsi.gen.state import N_FEATURES, build_state
from mrsi.gen.unified import UnifiedGenerator
from mrsi.gen.value import DIM, BayesRidge
from mrsi.improve import improve
from mrsi.measure import measure
from mrsi.ops.builtin import default_registry
from mrsi.verify.spec import BASE

KINDS = ("ops", "pipe", "kit")


def g(v):
    return {"answer": v, "valid": v, "steps": float(v)}


def fake_run(system, unit):
    """An evaluator-shaped record whose quality depends on two settings, so improvement is possible."""
    rng = random.Random(f"{unit}/{json.dumps(system, sort_keys=True)}")
    p = 0.25 + 0.4 * system["memory"]["replay"] + (0.1 if system.get("components") else 0)
    rows, tests = [], []
    for i, kind in enumerate(KINDS):
        t = [{"prompt": f"### Problem\nCompute {kind} {j}.\n### Solution\n", "target": f"{kind}: {j} = {j}\nAnswer: {j}\n", "structure": "iid" if j < N else "long"}
             for j in range(2 * N)]
        after = [g(rng.random() < p) for _ in range(2 * N)]
        outs = [e["target"] if a["valid"] else e["target"].replace("=", "= 1 +") for e, a in zip(t, after)]
        rows.append({"kind": kind, "outputs": outs, "after": after, "plain_after": after, "bare_after": after,
                     "end": [g(rng.random() < p) for _ in range(N)] if i < 2 else None, "before": [g(False)] * (2 * N)})
        tests.append(t)
    scores, each = measure(rows, N)
    return {"scores": scores, "by_concept": [{"kind": r["kind"], **e} for r, e in zip(rows, each)], "concepts": rows, "tests": tests,
            "losses": [[1.0 - 0.03 * k for k in range(24)] for _ in KINDS], "cost": 10.0, "cost_train": 8.0, "cost_inference": 2.0, "applied": [], "numeric_path": None}


class StubLLM:
    def __init__(self, replies):
        self.replies, self.prompts = replies, []

    def propose(self, prompt, n, temperature, seed, thinking, think_tokens, answer_tokens, **kw):
        self.prompts.append(prompt)
        return {"thought": "replay is low and earlier concepts are forgotten", "texts": self.replies[:n], "tokens": {"prefill": 900, "thought": 120, "answers": 300}}

    def embed(self, prefix, candidates, numeric=None, with_tokens=False):
        h = [[float(len(c) % 7)] * 8 for c in candidates]
        return (h, 100 + 10 * len(candidates)) if with_tokens else h


REPLY = json.dumps({"proposals": [
    {"rationale": "forgetting: retention low", "changes": [{"op": "memory.replay@1", "args": {"value": 0.5}}], "expected_gain": 0.1},
    {"rationale": "more steps", "changes": [{"op": "weights.adam_steps@1", "args": {"k": 2}}, {"op": "memory.per_concept@1", "args": {"value": 32}}]},
    {"rationale": "level 2", "changes": [{"compose": {"if": "x", "then": []}}]},
    {"rationale": "level 3", "changes": [{"extend": {"descriptor": {}}}]}],
    "gaps": [{"signal": "ops answers slip in arithmetic", "needed": "a check that recomputes each line", "why": "no listed operator verifies lines"}]})


def test_grammar_accepts_level_1_and_refuses_levels_2_and_3_with_reasons():
    props, refused, gaps = parse("<think>hmm</think> ```json\n" + REPLY + "\n```", default_registry(), copy.deepcopy(BASE))
    assert [p["changes"] for p in props] == [[("memory.replay@1", {"value": 0.5})], [("weights.adam_steps@1", {"k": 2}), ("memory.per_concept@1", {"value": 32})]]
    assert sorted(r["reason"] for r in refused) == ["level 2 (compose) is not enabled", "level 3 (create a new operator) is not enabled"]
    assert gaps[0]["needed"].startswith("a check")
    too_many = json.dumps({"proposals": [{"changes": [{"op": "memory.replay@1", "args": {"value": 0.25}}] * 4}]})
    assert parse(too_many, default_registry(), BASE)[1][0]["reason"].startswith("needs 1 to 3")


def test_value_model_learns_and_ranks_by_lower_bound():
    m, rng = BayesRidge(), np.random.default_rng(0)
    a, b = np.zeros(DIM), np.zeros(DIM)
    a[0] = b[0] = 1.0; a[5] = 1.0; b[6] = 1.0
    for _ in range(20):
        m.update(a, 0.05 + rng.normal(0, 0.01)); m.update(b, -0.02 + rng.normal(0, 0.01))
    assert m.predict(a)[0] > 0.03 > m.predict(b)[0] and m.lcb(a) < m.predict(a)[0]


def test_memory_learns_from_practice_only(tmp_path):
    M = ExperienceMemory(str(tmp_path / "exp.jsonl"))
    M.add(np.ones(N_FEATURES), [("memory.replay@1", {"value": 0.5})], 0.04, "practice")
    M.add(np.ones(N_FEATURES), [("memory.replay@1", {"value": 0.5})], 0.02, "practice")
    with pytest.raises(MemoryError_):
        M.add(np.ones(N_FEATURES), [], 1.0, "sealed")
    assert M.best_change() == [("memory.replay@1", {"value": 0.5})]
    assert len(ExperienceMemory(str(tmp_path / "exp.jsonl")).rows) == 2           # persisted, append-only


def test_state_is_rich_and_per_concept():
    s = build_state([fake_run(BASE, u) for u in range(2)], BASE)
    assert s.features.shape == (N_FEATURES,) and "first wrong line" in s.text and "pipe (stream 1, concept 1)" in s.text and s.numeric is None


def test_one_generation_with_a_stub_model():
    R = default_registry()
    gen = UnifiedGenerator(StubLLM([REPLY] * 3), R, K=3)
    runs = [fake_run(BASE, u) for u in range(2)]
    x = gen.propose(copy.deepcopy(BASE), runs, [], seed=0)
    srcs = [c["source"] for c in x["ranked"]]
    assert "none" in srcs and srcs.count("model") == 2                               # duplicates across the 3 replies merged
    assert len(x["refused"]) == 6 and x["gaps"] and x["generator_cost"] > 0
    assert "OPERATOR LIBRARY" in gen.llm.prompts[0] and "weights.direction_step@1" in gen.llm.prompts[0]
    for c in x["ranked"]:
        assert c["lcb"] <= c["mean"]
        if c["changes"]:
            assert c["system"] != BASE and "edit" in c


def test_improve_with_the_unified_generator_learns_from_practice_outcomes():
    gen = UnifiedGenerator(StubLLM([REPLY] * 3), default_registry(), K=3, explore=0.0)
    system, log = improve(copy.deepcopy(BASE), gen, fake_run, [0, 1], rounds=2, seed=1, checks=2)
    assert log[0]["checked"] == 2 and log[0]["ops"] and gen.value.n >= 3 and len(gen.memory.rows) >= 3
    assert all(r["role"] == "practice" for r in gen.memory.rows)
    assert system["memory"]["replay"] >= 0.5 or "components" in system                # a kept change came from a measured candidate
    assert "Changes tried on this learner so far" in gen.llm.prompts[1]


def test_bridge_is_exactly_zero_until_trained():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from mrsi.gen.bridge import NumericBridge
        b = NumericBridge(d_model=32, n_queries=4, d=16, n_modules=6)
        num = {"sketch": np.random.default_rng(0).normal(size=(2, 6, 2, 64)).astype(np.float32), "stats": np.abs(np.random.default_rng(1).normal(size=(2, 6, 6))).astype(np.float32)}
        z = b(num)
        assert z.shape == (4, 32) and float(mx.abs(z).max()) == 0.0 and not b.enabled
        assert sum(v.size for _, v in tree_flatten(b.trainable_parameters())) > 0
    finally:
        mx.set_default_device(before)


def test_functional_duplicates_are_merged_only_when_training_and_answering_behaviour_agree():
    beh = {0.5: ([1, 2, 3, 4], "a"), 0.25: ([1, 2, 3, 4.0001], "a"), 0.75: ([1, 2, 3, 4], "b")}

    def probe(cand, base):
        v = beh.get(cand["memory"]["replay"], ([4, 3, 2, 1], "base"))
        return {"losses": v[0], "answers": v[1]}
    reply = json.dumps({"proposals": [{"changes": [{"op": "memory.replay@1", "args": {"value": r}}]} for r in (0.5, 0.25, 0.75)]})
    gen = UnifiedGenerator(StubLLM([reply]), default_registry(), K=1, probe=probe)
    x = gen.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=0)
    kept = [c["changes"][0][1]["value"] for c in x["ranked"] if c["changes"]]
    assert sorted(kept) == [0.5, 0.75] and x["diversity"]["measured"] and x["diversity"]["candidates"] == 3   # 0.25 behaves like 0.5


def test_prompt_shows_current_values_and_candidates_get_structurally_different_starts():
    llm = StubLLM([REPLY] * 4)
    calls = []
    real = llm.propose
    llm.propose = lambda *a, **kw: (calls.append(kw), real(*a, **kw))[1]
    gen = UnifiedGenerator(llm, default_registry(), K=4)
    gen.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=0)
    q = llm.prompts[0]
    assert "CURRENT SYSTEM" in q and 'execution.check@1 = "none"' in q and "components: none" in q
    assert q.index("OPERATOR LIBRARY") < q.index("CURRENT SYSTEM") < q.index("EVIDENCE")            # static part first: prefix reuse
    starts = calls[0]["starts"]
    assert len(starts) == 4 and len(set(starts)) == 4 and starts[0] == '{"proposals": [{"rationale": "'


def test_improve_budget_charges_everything_and_stops_at_the_budget():
    from mrsi.gen.policies import NumericOnly, RandomSearch
    from mrsi.improve import improve_budget
    R = default_registry()
    calls = []

    def run(s, u):
        calls.append(1)
        return fake_run(s, u)                                                         # each record costs 10.0 units (fake_run)
    sys_, log, spent = improve_budget(copy.deepcopy(BASE), RandomSearch(R, n=4), run, [0], budget=35.0, seed=0, checks=2)
    assert 25.0 <= spent <= 35.0 and all(len(e["checked"]) <= 2 for e in log)        # fixed: never more than the budget
    probed = []
    probe = lambda c, b: (probed.append(1), {"score": c["memory"]["replay"], "cost": 1.0})[1]
    _, log2, spent2 = improve_budget(copy.deepcopy(BASE), RandomSearch(R, n=6), run, [0], budget=30.0, seed=1, probe=probe, probe_first=True, n_probe=6, checks=1)
    assert probed and log2[0]["checked"] and spent2 <= 30.0
    n = NumericOnly(R)
    improve_budget(copy.deepcopy(BASE), n, run, [0], budget=25.0, seed=2)
    assert n.value.n >= 2                                                              # learned from practice outcomes (and no change = 0)
    with pytest.raises(ValueError):
        n.learn({"features": [0.0] * 10, "changes": []}, 1.0, role="sealed")


def test_a_supplied_hidden_state_projection_is_kept_and_used():
    from mrsi.gen.value import N_HIDDEN
    P = (np.full((8, N_HIDDEN), 0.1, np.float32), np.zeros(8, np.float32))
    gen = UnifiedGenerator(StubLLM([REPLY] * 2), default_registry(), K=2, use_hidden=True, value_proj=P)
    assert gen._proj is P
    x = gen.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=0)
    assert gen._proj is P                                                          # not replaced by a random fallback
    for c in x["ranked"]:                         # the stub embeds a candidate as 8 copies of len(json)%7: tanh((h - 0) @ P) = tanh(0.8 v)
        v = len(json.dumps(c["changes"])) % 7
        assert np.allclose(c["features"][-N_HIDDEN:], np.tanh(0.8 * v), atol=1e-5)
    trained = BayesRidge(); trained.n = 3
    g2 = UnifiedGenerator(StubLLM([REPLY] * 2), default_registry(), K=2, use_hidden=True, value=trained)
    with pytest.raises(ValueError):
        g2.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=0)


def test_generator_cost_counts_decode_prefill_and_embeddings():
    from mrsi.gen.unified import MS_FWD, MS_GEN
    g = UnifiedGenerator(StubLLM([REPLY] * 2), default_registry(), K=2, use_hidden=True)
    x = g.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=0)
    emb = x["generator_tokens"]["embedding"]
    assert emb > 0 and abs(x["generator_cost"] - (MS_GEN * (120 + 300) + MS_FWD * (900 + emb)) / 1000) < 1e-9


def test_tpe_baseline_learns_to_prefer_what_worked():
    from mrsi.gen.policies import TPE
    from mrsi.improve import improve_budget
    t = TPE(default_registry(), pool=16, min_obs=2)
    improve_budget(copy.deepcopy(BASE), t, fake_run, [0], budget=120.0, seed=3, checks=2)
    assert len(t.obs) >= 4
    good = max(t.obs, key=lambda o: o[1])[0]
    x = t.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=9)
    assert "tpe" in x["ranked"][0] and x["ranked"][0]["tpe"] >= x["ranked"][-2].get("tpe", 0)


def test_extra_candidates_are_scored_like_the_models_own():
    g = UnifiedGenerator(StubLLM([REPLY]), default_registry(), K=1, use_hidden=True)
    x = g.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=0, extra=[[("memory.retrieve@1", {"value": 4})]])
    ex = [c for c in x["ranked"] if c.get("source") == "extra"]
    assert len(ex) == 1 and "lcb" in ex[0] and ex[0]["gen_index"] == 1000 and len(ex[0]["features"]) == len(x["ranked"][0]["features"])


def test_zoo_rows_find_their_evaluator_records_despite_two_digest_formats(tmp_path):
    """Regression: evaluator records store the evaluator's short digest, zoo rows the full spec digest."""
    from mrsi.evaluate import digest as short
    from mrsi.gen import numeric_qa as Q
    from mrsi.verify.spec import digest as full
    s = copy.deepcopy(BASE)
    (tmp_path / "cache" / "adapters" / "d").mkdir(parents=True)
    np.savez(tmp_path / "cache" / "adapters" / "d" / "numeric.npz", names=np.array(["m"]), sketch=np.zeros((1, 1, 2, 64)), stats=np.zeros((1, 1, 6)), where=np.zeros((1, 3)))
    json.dump({"system": short(s), "unit": 7}, open(tmp_path / "cache" / "gen_zoo_7_abc.json", "w"))
    row = {"learner": 7, "pool": "gen_zoo", "unit": 7, "system": s, "system_digest": full(s), "numeric_path": "/elsewhere/cache/adapters/d/numeric.npz"}
    open(tmp_path / "d1_zoo.jsonl", "w").write(json.dumps(row) + "\n")
    assert short(s) != full(s) and len(Q.load_streams(str(tmp_path))) == 1



# ---- regression tests for the independent review of 636c66f

def test_value_model_scoring_is_state_conditioned():
    """Same two candidates, two learner states: the trained model must be able to prefer A in one state and B in the other."""
    from mrsi.gen.value import candidate_features, features
    R = default_registry()
    A, B = [("memory.replay@1", {"value": 0.5})], [("execution.check@1", {"value": "arithmetic"})]
    s1, s2 = np.zeros(N_FEATURES), np.zeros(N_FEATURES)
    s1[4], s2[12] = 2.0, 2.0                                   # s1: retention signal high; s2: arithmetic slips high
    x = lambda s, c: features(s, candidate_features(c, R, BASE))
    m = BayesRidge()
    for _ in range(30):
        m.update(x(s1, A), 0.1); m.update(x(s1, B), -0.1); m.update(x(s2, A), -0.1); m.update(x(s2, B), 0.1)
    assert m.predict(x(s1, A))[0] > m.predict(x(s1, B))[0] and m.predict(x(s2, B))[0] > m.predict(x(s2, A))[0]


def test_distinct_interventions_have_distinct_features():
    from mrsi.gen.value import candidate_features
    R = default_registry()
    base = {"direction": "adam", "scope": "all", "modules": "all", "eta": 1e-3, "opt_state": "keep"}
    vs = [base] + [{**base, k: v} for k, v in (("direction", "grad"), ("direction", "proj"), ("scope", "late"), ("modules", "mlp"), ("opt_state", "advance"))]
    F = [candidate_features([("weights.direction_step@1", a)], R, BASE).tobytes() for a in vs]
    assert len(set(F)) == len(F)
    c = lambda v: candidate_features([("memory.replay_rule@1", {"value": v})], R, BASE).tobytes()
    assert c("hardest") != c("by_concept")


def test_thompson_uses_one_posterior_draw_per_decision(monkeypatch):
    g = UnifiedGenerator(StubLLM([REPLY] * 3), default_registry(), K=3, explore=1.0)
    calls = []
    real = g.value.sample
    monkeypatch.setattr(g.value, "sample", lambda rng: (calls.append(1), real(rng))[1])
    g.propose(copy.deepcopy(BASE), [fake_run(BASE, 0)], [], seed=0)
    assert len(calls) == 1


def test_an_empty_batch_does_not_end_improvement_and_rounds_are_fully_logged():
    from mrsi.improve import improve_budget

    class Late:
        n = 0
        def propose(self, system, runs, log, seed, probes=None):
            self.n += 1
            if self.n != 2:                                  # rounds 1 and 3+: nothing usable; round 2: one candidate
                return {"ranked": [{"changes": [], "system": system, "source": "none"}], "generator_cost": 1.0, "refused": [{"reason": "x"}], "replies": ["r"]}
            s2 = default_registry().apply(system, __import__("mrsi.ops.registry", fromlist=["x"]).edit_for(system, [("memory.replay@1", {"value": 0.5})]))
            return {"ranked": [{"changes": [("memory.replay@1", {"value": 0.5})], "system": s2, "source": "model", "mean": 0.1, "sd": 0.05, "lcb": 0.05}], "generator_cost": 1.0}
    _, log, _ = improve_budget(copy.deepcopy(BASE), Late(), fake_run, [0], budget=50.0, seed=0)
    assert len(log) >= 2 and log[1]["checked"]                                       # the empty first round did not end it
    assert log[0]["refused"] == [{"reason": "x"}] and log[0]["replies"] == ["r"] and log[1]["ranked"][0]["lcb"] == 0.05
    assert {"cost", "scores", "prediction"} <= set(log[1]["checked"][0]) and "kept" in log[1]


def test_ablation_curves_charge_the_actual_selected_costs():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("rc", os.path.join(os.path.dirname(__file__), "../scripts/step5_ablation_recompute.py"))
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    cs = [{"gain": 0.1, "check_cost": 300.0, "gen_rank": 1, "probe_score": 0.0}, {"gain": 0.0, "check_cost": 100.0, "gen_rank": 0, "probe_score": 1.0}]
    mean = 200.0
    rec = {"candidates": cs, "curves": {"learned": [{"cost": mean + 5.0}], "probe": [{"cost": mean + 40.0}]}}
    out, sc = rc.recompute(rec, n_perm=200)
    assert out["learned"][0]["cost"] == 300.0 + 5.0 and out["generator"][0]["cost"] == 100.0 and out["probe"][0]["cost"] == 100.0 + 40.0
    assert out["exhaustive"][0]["cost"] == 400.0 and abs(out["random"][0]["cost"] - 200.0) < 20
