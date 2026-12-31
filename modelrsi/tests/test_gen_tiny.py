"""Unified generator on the tiny random model (GPU, seconds): weight operators, learner hooks, numeric state, the model interface."""
import copy
import random

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mrsi import evaluate as E
from mrsi.learner import Learner
from mrsi.lifetime import Budget, run_lifetime
from mrsi.ops import builtin as B
from mrsi.ops.builtin import default_registry
from mrsi.ops.registry import RegistryError, edit_for
from mrsi.ops.runtime import Ctx, ResourceExceeded
from mrsi.system import SystemLearner, numeric_snapshot
from mrsi.tasks import Example
from mrsi.verify.spec import BASE

SMALL = Budget(chunks=2, chunk=8, updates=2, batch=4, n_iid=2, n_ood=2)
CONCEPTS = [("math", "train", 1, "ops")]


def with_component(op, args, base=None):
    s = copy.deepcopy(base or BASE)
    return default_registry().apply(s, edit_for(s, [(op, args)]))


def exs(n=8):
    return [Example(f"### Problem\nCompute {i} plus {i}.\n### Solution\n", f"{i} + {i} = {2 * i}\nAnswer: {2 * i}\n", str(2 * i), "iid", None) for i in range(n)]


def same(a, b):
    A, Bt = dict(tree_flatten(a)), dict(tree_flatten(b))
    return set(A) == set(Bt) and all(bool(mx.array_equal(A[k], Bt[k])) for k in A)


def test_numeric_state_is_observation_only(tiny, monkeypatch):
    a = run_lifetime(tiny, SystemLearner(copy.deepcopy(BASE), 0), CONCEPTS, 0, SMALL, retention=False, log=lambda *_: None)
    monkeypatch.setattr("mrsi.system.numeric_snapshot", lambda *x, **k: {})
    b = run_lifetime(tiny, SystemLearner(copy.deepcopy(BASE), 0), CONCEPTS, 0, SMALL, retention=False, log=lambda *_: None)
    assert a["concepts"][0]["losses"] == b["concepts"][0]["losses"] and a["concepts"][0]["curve"] == b["concepts"][0]["curve"]
    monkeypatch.undo()
    L = SystemLearner(copy.deepcopy(BASE), 0)
    run_lifetime(tiny, L, CONCEPTS, 0, SMALL, retention=False, log=lambda *_: None, scoring=False)
    assert len(L.numeric) == SMALL.chunks and L.numeric[-1]["sketch"].shape[1:] == (2, 64) and L.numeric[-1]["stats"][:, 0].max() > 0


def test_direction_step_adam_advance_is_exactly_one_learner_adam_step(tiny):
    s = with_component("weights.direction_step@1", {"direction": "adam", "scope": "all", "modules": "all", "eta": 1e-3, "opt_state": "advance"})
    tiny.reset(0)
    L, pool, hist = SystemLearner(s, 0), exs(), [[] for _ in range(8)]
    per, g = tiny.grads(pool[:4], [1.0] * 4)
    new, _ = L.update_weights(tiny.adapter(), g, 1e-3)
    tiny.set_adapter(new)
    start, opt = tiny.adapter(), copy.copy(L.opt)
    t0 = opt["t"]
    L.chunk_end(tiny, pool, hist, 0, 0, 1, None)                     # the component: one Adam step at eta on its own batch
    after = tiny.adapter()
    tiny.set_adapter(start)
    L2 = SystemLearner(copy.deepcopy(BASE), 0)
    L2.opt = opt
    rng = random.Random("direction_step/0/0")
    k = min(8, BASE["learning"]["batch"])                            # the component's batch: the system's batch size
    batch = [pool[i] for i in sorted(rng.sample(range(8), k))]
    _, g2 = tiny.grads(batch, [1.0] * k)
    expect, _ = Learner.update_weights(L2, start, g2, 1e-3)
    assert same(after, expect) and L.opt["t"] == t0 + 1
    assert L.components.log[-1]["delta_sha256"] and L.components.log[-1]["direction"] == "adam"


def test_direction_step_keeps_moments_and_respects_the_trust_region(tiny):
    s = with_component("weights.direction_step@1", {"direction": "grad", "scope": "early", "modules": "mlp", "eta": 1e-2, "opt_state": "keep"})
    tiny.reset(0)
    L = SystemLearner(s, 0)
    before = dict(tree_flatten(tiny.adapter()))
    L.chunk_end(tiny, exs(), [[] for _ in range(8)], 0, 0, 0, None)
    after = dict(tree_flatten(tiny.adapter()))
    changed = [k for k in before if not bool(mx.array_equal(before[k], after[k]))]
    assert changed and all("mlp" in k for k in changed) and L.opt is None        # only the chosen scope moved; moments untouched
    for k in changed:
        d, p = after[k] - before[k], before[k]
        assert float(mx.sqrt((d * d).sum())) <= B.TAU * (float(mx.sqrt((p * p).sum())) + 1e-3 * p.size ** 0.5) * 1.0001


def test_adam_steps_are_real_updates_and_resources_are_bounded(tiny):
    n0 = tiny.counters["updates"]
    run_lifetime(tiny, SystemLearner(copy.deepcopy(BASE), 0), CONCEPTS, 0, SMALL, retention=False, log=lambda *_: None, scoring=False)
    plain = tiny.counters["updates"] - n0
    n1 = tiny.counters["updates"]
    run_lifetime(tiny, SystemLearner(with_component("weights.adam_steps@1", {"k": 2}), 0), CONCEPTS, 0, SMALL, retention=False, log=lambda *_: None, scoring=False)
    assert tiny.counters["updates"] - n1 == plain + 2 * SMALL.chunks
    d = default_registry().descriptor("weights.adam_steps@1")
    ctx = Ctx(d, tiny, None, update=lambda: None)
    for _ in range(d.cost["extra_updates"]):
        ctx.update()
    with pytest.raises(ResourceExceeded):
        ctx.update()


def test_init_from_starts_every_stream_from_the_stored_adapter(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(B, "ARTIFACT_ROOTS", [str(tmp_path)])
    tiny.reset(3)
    stored = {k: v + 0.01 for k, v in tree_flatten(tiny.adapter())}
    mx.save_safetensors(str(tmp_path / "a.safetensors"), stored)
    ref = {"path": str(tmp_path / "a.safetensors"), "sha256": B.file_sha256(str(tmp_path / "a.safetensors"))}
    s = with_component("weights.init_from@1", {"tensor": ref, "scale": 1.0})
    tiny.reset(0)
    L = SystemLearner(s, 0)
    L.adapter_init(tiny)
    assert same(tiny.adapter(), __import__("mlx.utils", fromlist=["x"]).tree_unflatten(list(stored.items())))
    with pytest.raises(RegistryError):
        with_component("weights.init_from@1", {"tensor": {**ref, "sha256": "0" * 64}, "scale": 1.0})
    monkeypatch.setattr(B, "ARTIFACT_ROOTS", [str(tmp_path / "elsewhere")])
    with pytest.raises(RegistryError):
        with_component("weights.init_from@1", {"tensor": ref, "scale": 1.0})


def test_evaluator_records_components_and_numeric_state(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(E, "N", 2)
    monkeypatch.setattr(E, "Budget", lambda **kw: Budget(chunks=2, chunk=8, updates=2, batch=8, n_iid=2, n_ood=2))
    real = E.answer
    monkeypatch.setattr(E, "answer", lambda r, p, s, st, seed, **kw: real(r, p, {**s, "execution": {**s["execution"], "max_tokens": 16}}, st, seed, **kw))
    ev = E.Evaluator(tiny, str(tmp_path))
    plain = ev.run(copy.deepcopy(BASE), "diagnosis", 0)
    comp = ev.run(with_component("weights.adam_steps@1", {"k": 1}), "diagnosis", 0)
    assert plain["applied"] == [] and comp["cost_train"] > plain["cost_train"]
    num = E.load_numeric(comp["numeric_path"])
    assert num["sketch"].shape[0] == 3 * 2 and num["where"][-1][0] == 2


def test_model_interface_shared_prefill_and_hidden_states(tiny):
    from mrsi.llm import embed_job, propose_job
    m, tok = tiny.model, tiny.tok
    r = propose_job(m, tok, {"prompt": "Improve the learner.", "n": 3, "temperature": 0.7, "seed": 0, "thinking": True, "think_tokens": 6, "answer_tokens": 5})
    assert len(r["texts"]) == 3 and r["tokens"]["prefill"] > 0 and r["tokens"]["answers"] > 0
    h = embed_job(m, tok, {"prefix": "Improve the learner.", "candidates": ["a", "bb"]})["hidden"]
    assert len(h) == 2 and len(h[0]) == 64


def test_short_run_probe_separates_training_from_answering(tiny):
    from mrsi import tasks2
    from mrsi.gen.probe import ShortRunProbe
    p = ShortRunProbe(tiny, tasks2, budget=Budget(chunks=1, chunk=8, updates=2, batch=4, n_iid=4, n_ood=2), n_answers=2)
    base = copy.deepcopy(BASE); base["execution"]["max_tokens"] = 8
    lr = copy.deepcopy(base); lr["weights"]["lr"] = 5e-3
    short = copy.deepcopy(base); short["execution"]["max_tokens"] = 16
    a, b, c = p(base, base), p(lr, base), p(short, base)
    assert len(a["losses"]) == 4 and list(a["losses"]) != list(b["losses"])          # training change: different losses
    assert list(a["losses"]) == list(c["losses"]) and len(p._train) == 2             # answering-only change: same training, cached


@pytest.mark.parametrize("budget", [3, 40])
def test_cached_proposal_path_feeds_every_token_exactly_once(tiny, budget):
    """Nothing is computed twice and nothing is lost: after thinking, the cache holds exactly the tokens fed so far and `nxt` the rest,
    and the next-token distribution equals that of a fresh prefill of the identical sequence (up to floating-point order)."""
    import copy as _copy
    from mrsi.llm import PrefixCache, propose_job, think
    m, tok = tiny.model, tiny.tok
    j = {"prompt": "Improve the learner. Evidence: loss stays flat.", "n": 2, "temperature": 0.0, "seed": 0, "thinking": True, "think_tokens": budget, "answer_tokens": 6}
    cache, nxt, ids, thought, T = think(m, tok, j, PrefixCache())
    end = tok.convert_tokens_to_ids("</think>")
    full = list(ids) + thought + [end] + tok.encode("\n\n", add_special_tokens=False)
    assert cache[0].offset + len(nxt) == len(full)
    a = m(mx.array(nxt)[None], cache=_copy.deepcopy(cache))[0, -1].astype(mx.float32)
    b = m(mx.array(full)[None])[0, -1].astype(mx.float32)
    assert float(mx.abs(a - b).max()) < 1e-2 * float(mx.abs(b).max()) and int(a.argmax()) == int(b.argmax())
    pc = PrefixCache()
    r1 = propose_job(m, tok, j, pc)
    r2 = propose_job(m, tok, {**j, "prompt": j["prompt"] + " More evidence."}, pc)          # the shared beginning is reused
    assert len(r1["texts"]) == 2 and r2["tokens"]["prefill_reused"] > 0 and r2["timing"]["prefill_tokens"] < len(ids)


def test_hindsight_coefficients_explain_the_next_chunk(tiny):
    L = SystemLearner(copy.deepcopy(BASE), 0)
    run_lifetime(tiny, L, CONCEPTS, 0, Budget(chunks=3, chunk=8, updates=2, batch=4, n_iid=2, n_ood=2), retention=False, log=lambda *_: None, scoring=False)
    assert len(L.hindsight) == 2                                                    # transitions chunk 0->1 and 1->2 within the concept
    h = L.hindsight[-1]
    assert h["coef"].shape[1:] == (2, 4) and ((h["r2"] >= -1e-6) & (h["r2"] <= 1 + 1e-6)).all() and h["r2"].mean() > 0.3


def test_bridge_training_runs_and_reports_every_control(tiny, tmp_path, monkeypatch):
    from mrsi.gen import numeric_qa as Q
    from mrsi.gen.train_bridge import controls, train
    monkeypatch.setattr(E, "N", 2)
    monkeypatch.setattr(E, "Budget", lambda **kw: Budget(chunks=4, chunk=4, updates=1, batch=4, n_iid=2, n_ood=2))
    real = E.answer
    monkeypatch.setattr(E, "answer", lambda r, p, s, st, seed, **kw: real(r, p, {**s, "execution": {**s["execution"], "max_tokens": 8}}, st, seed, **kw))
    ev = E.Evaluator(tiny, str(tmp_path))
    streams = []
    for j, (pool, lr) in enumerate((("gen_zoo", 1e-3), ("gen_zoo", 5e-3), ("gen_select", 2e-3))):
        s = copy.deepcopy(BASE); s["weights"]["lr"] = lr
        r = ev.run(s, pool, j)
        streams.append((j, pool, E.load_numeric(r["numeric_path"]), r))
    tr, te, nums = Q.dataset(streams, 2)
    assert tr and te and {x["question"] for x in tr} >= {"where", "part", "solves", "falls"}
    bridge, curve, best = train(tiny.model, tiny.tok, tr, te, nums, steps=4, bs=4, eval_every=2, log=lambda *_: None, out_path=str(tmp_path / "b.safetensors"))
    assert len(curve) == 2 and best in (2, 4) and float(mx.abs(bridge.scale).max()) > 0            # it trained: the zero scale moved
    c = controls(tiny.model, tiny.tok, bridge, tr, te, nums)
    assert set(c) == {"bridge", "shuffled", "text", "majority", "logreg"} and all(0 <= v <= 1 for v in c["bridge"].values())


def test_residual_head_trains_and_runs_as_an_operator(tiny, tmp_path, monkeypatch):
    from mrsi.gen import residual as RS
    from mrsi.ops.registry import OperatorRegistry
    from mrsi.system import BUILT
    streams = []
    for j, lr in enumerate((1e-3, 3e-3, 2e-3)):
        s = copy.deepcopy(BASE); s["weights"]["lr"] = lr
        L = SystemLearner(s, j)
        run_lifetime(tiny, L, CONCEPTS, j, Budget(chunks=3, chunk=8, updates=2, batch=4, n_iid=2, n_ood=2), retention=False, log=lambda *_: None, scoring=False)
        path = str(tmp_path / f"n{j}.npz"); E.save_numeric(path, L.numeric, L.hindsight)
        streams.append((j, "gen_select" if j == 2 else "gen_zoo", E.load_numeric(path), None))
    items = RS.transitions(streams)
    tr, te = [x for x in items if x["pool"] == "gen_zoo"], [x for x in items if x["pool"] == "gen_select"]
    head, rep = RS.train(tr, te, steps=6, eval_every=3, log=lambda *_: None, out_path=str(tmp_path / "head.safetensors"))
    assert rep["heldout"]["constant"] > 0 and rep["heldout"]["hindsight_ls (lower bound)"] <= rep["heldout"]["constant"] + 1e-6
    monkeypatch.setattr(B, "ARTIFACT_ROOTS", [str(tmp_path)])
    R = OperatorRegistry(BUILT)
    for d in default_registry().view():
        R.register(d, default_registry().entries[d.key]["impl"], "built_in")
    key = B.register_residual_step(R, str(tmp_path / "head.safetensors"), 1)
    s = R.apply(copy.deepcopy(BASE), edit_for(BASE, [(key, {"gain": 1.0, "scope": "all", "modules": "all"})]))
    B.use_registry(R)
    try:
        L = SystemLearner(s, 0)
    finally:
        B.use_registry(None)
    run_lifetime(tiny, L, CONCEPTS, 0, Budget(chunks=2, chunk=8, updates=2, batch=4, n_iid=2, n_ood=2), retention=False, log=lambda *_: None, scoring=False)
    assert [a["op"] for a in L.components.log] == [key] * 2 and L.components.log[-1]["head_sha256"]


def test_soft_tokens_enter_at_the_marker_and_the_cache_stays_exact(tiny):
    import numpy as np
    from mrsi import llm as M
    from mrsi.gen.bridge import NumericBridge
    m, tok = tiny.model, tiny.tok
    num = {"sketch": np.random.default_rng(0).normal(size=(6, 2, 64)).astype("float32").tolist(), "stats": np.ones((6, 6), "float32").tolist()}
    j = {"prompt": f"Static part.\n{M.MARK}\nEvidence part.", "n": 2, "temperature": 0.0, "seed": 0, "thinking": True, "think_tokens": 3, "answer_tokens": 4, "numeric": num}
    M.BRIDGE[0] = None
    r0 = M.propose_job(m, tok, j, M.PrefixCache())
    assert "soft_tokens" not in r0["timing"]                                         # no bridge: the marker is simply removed
    b = NumericBridge(64, n_queries=4, d=16, n_modules=6); b.scale = mx.ones((1,))
    M.BRIDGE[0] = b
    try:
        cache, nxt, ids, thought, T = M.think(m, tok, j, M.PrefixCache())
        assert T["soft_tokens"] == 4 and cache[0].offset + len(nxt) == len(ids) + len(thought) + len(nxt)
        r = M.propose_job(m, tok, j, M.PrefixCache())
        assert len(r["texts"]) == 2
        h = M.embed_job(m, tok, {"prefix": j["prompt"], "candidates": ["x"], "numeric": num})["hidden"]
        assert len(h[0]) == 64
    finally:
        M.BRIDGE[0] = None


def test_adapter_dpo_trains_from_practice_pairs_and_starts_at_the_base(tiny, tmp_path):
    from mlx_lm.models import qwen3
    from mrsi.gen import train_adapter as TA
    mx.random.seed(1)
    m = qwen3.Model(qwen3.ModelArgs(model_type="qwen3", hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4,
                                    num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6, vocab_size=151936, max_position_embeddings=2048,
                                    rope_theta=1e6, tie_word_embeddings=True))
    mx.eval(m.parameters())
    TA.attach_lora(m, layers=2)
    gens = [{"learner": l, "prompt": f"Improve learner {l}.", "candidates": [{"changes": [["memory.replay@1", {"value": 0.5}]], "rationale": "forgetting"},
                                                                       {"changes": [["weights.lr@1", {"value": 0.01}]], "rationale": "faster"}]} for l in (1, 2)]
    outs = [{"learner": l, "changes": [["memory.replay@1", {"value": 0.5}]], "probe_score": 0.02, "full_change": 0.05} for l in (1, 2)] + \
           [{"learner": l, "changes": [["weights.lr@1", {"value": 0.01}]], "probe_score": -0.01, "full_change": -0.03} for l in (1, 2)]
    P = TA.pairs(gens, outs)
    assert len(P) == 2 and all(p["fidelity"] == "full" and "replay" in p["better"] for p in P)
    rep = TA.train(m, tiny.tok, [P[0]], [P[1]], steps=3, eval_every=3, log=lambda *_: None, out_path=str(tmp_path / "phi.safetensors"))
    assert rep["curve"][-1]["base_pref_acc"] is not None and (tmp_path / "phi.safetensors").exists()
