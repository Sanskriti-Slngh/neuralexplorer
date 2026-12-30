"""Mechanics on a tiny random Qwen3 (needs only the cached tokenizer, not the weights)."""
import random

import mlx.core as mx
import pytest
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.models import qwen3
from mlx_lm.utils import load_tokenizer

from mrsi import tasks as T
from mrsi.learner import BASELINE, Learner
from mrsi.lifetime import Budget, aulc, run_lifetime
from mrsi.model import BASE, BASE_REV, Reasoner


@pytest.fixture(scope="module")
def tiny():
    from pathlib import Path
    tok = load_tokenizer(Path(snapshot_download(BASE, revision=BASE_REV, allow_patterns=["*.json", "*.txt"],
                                                ignore_patterns=["*.safetensors*"], local_files_only=True)))
    mx.random.seed(0)
    m = qwen3.Model(qwen3.ModelArgs(model_type="qwen3", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
                                    vocab_size=151936, max_position_embeddings=2048, rope_theta=1e6,
                                    tie_word_embeddings=True))
    mx.eval(m.parameters())
    return Reasoner(loaded=(m, tok), layers=2)


def _exs(n=4):
    return T.make_data(T.make_concept("algo", "train", 0), 0, n, 2, 2)[0]


def test_reset_is_base_and_reproducible(tiny):
    x = mx.array([tiny.tok.encode("hello there")])
    tiny.reset(1); a = tiny.model(x)
    tiny.reset(2); b = tiny.model(x)
    assert mx.array_equal(a, b)  # B = 0: the adapter seed cannot matter yet
    tiny.reset(1); p = dict(tree_flatten(tiny.adapter())); p = {k: mx.array(v) for k, v in p.items()}
    tiny.reset(1)
    assert all(mx.array_equal(v, p[k]) for k, v in tree_flatten(tiny.adapter()))


def test_loss_ignores_padding_and_batching(tiny):
    tiny.reset(0)
    ex = _exs(4)
    together, _ = tiny.grads(ex, [1.0] * 4)
    alone = [tiny.grads([e], [1.0])[0][0] for e in ex]
    assert together == pytest.approx(alone, rel=2e-3)


def test_gradient_matches_finite_difference(tiny):
    tiny.reset(0)
    ex, w = _exs(3), [1.0, 2.0, 0.5]
    _, g = tiny.grads(ex, w)
    base = tiny.adapter()
    n = sum((v ** 2).sum() for _, v in tree_flatten(g)) ** 0.5
    d = tree_map(lambda v: v / n, g)

    def loss(eps):
        tiny.set_adapter(tree_map(lambda p, q: p + eps * q, base, d))
        per, _ = tiny.grads(ex, w)
        return sum(a * b for a, b in zip(per, w)) / sum(w)
    fd = (loss(0.05) - loss(-0.05)) / 0.1
    tiny.set_adapter(base)
    assert fd == pytest.approx(n.item(), rel=0.03)


def test_batched_generation_equals_single(tiny):
    tiny.reset(0)
    ps = [e.prompt for e in _exs(5)]
    assert tiny.generate(ps, 12) == [tiny.generate([p], 12)[0] for p in ps]


def test_lifetime_reproducible_and_within_budget(tiny):
    b = Budget(chunks=2, chunk=8, updates=2, batch=4, n_iid=3, n_ood=3)
    cs = [("algo", "train", 0, "pipe"), ("code", "train", 1, None)]
    recs = [run_lifetime(tiny, Learner(BASELINE, 0), cs, 0, b, log=lambda *_: None) for _ in range(2)]
    assert [c["losses"] for c in recs[0]["concepts"]] == [c["losses"] for c in recs[1]["concepts"]]
    assert recs[0]["compute"]["updates"] == 2 * 2 * 2
    assert recs[0]["concepts"][0]["losses"][-1] < recs[0]["concepts"][0]["losses"][0]
    assert "acc_at_end" in recs[0]["concepts"][0]


def test_learner_uses_only_arrived_examples():
    L = Learner(BASELINE, 0)
    L.begin_concept()
    idx, mem = L.select_examples(list(range(16)), [[] for _ in range(96)], 8)
    assert len(set(idx)) == 8 and max(idx) < 16 and mem == []


def test_aulc():
    assert aulc([(0, 0.0), (10, 1.0)]) == 0.5


def test_recording_changes_nothing_and_is_complete(tiny, tmp_path):
    from mrsi.record import Recorder, read
    b = Budget(chunks=2, chunk=8, updates=2, batch=4, n_iid=3, n_ood=3)
    cs = [("algo", "train", 0, "pipe"), ("math", "train", 1, "ops")]
    kw = dict(budget=b, log=lambda *_: None)
    plain = run_lifetime(tiny, Learner(BASELINE, 0), cs, 0, **kw)
    end = {k: mx.array(v) for k, v in tree_flatten(tiny.adapter())}
    rec = Recorder(str(tmp_path / "t" / "x.jsonl.gz"), str(tmp_path / "a"))
    traced = run_lifetime(tiny, Learner(BASELINE, 0), cs, 0, recorder=rec, **kw)
    assert plain["concepts"] == traced["concepts"]
    assert all(mx.array_equal(v, end[k]) for k, v in tree_flatten(tiny.adapter()))
    rows = read(rec.path)
    n = lambda t: sum(r["type"] == t for r in rows)
    assert (n("concept"), n("update"), n("eval")) == (2, 8, 2 * 3 + 1)
    assert all(len(r["outputs"]) == 6 for r in rows if r["type"] == "eval")
    saved = mx.load(str(tmp_path / "a" / "c1.safetensors"))
    assert all(mx.array_equal(v, saved[k]) for k, v in end.items())


def test_diagnostic_matches_h1_then_branches_exactly(tiny):
    import sys
    sys.path.insert(0, "scripts")
    import h1_diag as D
    r = D.run(tiny, "algo", "pipe", 5)
    # the first 24 updates are H1's own procedure
    h1 = run_lifetime(tiny, Learner(BASELINE, 0), [("algo", "train", 5, "pipe")], 0, log=lambda *_: None)
    mean = [sum(u["losses"]) / len(u["losses"]) for u in r["updates_shared"]]
    assert [round(x, 4) for x in mean] == h1["concepts"][0]["losses"]
    assert all(max(u["idx"]) < 64 for u in r["updates_repeat"])
    assert {i for u in r["updates_new"] for i in u["idx"]} >= set(range(64, 128))
    assert [c[0] for c in r["curves"]["new"]] == [c[0] for c in r["curves"]["repeat"]] == [30, 36, 42, 48]


def test_diagnostic_concepts_are_new():
    import sys
    sys.path.insert(0, "scripts")
    import h1_diag as D
    from mrsi.behaviour import behaviour, h1_behaviours
    used = h1_behaviours(T.make_concept, D.KINDS)
    new = [behaviour(T.make_concept(f, "train", s, k)) for f, k, s in D.concepts()]
    assert len(set(new)) == 7 and not set(new) & used


def test_replay_keeps_compute_fixed_and_uses_old_examples(tiny, tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    import replay as P
    from mrsi.record import Recorder, read
    b = Budget(chunks=2, chunk=8, updates=2, batch=4, n_iid=3, n_ood=3)
    cs = [("algo", "train", 0, "pipe"), ("math", "train", 1, "ops")]
    rec = Recorder(str(tmp_path / "x.jsonl.gz"))
    r = run_lifetime(tiny, Learner(P.spec(0.5), 0), cs, 0, b, log=lambda *_: None, recorder=rec)
    rows = read(rec.path)
    up, con = [x for x in rows if x["type"] == "update"], [x for x in rows if x["type"] == "concept"]
    assert all(len(u["idx"]) + len(u["memory"]) == 4 for u in up)
    assert all(not u["memory"] for u in up if u["c"] == 0) and all(len(u["memory"]) == 2 for u in up if u["c"] == 1)
    old = {e["prompt"] for e in con[0]["train"]}
    tests = {e["prompt"] for c in con for e in c["eval"]}
    assert all(set(u["memory"]) <= old and not set(u["memory"]) & tests for u in up)
    assert 0 <= P.end_accuracy(r) <= 1 and len(P.tuning_stream()) == 7
