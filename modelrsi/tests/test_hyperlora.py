"""HyperLoRA as the learner's optimizer (mrsi/gen/hyperlora.py, scripts/hyperlora_run.py), on the tiny random model."""
import os
import sys

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mrsi.gen import hyperlora as H
from mrsi.tasks import Example

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import hyperlora_run as RUN  # noqa: E402


def exs(n, off=0):
    return [Example(f"### Problem\nCompute {i} plus {i}.\n### Solution\n", f"{i} + {i} = {2 * i}\nAnswer: {2 * i}\n", str(2 * i), "iid", None)
            for i in range(off, off + n)]


def flat(t):
    return dict(tree_flatten(t))


def batch(R, e):
    return R.collate([R.encode(x) for x in e])


def loss_at(R, th, b):
    """Reasoner._loss as a function of the adapter (flat dict), written with one-hot selection instead of gathers so MLX can
    differentiate it to second order (gather_axis has no VJP with respect to indices). The value equals Reasoner._loss."""
    R.model.update(tree_unflatten(list(th.items())))
    x, pos, lab, msk = b
    h = R.model.model(x)
    P = (mx.arange(h.shape[1])[None, None, :] == pos[..., None]).astype(h.dtype)          # [B, M, L]
    m = R.model
    logits = (m.model.embed_tokens.as_linear(P @ h) if m.args.tie_word_embeddings else m.lm_head(P @ h)).astype(mx.float32)
    tgt = (logits * (mx.arange(logits.shape[-1])[None, None, :] == lab[..., None])).sum(-1)
    ce = (mx.logsumexp(logits, axis=-1) - tgt) * msk
    return (ce.sum(1) / msk.sum(1)).mean()


def setup(tiny, state="none", mode="full", seed=1):
    tiny.reset(seed)
    # a nonzero B so every gradient row is nonzero (a fresh adapter has B = 0, hence dL/dA = 0)
    th = {k: (v + 0.05 * mx.random.normal(v.shape, key=mx.random.key(seed)) if k.endswith("lora_b") else v) for k, v in flat(tiny.adapter()).items()}
    tiny.set_adapter(tree_unflatten(list(th.items())))
    G = H.HyperLoRA(tiny.adapter(), state=state, mode=mode, d=32, cap=1.0, step0=1e-2)
    return G, th


def warm(G, tiny, th, steps=3):
    """A few meta-steps on random cotangents, so every parameter group is active (at init only the zero-initialised scales get gradient)."""
    per, g = tiny.grads(exs(4), [1.0] * 4)
    f = H.features(G._lay, tiny.adapter(), g, g if G._prev else None)
    ctx = mx.ones((H.N_CTX,))
    opt = optim.Adam(learning_rate=1e-2)
    vg = nn.value_and_grad(G, lambda w, Z: H.window_meta_loss(G, w, Z))
    for s in range(steps):
        cot = {k: mx.random.normal(v.shape, key=mx.random.key(100 + s)) for k, v in th.items()}
        _, gp = vg([{"feats": f, "ctx": ctx, "cot": cot}], G.initial_state())
        opt.update(G, gp)
        mx.eval(G.parameters())
    return f, ctx, vg


@pytest.mark.parametrize("state", H.STATES)
@pytest.mark.parametrize("mode", ["full", "const"])
def test_first_edit_is_exactly_zero_and_gradient_reaches_generator(tiny, state, mode):
    G, th = setup(tiny, state, mode)
    per, g = tiny.grads(exs(4), [1.0] * 4)
    f = H.features(G._lay, tiny.adapter(), g, g if G._prev else None)
    e, Z, info = G(f, mx.ones((H.N_CTX,)))
    assert set(e) == set(th) and max(float(mx.abs(v).max()) for v in e.values()) == 0.0
    cot = {k: mx.random.normal(v.shape) for k, v in e.items()}
    _, gp = nn.value_and_grad(G, lambda w, Z0: H.window_meta_loss(G, w, Z0))([{"feats": f, "ctx": mx.ones((H.N_CTX,)), "cot": cot}], G.initial_state())
    gp = flat(gp)
    assert all(bool(mx.isfinite(v).all()) for v in gp.values())
    assert float(mx.abs(gp["s_free"]).max()) > 0
    if mode == "full":
        assert any(k.startswith("mix") and float(mx.abs(v).max()) > 0 for k, v in gp.items())


@pytest.mark.parametrize("mode", ["full", "const"])
def test_after_warmup_every_group_gets_gradient_and_edit_changes_effective_weights(tiny, mode):
    G, th = setup(tiny, "persist", mode)
    f, ctx, vg = warm(G, tiny, th)
    cot = {k: mx.random.normal(v.shape, key=mx.random.key(7)) for k, v in th.items()}
    _, gp = vg([{"feats": f, "ctx": ctx, "cot": cot}, {"feats": f, "ctx": ctx, "cot": cot}], G.initial_state())
    dead = [k for k, v in tree_flatten(gp) if float(mx.abs(v).max()) == 0]
    if mode == "const":
        # never reads the learner: the context and side embeddings are unused, and with one key token the attention weight is
        # exactly 1, so the cross-attention query path gets no gradient. Nothing else may be dead.
        ok = lambda k: k == "e_side" or k.startswith("ctx.") or (k.startswith("cross.") and k.split(".")[2] in ("lq", "q"))
        assert dead and all(ok(k) for k in dead), [k for k in dead if not ok(k)]
    else:
        assert not dead, dead
    e, _, _ = G(f, ctx)
    assert max(float(mx.abs(v).max()) for v in e.values()) > 0
    b = batch(tiny, exs(4, 20))
    before = float(tiny._loss(*b, mx.ones((4,)))[0])
    tiny.set_adapter(tree_unflatten(H.apply_edit(tiny.adapter(), e)))
    now = flat(tiny.adapter())
    assert max(float(mx.abs(now[k] - (th[k] + e[k])).max()) for k in th) < 1e-6      # the learner holds theta + edit exactly
    assert float(tiny._loss(*b, mx.ones((4,)))[0]) != before                          # and the edit changes its function


def test_const_never_reads_the_learner_and_none_reset_ignore_carried_state(tiny):
    Gc, th = setup(tiny, "none", "const")
    f1, ctx1, _ = warm(Gc, tiny, th)
    _, g2 = tiny.grads(exs(4, 40), [1.0] * 4)
    f2 = H.features(Gc._lay, tiny.adapter(), g2)
    a, _, _ = Gc(f1, ctx1)
    b, _, _ = Gc(f2, mx.zeros((H.N_CTX,)) + 3.0)
    assert all(bool(mx.array_equal(a[k], b[k])) for k in a)
    for state in ("none", "reset", "persist"):
        G, th = setup(tiny, state)
        f, ctx, _ = warm(G, tiny, th)
        x, _, _ = G(f, ctx, None)
        y, _, _ = G(f, ctx, G.Z0 + 0.5)
        same = all(bool(mx.array_equal(x[k], y[k])) for k in x)
        assert same == (state != "persist"), state


def test_first_order_cotangent_method_equals_autodiff_and_one_step_is_exact(tiny):
    """K = 1: features at theta_0 do not depend on phi, so first-order IS exact. K = 2: the cotangent method equals autodiff
    of the unroll with stop-gradient features (persistent state, so the recurrence is differentiated too)."""
    G, th0 = setup(tiny, "persist")
    warm(G, tiny, th0)
    tiny.set_adapter(tree_unflatten(list(th0.items())))
    bt, bl = batch(tiny, exs(4)), batch(tiny, exs(4, 30))
    ctx = mx.ones((H.N_CTX,))
    gradL = mx.grad(lambda th, b: loss_at(tiny, th, b))

    def unroll(params, K, exact):
        G.update(params)
        th, Z, tot, prev = dict(th0), G.initial_state(), 0.0, None
        for _ in range(K):
            g = gradL(th, bt)
            f = H.features(G._lay, tree_unflatten(list(th.items())), tree_unflatten(list(g.items())),
                           tree_unflatten(list(prev.items())) if prev is not None else tree_unflatten(list(g.items())), detach=not exact)
            e, Z, _ = G(f, ctx, Z)
            th = {k: th[k] + e[k] for k in th}
            prev = e
            tot = tot + loss_at(tiny, th, bl) / K
        return tot

    assert abs(float(loss_at(tiny, th0, bl)) - float(tiny._loss(*bl, mx.ones((4,)))[0])) < 1e-4    # same loss as the learner's
    tiny.set_adapter(tree_unflatten(list(th0.items())))
    P = G.trainable_parameters()
    for K in (1, 2):
        fo = flat(mx.grad(lambda p: unroll(p, K, False))(P))
        ex = flat(mx.grad(lambda p: unroll(p, K, True))(P))
        # cotangent method: rerun the live passes, collect detached features and post-edit lookahead gradients
        G.update(P)
        th, Z, prev, win, looks = dict(th0), G.initial_state(), None, [], []
        for _ in range(K):
            g = gradL(th, bt)
            f = H.features(G._lay, tree_unflatten(list(th.items())), tree_unflatten(list(g.items())),
                           tree_unflatten(list(prev.items())) if prev is not None else tree_unflatten(list(g.items())))
            e, Z, _ = G(f, ctx, Z)
            th = {k: th[k] + e[k] for k in th}
            prev = e
            win.append({"feats": f, "ctx": ctx})
            looks.append(tree_unflatten(list(gradL(th, bl).items())))      # at the post-edit weights
        cots = H.cotangents(looks)
        cm = flat(mx.grad(lambda p: (G.update(p), H.window_meta_loss(G, [{**w, "cot": c} for w, c in zip(win, cots)], G.initial_state()))[1])(P))
        v = lambda d: np.concatenate([np.array(d[k]).ravel() for k in sorted(d)])
        a, b, c = v(fo), v(cm), v(ex)
        assert np.linalg.norm(a) > 0
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-4, K
        cos = float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c)))
        rel = float(np.linalg.norm(a - c) / np.linalg.norm(c))
        print(f"K={K}: first-order vs exact cosine {cos:.6f}, relative difference {rel:.2e}")
        if K == 1:
            assert rel < 1e-4
        else:
            assert np.isfinite(cos)
    tiny.set_adapter(tree_unflatten(list(th0.items())))


def test_lookahead_gradient_is_at_post_edit_weights(tiny):
    G, th = setup(tiny)
    f, ctx, _ = warm(G, tiny, th)
    tiny.set_adapter(tree_unflatten(list(th.items())))
    e, _, _ = G(f, ctx)
    lb = exs(4, 50)
    _, g_pre = tiny.grads(lb, [1.0] * 4)
    tiny.set_adapter(tree_unflatten(H.apply_edit(tiny.adapter(), e)))
    _, g_post = tiny.grads(lb, [1.0] * 4)                                   # what the runner does after applying the edit
    ref = flat(mx.grad(lambda t: loss_at(tiny, t, batch(tiny, lb)))({k: th[k] + e[k] for k in th}))
    v = lambda d: np.concatenate([np.array(d[k]).ravel() for k in sorted(ref)])
    gp, g0, rf = v(flat(g_post)), v(flat(g_pre)), v(ref)
    err_post, err_pre = np.linalg.norm(gp - rf) / np.linalg.norm(rf), np.linalg.norm(g0 - rf) / np.linalg.norm(rf)
    assert err_post < 1e-3 and err_pre > 10 * err_post, (err_post, err_pre)
    tiny.set_adapter(tree_unflatten(list(th.items())))


def test_lookahead_examples_are_training_examples_disjoint_from_tests():
    from mrsi import evaluate as E
    from mrsi import tasks2 as T
    taken = set()
    for pool, units in (("gen_zoo", (300, 301, 302, 303)), ("gen_select", (300, 301))):    # 303 holds a repeated prompt (regression)
        for u in units:
            for fam, split, cs, kind in E.concepts_for(pool, u):
                c = T.make_concept(fam, split, cs, kind, tuple(sorted(taken)))
                taken |= set(c.names)
                train, look, iid, ood = RUN.concept_data(c, u)           # asserts prefix identity and disjointness itself
                ref, i2, o2 = T.make_data(c, u, RUN.N_TRAIN, E.N, E.N)
                assert [e.prompt for e in train] == [e.prompt for e in ref]
                assert len(look) >= 16 and not {e.prompt for e in look} & {e.prompt for e in iid + ood + train}


def test_accumulated_edits_stay_exact_in_float32(tiny):
    """500 passes of generator-sized edits applied through set_adapter vs a float64 running sum."""
    tiny.reset(3)
    th = flat(tiny.adapter())
    shadow = {k: np.array(v, dtype=np.float64) for k, v in th.items()}
    for s in range(500):
        e = {k: 1e-3 * mx.random.normal(v.shape, key=mx.random.key(s)) for k, v in th.items()}
        tiny.set_adapter(tree_unflatten(H.apply_edit(tiny.adapter(), e)))
        for k in e:
            shadow[k] += np.array(e[k], dtype=np.float64)
    now = flat(tiny.adapter())
    drift = max(float(np.abs(np.array(now[k], dtype=np.float64) - shadow[k]).max()) for k in now)
    assert drift < 1e-5 and all(bool(mx.isfinite(v).all()) for v in now.values())


def test_generator_learns_beneficial_edits_on_tiny(tiny):
    """Online one-shot meta-training on a fixed small task: post-edit lookahead loss must fall below the no-edit loss."""
    G, th = setup(tiny, "none")
    tiny.set_adapter(tree_unflatten(list(th.items())))
    opt = optim.Adam(learning_rate=3e-3)
    vg = nn.value_and_grad(G, lambda w, Z: H.window_meta_loss(G, w, Z))
    tr, lb = exs(8), exs(8, 100)
    start = RUN.loss_only(tiny, lb)
    gains = []
    for s in range(60):
        per, g = tiny.grads(tr[(s % 2) * 4:(s % 2) * 4 + 4], [1.0] * 4)
        f = H.features(G._lay, tiny.adapter(), g)
        ctx = RUN.ctx_vector(G, f, per, 0.0, 0.0, s % 24, 0, s % 6)
        pre = RUN.loss_only(tiny, lb)
        e, _, _ = G(f, ctx)
        tiny.set_adapter(tree_unflatten(H.apply_edit(tiny.adapter(), e)))
        lper, lg = tiny.grads(lb, [1.0] * 8)
        gains.append(pre - float(np.mean(lper)))
        _, gp = vg([{"feats": f, "ctx": ctx, "cot": flat(lg)}], G.initial_state())
        gp, _ = optim.clip_grad_norm(gp, 1.0)
        opt.update(G, gp)
        mx.eval(G.parameters())
    end = RUN.loss_only(tiny, lb)
    assert np.mean(gains[-20:]) > 0 and end < start - 0.05, (start, end, gains[-5:])


# ---------------------------------------------------------------- Stage 2: cold-start integration (runner end to end, tiny model)
class _TestLedger(RUN.Ledger):
    """Tiny-model runs only: the budget cap still applies, the laptop AC-power guard (meant for real GPU work) does not."""
    def check(self, need=0.0):
        if self.spent() + need > self.cap:
            raise RUN.OverBudget("over cap")


def run_main(argv):
    old, led = sys.argv, RUN.Ledger
    sys.argv, RUN.Ledger = ["hyperlora_run.py"] + argv, _TestLedger
    try:
        RUN.main()
    finally:
        sys.argv, RUN.Ledger = old, led


def read(d):
    import json
    return json.load(open(f"{d}/summary.json")), [json.loads(l) for l in open(f"{d}/passes.jsonl")]


@pytest.mark.parametrize("state", ["reset", "persist"])
def test_stage2_cold_start_two_eight_pass_windows_then_frozen_eval(tmp_path, state):
    """From a fresh learner and generator: previous-edit input starts at zeros, >= 2 eight-pass meta-steps, the learned Z0 is
    trained, persistent state changes (logged against Z0 at the first pass), the frozen eval phase runs with the memory probes."""
    import mlx.core as mx2
    out = str(tmp_path / state)
    run_main(["--arm", "gen", "--state", state, "--window", "8", "--tiny", "--d", "32", "--out", out,
              "--train-units", "300", "--eval-units", "300", "--max-concepts", "4"])
    s, rows = read(out)
    tr = [r for r in rows if r["phase"] == "train"]
    assert len(tr) == 72 and s["meta_steps"] == 9 >= 2                       # 72 passes / disjoint 8-pass windows
    assert all(np.isfinite(r["look_post"]) for r in rows)
    assert all(np.isfinite(r["meta_grad_norm"]) for r in tr if "meta_grad_norm" in r)
    ev = [r for r in rows if r["phase"] == "eval"]
    assert ev and "look_noprev" in ev[0] and (("look_resetstate" in ev[0]) == (state == "persist"))
    if state == "persist":
        assert tr[0]["state_change"] > 0 and all(r["state_change"] > 0 for r in tr)
    assert all("cos_negg" in r for r in tr) and all("fit_b" in r for r in tr[9:])     # edits are exactly zero until the first meta-step (pass 8)
    phi0 = H.HyperLoRA(RUN.tiny_reasoner().adapter(), state=state, d=32)    # same seed: the untrained generator
    trained = mx2.load(f"{out}/phi_after_train.safetensors")
    moved = float(mx2.abs(trained["Z0"] - phi0.Z0).max()) > 0
    # reset uses Z0 at every pass, so it is trained. persist uses Z0 only in the first window, where every edit is still exactly zero
    # (zero-initialised heads), so Z0 gets no gradient there: correct truncated BPTT, not a cut path (see the warm-up test).
    assert moved == (state == "reset")
    assert any(float(mx2.abs(trained[k] - v).max()) > 0 for k, v in tree_flatten(phi0.parameters()) if k.startswith("mix"))
    assert os.path.exists(f"{out}/boundary.pkl")


@pytest.mark.parametrize("arm", ["gen", "adamw"])
def test_resume_from_boundary_reproduces_eval_phase_and_retention(tmp_path, arm):
    """Two eval concepts after the boundary, so retention must be matched to the right concept records (by ci, not by position)."""
    import shutil
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    args = ["--arm", arm, "--state", "persist" if arm == "gen" else "none", "--window", "8" if arm == "gen" else "1", "--tiny", "--d", "32",
            "--train-units", "300", "--eval-units", "300", "--max-concepts", "5"]
    run_main(args + ["--out", a])
    os.makedirs(b)
    shutil.copy(f"{a}/boundary.pkl", f"{b}/boundary.pkl")
    run_main(args + ["--out", b, "--resume"])
    sa, ra = read(a)
    sb, rb = read(b)
    ea, eb = [r for r in ra if r["phase"] == "eval"], [r for r in rb if r["phase"] == "eval"]
    assert len(ea) == len(eb) == 48
    assert max(abs(x["look_post"] - y["look_post"]) for x, y in zip(ea, eb)) < 1e-4
    assert [c["ci"] for c in sa["concepts"]] == [c["ci"] for c in sb["concepts"]] == list(range(5))
    for x, y in zip(sa["concepts"], sb["concepts"]):
        assert x["curve"] == y["curve"]
        if x["phase"] == "eval":
            assert "end_iid" in x and (x["end_iid"], x["end_ood"]) == (y["end_iid"], y["end_ood"])
        else:
            assert "end_iid" not in x and "end_iid" not in y


def test_overlapping_windows_need_explicit_flag(tmp_path):
    out = str(tmp_path / "s")
    with pytest.raises(SystemExit):        # overlapping windows replay stale trajectories: refused unless explicitly allowed
        run_main(["--arm", "gen", "--state", "persist", "--window", "8", "--stride", "4", "--tiny", "--out", out])
    run_main(["--arm", "gen", "--state", "persist", "--window", "8", "--stride", "4", "--allow-overlap", "--tiny", "--d", "32", "--out", out,
              "--train-units", "300", "--eval-units", "--max-concepts", "3"])
    s, _ = read(out)
    assert s["meta_steps"] == (72 - 8) // 4 + 1


def test_normgrad_arm_and_momentum_fit(tmp_path):
    out = str(tmp_path / "n")
    run_main(["--arm", "normgrad", "--tiny", "--out", out, "--train-units", "300", "--eval-units", "--max-concepts", "1"])
    s, rows = read(out)
    # -lr * g / RMS(g) per tensor: every tensor moves along its own -g, so the whole update has positive cosine with -g (not 1:
    # each tensor is rescaled separately)
    assert len(rows) == 24 and all(r["cos_negg"] > 0.3 for r in rows)
    ng, pd = mx.random.normal((1000,)), mx.random.normal((1000,))
    f = RUN.momentum_fit(0.3 * ng + 0.7 * pd, ng, pd)
    assert abs(f["fit_a"] - 0.3) < 1e-4 and abs(f["fit_b"] - 0.7) < 1e-4 and f["fit_r2"] > 0.9999


def test_score_every_and_interference_tracking(tmp_path):
    """Training-phase accuracy only at every N-th training concept; held-out scoring and per-pass losses unchanged; every concept
    records its initial and final lookahead loss and the chunk-start / chunk-end recovery trajectory."""
    out = str(tmp_path / "e")
    run_main(["--arm", "adamw", "--tiny", "--out", out, "--train-units", "300", "--eval-units", "300", "--max-concepts", "5", "--score-every", "2"])
    s, rows = read(out)
    tr = [c for c in s["concepts"] if c["phase"] == "train"]
    ev = [c for c in s["concepts"] if c["phase"] == "eval"]
    assert [c["final_iid"] is not None for c in tr] == [False, True, False]
    assert all(len(c["curve"]) == 5 and c["aulc_iid"] is not None and "end_iid" in c for c in ev)
    assert len(rows) == 5 * 24
    for c in s["concepts"]:
        mine = [r for r in rows if r["ci"] == c["ci"]]
        assert c["look_initial"] == pytest.approx(mine[0]["look_pre"], abs=1e-4) and c["look_final"] == pytest.approx(mine[-1]["look_post"], abs=1e-4)
        assert len(c["chunk_pre"]) == len(c["chunk_post"]) == 4
        assert c["chunk_post"][0] == pytest.approx([r for r in mine if r["k"] == 0][-1]["look_post"], abs=1e-4)
