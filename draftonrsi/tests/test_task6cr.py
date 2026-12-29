"""Task 6C-R: stabilised generator configuration (backward compatible; the original path is pinned elsewhere)."""
import numpy as np
import pytest
import torch

from srsi_meta import linear as L
from srsi_meta.adapt import adapt, adaptation_lock
from srsi_meta.edits import EditSpace
from srsi_meta.generator import LOG_MULT_MAX, UpdateGenerator
from srsi_meta.rules import Adam
from tests.tiny6b import tiny_inducer, tiny_task

CPU = torch.device("cpu")


def _setup():
    env = L.LinearEnv(L.EnvConfig()); m = env.model(); sp = EditSpace(m, rank=1)
    return env, m, sp


def _gen(sp, d, variant="G1", stab=True, lr=3e-2, seed=0):
    torch.manual_seed(seed)
    return UpdateGenerator(sp, lr, variant, rule_dim=d, stabilized=stab)


def test_stabilized_init_equals_lora_adam_linear_and_grid():
    env, m, sp = _setup(); t = env.task("val_in", 1)
    ref, rl = L.adapt_linear(m, sp, Adam(3e-2), t["support"], 6, CPU)
    for v in ("G1", "metasgd", "conv_blind"):
        st, lg = L.adapt_linear(m, sp, _gen(sp, env.cfg.d, v), t["support"], 6, CPU)
        for a, b in zip(rl["trace"], lg["trace"]):
            assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"])), v
    assert float(L.adapt_linear(m, sp, _gen(sp, env.cfg.d, "G0"), t["support"], 6, CPU)[0]["B"][0].abs().sum()) == 0
    ind = tiny_inducer(); gsp = EditSpace(ind); task = tiny_task()                      # grid compatibility
    a, _ = adapt(ind, gsp, Adam(1e-2), task["support"], 3, CPU)
    b, _ = adapt(ind, gsp, UpdateGenerator(gsp, 1e-2, "G1", rule_dim=16, stabilized=True), task["support"], 3, CPU)
    assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"]))


def test_shared_parameters_match_the_original_initialisation():
    env, m, sp = _setup()
    o, s = _gen(sp, env.cfg.d, stab=False).state_dict(), _gen(sp, env.cfg.d, stab=True).state_dict()
    assert all(torch.equal(o[k], s[k]) for k in o)
    assert set(s) - set(o) == {f"{n}.{p}" for n in ("ln_enc", "ln_c1", "ln_c2") for p in ("weight", "bias")}


def test_finite_nonzero_meta_gradients_and_finite_differences():
    env, m, sp = _setup(); t = env.task("val_in", 2); g = _gen(sp, env.cfg.d)
    L.meta_train_linear(env, m, sp, g, lambda s, j: env.task("train", s), 3, 2, CPU, lr=5e-2, meta_batch=1)
    J = lambda K, mode: (lambda st_lg: L.linear_objective(env, sp, st_lg[0], st_lg[1]["trace"][1], t, st_lg[1]["trace"])[0])(
        L.adapt_linear(m, sp, g, t["support"], K, CPU, mode=mode))
    g.zero_grad(); J(2, "first").backward()
    for name, p in g.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for name in ("coord_out.weight", "coord1.weight", "film.weight", "ctx1.weight", "ln_c1.weight", "ln_c2.weight", "ln_enc.weight", "log_alpha"):
        assert float(dict(g.named_parameters())[name].grad.abs().sum()) > 0, name
    p, idx, h = g.coord_out.bias, 1, 1e-6
    for K, fo_exact in ((1, True), (2, False)):
        with torch.no_grad():
            old = p[idx].item(); p[idx] = old + h
        jp = float(J(K, "second"))
        with torch.no_grad():
            p[idx] = old - h
        jm = float(J(K, "second"))
        with torch.no_grad():
            p[idx] = old
        fd = (jp - jm) / (2 * h); ag = {}
        for mode in ("first", "second"):
            g.zero_grad(); J(K, mode).backward(); ag[mode] = float(p.grad[idx])
        assert abs(ag["second"] - fd) <= 1e-5 * max(1.0, abs(fd))
        if fo_exact:
            assert abs(ag["first"] - fd) <= 1e-5 * max(1.0, abs(fd))


def test_isolation_and_monitor_does_not_change_updates():
    env, m, sp = _setup(); t = env.task("val_in", 0); g = _gen(sp, env.cfg.d)
    torch.nn.init.normal_(g.coord_out.weight, std=0.3); torch.nn.init.normal_(g.film.weight, std=0.3)
    with pytest.raises(TypeError):
        L.adapt_linear(m, sp, g, t["eval"], 2, CPU)
    a, _ = L.adapt_linear(m, sp, g, t["support"], 4, CPU)
    pr = L.probe_generator(m, sp, g, t, 4, CPU)                                          # monitor on
    b, _ = L.adapt_linear(m, sp, g, t["support"], 4, CPU)
    t["eval"].get()["Y"].zero_(); t["hidden"].get()["dW"].zero_()
    c, _ = L.adapt_linear(m, sp, g, t["support"], 4, CPU)
    assert all(torch.equal(x, y) and torch.equal(x, z) for x, y, z in zip(a["A"] + a["B"], b["A"] + b["B"], c["A"] + c["B"]))
    assert len(pr["inner_steps"]) == 4 and "o2_saturated_share" in pr["inner_steps"][0] and "film_gain_max" in pr["inner_steps"][0]


def _probe(g, m, sp, X, Y, K=2):
    g.monitor_on = True; g.last_monitor = None
    st, _ = L.adapt_linear(m, sp, g, {"X": X, "Y": Y}, K, CPU, tau=0.5)
    mon = g.last_monitor; g.monitor_on = False
    return st, mon


def test_context_is_scale_invariant_under_large_inputs():
    env, m, sp = _setup(); t = env.task("val_in", 5); ctx = {}
    for stab in (False, True):
        g = _gen(sp, env.cfg.d, stab=stab)
        with torch.no_grad():
            for p in g.parameters():
                p.normal_(0, 3.0)                                                         # far-from-init network weights
            g.log_alpha.zero_(); g.log_sigma.zero_()
        for scale in (1.0, 1e3):                                                          # unusually large context inputs
            st, mon = _probe(g, m, sp, t["support"]["X"] * scale, t["support"]["Y"] * scale)
            ctx[(stab, scale)] = max(s_["ctx_out_absmax"] for s_ in mon)
            if stab:
                assert all(np.isfinite(v) for s_ in mon for v in s_.values() if isinstance(v, float))
                assert all(torch.isfinite(x).all() for x in st["A"] + st["B"])
                assert all(0.5 - 1e-12 <= s_["film_gain_min"] and s_["film_gain_max"] <= 1.5 + 1e-12 and s_["film_bias_absmax"] <= 1 + 1e-12 for s_ in mon)
            elif scale == 1.0:
                assert max(s_["film_gain_max"] for s_ in mon) > 10                        # the original gain is unbounded
    assert ctx[(True, 1e3)] < 2 * ctx[(True, 1.0)]                                       # stabilised context ~ scale-invariant
    assert ctx[(False, 1e3)] > 1e3 * ctx[(False, 1.0)]                                   # the original scales with the inputs


def test_multipliers_and_updates_stay_bounded_with_extreme_parameters():
    env, m, sp = _setup(); t = env.task("val_in", 6)
    g = _gen(sp, env.cfg.d, stab=True)
    with torch.no_grad():
        for p in g.parameters():
            p.normal_(0, 3.0)
        g.log_alpha.fill_(50.0); g.log_sigma.fill_(50.0)
    st, mon = _probe(g, m, sp, t["support"]["X"] * 1e3, t["support"]["Y"] * 1e3)
    assert max(g.multipliers()["alpha"]) <= 10 + 1e-9 and max(g.multipliers()["sigma"]) <= 10 + 1e-9
    assert all(torch.isfinite(x).all() for x in st["A"] + st["B"]) and float(sp.rel_norms(st)[0]) <= 0.5 + 1e-9   # trust region binds
    assert all(np.isfinite(v) for s_ in mon for v in s_.values() if isinstance(v, float))
    assert float(torch.exp(LOG_MULT_MAX * torch.tanh(torch.tensor(0.0) / LOG_MULT_MAX))) == 1.0


def test_resume_with_monitor_is_exact(tmp_path):
    env, m, sp = _setup(); t = env.task("train", 0); fn = lambda s, j: t
    full = _gen(sp, env.cfg.d)
    L.meta_train_linear(env, m, sp, full, fn, 6, 2, CPU, lr=1e-2, meta_batch=1, monitor_task=t, monitor_every=2)
    part = _gen(sp, env.cfg.d)
    L.meta_train_linear(env, m, sp, part, fn, 6, 2, CPU, lr=1e-2, meta_batch=1, ckpt=tmp_path / "c.pt", stop_at=3, monitor_task=t, monitor_every=2)
    res = _gen(sp, env.cfg.d, seed=7)
    lg = L.meta_train_linear(env, m, sp, res, fn, 6, 2, CPU, lr=1e-2, meta_batch=1, resume=tmp_path / "c.pt", monitor_task=t, monitor_every=2)
    assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), res.state_dict().values()))
    assert lg["monitor"] and all(r["params_finite"] for r in lg["monitor"])
