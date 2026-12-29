"""Task 6C: identifiable linear environment, generator compatibility, gradient flow, isolation, resume, exclusion."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from srsi_meta import linear as L
from srsi_meta.adapt import Held, adapt, adaptation_lock, meta_objective
from srsi_meta.edits import EditSpace
from srsi_meta.generator import UpdateGenerator
from srsi_meta.rules import SGD, Adam

CPU = torch.device("cpu")


def _setup(cfg=None):
    env = L.LinearEnv(cfg or L.EnvConfig()); m = env.model(); sp = EditSpace(m, rank=env.cfg.rank)
    return env, m, sp


# ---------------------------------------------------------------- Phase A: environment validity
def test_environment_validity_float64():
    env, m, sp = _setup()
    for split in env.SPLITS:
        for i in range(25):
            t = env.task(split, i); dW = t["hidden"].get()["dW"]
            assert float((L.ls_oracle(env, t["support"]) - dW).norm() / dW.norm()) < 1e-5          # oracle recovers dW*
            assert t["support_rank"] == env.cfg.d and np.isfinite(t["support_condition"])          # full input rank
            assert int(torch.linalg.matrix_rank(dW)) <= env.cfg.rank                               # within the rank
            rel = float(dW.norm() / env.W0.norm())
            assert env.cfg.rho[0] - 1e-12 <= rel <= env.cfg.rho[1] + 1e-12 < env.cfg.tau          # within the trust region
            Q = t["eval"].get()
            assert L.frozen_mse(env, Q) / float(Q["Y"].pow(2).mean()) > 1e-3                       # nontrivial frozen error
            assert not torch.equal(t["support"]["X"][: env.cfg.d], Q["X"][: env.cfg.d])            # independent inputs


def test_hidden_edits_vary_and_families_are_structured():
    env, m, sp = _setup()
    a, b = env.task("train", 0)["hidden"].get()["dW"], env.task("train", 1)["hidden"].get()["dW"]
    assert abs(L.cos(a, b)) < 0.999
    assert not torch.equal(env.task("train", 3)["support"]["X"], env.task("test_in", 3)["support"]["X"])   # split namespaces
    for split in ("train", "test_out"):
        U, V = (torch.tensor(x) for x in env.families[env.SPLITS[split][1]])
        dW = env.task(split, 7)["hidden"].get()["dW"]; I = torch.eye(env.cfg.d, dtype=torch.float64)
        assert float(((I - U @ U.T) @ dW).norm()) < 1e-10 and float((dW @ (I - V @ V.T)).norm()) < 1e-10
    assert float(np.linalg.norm(env.families["F_train"][0].T @ env.families["F_test"][0])) < 2.0     # families differ


def test_rank4_and_d16_configuration_is_also_valid():
    env, m, sp = _setup(L.EnvConfig(d=16, rank=4, n_support=32))
    t = env.task("val_in", 0); dW = t["hidden"].get()["dW"]
    assert float((L.ls_oracle(env, t["support"]) - dW).norm() / dW.norm()) < 1e-5 and int(torch.linalg.matrix_rank(dW)) <= 4


# ---------------------------------------------------------------- isolation and information
def test_adaptation_sees_only_the_support_set():
    env, m, sp = _setup(); t = env.task("val_in", 0)
    with pytest.raises(TypeError):
        L.adapt_linear(m, sp, Adam(1e-2), t["eval"], 2, CPU)
    with pytest.raises(TypeError):
        L.adapt_linear(m, sp, Adam(1e-2), {**t["support"], "dW": t["hidden"].get()["dW"]}, 2, CPU)
    with adaptation_lock():
        with pytest.raises(PermissionError):
            t["hidden"].get()
    torch.manual_seed(0); gen = UpdateGenerator(sp, 1e-2, "G1", rule_dim=env.cfg.d)
    torch.nn.init.normal_(gen.coord_out.weight, std=0.1)
    a, _ = L.adapt_linear(m, sp, gen, t["support"], 4, CPU)
    t["eval"].get()["Y"].zero_(); t["hidden"].get()["dW"].zero_()                                 # corrupt held data
    b, _ = L.adapt_linear(m, sp, gen, t["support"], 4, CPU)
    assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"]))


def test_generator_inputs_carry_task_information():
    env, m, sp = _setup(); cs = []
    for i in range(20):
        t = env.task("val_in", i); X, Y = t["support"]["X"], t["support"]["Y"]
        cs.append(L.cos(-(X @ env.W0.T - Y).T @ X, t["hidden"].get()["dW"]))        # support gradient direction vs dW*
    assert np.mean(cs) > 0.7
    # the sketches handed to the generator differ between tasks
    from srsi_meta.adapt import Capture
    sk = []
    for i in range(2):
        t = env.task("val_in", i); st = sp.zeros(); ts = [x.requires_grad_() for x in sp.tensors(st)]; sp.apply(sp.from_tensors(st, ts))
        with Capture(sp, keep_graph=False) as cap:
            loss = (m(t["support"]["X"]) - t["support"]["Y"]).pow(2).mean(); torch.autograd.grad(loss, ts)
        sk.append(cap.features(sp.from_tensors(st, ts))[0]); sp.clear()
    assert not torch.allclose(sk[0][0], sk[1][0]) and not torch.allclose(sk[0][1], sk[1][1])


# ---------------------------------------------------------------- generator compatibility and exact initialisation
def test_generator_at_init_equals_lora_adam_on_the_linear_model():
    env, m, sp = _setup(); t = env.task("val_in", 1)
    ref, rl = L.adapt_linear(m, sp, Adam(3e-2), t["support"], 6, CPU)
    for v in ("G1", "metasgd", "conv_blind"):
        st, lg = L.adapt_linear(m, sp, UpdateGenerator(sp, 3e-2, v, rule_dim=env.cfg.d), t["support"], 6, CPU)
        for a, b in zip(rl["trace"], lg["trace"]):
            assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"])), v
    st0, _ = L.adapt_linear(m, sp, UpdateGenerator(sp, 3e-2, "G0", rule_dim=env.cfg.d), t["support"], 6, CPU)
    assert float(st0["B"][0].abs().sum()) == 0
    assert UpdateGenerator(sp, 3e-2, "G1", rule_dim=env.cfg.d).slot_emb.num_embeddings == 2


# ---------------------------------------------------------------- gradient flow
def _J(env, m, sp, gen, t, K, mode):
    st, lg = L.adapt_linear(m, sp, gen, t["support"], K, CPU, mode=mode)
    return L.linear_objective(env, sp, st, lg["trace"][1], t, lg["trace"])[0]


def test_nonzero_meta_gradients_and_finite_differences():
    env, m, sp = _setup(); t = env.task("val_in", 2)
    torch.manual_seed(0); gen = UpdateGenerator(sp, 3e-2, "G1", rule_dim=env.cfg.d)
    L.meta_train_linear(env, m, sp, gen, lambda s, j: env.task("train", s), 3, 2, CPU, lr=5e-2, meta_batch=1)
    gen.zero_grad(); _J(env, m, sp, gen, t, 2, "first").backward()
    for name in ("coord_out.weight", "coord1.weight", "film.weight", "ctx1.weight", "enc_summary.weight", "log_alpha", "log_sigma"):
        assert float(dict(gen.named_parameters())[name].grad.abs().sum()) > 0, name
    p, idx, h = gen.coord_out.bias, 1, 1e-6
    for K, expect_fo_exact in ((1, True), (2, False)):
        with torch.no_grad():
            old = p[idx].item(); p[idx] = old + h
        jp = float(_J(env, m, sp, gen, t, K, "second"))
        with torch.no_grad():
            p[idx] = old - h
        jm = float(_J(env, m, sp, gen, t, K, "second"))
        with torch.no_grad():
            p[idx] = old
        fd = (jp - jm) / (2 * h); grads = {}
        for mode in ("first", "second"):
            gen.zero_grad(); _J(env, m, sp, gen, t, K, mode).backward(); grads[mode] = float(p.grad[idx])
        assert abs(grads["second"] - fd) <= 1e-5 * max(1.0, abs(fd))
        if expect_fo_exact:
            assert abs(grads["first"] - fd) <= 1e-5 * max(1.0, abs(fd))
    cmp = L.compare_meta_gradients(env, m, sp, gen, [t], 1, CPU)
    assert cmp["cos"] > 1 - 1e-9 and cmp["rel_err"] < 1e-6                               # K = 1: first order is exact


def test_penalties_do_not_prevent_recovery():
    b = L.penalty_bias(0.4)
    assert b["s_star"] > 0.98 and b["normalised_residual"] < 1e-3
    env, m, sp = _setup(); t = env.task("val_in", 3); dW = t["hidden"].get()["dW"]
    st_true = sp.zeros(); U, S, Vh = torch.linalg.svd(dW); st_true["A"][0] = Vh[:1]; st_true["B"][0] = U[:, :1] * S[:1]
    j_true = L.linear_objective(env, sp, st_true, st_true, t, None)[0]
    j_frozen = L.linear_objective(env, sp, sp.zeros(), sp.zeros(), t, None)[0]
    assert float(j_true) < 0.05 < float(j_frozen)


def test_metrics_and_closed_form_baselines():
    env, m, sp = _setup(); t = env.task("val_in", 4)
    mo = L.edit_metrics(env, t, L.ls_oracle(env, t["support"], 1))
    assert mo["recovery_error"] < 1e-8 and mo["cos_true"] > 1 - 1e-10 and mo["normalised_residual"] < 1e-12
    mf = L.edit_metrics(env, t, torch.zeros_like(env.W0))
    assert abs(mf["normalised_residual"] - 1) < 1e-12 and mf["recovery_error"] == 1.0
    mp = L.edit_metrics(env, t, L.projected_gradient_step(env, t["support"], 1))
    assert mp["support_mse"] < L.frozen_mse(env, t["support"])                              # exact line search helps on support
    sh = L.shuffled_support(t)
    assert float((L.ls_oracle(env, sh) - t["hidden"].get()["dW"]).norm() / t["hidden"].get()["dW"].norm()) > 0.5


def test_meta_training_resume_is_exact(tmp_path):
    env, m, sp = _setup(); fn = lambda s, j: env.task("train", s * 2 + j)
    torch.manual_seed(0); full = UpdateGenerator(sp, 3e-2, "G1", rule_dim=env.cfg.d)
    L.meta_train_linear(env, m, sp, full, fn, 4, 2, CPU, meta_batch=2)
    torch.manual_seed(0); part = UpdateGenerator(sp, 3e-2, "G1", rule_dim=env.cfg.d)
    L.meta_train_linear(env, m, sp, part, fn, 4, 2, CPU, meta_batch=2, ckpt=tmp_path / "c.pt", stop_at=2)
    assert torch.load(tmp_path / "c.pt", weights_only=False)["step"] == 2
    torch.manual_seed(1); res = UpdateGenerator(sp, 3e-2, "G1", rule_dim=env.cfg.d)          # different init: overwritten by resume
    L.meta_train_linear(env, m, sp, res, fn, 4, 2, CPU, meta_batch=2, resume=tmp_path / "c.pt")
    assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), res.state_dict().values()))


# ---------------------------------------------------------------- Task 6B behaviour and global exclusion
def test_grid_adaptation_unchanged_by_the_6c_refactor():
    from tests.tiny6b import tiny_inducer, tiny_task
    ref = json.loads((Path(__file__).parent / "data" / "fingerprint_6b_grid.json").read_text())
    h = lambda ts: hashlib.sha256(b"".join(t.detach().cpu().contiguous().numpy().tobytes() for t in ts)).hexdigest()
    ind = tiny_inducer(); sp = EditSpace(ind); task = tiny_task()
    for name in ("adam", "G1", "G0", "metasgd", "conv_blind"):
        for mode in ("first", "second"):
            torch.manual_seed(5)
            rule = Adam(1e-2) if name == "adam" else UpdateGenerator(sp, 1e-2, name, rule_dim=16)
            if name != "adam":
                for p in rule.parameters():
                    torch.nn.init.normal_(p, std=0.05)
            st, lg = adapt(ind, sp, rule, task["support"], 3, CPU, mode=mode)
            obj, _ = meta_objective(ind, sp, st, lg["trace"][1], Held(task["eval"]), Held(task["support"]), torch.zeros((), dtype=torch.float64), CPU, trace=lg["trace"])
            r = ref[f"{name}|{mode}"]
            assert h(st["A"] + st["B"]) == r["edit"] and float(obj.detach()) == r["obj"], (name, mode)
            if name != "adam":
                g = torch.autograd.grad(obj, list(rule.parameters()), allow_unused=True)
                assert h([x for x in g if x is not None]) == r["meta_grad"], (name, mode)


def test_global_exclusion_of_earlier_evaluation_grids():
    from srsi_meta import env as E
    from srsi_meta.exclusion import previous_eval_hashes, task_with_exclusion
    from tests.tiny6b import lib
    ex = previous_eval_hashes()
    assert len(ex) > 7000
    t = task_with_exclusion(lib(), lib().classes["test_T1"][0], E._rng("excl"), 4, 4)
    hs = {E.ghash(x) for e in t["support"] + t["eval"] for x in list(e["xs"]) + [e["query"]]}
    assert not (hs & ex)
