"""Task 6B correction 5: gradient-flow verification (tiny float64 model on CPU)."""
import copy

import numpy as np
import torch

from srsi_meta.adapt import Held, adapt, edit_loss, meta_objective, to_samples
from srsi_meta.edits import EditSpace
from srsi_meta.generator import UpdateGenerator
from srsi_meta.meta import meta_train
from srsi_meta.rules import SGD
from tests.tiny6b import tiny_inducer, tiny_task

CPU = torch.device("cpu")


def _setup(variant="G1", lr0=1e-2):
    ind = tiny_inducer(); sp = EditSpace(ind)
    gen = UpdateGenerator(sp, lr0, variant, rule_dim=16).double()
    return ind, sp, gen, tiny_task()


def _J(ind, sp, gen, task, K, mode):
    st, lg = adapt(ind, sp, gen, task["support"], K, CPU, mode=mode)
    obj, _ = meta_objective(ind, sp, st, lg["trace"][1], Held(task["eval"]), Held(task["support"]), torch.zeros((), dtype=torch.float64), CPU,
                            lam_ret=0.0, trace=lg["trace"])
    return obj


def _probe_params(gen):
    """A few scalar generator parameters that affect the edit at initialisation."""
    return [("log_alpha", gen.log_alpha, 1), ("coord_out.bias", gen.coord_out.bias, 1), ("coord_out.weight", gen.coord_out.weight, (1, 3))]


def _fd(ind, sp, gen, task, K, p, idx, h=1e-6):
    with torch.no_grad():
        old = p[idx].item(); p[idx] = old + h
    jp = float(_J(ind, sp, gen, task, K, "second"))
    with torch.no_grad():
        p[idx] = old - h
    jm = float(_J(ind, sp, gen, task, K, "second"))
    with torch.no_grad():
        p[idx] = old
    return (jp - jm) / (2 * h)


def _autograd(ind, sp, gen, task, K, mode, p, idx):
    gen.zero_grad(set_to_none=True)
    _J(ind, sp, gen, task, K, mode).backward()
    return float(p.grad[idx])


def test_nonzero_meta_gradients_reach_generator():
    ind, sp, gen, task = _setup()
    _J(ind, sp, gen, task, 2, "first").backward()
    assert float(gen.coord_out.weight.grad.abs().sum()) > 0 and float(gen.log_alpha.grad.abs().sum()) > 0
    # after a few meta-steps every parameter group receives gradient (zero-initialised layers unblock)
    meta_train(ind, sp, gen, lambda s, j: {**tiny_task(s * 10 + j), "ret": []}, 3, 2, CPU, lr=1e-2, meta_batch=1, log_every=1)
    gen.zero_grad(set_to_none=True); _J(ind, sp, gen, task, 2, "first").backward()
    for name in ("coord1.weight", "coord2.weight", "film.weight", "ctx1.weight", "enc_summary.weight", "slot_emb.weight", "log_sigma"):
        g = dict(gen.named_parameters())[name].grad
        assert g is not None and float(g.abs().sum()) > 0, name


def test_lora_factors_are_applied_correctly_and_differentiably():
    ind = tiny_inducer(); sp = EditSpace(ind); s = to_samples(tiny_task()["support"])
    st = sp.zeros()
    for B in st["B"]:
        torch.nn.init.normal_(B, std=0.05)
    ref = copy.deepcopy(ind)
    for (name, m), A, B in zip([(n, m) for n, m in ref.named_modules() if n in sp.names], st["A"], st["B"]):
        m.base.weight.data += B @ A                                           # explicit W + B A
    with torch.no_grad():
        sp.apply(st); a = ind(s, 2, 6, CPU)[0][2][0]; sp.clear()
        b = ref(s, 2, 6, CPU)[0][2][0]
    assert torch.allclose(a, b, atol=1e-10)
    # gradients: dL/dB = G A^T and dL/dA = B^T G with G the dense gradient dL/d(dW)
    A = [x.clone().requires_grad_() for x in st["A"]]; B = [x.clone().requires_grad_() for x in st["B"]]
    sp.apply({"A": A, "B": B}); L = edit_loss(ind, sp, None, s, CPU)
    gA = torch.autograd.grad(L, A + B)
    D = [torch.zeros_like(x @ y).requires_grad_() for x, y in zip(B, A)]
    for (_, m), Dl, Al, Bl in zip(sp.mods, D, A, B):
        m.set_delta(torch.eye(Al.shape[1], dtype=Al.dtype), (Bl @ Al).detach() + Dl, 1.0)
    G = torch.autograd.grad(edit_loss(ind, sp, None, s, CPU), D)
    sp.clear()
    n = sp.n
    for l in range(n):
        assert torch.allclose(gA[n + l], G[l] @ A[l].detach().T, atol=1e-10)
        assert torch.allclose(gA[l], B[l].detach().T @ G[l], atol=1e-10)


def test_finite_difference_one_step_matches_both_modes():
    ind, sp, gen, task = _setup()
    for name, p, idx in _probe_params(gen):
        fd = _fd(ind, sp, gen, task, 1, p, idx)
        for mode in ("first", "second"):
            ag = _autograd(ind, sp, gen, task, 1, mode, p, idx)
            assert abs(ag - fd) <= 1e-5 * max(1.0, abs(fd)), (name, mode, ag, fd)   # K = 1: first order is exact


def test_second_order_is_exact_and_first_order_is_an_approximation_at_two_steps():
    ind, sp, gen, task = _setup()
    meta_train(ind, sp, gen, lambda s, j: {**tiny_task(100 + s), "ret": []}, 2, 2, CPU, lr=5e-2, meta_batch=1)   # move off the init
    diffs = []
    for name, p, idx in _probe_params(gen):
        fd = _fd(ind, sp, gen, task, 2, p, idx)
        so = _autograd(ind, sp, gen, task, 2, "second", p, idx)
        fo = _autograd(ind, sp, gen, task, 2, "first", p, idx)
        assert abs(so - fd) <= 1e-5 * max(1.0, abs(fd)), (name, so, fd)
        assert np.isfinite(fo)
        diffs.append(abs(fo - so))
    assert max(diffs) > 0                                                    # the first-order approximation is not exact


def test_no_unintended_detachment():
    ind, sp, gen, task = _setup()
    st, lg = adapt(ind, sp, gen, task["support"], 3, CPU)
    for k, s in enumerate(lg["trace"][1:], 1):
        total = sum(b.sum() for b in s["B"]) + sum(a.sum() for a in s["A"])
        g = torch.autograd.grad(total, [gen.log_alpha, gen.coord_out.bias], retain_graph=True, allow_unused=True)
        assert all(x is not None and float(x.abs().sum()) > 0 for x in g), k


def test_accumulation_and_reset_of_task_local_edits():
    ind = tiny_inducer(); sp = EditSpace(ind); task = tiny_task()
    rule = SGD(0.05)
    st, lg = adapt(ind, sp, rule, task["support"], 3, CPU, tau=None)
    assert not sp.active() and len(lg["trace"]) == 4 and lg["fwd"] == lg["bwd"] == 3
    steps = [torch.cat([b.reshape(-1) for b in s2["B"]]) - torch.cat([b.reshape(-1) for b in s1["B"]]) for s1, s2 in zip(lg["trace"], lg["trace"][1:])]
    assert torch.allclose(sum(steps), torch.cat([b.reshape(-1) for b in st["B"]]))       # the edit is the sum of the steps
    st2, _ = adapt(ind, sp, rule, task["support"], 3, CPU, tau=None)                       # a new task starts from zero
    assert all(torch.equal(a, b) for a, b in zip(st["B"], st2["B"]))
    assert all(torch.equal(a, a0) for a, a0 in zip(lg["trace"][0]["A"], sp.A0)) and all(float(b.abs().sum()) == 0 for b in lg["trace"][0]["B"])
    big = adapt(ind, sp, SGD(50.0), task["support"], 2, CPU, tau=0.05)[0]                  # trust region binds
    assert all(float(r) <= 0.05 + 1e-9 for r in sp.rel_norms(big))
