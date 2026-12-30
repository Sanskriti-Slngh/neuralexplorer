"""Task 7-PoC-D: table rule equivalence, factorisation-invariant dense loss, gradient reach."""
import torch

from scripts import task7b as T
from scripts import task7poc as PC
from scripts import task7pocd as PD
from srsi_meta import flood_adapt as FA
from srsi_meta.meta_train import meta_train
from srsi_meta.rules import Adam

CPU = torch.device("cpu")


def _setup(dtype=torch.float32):
    m = T.load_model(T.S0_CKPT, CPU).to(dtype); sp = PC.edit_space(m)
    return m, sp, PC.stream_uncached(1, 0, frozenset())


def test_table_rule_at_init_equals_lora_adam_bitwise():
    m, sp, ep = _setup()
    _, ref = FA.adapt_flood(m, sp, Adam(1e-2), ep["support"], 3, CPU)
    for s0 in (1.0, 4.0):
        _, lg = FA.adapt_flood(m, sp, PD.make_rule(sp, "table", s0, 1e-2), ep["support"], 3, CPU)
        for a, b in zip(ref["trace"], lg["trace"]):
            assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"]))


def test_dense_loss_is_invariant_to_lora_factorisation():
    m, sp, _ = _setup(torch.float64); torch.manual_seed(3)
    Dt = [torch.randn(o, i, dtype=torch.float64) for o, i in sp.shapes]
    st = {"A": [torch.randn(4, i, dtype=torch.float64) for _, i in sp.shapes], "B": [torch.randn(o, 4, dtype=torch.float64) for o, _ in sp.shapes]}
    G = torch.randn(4, 4, dtype=torch.float64) + 3 * torch.eye(4, dtype=torch.float64)
    st2 = {"A": [torch.linalg.solve(G, A) for A in st["A"]], "B": [B @ G for B in st["B"]]}
    assert torch.allclose(PD.dense_loss(sp, st, Dt), PD.dense_loss(sp, st2, Dt), rtol=1e-10)


def test_supervised_gradients_reach_table_and_every_network_group():
    m, sp, _ = _setup(); Dt = PD.target(sp, CPU); fn = lambda s, j: PC.stream_uncached(s, j, frozenset())
    tab = PD.make_rule(sp, "table", 1.0, 1e-2)
    log = meta_train(tab, fn, PD.sup_run_fn(m, sp, CPU, Dt), 1, 1e-2, 1, log_every=1)
    assert log["curve"][0]["group_grad_norms"]["table"] > 0
    net = PD.make_rule(sp, "network", 1.0, 1e-2)
    log = meta_train(net, fn, PD.sup_run_fn(m, sp, CPU, Dt), 3, 1e-2, 1, log_every=1)
    assert all(v > 0 for v in log["curve"][-1]["group_grad_norms"].values()), log["curve"][-1]["group_grad_norms"]
