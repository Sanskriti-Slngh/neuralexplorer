"""Task 6B correction 1: the generator at initialisation reproduces LoRA-Adam bit-for-bit (real 5F model, CPU)."""
import torch

from scripts.task5e import build_inducer
from srsi_meta import env as E
from srsi_meta.adapt import adapt
from srsi_meta.edits import EditSpace
from srsi_meta.generator import VARIANTS, UpdateGenerator
from srsi_meta.rules import Adam, floor_steps
from tests.tiny6b import lib

CPU = torch.device("cpu")


def _model():
    enc = torch.load("runs5f/ckpt/phaseB_final.pt", map_location="cpu", weights_only=False)["encoder"]
    ind = build_inducer("5d", enc); ind.requires_grad_(False); ind.eval()
    return ind


def test_conventional_rule_equals_torch_adamw():
    torch.manual_seed(0)
    ps = [torch.randn(6, 4), torch.randn(3, 4)]; ref = [p.clone().requires_grad_() for p in ps]
    opt = torch.optim.AdamW(ref, lr=2e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, foreach=False)
    rule = Adam(2e-3); st = rule.init(ps); cur = [p.clone() for p in ps]
    for _ in range(8):
        gs = [torch.randn_like(p) * 5 for p in ps]
        for r, g in zip(ref, gs):
            r.grad = g.clone()
        torch.nn.utils.clip_grad_norm_(ref, 1.0, foreach=False); opt.step()
        cur, st = rule.step(cur, gs, st)
        assert all(torch.equal(a, b.detach()) for a, b in zip(cur, ref))


def test_generator_variants_at_init_reproduce_lora_adam_bitwise_over_several_steps():
    ind = _model(); sp = EditSpace(ind); L = lib()
    task = E.make_task(L, L.classes["train"][77], E._rng("equiv"), 4, 2)
    ref, rlog = adapt(ind, sp, Adam(1e-3), task["support"], 4, CPU)
    for v in ("G1", "metasgd", "conv_blind"):
        st, lg = adapt(ind, sp, UpdateGenerator(sp, 1e-3, v), task["support"], 4, CPU)
        for k, (a, b) in enumerate(zip(rlog["trace"], lg["trace"])):
            assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"])), (v, k)
    st0, _ = adapt(ind, sp, UpdateGenerator(sp, 1e-3, "G0"), task["support"], 4, CPU)     # G0 has no conventional term
    assert all(float(b.abs().sum()) == 0 for b in st0["B"]) and all(torch.equal(a, a0) for a, a0 in zip(st0["A"], sp.A0))
    sizes = {UpdateGenerator(sp, 1e-3, v).n_params() for v in VARIANTS}
    assert sizes == {37_954}


def test_baseline_steps_use_a_floor():
    assert floor_steps(4, 1.3, 1.0) == 5 and floor_steps(4, 1.24, 1.0) == 4 and floor_steps(1, 0.9, 1.0) == 0
