"""Task 4A adaptation machinery (CPU, synthetic; no task data)."""
import numpy as np
import pytest
import torch

from srsi_data.loader import ARCData, V2_ROOT
from srsi_model.adapt import TargetGate, attach_lora, n_params, run_session
from srsi_model.data import collate
from srsi_model.model import LoopedReasoner, ModelConfig


def synth(i, rng):
    a = rng.integers(0, 4, (3, 3)).astype(np.int8)
    demos = ((a, (a + 1).astype(np.int8)),)
    q = rng.integers(0, 4, (3, 3)).astype(np.int8)
    return (f"u{i}", 0, demos, q), (q + 1).astype(np.int8)


def test_lora_zero_init_and_frozen_base():
    torch.manual_seed(0)
    m = LoopedReasoner(ModelConfig()).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    rng = np.random.default_rng(0)
    s, _ = synth(0, rng)
    b = collate([(*s, None)], 10, "cpu")
    base = m(b, 3)[3][0].clone()
    ps = attach_lora(m, 4)
    assert n_params(ps) == 16384 and len(ps) == 16
    assert torch.allclose(m(b, 3)[3][0], base, atol=1e-6)          # B = 0 -> identical function
    assert all(p.abs().sum() > 0 for p in ps[0::2]) and all(p.abs().sum() == 0 for p in ps[1::2])
    m.clear_deltas()


def test_session_updates_only_adapter_and_restores_backbone():
    torch.manual_seed(0)
    m = LoopedReasoner(ModelConfig()).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    rng = np.random.default_rng(1)
    data = [synth(i, rng) for i in range(8)]
    gate = TargetGate({(s[0], s[1]): t for s, t in data})
    batches = [[data[2 * i][0], data[2 * i + 1][0]] for i in range(4)]
    seen = []
    for method in ("lora_sgd", "lora_adamw", "full_adamw"):
        g = TargetGate({(s[0], s[1]): t for s, t in data})
        info = run_session(m, method, 1e-2, batches, g, torch.device("cpu"), {0, 2, 4},
                           lambda model, step: seen.append((method, step)), 4096)
        assert len(info["step_s"]) == 4 and len(g.online) == 8
        assert all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())   # backbone untouched
        assert all(lin.delta is None for lin in m.adaptable_linears().values())
    assert info["trainable_params"] == sum(p.numel() for p in m.parameters())
    assert ("lora_sgd", 0) in seen and ("full_adamw", 4) in seen


def test_gate_requires_prediction_first():
    g = TargetGate({("a", 0): np.zeros((1, 1), np.int8)})
    with pytest.raises(PermissionError):
        g.reveal(("a", 0))
    g.record(("a", 0), np.zeros((1, 1), np.int8)); assert g.reveal(("a", 0)).shape == (1, 1)


def test_training_targets_uid_filter():
    d = ARCData(V2_ROOT)
    u = d.uids("metatrain", "train")[:3]
    t = d.training_targets("metatrain", "train", uids=u)
    assert sorted(t) == sorted(u)
    with pytest.raises(PermissionError):
        d.training_targets("metatrain", "train", uids=d.uids("metatrain", "eval")[:1] or ["nope"])
