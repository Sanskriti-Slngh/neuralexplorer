"""Shared fixtures for the Task 6B tests: a tiny float64 inducer and a few tasks."""
import torch

from srsi_meta import env as E
from srsi_model.model import LoopedReasoner, ModelConfig
from srsi_model.rule_encoder import DemoEncoder, RuleInducer

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        _LIB = E.Library()
    return _LIB


def tiny_inducer(dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    bb = LoopedReasoner(ModelConfig(d_model=16, n_heads=2, d_ffn=32, n_blocks=2, max_loops=4, n_ops=4))
    enc = DemoEncoder(d_out=16, d=8, n_heads=2, d_ffn=16, n_blocks=2)
    ind = RuleInducer(bb, enc).to(dtype)
    ind.requires_grad_(False); ind.eval()
    return ind


def tiny_task(seed=0, n_S=3, n_Q=3, cls_index=40):
    L = lib()
    return E.make_task(L, L.classes["train"][cls_index], E._rng("tiny", seed), n_S, n_Q)
