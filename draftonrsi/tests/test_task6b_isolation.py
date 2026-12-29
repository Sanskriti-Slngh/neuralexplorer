"""Task 6B: evaluation targets are unreachable during adaptation; edits are task-local."""
import numpy as np
import pytest
import torch

from srsi_meta.adapt import Held, adapt, adaptation_lock
from srsi_meta.edits import EditSpace
from srsi_meta.generator import UpdateGenerator
from srsi_meta.rules import Adam
from tests.tiny6b import tiny_inducer, tiny_task

CPU = torch.device("cpu")


def test_adapt_refuses_held_data_and_held_is_locked():
    ind = tiny_inducer(); sp = EditSpace(ind); task = tiny_task()
    with pytest.raises(TypeError):
        adapt(ind, sp, Adam(1e-3), Held(task["eval"]), 1, CPU)
    h = Held(task["eval"])
    with adaptation_lock():
        with pytest.raises(PermissionError):
            h.get()
    assert len(h.get()) == len(task["eval"])


def test_changing_evaluation_targets_cannot_change_the_edit():
    ind = tiny_inducer(); sp = EditSpace(ind); task = tiny_task()
    gen = UpdateGenerator(sp, 1e-2, "G1", rule_dim=16).double()
    torch.nn.init.normal_(gen.coord_out.weight, std=0.1)                    # a non-trivial generator
    a, _ = adapt(ind, sp, gen, task["support"], 3, CPU)
    for e in task["eval"]:
        e["target"] = np.zeros_like(e["target"])                              # corrupt every evaluation target
    b, _ = adapt(ind, sp, gen, task["support"], 3, CPU)
    assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"]))


def test_support_and_evaluation_grids_are_disjoint():
    from srsi_meta.env import ghash
    task = tiny_task(n_S=8, n_Q=8)
    hs = lambda eps: {ghash(x) for e in eps for x in list(e["xs"]) + [e["query"]]}
    assert not (hs(task["support"]) & hs(task["eval"]))
