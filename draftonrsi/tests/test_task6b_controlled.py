"""Task 6B correction 4: the controlled task has a known, attainable low-rank solution."""
import torch

from scripts.task5e import build_inducer
from srsi_meta.adapt import exact_rate
from srsi_meta.controlled import Teacher, controlled_task
from srsi_meta.edits import EditSpace
from srsi_meta.stats import hier_bootstrap, paired_difference

CPU = torch.device("cpu")


def test_known_solution_is_attainable_and_nontrivial():
    enc = torch.load("runs5f/ckpt/phaseB_final.pt", map_location="cpu", weights_only=False)["encoder"]
    ind = build_inducer("5d", enc); ind.requires_grad_(False); ind.eval()
    sp = EditSpace(ind); T = Teacher(sp, rel=0.08)
    task = controlled_task(T, ind, CPU, seed=3, n_S=4, n_Q=16)
    st = T.state(task["z"])
    assert sum(exact_rate(ind, sp, st, task["eval"], CPU)) == 16                 # the known edit reproduces the teacher
    assert torch.linalg.matrix_rank(T.dense(task["z"])) <= 4
    assert abs(float(sp.rel_norms(st)[T.l]) - 0.08) < 1e-5                         # inside the 0.1 trust region
    assert all(torch.equal(a, b) for a, b in zip(st["B"], sp.project(st, 0.1)["B"]))   # untouched by the projection
    assert not sp.active()


def test_hierarchical_bootstrap():
    r = hier_bootstrap([[1, 0, 1, 1], [0, 1, 1, 0]], n=2000)
    assert r["lo"] <= r["mean"] <= r["hi"] and r["seed_variance_measured"]
    d = paired_difference([[1, 1, 1]], [[0, 0, 1]], n=2000)
    assert abs(d["mean"] - 2 / 3) < 1e-9 and not d["seed_variance_measured"]
