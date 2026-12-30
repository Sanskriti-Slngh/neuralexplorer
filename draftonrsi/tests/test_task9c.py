"""Task 9C correctness tests (CPU, small)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task9c as T  # noqa: E402
from srsi_meta import env9c as E9, linear as L  # noqa: E402

torch.set_num_threads(1)


def test_checkpoint_integrity():
    assert hashlib.sha256(T.G1_CKPT.read_bytes()).hexdigest() == T.G1_SHA


def test_same_w0_and_original_families_as_6ct():
    env = E9.Env9C(); ref = L.LinearEnv(L.EnvConfig(d=16, rank=4, n_support=32), dtype=torch.float64)
    assert torch.equal(env.W0, ref.W0)
    for f in ("F_train", "F_val", "F_test"):
        assert np.array_equal(env.families[f][0], ref.families[f][0])


def test_rank_and_structure_independent_and_exact():
    env = E9.Env9C()
    for kind in ("structured", "unstructured"):
        for r in (1, 2, 3, 4):
            t = env.task9("t", kind, "C0" if kind == "structured" else None, r, 0)
            dW = t["hidden"].get()["dW"]
            assert int(torch.linalg.matrix_rank(dW, rtol=1e-8)) == r
            assert float(dW.norm() / env.W0.norm()) < env.cfg.tau
            assert t["support_rank"] == env.cfg.d


def test_structured_edits_live_in_family_subspace():
    env = E9.Env9C(); U, V = env.families["H2"]
    dW = env.task9("t", "structured", "H2", 4, 3)["hidden"].get()["dW"].numpy()
    assert np.allclose(U @ U.T @ dW @ V @ V.T, dW, atol=1e-10)


def test_fresh_namespace_differs_from_6ct_tasks():
    env = E9.Env9C()
    a = env.task("test_in", 0)["support"]["X"]; b = env.task9("final", "structured", "F_train", 4, 0)["support"]["X"]
    assert not torch.equal(a, b)


def test_task_local_reset_and_frozen_solver():
    env, model, space = T.setup(); g = T.load_g1(space); w = model.lin.base.weight.detach().clone()
    t = env.task9("t", "unstructured", None, 2, 0)
    st1, _ = L.adapt_linear(model, space, g, t["support"], 4, T.DEV, tau=env.cfg.tau)
    st2, _ = L.adapt_linear(model, space, g, t["support"], 4, T.DEV, tau=env.cfg.tau)
    assert torch.equal(L.dense_of(space, st1), L.dense_of(space, st2))       # no carry-over between tasks
    assert torch.equal(model.lin.base.weight, w)


def test_small_subset_only_and_bound_projection():
    env, model, space = T.setup(); g = T.load_g1(space); g0 = T.load_g1(space)
    fn = lambda s, j: env.task9("t", "unstructured", None, 4, s * 2 + j)
    lg = T.meta_train(env, model, space, g, fn, 3, 0.5, "small", bound_rel=0.01, meta_batch=2)   # huge lr forces projection
    for (n, p), (_, q) in zip(g.named_parameters(), g0.named_parameters()):
        if n.split(".")[0] not in T.SMALL:
            assert torch.equal(p, q), n
    d = float((T.flat(g, "small") - T.flat(g0, "small")).norm())
    assert d <= 0.01 * T.g1_edit_norm(space, "small") * (1 + 1e-9) and lg["projections"] >= 1


def test_leave_no_arc_or_sealed_imports():
    src = (Path(T.__file__)).read_text() + Path(E9.__file__).read_text()
    for bad in ("arc_tgi", "final_transfer", "srsi_data", "arc_dsl"):
        assert bad not in src


def test_mixed_stream_covers_all_families_for_every_rank():
    env = E9.Env9C(); fn = T.mixed_stream(env, 0, "t"); seen = {}
    for idx in range(8 * 12):
        task = fn(idx // 8, idx % 8)
        if task["kind"] == "structured":
            seen.setdefault(task["rank"], set()).add(task["family"])
    assert all(seen[r] == set(E9.NEW_FAMILIES["construct"]) for r in (1, 2, 3, 4)), seen


def test_e_anchor_is_g1_across_cycles():
    env, model, space = T.setup(); g = T.load_g1(space); a0 = [p.detach().clone() for n, p in g.named_parameters() if T.editable(n, "small")]
    fn = lambda s, j: env.task9("t", "unstructured", None, 3, s * 2 + j)
    for _ in range(2):
        T.meta_train(env, model, space, g, fn, 2, 0.5, "small", bound_rel=0.01, meta_batch=2, anchor=a0)
    d = float((T.flat(g, "small") - torch.cat([a.reshape(-1) for a in a0])).norm())
    assert d <= 0.01 * T.g1_edit_norm(space, "small") * (1 + 1e-9)
