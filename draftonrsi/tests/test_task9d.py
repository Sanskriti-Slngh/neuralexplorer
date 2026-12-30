"""Task 9D correctness tests (CPU, tiny)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task9c as T9, task9d as D  # noqa: E402
from srsi_meta import linear as L, selfmod as S  # noqa: E402
from srsi_meta.adapt import Held  # noqa: E402
from srsi_persist.evidence import EvidenceError, EvidenceRecord, EvidenceRegistry  # noqa: E402
from srsi_persist.psv import LifetimeAlpha  # noqa: E402

torch.set_num_threads(1)
ENV, MODEL, SPACE = T9.setup()
CFG = S.GenConfig(K_self=2, n_batches=1, n_construct=2, scales=(1.0,), n_select=3, n_accept=4, n_retain=2)


def tasks(key, n):
    return [D.mixed_task(ENV, key, i) for i in range(n)]


def nonedit_state(g):
    names = {n for n, _ in S.SELF_TENSORS}
    return {n: p.detach().clone() for n, p in g.named_parameters() if n not in names}


def test_self_gradient_finite_and_independent_first_order():
    g = T9.load_g1(SPACE); th = S.get_editable(g); ts = tasks(("t9d_grad",), 2)
    grads, _, _ = S.performance_gradient(ENV, MODEL, SPACE, g, th, ts)
    assert all(torch.isfinite(x).all() for x in grads)
    # independent code path: fresh generator, torch.autograd.grad per task, explicit mean
    h = T9.load_g1(SPACE); P = dict(h.named_parameters()); ps = [P[n] for n, _ in S.SELF_TENSORS]
    acc = [torch.zeros_like(p) for p in ps]
    for t in ts:
        st, lg = L.adapt_linear(MODEL, SPACE, h, t["support"], 8, torch.device("cpu"), tau=ENV.cfg.tau)
        o, _ = L.linear_objective(ENV, SPACE, st, lg["trace"][1], t, lg["trace"])
        for a, gi in zip(acc, torch.autograd.grad(o, ps)):
            a += gi / len(ts)
    for x, a in zip(grads, acc):
        assert torch.allclose(x.reshape(-1), a.reshape(-1), rtol=1e-10, atol=1e-14)


def test_exact_gradient_matches_finite_differences():
    """The autograd chain through the inner adaptation, checked against central differences (exact second order)."""
    g = T9.load_g1(SPACE); t = tasks(("t9d_fd",), 1)[0]; P = dict(g.named_parameters())

    def J():
        st, lg = L.adapt_linear(MODEL, SPACE, g, t["support"], 8, torch.device("cpu"), mode="second", tau=ENV.cfg.tau)
        return L.linear_objective(ENV, SPACE, st, lg["trace"][1], t, lg["trace"])[0]
    names = [("log_alpha", 1), ("log_sigma", 0), ("coord_out.weight", 5), ("coord_out.bias", 1)]
    gr = torch.autograd.grad(J(), [P[n] for n, _ in names])
    for (n, i), gfull in zip(names, gr):
        p = P[n]; h = 1e-6
        with torch.no_grad():
            p.view(-1)[i] += h
        jp = float(J())                                                                 # objective needs autograd internally
        with torch.no_grad():
            p.view(-1)[i] -= 2 * h
        jm = float(J())
        with torch.no_grad():
            p.view(-1)[i] += h
        fd = (jp - jm) / (2 * h); an = float(gfull.reshape(-1)[i])
        assert abs(fd - an) <= 1e-5 * max(1.0, abs(fd)), (n, i, fd, an)


def test_only_authorized_parameters_change_and_solver_resets():
    obj = T9.load_g1(SPACE); upd = T9.load_g1(SPACE); w0 = MODEL.lin.base.weight.detach().clone()
    ne_obj, ne_upd, upd_edit = nonedit_state(obj), nonedit_state(upd), S.get_editable(upd)
    th = S.get_editable(obj); ts = tasks(("t9d_auth",), 2)
    delta, _ = S.propose_learned(ENV, MODEL, SPACE, upd, obj, th, ts, 2, S.SelfSpace(th))
    for n, v in nonedit_state(obj).items():
        assert torch.equal(v, ne_obj[n]), n
    for n, v in nonedit_state(upd).items():
        assert torch.equal(v, ne_upd[n]), n
    assert all(torch.equal(a, b) for a, b in zip(S.get_editable(upd), upd_edit))     # the updater is not trained by proposing
    assert torch.equal(MODEL.lin.base.weight, w0)
    st1, _ = L.adapt_linear(MODEL, SPACE, obj, ts[0]["support"], 4, torch.device("cpu"), tau=ENV.cfg.tau)
    st2, _ = L.adapt_linear(MODEL, SPACE, obj, ts[0]["support"], 4, torch.device("cpu"), tau=ENV.cfg.tau)
    assert torch.equal(SPACE.dense(st1)[0], SPACE.dense(st2)[0])                        # task-local edits restart from zero
    assert float(S.flat(delta).norm()) > 0


def test_candidate_evaluation_cannot_access_future_or_construction_data():
    d0 = S.generation_tasks(ENV, 0, 0, CFG, D.mixed_task, D.orig_task); d1 = S.generation_tasks(ENV, 0, 1, CFG, D.mixed_task, D.orig_task)
    ids = lambda d, r: {S.unit_id(t) for t in (sum(d[r], []) if r == "construct" else d[r])}
    roles = ["construct", "select", "accept", "retain"]
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            assert not ids(d0, a) & ids(d0, b)
        assert not ids(d0, a) & ids(d1, a)                                              # later generations are new data
    for r in roles:                                                                      # every unit is tagged with its generation
        assert all(u.split(":")[2] == "0" for u in ids(d0, r)) and all(u.split(":")[2] == "1" for u in ids(d1, r))
    reg = EvidenceRegistry(); reg.open("w", "G1", ["v"], "m", frozen_step=1, construction_units=ids(d0, "construct"))
    cu = next(iter(ids(d0, "construct")))
    with pytest.raises(EvidenceError):
        reg.add(EvidenceRecord("w", "G1", ("v",), "m", "decision", cu, 1, 1, {"v": {}}))
    with pytest.raises(EvidenceError):                                                  # unit created before the freeze
        reg.add(EvidenceRecord("w", "G1", ("v",), "m", "decision", "fresh#0", 0, 1, {"v": {}}))
    with pytest.raises(TypeError):                                                      # adaptation never receives held data
        L.adapt_linear(MODEL, SPACE, T9.load_g1(SPACE), d0["select"][0]["eval"], 2, torch.device("cpu"))
    with pytest.raises(PermissionError):
        with __import__("srsi_meta.adapt", fromlist=["adaptation_lock"]).adaptation_lock():
            d0["select"][0]["eval"].get()


def test_rejected_changes_leave_generator_unchanged_and_exact_rollback(tmp_path):
    g = T9.load_g1(SPACE); th = S.get_editable(g); store = S.GenVersionStore(th, tmp_path / "vs")
    h0 = S.editable_hash(store.theta(store.head))
    v1 = store.propose([t + 0.01 for t in th], 1); store.reject(v1, "test")
    assert store.head == "G1" and S.editable_hash(store.theta(store.head)) == h0
    v2 = store.propose([t + 0.02 for t in th], 2); store.commit(v2, {"accepted": v2})
    with pytest.raises(ValueError):
        store.commit(store.propose([t + 0.03 for t in th], 3), {"accepted": "other"})
    store.save(); s2 = S.GenVersionStore.load(tmp_path / "vs")
    assert s2.head == v2 and all(torch.equal(a, b) for a, b in zip(s2.theta(v2), store.theta(v2)))
    s2.rollback("test"); assert s2.head == "G1" and S.editable_hash(s2.theta(s2.head)) == h0
    S.set_editable(g, s2.theta(s2.head)); assert S.editable_hash(S.get_editable(g)) == h0                  # generator restored exactly


def test_C_and_D_identical_at_gen0_diverge_only_through_updater():
    v = S.FrozenVerifier()
    a_c = D.run_arm("C", 0, 1, CFG, ENV, MODEL, SPACE, v); a_d = D.run_arm("D", 0, 1, CFG, ENV, MODEL, SPACE, v)
    hc, hd = a_c.history[0], a_d.history[0]
    assert hc["selection_aulc"] == hd["selection_aulc"] and hc["selected"] == hd["selected"]
    assert hc["decision"] == hd["decision"] and S.editable_hash(a_c.store.theta(a_c.store.head)) == S.editable_hash(a_d.store.theta(a_d.store.head))
    assert hc["proposals"]["b0"]["proposal_norm"] == hd["proposals"]["b0"]["proposal_norm"]
    # force an accepted modification of D's head, then: D's updater differs, C's does not
    th = a_d.store.theta(a_d.store.head); mod = [t.clone() for t in th]; mod[0] = mod[0] + 0.2; mod[2] = mod[2] * 1.1
    vid = a_d.store.propose(mod, 5); a_d.store.commit(vid, {"accepted": vid})
    data = S.generation_tasks(ENV, 0, 7, CFG, D.mixed_task, D.orig_task)["construct"][0]
    head = a_d.store.theta(a_d.store.head); ss = S.SelfSpace(a_d.theta_g1)
    p_d, _ = S.propose_learned(ENV, MODEL, SPACE, a_d.updater_of(a_d.store), a_d.obj, head, data, 2, ss)
    p_c, _ = S.propose_learned(ENV, MODEL, SPACE, a_c.updater_of(a_c.store), a_c.obj, head, data, 2, ss)
    assert not torch.equal(S.flat(p_d), S.flat(p_c))                                    # accepted change affects proposals
    S.set_editable(a_d.updater, a_d.theta_g1)                                           # same updater -> identical proposal
    p_d2, _ = S.propose_learned(ENV, MODEL, SPACE, a_d.updater, a_d.obj, head, data, 2, ss)
    assert torch.equal(S.flat(p_d2), S.flat(p_c))


def test_generation_rejection_keeps_head_and_registry_blocks_reuse():
    a = D.Arm("D", SPACE); v = S.FrozenVerifier()
    data = S.generation_tasks(ENV, 0, 0, CFG, D.mixed_task, D.orig_task)
    out = S.run_generation("D", 0, ENV, MODEL, SPACE, a.store, a.updater_of, a.obj, v, CFG, data, a.registry, LifetimeAlpha(), a.theta_g1)
    if out.get("decision") == "rejected" or out["selected"] == "no_change":
        assert a.store.head == "G1"
    assert S.editable_hash(S.get_editable(a.obj)) == S.editable_hash(a.store.theta(a.store.head))
    if "candidate_vid" in out:                                                          # acceptance units cannot be reused
        with pytest.raises(EvidenceError):
            a.registry.open("again", a.store.head, ["x"], "m", 0); a.registry.add(EvidenceRecord("again", a.store.head, ("x",), "m", "decision", S.unit_id(data["accept"][0]), 0, 0, {"x": {}}))


def test_iid_sampling_covers_all_families_and_ranks_across_generations_and_seeds():
    fams, ranks = set(), set()
    for seed in (0, 1, 2):
        for gen in range(6):
            for b in range(2):
                for i in range(16):
                    t = D.mixed_task(ENV, ("9d_construct", seed, gen, b), i)
                    ranks.add((t["kind"], t["rank"]))
                    if t["kind"] == "structured":
                        fams.add(t["family"])
    assert fams == set(__import__("srsi_meta.env9c", fromlist=["x"]).NEW_FAMILIES["construct"]) and len(ranks) == 8


def test_in_trajectory_scaling_semantics():
    g = T9.load_g1(SPACE); obj = T9.load_g1(SPACE); th = S.get_editable(g); ss = S.SelfSpace(th); ts = tasks(("t9d_inscale",), 2)
    post, _ = S.propose_learned(ENV, MODEL, SPACE, g, obj, th, ts, 2, ss)
    same, _ = S.propose_learned(ENV, MODEL, SPACE, g, obj, th, ts, 2, ss, inner_scale=1.0)
    assert torch.allclose(S.flat(post), S.flat(same), rtol=0, atol=1e-12)               # c = 1 reproduces the unscaled trajectory (up to rounding of d + (n - d))
    sc, lg = S.propose_learned(ENV, MODEL, SPACE, g, obj, th, ts, 2, ss, inner_scale=0.1)
    assert not torch.allclose(S.flat(sc), 0.1 * S.flat(post))                           # 2nd gradient taken at the scaled position
    assert lg["grad_task_evals"] == 4 and np.isfinite(lg["cos_with_first_neg_grad"])
