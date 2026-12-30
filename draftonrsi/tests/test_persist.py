"""Task 8 critical correctness tests (CPU): persistent accumulation, exact rollback, gradients at the current weights,
trust-region scaling, statistical acceptance, fresh-data isolation, no evidence reuse across changed candidates,
checkpoint recovery, protected core, ARC allocation rules, UNVERIFIED labelling."""
import math

import numpy as np
import pytest
import torch

from scripts import task7b as T
from scripts import task7poc as PC
from srsi_meta import flood_adapt as FA
from srsi_meta import hyperlora as HL
from srsi_persist import arc_plan, flood as FL
from srsi_persist.core import MechanismProposal, MechanismRegistry, ProtectedCore, RecursionNotActivated
from srsi_persist.evidence import EvidenceError, EvidenceRecord, EvidenceRegistry
from srsi_persist.psv import BettingEProcess, Component, LifetimeAlpha, PSVWindow, min_units_noninferiority
from srsi_persist.trust import TrustRegion
from srsi_persist.versioning import VersionStore, low_rank

CPU = torch.device("cpu")


def _model():
    m = T.load_model(T.S0_CKPT, CPU); return m, PC.edit_space(m)


def _edit(sp, seed, scale=0.02):
    g = torch.Generator().manual_seed(seed)
    A = [torch.randn(4, i, generator=g) for o, i in sp.shapes]
    B = [torch.randn(o, 4, generator=g) for o, i in sp.shapes]
    for l, (a, b) in enumerate(zip(A, B)):                                  # relative size `scale` of ||W_l||
        B[l] = b * (scale * sp.wnorm[l] / float((b @ a).norm()))
    return A, B


def _accept(store, vid):
    return {"status": "accepted", "accepted": vid, "incumbent": store.head}


# ---------------------------------------------------------------- versioning
def test_persistent_accumulation_is_exact(tmp_path):
    m, sp = _model(); W0 = [x.base.weight.detach().double().clone() for _, x in sp.mods]
    st = VersionStore(m, sp, tmp_path)
    A1, B1 = _edit(sp, 1); v1 = st.propose(A1, B1, 1); st.commit(v1, _accept(st, v1), 1)
    A2, B2 = _edit(sp, 2); v2 = st.propose(A2, B2, 2); st.commit(v2, _accept(st, v2), 2)
    for (_, x), w0, a1, b1, a2, b2 in zip(sp.mods, W0, A1, B1, A2, B2):
        ref = (w0 + b1.double() @ a1.double() + b2.double() @ a2.double()).float()
        assert torch.equal(x.base.weight.detach(), ref)                     # bit-exact rebuild from S0 + ledger
    assert st.counts()["committed"] == 3 and st.head == v2
    assert st.drift(v2)["mean"] > st.drift(v1)["mean"] > 0


def test_exact_rollback_and_reload(tmp_path):
    m, sp = _model(); s0 = [x.base.weight.detach().clone() for _, x in sp.mods]
    st = VersionStore(m, sp, tmp_path); h0 = st.weight_hash()
    v1 = st.propose(*_edit(sp, 1), 1); st.commit(v1, _accept(st, v1), 1); h1 = st.weight_hash()
    v2 = st.propose(*_edit(sp, 2), 2); st.commit(v2, _accept(st, v2), 2)
    st.rollback("test", 3); assert st.head == v1 and st.weight_hash() == h1 and st.versions[v2]["status"] == "rolled_back"
    st.rollback("test", 4); assert st.head == "S0" and st.weight_hash() == h0
    assert all(torch.equal(x.base.weight.detach(), w) for (_, x), w in zip(sp.mods, s0))
    with pytest.raises(RuntimeError):
        st.rollback("S0 cannot roll back", 5)
    v3 = st.propose(*_edit(sp, 3), 6); st.commit(v3, _accept(st, v3), 6); st.save(); h3 = st.weight_hash()
    m2, sp2 = _model(); st2 = VersionStore.load(m2, sp2, tmp_path)
    assert st2.head == v3 and st2.weight_hash() == h3 and st2.counts() == st.counts()


def test_states_and_commit_rules(tmp_path):
    m, sp = _model(); st = VersionStore(m, sp, tmp_path)
    a, b = st.propose(*_edit(sp, 1), 1), st.propose(*_edit(sp, 2), 1)
    assert st.versions[a]["status"] == st.versions[b]["status"] == "provisional"
    with pytest.raises(RuntimeError):                                       # commit needs a binding accepted decision
        st.commit(a, {"status": "deferred"}, 2)
    with pytest.raises(RuntimeError):
        st.commit(a, {"status": "accepted", "accepted": b, "incumbent": "S0"}, 2)
    st.commit(a, _accept(st, a), 2)
    assert st.versions[b]["status"] == "rejected" and st.versions[b]["reason"] == "incumbent_changed"   # no pooling
    big = st.propose(*_edit(sp, 9, scale=0.9), 3)                           # drift cap
    assert st.versions[big]["status"] == "rejected" and "drift" in st.versions[big]["reason"]
    with st.session(st.head):
        pass
    with pytest.raises(RuntimeError):
        with st.session(st.head):
            with torch.no_grad():
                sp.mods[0][1].base.weight.add_(1e-3)                         # tampering is detected


# ---------------------------------------------------------------- gradients at the current weights
def test_gradients_are_computed_at_the_current_weights(tmp_path):
    m, sp = _model(); st = VersionStore(m, sp, tmp_path)
    ep = PC.stream_uncached(1, 0, frozenset()); sup = ep["support"][:12]
    G0 = HL.support_features(m, sp, sup, CPU)["G"]
    v = st.propose(*_edit(sp, 4, scale=0.08), 1); st.commit(v, _accept(st, v), 1)
    G1 = HL.support_features(m, sp, sup, CPU)["G"]
    b = FA.batch_of([g for g, _ in sup], [y for _, y in sup], CPU)            # independent autograd at the live weights
    Ws = [x.base.weight for _, x in sp.mods]
    for w in Ws:
        w.requires_grad_(True)
    outs, _ = FA.run_loops(m, b, 8, range(1, 9)); L, _ = FA.per_loop_losses(outs, b, range(1, 9))
    gW = torch.autograd.grad(FA.multi_depth(L), Ws)
    for w in Ws:
        w.requires_grad_(False)
    for g1, gw, g0 in zip(G1, gW, G0):
        assert torch.allclose(g1, gw, rtol=1e-4, atol=1e-7)
    assert sum(float((a - c).norm()) for a, c in zip(G1, G0)) > 1e-4         # differs from S0's gradient
    assert sp.wnorm != sp.wnorm0                                             # norms refreshed to the current weights


# ---------------------------------------------------------------- trust region
def test_trust_region_scaling_uses_current_norms_and_never_exceeds_cap(tmp_path):
    m, sp = _model(); st = VersionStore(m, sp, tmp_path)
    v = st.propose(*_edit(sp, 5, scale=0.1), 1); st.commit(v, _accept(st, v), 1)
    tr = TrustRegion(sp.names, 0.05, 0.01, 0.10)
    D = [torch.randn(o, i, dtype=torch.float64) for o, i in sp.shapes]
    for s in (1.0, 0.5):
        out = tr.scale(D, sp.wnorm, s)
        for d, o, w, t in zip(D, out, sp.wnorm, tr.per_matrix()):
            assert float(o.norm()) <= s * t * w * (1 + 1e-9)
            assert torch.allclose(o / o.norm(), d / d.norm())                # direction preserved
    small = [x * 1e-6 for x in D]
    assert all(torch.allclose(a, b) for a, b in zip(tr.scale(small, sp.wnorm), small))   # projection never inflates
    with pytest.raises(ValueError):
        tr.scale(D, sp.wnorm, 1.5)
    for _ in range(10):
        tr.update("accepted", rho=1.0)
    assert all(t <= 0.10 + 1e-12 for t in tr.tau.values())
    for _ in range(10):
        tr.update("rollback")
    assert all(t >= 0.01 - 1e-12 for t in tr.tau.values())


# ---------------------------------------------------------------- statistical acceptance
def test_betting_test_type_I_and_power():
    g = np.random.default_rng(0); n, a = 200, 0.05
    rej = 0
    for _ in range(400):
        e = BettingEProcess(0.5)
        for x in (g.random(n) < 0.5).astype(float):
            if e.update(x) >= 1 / a:
                rej += 1; break
    assert rej / 400 <= a + 0.02
    e = BettingEProcess(0.5)
    hits = [e.update(x) >= 1 / a for x in (g.random(n) < 0.75).astype(float)]
    assert any(hits)
    assert min_units_noninferiority(0.02, 0.05) == 149


def _window(alpha=0.05, n_max=400):
    comps = [Component("gain", "decision", -1, 1, 0.0), Component("ret", "retention", -1, 1, -0.02)]
    return PSVWindow("w", "inc", ["c1", "c2"], comps, alpha, {"decision": n_max})


def test_window_accepts_clear_improvement_and_respects_intersection_union():
    g = np.random.default_rng(1)
    w = _window(); res = None
    for i in range(400):
        res = w.observe("decision", {"c1": {"gain": float(g.random() < 0.7) - float(g.random() < 0.2)}, "c2": {"gain": 0.0}})
        res = w.observe("retention", {"c1": {"ret": 0.0}, "c2": {"ret": 0.0}})
        if res.status != "open":
            break
    assert res.status == "accepted" and res.accepted == "c1"
    acc = 0                                                                 # retention-harmful candidate: never accepted
    for rep in range(100):
        w = _window(); g = np.random.default_rng(100 + rep)
        for i in range(300):
            w.observe("decision", {"c1": {"gain": 1.0}, "c2": {"gain": 1.0}})
            r = w.observe("retention", {"c1": {"ret": -float(g.random() < 0.05)}, "c2": {"ret": -float(g.random() < 0.05)}})
            if r.status != "open":
                acc += r.status == "accepted"; break
    assert acc / 100 <= 0.05


def test_lifetime_alpha_budget():
    la = LifetimeAlpha(0.05)
    s = sum(la.next_level() for _ in range(100_000))
    assert s <= 0.05 and abs(la.spent_total() - s) < 1e-12


# ---------------------------------------------------------------- fresh data and provenance
def test_fresh_data_isolation_and_no_reuse_across_changed_candidates():
    reg = EvidenceRegistry()
    reg.open("w1", "S0", ["vA"], "gen", frozen_step=10, construction_units=["exp/0"])
    rec = lambda **k: EvidenceRecord(**{**dict(window="w1", incumbent="S0", candidates=("vA",), mechanism="gen", stream="decision",
                                                unit_id="u1", unit_created_step=10, step=10, values={"vA": {"gain": 1.0}}), **k})
    reg.add(rec())
    for bad in (dict(unit_id="u1"), dict(unit_id="exp/0"), dict(unit_id="u2", unit_created_step=9), dict(unit_id="u3", incumbent="vX"),
                dict(unit_id="u4", candidates=("vB",), values={"vB": {}}), dict(unit_id="u5", mechanism="other"), dict(unit_id="u6", values={})):
        with pytest.raises(EvidenceError):
            reg.add(rec(**bad))
    reg.open("w2", "S0", ["vB"], "gen", frozen_step=11)                     # a changed candidate: a NEW window
    with pytest.raises(EvidenceError):                                       # its units cannot be the old window's
        reg.add(rec(window="w2", candidates=("vB",), values={"vB": {}}, unit_id="u1", unit_created_step=11))
    reg.add(rec(window="w2", candidates=("vB",), values={"vB": {}}, unit_id="u7", unit_created_step=11))
    s = reg.state(); r2 = EvidenceRegistry.from_state(s)
    with pytest.raises(EvidenceError):
        r2.add(rec(window="w2", candidates=("vB",), values={"vB": {}}, unit_id="u7", unit_created_step=12))


# ---------------------------------------------------------------- protected core, recursion off, ARC rules, labels
def test_protected_core_and_recursion_inactive():
    c = ProtectedCore()
    assert c.alpha_total == 0.05 and c.eps_correct == c.eps_retention == c.eps_anchor == 0.02 and not c.recursion_enabled
    c.validate({"alpha_total": 0.01, "tau_cap": 0.05})
    for bad in ({"alpha_total": 0.1}, {"eps_correct": 0.05}, {"tau_cap": 0.2}, {"fresh_data_only": False}, {"recursion_enabled": True}):
        with pytest.raises(PermissionError):
            c.validate(bad)
    with pytest.raises(RecursionNotActivated):
        MechanismRegistry(c, "7SF").propose(MechanismProposal("L2", "7SF", {}))


def test_arc_allocation_rules():
    parts = {"u1": "update_val", "u2": "adapt", "u3": "eval", "u4": "heldout_instances", "u5": "lifetime_prefix", "u6": "lifetime_prefix", "u7": "lifetime_prefix"}
    r = arc_plan.allocate("rsi", parts)
    assert r["decision_update_val"] == ["u1"] and r["decision_adapt_prequential"] == ["u2"]
    assert set(r["excluded"]) == {"u3", "u4"} and not (set(r["retention"]) & set(r["anchor"]))
    with pytest.raises(PermissionError):
        arc_plan.allocate("final_transfer", parts)
    f = arc_plan.feasibility(100, 500, 500, 0.0304)
    assert not f["certifiable"] and f["action"].startswith("DEFER")


def test_task_local_selection_is_labelled_unverified():
    m, sp = _model(); ep = PC.stream_uncached(1, 0, frozenset())
    sel, info = FL.task_local_select(m, sp, [None, None], ep["support"][12:16], CPU)
    assert sel.verified is False and "UNVERIFIED" in sel.label


# ---------------------------------------------------------------- checkpoint recovery (small CPU lifetime)
def test_checkpoint_recovery_reproduces_the_uninterrupted_lifetime(tmp_path, monkeypatch):
    from scripts import task8 as T8
    for k, v in {"n_q": 2, "V": 1, "R": 1, "A": 1, "B": 2, "ckpt_every": 2, "eval_every": 3, "probation": 2}.items():
        monkeypatch.setitem(T8.P, k, v)
    monkeypatch.setattr(T8, "power_ok", lambda: (True, "test"))
    monkeypatch.setattr(T8, "mem_free_pct", lambda: 50)
    monkeypatch.setattr(T8, "elapsed", lambda: 0.0)
    arms = ("S0", "CONV", "PSV")
    full = T8.run_lifetime(0, "interleaved", 8, CPU, tmp_path / "full", arms)
    T8.run_lifetime(0, "interleaved", 8, CPU, tmp_path / "part", arms, stop_after=4)
    resumed = T8.run_lifetime(0, "interleaved", 8, CPU, tmp_path / "part", arms)
    import json
    a = json.loads((tmp_path / "full" / "result.json").read_text()); b = json.loads((tmp_path / "part" / "result.json").read_text())
    assert full["status"] == resumed["status"] == "completed"
    for arm in arms:
        assert a["rec"][arm] == b["rec"][arm], arm
    assert a["summary"]["psv"]["counts"] == b["summary"]["psv"]["counts"] and a["summary"]["psv"]["head"] == b["summary"]["psv"]["head"]
