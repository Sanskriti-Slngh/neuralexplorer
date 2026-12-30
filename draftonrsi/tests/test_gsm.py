"""Task 10 Stage 3: correctness tests for the general self-modification system (CPU, fast)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from srsi_gsm import diagnose as DG, editors as ED, loop as LP, modification as M, selector as SEL, system as SY, verify as V  # noqa: E402
from srsi_meta import linear as L, selfmod as S  # noqa: E402

NONDEFAULT = {"learning.log_lr_scale": 0.7, "learning.lr_decay": 0.2, "learning.example_power": 1.0, "learning.minibatch_frac": 0.5,
              "execution.backtrack_retries": 2, "execution.early_stop_tol": 0.05, "tools.linesearch": True, "tools.grad_project": 0.5,
              "workspace.enabled": True, "workspace.init_mix": 1.0}


@pytest.fixture(scope="module")
def ctx():
    return SY.Ctx("R2")


@pytest.fixture(scope="module")
def tasks(ctx):
    return [ctx.sampler(ctx.env, ("t10_test",), i) for i in range(3)]


@pytest.fixture(scope="module")
def experience(ctx):
    return [V.support_only(ctx.sampler(ctx.env, ("t10_test_exp",), i)) for i in range(6)]


def sizes():
    return {"construct": 4, "diag": 3, "experience": 4, "select": 4, "accept": 4, "retain": 3}


# ---------------------------------------------------------------- baseline preserved
def test_default_system_reproduces_G1_bit_exactly(ctx, tasks):
    v = V.SystemVerifier()
    assert v.curve_sys(ctx, ctx.root_system(), tasks) == S.FrozenVerifier().curve(ctx.env, ctx.model, ctx.space, ctx.gen, tasks)
    assert torch.equal(S.flat(list(ctx.root_system().theta)), S.flat(list(ctx.theta_root)))


def test_every_component_setting_changes_behaviour(ctx, tasks, experience):
    root = ctx.root_system(); sup = tasks[0]["support"]
    d0, _, _ = SY.system_adapt(ctx, root, sup, 8)
    for p, v in NONDEFAULT.items():
        extra = {"workspace.enabled": True} if p.startswith("workspace.") or p == "tools.grad_project" else {}
        extra.update({"workspace.init_mix": 1.0} if p == "workspace.enabled" else {})
        s = root.with_changes({p: v, **extra}); mem = SY.build_memory(ctx, s, experience)
        d1, _, _ = SY.system_adapt(ctx, s, sup, 8, mem)
        assert not torch.equal(d0, d1), p


# ---------------------------------------------------------------- 1 editors modify only their authorised component
def test_editors_stay_in_scope(ctx):
    root = ctx.root_system(); rng = np.random.default_rng(0); f = np.zeros(len(DG.FEATURES))
    for comp in ("learning", "execution", "tools", "workspace"):
        ed = ED.ConfigEditor(comp, len(DG.FEATURES))
        for mod in ed.propose({}, root, f, rng, 12):
            assert mod.component == comp and all(p.startswith(comp + ".") for p in mod.paths())
            new = M.apply(root, mod)
            assert {p for p, v in new.config if dict(root.config)[p] != v} <= set(mod.paths())
            assert all(torch.equal(a, b) for a, b in zip(new.theta, root.theta))
    forged = M.Modification("learning", (("tools.linesearch", False, True),), root.hash(), "learning_editor")
    with pytest.raises(M.UnauthorisedModification):
        M.apply(root, forged)
    with pytest.raises(M.UnauthorisedModification):
        M.apply(root, M.Modification("verifier", (("eps_k16", 0.005, 1.0),), root.hash(), "x"))
    with pytest.raises(ValueError):
        M.apply(root, M.config_mod(root, "learning", "learning_editor", {"learning.log_lr_scale": 99.0}))
    wm = M.weight_mod(root, "weights_editor", [t + 0.01 for t in root.theta])
    assert M.apply(root, wm).config == root.config


# ---------------------------------------------------------------- 2 original unchanged before acceptance; 3 rejection leaves it unchanged
def test_original_unchanged_before_acceptance_and_after_rejection(ctx, tasks, experience):
    root = ctx.root_system(); h0 = root.hash(); store = V.SystemVersionStore(root); v = V.SystemVerifier()
    before = v.curve_sys(ctx, root, tasks)
    cand = M.apply(root, M.config_mod(root, "execution", "execution_editor", {"execution.backtrack_retries": 2}))
    vid = store.propose(cand, 1)
    assert root.hash() == h0 and store.head == "S0" and store.system("S0").hash() == h0
    v.curve_sys(ctx, cand, tasks)                                                # evaluating a candidate leaves no trace
    store.reject(vid, "test")
    assert store.head == "S0" and store.versions[vid]["status"] == "rejected"
    assert v.curve_sys(ctx, store.system(store.head), tasks) == before


def test_commit_requires_the_verifier_decision(ctx):
    root = ctx.root_system(); store = V.SystemVersionStore(root)
    vid = store.propose(root.with_changes({"learning.lr_decay": 0.1}), 1)
    with pytest.raises(ValueError):
        store.commit(vid, {"accept": True})                                      # generator cannot certify itself
    store.commit(vid, {"accepted": vid})
    assert store.head == vid


# ---------------------------------------------------------------- 4 rollback restores the exact previous state
def test_rollback_and_reload_are_exact(ctx, tasks, tmp_path):
    root = ctx.root_system(); store = V.SystemVersionStore(root, tmp_path / "vs"); v = V.SystemVerifier()
    before = v.curve_sys(ctx, root, tasks[:2])
    c1 = M.apply(root, M.weight_mod(root, "weights_editor", [t + 1e-3 * torch.randn_like(t) for t in root.theta]))
    vid = store.propose(c1, 1); store.commit(vid, {"accepted": vid})
    assert v.curve_sys(ctx, store.system(store.head), tasks[:2]) != before
    store.save(); re = V.SystemVersionStore.load(tmp_path / "vs")
    assert re.system(re.head).hash() == c1.hash()
    store.rollback("test")
    back = store.system(store.head)
    assert back.hash() == root.hash() and all(torch.equal(a, b) for a, b in zip(back.theta, root.theta)) and back.config == root.config
    assert v.curve_sys(ctx, back, tasks[:2]) == before


# ---------------------------------------------------------------- 5 composed modifications
def test_composition_and_exact_inverse(ctx, tasks, experience):
    root = ctx.root_system()
    comp, end = M.compose(root, [("workspace", "workspace_editor", {"workspace.enabled": True, "workspace.init_mix": 0.8}),
                                 ("learning", "learning_editor", {"learning.example_power": 1.0})])
    assert comp.apply(root).hash() == end.hash()
    step = M.apply(M.apply(root, comp.mods[0]), comp.mods[1])
    assert step.hash() == end.hash() and comp.mods[1].parent == M.apply(root, comp.mods[0]).hash()
    with pytest.raises(M.StaleModification):
        M.apply(root, comp.mods[1])                                              # out-of-order application refused
    back, cur = end, end
    for m in reversed(comp.mods):
        inv = m.inverse(cur.hash()); cur = M.apply(cur, inv)
    assert cur.hash() == root.hash()
    mem = SY.build_memory(ctx, end, experience)
    d_c, _, _ = SY.system_adapt(ctx, end, tasks[0]["support"], 8, mem)
    d_w, _, _ = SY.system_adapt(ctx, M.apply(root, comp.mods[0]), tasks[0]["support"], 8, SY.build_memory(ctx, M.apply(root, comp.mods[0]), experience))
    assert not torch.equal(d_c, d_w)                                             # both members take effect


# ---------------------------------------------------------------- 6 the selector receives no evaluation labels
def test_diagnosis_reads_support_only(ctx, experience):
    full = [ctx.sampler(ctx.env, ("t10_test_diag",), i) for i in range(2)]
    with pytest.raises(PermissionError):
        DG.diagnose(ctx, ctx.root_system(), full, experience, probes=False)    # full tasks (with eval data) refused
    views = [V.support_only(t) for t in full]
    r1 = DG.diagnose(ctx, ctx.root_system(), views, experience)
    tampered = copy.deepcopy(full)
    for t in tampered:                                                           # change every evaluation / hidden target
        t["eval"] = type(t["eval"])({"X": t["eval"].get()["X"], "Y": -t["eval"].get()["Y"]})
    r2 = DG.diagnose(ctx, ctx.root_system(), [V.support_only(t) for t in tampered], experience)
    assert r1 == r2
    assert set(DG.FEATURES) <= set(r1) and all(np.isfinite(list(r1.values())))


# ---------------------------------------------------------------- 7 the generator cannot access acceptance or retention data
def test_acceptance_and_retention_are_sealed(ctx):
    data = V.roles(ctx, 0, 0, sizes(), prefix="t10test")
    with pytest.raises(PermissionError):
        data["accept"].get()
    with pytest.raises(PermissionError):
        data["retain"].get()
    view = V.generator_view(data)
    assert "accept" not in view and "retain" not in view
    with V.verifier_context():
        assert len(data["accept"].get()) == 4
    ids = lambda ts: {(t["split"], t["i"]) for t in ts}
    with V.verifier_context():
        acc, ret = ids(data["accept"].get()), ids(data["retain"].get())
    assert not (ids(view["construct"]) & acc) and not (ids(view["select"]) & acc) and not (ids(view["experience"]) & acc) and not (acc & ret)


# ---------------------------------------------------------------- 8 later proposals depend on previously accepted modifications
def test_later_proposals_build_on_accepted(ctx):
    root = ctx.root_system(); store = V.SystemVersionStore(root); rng = np.random.default_rng(1); f = np.zeros(len(DG.FEATURES))
    ed = ED.ConfigEditor("learning", len(DG.FEATURES))
    early = ed.propose({}, root, f, rng, 1)[0]
    acc = M.apply(root, M.config_mod(root, "learning", "learning_editor", {"learning.log_lr_scale": 1.0}))
    vid = store.propose(acc, 1); store.commit(vid, {"accepted": vid})
    head = store.system(store.head)
    with pytest.raises(M.StaleModification):
        M.apply(head, early)                                                     # proposals made before the commit are stale
    for mod in ed.propose({}, head, f, rng, 8):
        assert mod.parent == head.hash()
        for p, old, new in mod.changes:
            assert old == head.cfg[p]
    assert head.cfg["learning.log_lr_scale"] == 1.0


def test_weight_editor_proposes_from_current_head(ctx):
    data = V.roles(ctx, 0, 0, sizes(), prefix="t10test"); view = V.generator_view(data)
    head = M.apply(ctx.root_system(), M.weight_mod(ctx.root_system(), "w", [t + 1e-3 for t in ctx.theta_root]))
    mods = ED.WeightEditor(ctx).propose(view, head, np.zeros(1), np.random.default_rng(0), 3)
    assert len(mods) == 3 and all(m.parent == head.hash() and m.component == "weights" for m in mods)
    norms = [float(S.flat([b - a for a, b in zip(m.changes[0][1], m.changes[0][2])]).norm()) for m in mods]
    assert norms[0] < norms[1] < norms[2]


# ---------------------------------------------------------------- end to end: one generation through the shared interface
def test_one_generation_end_to_end(ctx):
    data = V.roles(ctx, 0, 0, sizes(), prefix="t10test")
    store = V.SystemVersionStore(ctx.root_system()); log = LP.ExperienceLog()
    eds = ED.make_editors(ctx, len(DG.FEATURES))
    row = LP.run_generation(ctx, store, SEL.FixedSelector("execution"), eds, V.SystemVerifier(), data, 1, np.random.default_rng(0), log, n_props=2)
    assert row["strategy"] == "execution" and row["outcome"] in ("committed", "rejected", "no_candidate_improved_on_selection")
    if row["outcome"] == "committed":
        assert store.head == row["version"]
    else:
        assert store.head == "S0"
    assert len(log.rows) == 1 and "diagnosis" in log.rows[0]
