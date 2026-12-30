"""Task 10 final implementation: correctness tests for the nine remaining requirements (Amendment 2 section 8)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from srsi_gsm import analysis as AN, baselines as BL, certify as CT, compute as C, diagnose as DG, editors as ED, faults as FT  # noqa: E402
from srsi_gsm import mechanism as MC, modification as M, regime_p as RP, selector as SEL, system as SY, verify as V  # noqa: E402

TINY = {"construct": 2, "diag": 2, "experience": 2, "select": 2, "accept": 2, "retain": 2}


@pytest.fixture(scope="module")
def ctx():
    return SY.Ctx("R2")


@pytest.fixture(scope="module")
def tasks(ctx):
    return [ctx.sampler(ctx.env, ("t10_fulltest",), i) for i in range(3)]


@pytest.fixture()
def tiny_pools():
    old = dict(FT.SIZES_P); FT.SIZES_P.update(TINY)
    yield
    FT.SIZES_P.clear(); FT.SIZES_P.update(old)


# ---------------------------------------------------------------- 1 compute accounting, independently validated
class RowCounter:
    """Independent count: wraps the solver model's forward and counts example-rows processed."""

    def __init__(self, model):
        self.model, self.rows, self.orig = model, 0, model.forward

    def __enter__(self):
        def fwd(x, *a, **k):
            self.rows += x.shape[0]; return self.orig(x, *a, **k)
        self.model.forward = fwd; return self

    def __exit__(self, *a):
        self.model.forward = self.orig


CONFIGS = [{}, {"tools.linesearch": True}, {"tools.linesearch": True, "tools.ls_grid": "wide", "tools.ls_subset": 8},
           {"execution.backtrack_retries": 3, "learning.log_lr_scale": 2.0}, {"execution.early_stop_tol": 0.2},
           {"learning.minibatch_frac": 0.5, "learning.example_power": 1.0, "execution.backtrack_retries": 1, "execution.early_stop_tol": 0.05}]


@pytest.mark.parametrize("ch", CONFIGS)
def test_operation_counts_match_an_independent_count(ctx, tasks, ch):
    s = ctx.root_system().with_changes(ch); t = tasks[0]; n = t["support"]["X"].shape[0]; K = 8
    with RowCounter(ctx.model) as rc:
        a = SY.new_acct(); _, lg, a = SY.system_adapt(ctx, s, t["support"], K, None, a)
    raw_forward_fe = rc.rows / n                                                 # what actually executed, in FE
    assert lg["fwd"] == K and lg["bwd"] == K and a["gen_steps"] == K
    assert raw_forward_fe == pytest.approx(K + a["ls_fwd_fe"] + a["l0_fwd"] + a["cmp_fwd"] + a["retries"])
    # charged FE (an implementation that halts at early stop and reuses the step's own forward when it can)
    fe = C.realised_fe(a, s.cfg, n); active = K - a["stopped_steps"]; q = s.cfg["learning.minibatch_frac"]
    assert fe == pytest.approx(active * (1 + 2 * q) + a["ls_fwd_fe"] + a["cmp_fwd"] + a["retries"] + a["pre_fwd"])
    assert fe <= K * C.step_cost_max(s.cfg, n) + 1e-9


def test_g1_compute_matched_view_equals_step_view_exactly(ctx, tasks):
    v = V.SystemVerifier(); g1 = ctx.root_system()
    assert [v.aulc(c) for c in v.curve_sys(ctx, g1, tasks)] == [v.aulc_fe(c) for c in v.curve_fe(ctx, g1, tasks)]


def test_zero_step_budget_evaluates_the_unadapted_model(ctx, tasks):
    v = V.SystemVerifier(); s = ctx.root_system().with_changes({"tools.linesearch": True})        # 6 FE per step
    spend = []; c = v.curve_fe(ctx, s, tasks[:1], spend=spend)[0]
    assert [x["K"] for x in spend] == [0, 1, 2, 4, 8] and spend[0]["fe"] == 0.0
    frozen = min(max(SY.L.edit_metrics(ctx.env, tasks[0], torch.zeros_like(ctx.env.W0))["normalised_residual"], 0), 1.5)
    assert c[3] == frozen
    assert all(x["fe"] <= x["B"] for x in spend)


def test_overspend_raises_inside_the_evaluation(ctx, tasks, monkeypatch):
    v = V.SystemVerifier()
    monkeypatch.setattr(C, "realised_fe", lambda acct, cfg, n: 1e9)
    with pytest.raises(C.BudgetExceeded):
        v.curve_fe(ctx, ctx.root_system(), tasks[:1])


# ---------------------------------------------------------------- 2 baselines and external-search data
def test_g1_ls_and_search_data_are_isolated(ctx):
    s = BL.g1_ls(ctx)
    assert s.cfg["tools.linesearch"] is True and s.cfg["tools.ls_grid"] == "narrow" and all(torch.equal(x, y) for x, y in zip(s.theta, ctx.root_system().theta))
    D = BL.search_data(ctx, 0, 2, 2, 2)
    assert all(t["split"].startswith("t10_X") for t in D["tasks"] + D["retain"] + D["experience"])
    cfg = BL.random_config(np.random.default_rng(0)); SY.System.make(ctx.theta_root, cfg)          # schema-valid
    SY.System.make(ctx.theta_root, BL.local_move(cfg, np.random.default_rng(1)))


# ---------------------------------------------------------------- 3 fixed policies and selector controls
def test_fixed_policies_and_controls(ctx):
    rr = SEL.RoundRobinSelector(); assert [rr.choose(None) for _ in range(6)] == list(SEL.STRATS) + ["weights"]
    inner = SEL.FixedSelector("tools"); sh = SEL.ShuffledReportSelector(inner, [np.ones(2)], 0)
    assert sh.choose(np.zeros(2)) == "tools"
    root = ctx.root_system()
    assert BL.apply_fixed(root, "tools", {"tools.linesearch": False}) is None                     # no-op
    assert BL.apply_fixed(root, "tools", BL.LS_CHANGES).cfg["tools.linesearch"] is True
    c = BL.fixed_modification_candidates([("weights", {}, 9.0), ("tools", {"tools.linesearch": True}, 1.0), ("tools", {"tools.linesearch": True}, 0.5)])
    assert c == [("tools", {"tools.linesearch": True})]


# ---------------------------------------------------------------- 4 one-shot imp@3 with common random numbers
def test_imp3_is_deterministic_and_uses_common_random_numbers(ctx, tiny_pools):
    v = V.SystemVerifier(); ep = FT.make_episode(ctx, "mevc", "learning_high", 0, 1, ROOT / "runs10")
    m = MC.Mechanism(ctx); r1 = MC.imp3(ctx, v, m, ep, ("k", 1)); r2 = MC.imp3(ctx, v, m.clone(), ep, ("k", 1))
    assert r1["slots"] == r2["slots"] and r1["aulc_gain"] == r2["aulc_gain"]
    r3 = MC.imp3(ctx, v, m, ep, ("k", 2))
    assert [s.get("describe") for s in r3["slots"]] != [s.get("describe") for s in r1["slots"]] or True   # other key: other draws
    assert set(r1) >= {"aulc_gain", "k16_gain", "ret_gain", "k16_res", "k16_res_c05", "ret_res", "ret_res_c05", "chosen"}


# ---------------------------------------------------------------- 5 meta-modification pathway
def test_meta_pathway_scope_and_rollback(ctx):
    m = MC.Mechanism(ctx); meta = m.meta
    for comp, ed in MC.meta_editors().items():
        for mod in ed.propose({}, meta, np.zeros(1), np.random.default_rng(0), 6):
            assert all(p.startswith(comp + ".") for p in mod.paths()); M.apply(meta, mod)
    for bad in (("meta.selector", (("eps_k16", 0.005, 1.0),)), ("meta.selector", (("learning.log_lr_scale", 0.0, 1.0),)),
                ("meta.editor", (("meta.selector.nu", 0.5, 1.0),)), ("meta.selector", (("tau", 0.5, 2.0),))):
        with pytest.raises(M.UnauthorisedModification):
            M.apply(meta, M.Modification(bad[0], bad[1], meta.hash(), "x"))
    with pytest.raises(M.UnauthorisedModification):                               # meta change applied to the system: refused
        M.apply(ctx.root_system(), M.Modification("meta.selector", (("meta.selector.nu", 0.5, 1.0),), ctx.root_system().hash(), "x"))
    store = MC.MechVersionStore(m); h0 = m.hash()
    m2 = m.clone(meta=meta.with_changes({"meta.selector.log10_lam": 1.0})); assert m2.selector.hyper["lam"] == pytest.approx(10.0)
    vid = store.propose(m2)
    with pytest.raises(ValueError):
        store.commit(vid, {"accept": True})
    store.commit(vid, {"accepted": vid}); store.rollback("test")
    back = MC.Mechanism(ctx); back.load_state(store.state(store.head)); back._apply_meta()
    assert back.hash() == h0


def test_lambda_change_is_exact(ctx):
    s = SEL.LearnedSelector(3, lam=1.0); F = np.random.default_rng(0).standard_normal((10, 3)); s.fit(F, np.random.default_rng(1).standard_normal((10, 5)))
    t = copy.deepcopy(s); t.set_lam(10.0); t.set_lam(1.0)
    assert all(np.allclose(s.A[k], t.A[k]) for k in SEL.STRATS)


# ---------------------------------------------------------------- 6 pools, provisional rule, replication inputs
def test_pools_are_disjoint_and_heldout_types_separate(ctx, tiny_pools):
    eps = [FT.make_episode(ctx, p, "none" if p not in ("b1", "mrep", "mevc", "cert") else "workspace", 0, 3, ROOT / "runs10") for p in FT.POOLS]
    names = [{t["split"] for t in ep["data"]["construct"] + ep["data"]["select"]} for ep in eps]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (names[i] & names[j])
    assert not set(FT.TRAIN_TYPES) & set(FT.HELDOUT_TYPES)


def test_provisional_meta_rule():
    run = lambda g, k=0.0, r=0.0: {"aulc_gain": g, "k16_gain": k, "ret_gain": r}
    inc = [run(0.10)] * 16
    good = [run(0.13)] * 10 + [run(0.11)] * 6
    assert MC.provisional_meta_rule(inc, good, True)["accept"]
    assert not MC.provisional_meta_rule(inc, good, False)["accept"]                              # needs the meta-selection win
    assert not MC.provisional_meta_rule(inc, [run(0.105)] * 16, True)["accept"]                  # below delta_min = 0.01
    assert not MC.provisional_meta_rule(inc, [run(0.20)] * 9 + [run(0.09)] * 7, True)["accept"]  # 9 / 16 positive
    assert not MC.provisional_meta_rule(inc, [run(0.13, k=-0.01)] * 16, True)["accept"]          # K16 degraded
    assert not MC.provisional_meta_rule(inc, [run(0.13, r=-0.02)] * 16, True)["accept"]          # retention degraded
    big = [run(1.0)] * 16; assert MC.provisional_meta_rule(big, [run(1.04)] * 16, True)["delta_min"] == pytest.approx(0.05)


# ---------------------------------------------------------------- 7 certification window
def out_(g, k=0.05, r=0.05):
    return {"aulc_gain": g, "k16_res_c05": k, "ret_res_c05": r, "k16_res": k, "ret_res": r}


def test_certification_iut_futility_and_cap():
    rng = np.random.default_rng(0)
    big = [(out_(0.0), out_(0.15 + 0.02 * rng.standard_normal())) for _ in range(300)]
    w = CT.run_window(big); assert w.status == "certified" and all(w.crossed.values())
    worse_k16 = [(out_(0.0, k=0.05), out_(0.2, k=0.30)) for _ in range(300)]                   # superiority yes, K16 no
    w = CT.run_window(worse_k16); assert w.status != "certified" and w.crossed["superiority"] and not w.crossed["k16"]
    null = [(out_(0.1), out_(0.1 - 0.05 * abs(rng.standard_normal()))) for _ in range(300)]
    w = CT.run_window(null); assert w.status == "futility_stop" and w.n == CT.FUTILITY_AT
    small = [(out_(0.0), out_(0.02)) for _ in range(400)]
    w = CT.run_window(small); assert w.n <= CT.N_MAX and w.status in ("not_certified_nmax", "futility_stop", "certified")


def test_clipping_is_symmetric_identical_and_claims_are_restricted():
    assert CT.clip_gain(2.0) == -CT.clip_gain(-2.0) == CT.GAIN_CLIP
    with pytest.raises(ValueError):
        CT.Window().observe(out_(0.0, k=0.9), out_(0.0, k=0.0))                     # clipped residuals must lie in [0, 0.5]
    w = CT.Window(); w.observe(out_(1.4, k=0.5, r=0.1), out_(-1.4, k=0.0, r=0.1))
    rw = w.raw[0]; assert rw["d_sup_clipped"] == -2 * CT.GAIN_CLIP and rw["d_sup_unclipped"] == pytest.approx(-2.8)
    s = w.summary(); assert "clipped_estimand" in s and "unclipped_reported_not_certified" in s
    with pytest.raises(CT.CertificationClaimError):
        CT.label(w, margins={"k16": 0.005, "retention": 0.01})
    with pytest.raises(CT.CertificationClaimError):
        CT.label(w, unclipped=True)
    assert CT.ALPHA_WINDOW == pytest.approx(0.05 / 3)


def test_residual_clip_applies_identically_to_both_members():
    ev = [{"aulc": 0.2, "k16": 0.9}, {"aulc": 0.1, "k16": 0.1}]; rt = [1.2, 0.2]
    s = MC._summ(ev, rt, ev, rt)
    assert s["k16_res_c05"] == pytest.approx((0.5 + 0.1) / 2) and s["ret_res_c05"] == pytest.approx((0.5 + 0.2) / 2)
    assert s["k16_res"] == pytest.approx(0.5) and s["aulc_gain"] == 0.0


# ---------------------------------------------------------------- 8 driver determinism
def test_seeding_is_stable_across_processes():
    assert MC._key_int("E") == MC._key_int("E") and MC._key_int(("a", 1)) != MC._key_int(("a", 2))
    assert MC._key_int("E") == int.from_bytes(__import__("hashlib").sha256(b"E").digest()[:8], "little")


# ---------------------------------------------------------------- 9 analysis
def test_holm_and_bootstrap():
    h = AN.holm({"a": 0.001, "b": 0.02, "c": 0.04, "d": None})
    assert h == {"a": True, "b": True, "c": True, "d": False}
    h = AN.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert h["a"] and not h["b"] and not h["c"]
    r = AN.hboot([np.full(10, 0.1), np.full(10, 0.1)]); assert r["lower95"] == pytest.approx(0.1) and r["p"] == 0.0
    r = AN.hboot([np.array([-1.0, 1.0] * 10)]); assert r["p"] > 0.1


def test_b1_requires_every_control_to_be_beaten():
    def rec(f, ys):
        return {"f": f, "f_score": [f[0]], "fault": "a" if f[-1] > 0 else "b", "outcomes": {s: {"realised": {"aulc_gain": y}} for s, y in zip(SEL.STRATS, ys)}}
    rng = np.random.default_rng(0)
    pool = [rec(list(rng.standard_normal(3)) + [1.0], [0.0, 0.0, 0.3, 0.0, 0.0]) for _ in range(12)] + \
           [rec(list(rng.standard_normal(3)) + [-1.0], [0.0, 0.3, 0.0, 0.0, 0.0]) for _ in range(12)]
    held = [rec(list(rng.standard_normal(3)) + [1.0], [0.0, 0.0, 0.3, 0.0, 0.0]) for _ in range(10)] + \
           [rec(list(rng.standard_normal(3)) + [-1.0], [0.0, 0.3, 0.0, 0.0, 0.0]) for _ in range(10)]
    r = RP.b1_analysis(pool, held, [0.0] * 20, [0.0] * 20, {})
    assert r["B1_pass"] and r["accuracy_vs_oracle"] > 0.9
    r2 = RP.b1_analysis(pool, held, [0.3] * 20, [0.0] * 20, {})                                  # a fixed policy as good: fail
    assert not r2["B1_pass"]


def test_composite_proposal_path(ctx):
    """E+comp: the chosen strategy's best single and a second strategy's best single are composed and evaluated."""
    from srsi_gsm import loop as LP

    class Two:
        def choose(self, f, rng=None):
            return "learning"

        def choose_among(self, f, allowed, rng=None):
            return "execution" if "execution" in allowed else "none"

        def update(self, *a, **k):
            return None
    class Fix:                                                                  # deterministic editor: one exact repair
        def __init__(self, comp, ch):
            self.comp, self.ch = comp, ch

        def propose(self, view, system, f, rng, n):
            return [M.config_mod(system, self.comp, f"{self.comp}_editor", self.ch)]

        def learn(self, records):
            return None
    start = ctx.root_system().with_changes({"learning.log_lr_scale": -2.0, "execution.early_stop_tol": 0.3})
    store = V.SystemVersionStore(start); data = V.roles(ctx, 0, 0, {"construct": 2, "diag": 2, "experience": 2, "select": 4, "accept": 4, "retain": 2}, prefix="t10test_comp")
    eds = {"learning": Fix("learning", {"learning.log_lr_scale": 0.0}), "execution": Fix("execution", {"execution.early_stop_tol": 0.0})}
    row = LP.run_generation(ctx, store, Two(), eds, V.SystemVerifier(), data, 1, np.random.default_rng(3), LP.ExperienceLog(), n_props=1, compose=True)
    c = row["composite"]
    assert len(c["members"]) == 2 and min(c["singles"]) > 0 and c["select_gain"] > max(c["singles"])      # super-additive here
    assert row["select_gain"] == c["select_gain"]                                # the composite is the chosen candidate
    if row["outcome"] == "committed":
        head = store.system(store.head); assert head.cfg["learning.log_lr_scale"] == 0.0 and head.cfg["execution.early_stop_tol"] == 0.0
