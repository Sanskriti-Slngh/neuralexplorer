"""Task 7B: flood-fill families, adaptation interface, objectives, metrics, isolation, sealed data, resume (CPU)."""
import inspect
import json

import numpy as np
import pytest
import torch

from scripts import task7b as T
from srsi_env import flood_families as FF
from srsi_env.flood_store import FloodData, SealedError
from srsi_meta import flood_adapt as FA
from srsi_meta.adapt import Capture, Held, adaptation_lock
from srsi_meta.edits import EditSpace
from srsi_meta.generator import UpdateGenerator
from srsi_meta.meta_train import meta_train, train_external
from srsi_meta.rules import Adam

CPU = torch.device("cpu")


def _model(dtype=torch.float32):
    m = T.load_model(T.S0_CKPT, CPU)
    return m.to(dtype)


def _ep(fam="SH", idx=0, n_S=6, n_Q=6, key="t"):
    return FF.make_episode((key, fam, idx), fam, n_S, n_Q)


def _gen(space, lr0=1e-3, v="G1"):
    torch.manual_seed(0)
    return UpdateGenerator(space, lr0, v, rule_dim=FA.REP_DIM, stabilized=True)


# ---------------------------------------------------------------- previous fingerprints, descriptor fix
def test_block_descriptor_fix_and_previous_fingerprints_unchanged():
    from tests.test_task6c import test_grid_adaptation_unchanged_by_the_6c_refactor
    from tests.tiny6b import tiny_inducer
    test_grid_adaptation_unchanged_by_the_6c_refactor()                         # Task 6B grid fingerprint (bit-identical)
    g = UpdateGenerator(EditSpace(tiny_inducer()), 1e-2, "G1", rule_dim=16)
    assert g.slot_desc[::2, 3].tolist() == [0, 0, 0, 0, 1, 1, 1, 1] * 2           # backbone and encoder blocks 0 / 1 as before
    f = _gen(EditSpace(_model()))
    assert f.slot_desc[::2, 3].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]               # flood blocks.i.*: was all 0 before the fix


def test_family_functions_identical_to_5dr():
    from scripts import task5dr as R
    r = np.random.default_rng(3)
    for i in range(200):
        g, y, d = R.sample_flood(r, i % 5)
        y2, d2 = FF.flood(g)
        assert np.array_equal(y, y2) and d == d2 and R._ghash(g) == FF.ghash(g) and R.has_unreachable(g) == FF.has_unreachable(g)
    for fam in FF.ALL_FAMILIES:
        ep = _ep(fam, n_S=8, n_Q=8)
        for k, (g, y) in enumerate(ep.support + ep.query):
            assert np.array_equal(FF.flood(g)[0], y) and FF.flood(g)[1] >= 2 and g.shape[0] <= 6 and g.shape[1] <= 6
        assert all(ep.meta["unreachable_support"][0::2]) and all(ep.meta["unreachable_query"][0::2])
    assert min(_ep("SH", n_S=4, n_Q=4).meta["d_query"]) >= 2
    assert min(FF.make_episode(("t", "SH", 0), "SH", 4, 4, hard=True).meta["d_query"]) >= FF.HARD_D["SH"]


def test_run_loops_equals_forward():
    m = _model(); ep = _ep()
    b = FA.batch_of([g for g, _ in ep.query], [y for _, y in ep.query], CPU)
    with torch.no_grad():
        ref = m(b, 16, read_at=list(range(1, 17))); out, _ = FA.run_loops(m, b, 16, range(1, 17))
    assert all(torch.equal(a, c) for t in ref for a, c in zip(ref[t], out[t]))


# ---------------------------------------------------------------- equivalence, gradients, accumulation
def test_generator_at_init_equals_lora_adam_bitwise_on_flood():
    m = _model(); sp = EditSpace(m); sup = _ep(n_S=8).support
    ref, rlog = FA.adapt_flood(m, sp, Adam(3e-3), sup, 3, CPU)
    for v in ("G1", "metasgd"):
        st, lg = FA.adapt_flood(m, sp, _gen(sp, 3e-3, v), sup, 3, CPU)
        for a, b in zip(rlog["trace"], lg["trace"]):
            assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"])), v


def _float64_setup():
    m = _model(torch.float64); sp = EditSpace(m); ep = _ep(n_S=4, n_Q=4)
    return m, sp, ep


def test_gradients_through_low_rank_edits_match_finite_differences():
    m, sp, ep = _float64_setup(); torch.manual_seed(1)
    st = {"A": [a.clone().requires_grad_() for a in sp.A0], "B": [(0.01 * torch.randn_like(b)).requires_grad_() for b in sp.zeros()["B"]]}
    f = lambda s: FA.multi_depth(FA.edit_losses(m, sp, s, ep.query, CPU))
    loss = f(st); gA = torch.autograd.grad(loss, st["A"] + st["B"])
    for which, l, idx in (("B", 0, (5, 1)), ("A", 3, (2, 7)), ("B", 7, (100, 3)), ("A", 6, (0, 0))):
        h = 1e-6; k = l if which == "A" else sp.n + l
        def shifted(s):
            s2 = {kk: [x.detach().clone() for x in v] for kk, v in st.items()}; s2[which][l][idx] += s
            return float(f(s2))
        fd = (shifted(h) - shifted(-h)) / (2 * h)
        assert abs(fd - float(gA[k][idx])) <= 1e-6 * max(1.0, abs(fd)), (which, l, fd, float(gA[k][idx]))


def test_capture_accumulates_gradient_information_across_repeated_shared_block_calls():
    m, sp, ep = _float64_setup(); b = FA.batch_of([g for g, _ in ep.support], [y for _, y in ep.support], CPU)
    D = [torch.zeros(o, i, dtype=torch.float64, requires_grad=True) for o, i in sp.shapes]
    sp.apply({"D": D})
    with Capture(sp, keep_graph=False) as cap:
        outs, _ = FA.run_loops(m, b, FA.T_MAX, range(1, FA.T_MAX + 1)); L, _ = FA.per_loop_losses(outs, b, range(1, FA.T_MAX + 1))
        g = torch.autograd.grad(FA.multi_depth(L), D)
    sp.clear()
    assert all(len(cap.u[l]) == FA.T_MAX and len(cap.d[l]) == FA.T_MAX for l in range(sp.n))   # one record per loop (shared block)
    sk, _ = cap.features({"D": D})
    for l in range(sp.n):                                                       # G = sum_t delta_t u_t^T == dL/dD exactly
        assert torch.allclose(sk[l], g[l], rtol=1e-9, atol=1e-12), l
    st = {"A": [a.clone() for a in sp.A0], "B": [torch.zeros_like(x).requires_grad_() for x in sp.zeros()["B"]]}
    sp.apply(st)
    with Capture(sp, keep_graph=False) as cap2:
        outs, _ = FA.run_loops(m, b, FA.T_MAX, range(1, FA.T_MAX + 1)); L, _ = FA.per_loop_losses(outs, b, range(1, FA.T_MAX + 1))
        gB = torch.autograd.grad(FA.multi_depth(L), st["B"])
    sp.clear()
    sk2, _ = cap2.features(st)
    for l in range(sp.n):                                                       # B sketch = G A~^T = dL/dB diag(1 / |A rows|)
        At_norm = st["A"][l].norm(dim=1) + 1e-12
        assert torch.allclose(sk2[sp.n + l], gB[l] / At_norm[None, :], rtol=1e-8, atol=1e-12), l


def _tiny_episode_fn(n=4):
    def fn(step, j):
        ep = FF.train_episode(FF.TRAIN_FAMILIES[(step + j) % 4], 50 + step * 3 + j, n, n, frozenset())
        r = FF.rng("t_ret", step, j)
        return {"support": ep.support, "query": ep.query, "ret": [FF.base_instance(r, k % 5)[:2] for k in range(n)]}
    return fn


def _run(m, sp):
    return T.run_fn(m, sp, CPU, T.ret_base(m, CPU))


def test_nonzero_internal_meta_gradients_after_initialisation():
    m = _model(); sp = EditSpace(m); g = _gen(sp, 3e-3)
    log = meta_train(g, _tiny_episode_fn(), _run(m, sp), 3, 1e-2, 1, log_every=1)
    first, third = log["curve"][0]["group_grad_norms"], log["curve"][-1]["group_grad_norms"]
    assert first["coord_out"] > 0 and first["log_alpha"] > 0                       # output layer and step sizes at init
    assert all(v > 0 for v in third.values()), third                             # every group after initialisation


# ---------------------------------------------------------------- losses and metrics
def test_multi_depth_loss_and_frontier_metrics():
    m = _model(); ep = _ep(n_Q=5); b = FA.batch_of([g for g, _ in ep.query], [y for _, y in ep.query], CPU)
    from scripts.task5b_train import loss_per_example
    with torch.no_grad():
        outs, _ = FA.run_loops(m, b, 8, range(1, 9)); L, _ = FA.per_loop_losses(outs, b, range(1, 9))
        for t in range(1, 9):
            assert torch.allclose(L[t - 1].mean(), loss_per_example(outs[t], b)[0])
    Ltb = torch.tensor([[1.0, 3.0]] * 7 + [[5.0, 7.0]])
    assert float(FA.multi_depth(Ltb)) == pytest.approx(6.0 + (7 * 2 + 6) / 8)
    E = np.zeros((4, 16), bool)
    E[0, 3:] = True                                     # wrong 1-3, correct 4-16
    E[1, 1] = True; E[1, 3:] = True                     # correct at 2, wrong at 3, correct 4-16
    E[3, 4:8] = True                                    # correct 5-8 only
    f = FA.frontier(E)
    assert list(FA.wrong_loops(E)) == [3, 2, 8, 4] and f["W"] == pytest.approx(4.25)
    assert f["W"] == pytest.approx(sum(1 - f["acc_by_loop"][str(t)] for t in range(1, 9)))
    assert f["first_correct_mean_if_any"] == pytest.approx((4 + 2 + 5) / 3) and f["never_correct_share"] == 0.25
    assert f["sustained_to_16_mean_if_any"] == pytest.approx(4.0) and f["sustained_to_tmax_mean_if_any"] == pytest.approx((4 + 4 + 5) / 3)
    assert f["correct_at_tmax_then_wrong_later"] == 0.25
    assert f["transitions"]["2->3"]["correct_to_wrong"] == 0.25 and f["transitions"]["3->4"]["wrong_to_correct"] == 0.5
    acc = f["acc_by_loop"]
    assert FA.target_depth(acc, 0.5) == 4 and FA.target_depth(acc, 0.75) == 5 and FA.target_depth(acc, 0.9) is None
    S = np.zeros((4, 16), bool); S[0, 4] = True; S[1, 5:7] = True
    acc_h, loops = FA.stability_halt(E, S, k=1)
    assert loops == pytest.approx((5 + 6 + 8 + 8) / 4) and acc_h == pytest.approx(3 / 4)
    assert FA.flops_per_loop(67) == 57_287_680                                    # = torch flop counter (runs7a/inspect.json)


# ---------------------------------------------------------------- isolation
def test_model_visible_inputs_exclude_family_distance_and_theta():
    m = _model(); sp = EditSpace(m); ep = _ep()
    for bad in (ep, {"support": ep.support}, Held(ep.support), [(g, y, ep.meta) for g, y in ep.support], [ep.meta]):
        with pytest.raises(TypeError):
            FA.adapt_flood(m, sp, Adam(1e-3), bad, 1, CPU)
    src = inspect.getsource(FA)
    assert ".meta" not in src and "theta" not in src.split('"""', 2)[2] and "family" not in src.split('"""', 2)[2]
    g = [x for x, _ in ep.query]
    b1, b2 = FA.batch_of(g, [y for _, y in ep.query], CPU), FA.batch_of(g, [np.zeros_like(y) for _, y in ep.query], CPU)
    for k in ("colour", "row", "col", "role", "pair", "valid"):
        assert torch.equal(b1[k], b2[k])
    with torch.no_grad():
        assert all(torch.equal(a, c) for a, c in zip(m(b1, 8)[8], m(b2, 8)[8]))     # targets never enter the inputs
    ep2 = FF.Episode(ep.support, ep.query, {**ep.meta, "family": "XX", "theta": {}, "d_query": [0]})
    s1, _ = FA.adapt_flood(m, sp, _gen(sp), ep.support, 2, CPU); s2, _ = FA.adapt_flood(m, sp, _gen(sp), ep2.support, 2, CPU)
    assert all(torch.equal(a, c) for a, c in zip(s1["A"] + s1["B"], s2["A"] + s2["B"]))


def test_no_query_target_leakage_into_adaptation():
    m = _model(); sp = EditSpace(m); ep = _ep()
    held = Held(ep.query)
    with adaptation_lock():
        with pytest.raises(PermissionError):
            held.get()
    fn = T.run_fn(m, sp, CPU, T.ret_base(m, CPU)); r = FF.rng("leak"); R = [FF.base_instance(r, k % 5)[:2] for k in range(4)]
    o1, _, l1 = fn(_gen(sp), {"support": ep.support, "query": ep.query, "ret": R})
    shuffled = [(g, ep.query[(i + 1) % len(ep.query)][1]) for i, (g, _) in enumerate(ep.query)]
    o2, _, l2 = fn(_gen(sp), {"support": ep.support, "query": shuffled, "ret": R})
    assert all(torch.equal(a, c) for a, c in zip(l1["trace"][-1]["A"] + l1["trace"][-1]["B"], l2["trace"][-1]["A"] + l2["trace"][-1]["B"]))
    assert float(o1) != float(o2)                                                # the query targets enter the OUTER objective only


# ---------------------------------------------------------------- sealed data
def test_sealed_exclusion_and_manifest_integrity(tmp_path):
    sizes = {**T.SIZES, "val_in": 1, "val_out": 1, "val_hard": 1, "val_ret": 4, "test_in": 1, "test_out": 1, "test_hard": 1, "test_ret": 4,
             "n_S": 3, "n_Q_eval": 3}
    probe = FF.make_episode(("val_in", "R", 0), "R", 3, 3)                      # what val_in R/0 would contain without exclusion
    prior = set(FF.episode_hashes(probe))
    man, excl = T.build_splits(tmp_path, prior, sizes)
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    D = FloodData(tmp_path)
    hs = {n: {FF.ghash(g) for x in D.inputs(n) for g in [p[0] for p in x["support"]] + x["query_grids"]} for n in man["splits"]}
    assert not (hs["val_in"] & prior)                                            # prior grids are excluded
    val_h = set().union(*(hs[n] for n in hs if n.startswith("val")))
    for n in hs:
        if n.startswith("test"):
            assert not (hs[n] & prior) and not (hs[n] & val_h) and D.is_sealed(n)
    with pytest.raises(SealedError):
        D.targets("test_in")
    assert D.sealed_accesses()[-1]["granted"] is False
    assert len(D.targets("test_in", unseal=True, reason="test")) == 4 and D.sealed_accesses()[-1]["granted"] is True
    with pytest.raises(SealedError):
        D.episodes("test_in")
    D.episodes("val_in")                                                         # validation targets are readable
    ep = FF.train_episode("R", 0, 3, 3, frozenset())
    ep_ex = FF.train_episode("R", 0, 3, 3, frozenset(FF.episode_hashes(ep)))
    assert not (set(FF.episode_hashes(ep)) & set(FF.episode_hashes(ep_ex)))        # the training stream rejects excluded grids
    p = tmp_path / man["splits"]["val_in"]["files"]["inputs"]["path"]; raw = bytearray(p.read_bytes()); raw[len(raw) // 2] ^= 0xFF; p.write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        D.inputs("val_in")                                                        # integrity: sha256 mismatch is detected


# ---------------------------------------------------------------- merged edits, resume
def test_merged_and_unmerged_edits_are_equivalent():
    for dtype, tol in ((torch.float64, 1e-10), (torch.float32, 1e-4)):
        m = _model(dtype); sp = EditSpace(m); ep = _ep(n_Q=8); torch.manual_seed(2)
        st = sp.project({"A": [a.clone() for a in sp.A0], "B": [torch.randn_like(b) for b in sp.zeros()["B"]]}, 0.1)
        b = FA.batch_of([g for g, _ in ep.query], [y for _, y in ep.query], CPU)
        before = [x.base.weight.detach().clone() for _, x in sp.mods]
        with torch.no_grad():
            sp.apply(st); un = m(b, 16, read_at=[1, 8, 16]); sp.clear()
            with FA.merged(sp, st):
                me = m(b, 16, read_at=[1, 8, 16])
        assert all(torch.equal(w, x.base.weight) for w, (_, x) in zip(before, sp.mods))   # restored bit-exactly
        diff = max(float((a - c).abs().max()) for t in un for a, c in zip(un[t], me[t]))
        assert diff <= tol, (dtype, diff)
        E1, _ = FA.predict_matrix(m, [g for g, _ in ep.query], [y for _, y in ep.query], CPU, space=sp, st=st, merge=False)
        E2, _ = FA.predict_matrix(m, [g for g, _ in ep.query], [y for _, y in ep.query], CPU, space=sp, st=st, merge=True)
        assert (E1 == E2).all()


def test_meta_training_resume_is_exact(tmp_path):
    m = _model(); sp = EditSpace(m); fn = _tiny_episode_fn(3)
    full = _gen(sp); meta_train(full, fn, _run(m, sp), 4, 1e-2, 1)
    part = _gen(sp); meta_train(part, fn, _run(m, sp), 4, 1e-2, 1, ckpt=tmp_path / "c.pt", stop_at=2)
    torch.manual_seed(9); res = UpdateGenerator(sp, 1e-3, "G1", rule_dim=FA.REP_DIM, stabilized=True)
    meta_train(res, fn, _run(m, sp), 4, 1e-2, 1, resume=tmp_path / "c.pt")
    assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), res.state_dict().values()))


def test_external_training_resume_is_exact(tmp_path):
    bf = T.ext_batch(FF.TRAIN_FAMILIES, frozenset())
    small = lambda s: bf(s)[:6]
    for mode in ("full", "edit"):
        outs = []
        for run in ("full_run", "split"):
            m = _model(); sp = EditSpace(m)
            if mode == "full":
                ps = list(m.parameters()); lf = T.full_loss(m, CPU)
                st_fn = lambda m=m: {k: v.detach().clone() for k, v in m.state_dict().items()}; ld = lambda d, m=m: m.load_state_dict(d)
            else:
                st = {"A": [a.clone() for a in sp.A0], "B": [torch.zeros_like(b) for b in sp.zeros()["B"]]}; ps = st["A"] + st["B"]
                lf = T.edit_loss(m, sp, st, CPU); st_fn = ld = None
            if run == "full_run":
                train_external(ps, lf, small, 4, 1e-3, warm=1, state=st_fn, load=ld)
            else:
                ck = tmp_path / f"{mode}.pt"
                train_external(ps, lf, small, 4, 1e-3, warm=1, ckpt=ck, stop_at=2, state=st_fn, load=ld)
                for p in ps:
                    p.data.add_(1.0)                                              # perturb: resume must overwrite
                train_external(ps, lf, small, 4, 1e-3, warm=1, ckpt=ck, resume=ck, state=st_fn, load=ld)
            outs.append([p.detach().clone() for p in ps])
        assert all(torch.equal(a, b) for a, b in zip(*outs)), mode


def test_cached_streams_equal_on_the_fly_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "OUT", tmp_path); (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train_exclusion_hashes.json").write_text("[]")
    monkeypatch.setitem(T.EXT, "steps_specialist", 2); monkeypatch.setitem(T.EXT, "r4_steps_specialist", 2)
    monkeypatch.setitem(T.EXT, "steps_mixture", 8); monkeypatch.setitem(T.EXT, "r4_steps_shared", 8)
    monkeypatch.setitem(T.EXT, "batch_support", 3); monkeypatch.setitem(T.EXT, "batch_query", 3)
    monkeypatch.setitem(T.GEN, "pilot_steps", 2); monkeypatch.setitem(T.GEN, "meta_batch", 2)
    monkeypatch.setitem(T.SIZES, "n_S", 3); monkeypatch.setitem(T.SIZES, "n_Q_train", 3); monkeypatch.setitem(T.SIZES, "n_R", 2)
    T._CACHE.clear(); T.stage_cache(); T._CACHE.clear()
    same = lambda a, b: len(a) == len(b) and all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    fn = T.ext_batch(FF.TRAIN_FAMILIES, frozenset())
    for s in range(1, 9):
        f, i = FF.TRAIN_FAMILIES[(s - 1) % 4], (s - 1) // 4
        assert same(fn(s), T.ext_episode_uncached(f, i, frozenset()))
    g = T.gen_episode(frozenset())
    for s in (1, 2):
        for j in (0, 1):
            a, b = g(s, j), T.gen_episode_uncached(frozenset(), s, j)
            assert all(same(a[k], b[k]) for k in ("support", "query", "ret"))
    T._CACHE.clear()
