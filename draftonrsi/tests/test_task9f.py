"""Task 9F correctness tests (CPU, tiny)."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task9c as T9, task9d as T9D, task9f as TF  # noqa: E402
from srsi_meta import gen_lora as GL, linear as L, selfmod as S  # noqa: E402

torch.set_num_threads(1)
ENV, MODEL, SPACE = TF.setup()
DEV = torch.device("cpu")


def tasks(key, n):
    return [T9D.mixed_task(ENV, key, i) for i in range(n)]


def test_lora_initialisation_is_exactly_g1():
    plain = T9.load_g1(SPACE); lora = TF.gen_for(SPACE, "I1"); t = tasks(("t9f_init",), 1)[0]
    st_p, _ = L.adapt_linear(MODEL, SPACE, plain, t["support"], 8, DEV, tau=ENV.cfg.tau)
    st_l, _ = L.adapt_linear(MODEL, SPACE, lora, t["support"], 8, DEV, tau=ENV.cfg.tau)
    assert torch.equal(SPACE.dense(st_p)[0], SPACE.dense(st_l)[0])
    assert torch.equal(lora.coord2.lora_B, torch.zeros_like(lora.coord2.lora_B)) and torch.equal(lora.coord2.base.weight, plain.coord2.weight)
    th = S.get_editable(plain); ts = tasks(("t9f_init2",), 2)
    p1, _ = S.propose_learned(ENV, MODEL, SPACE, plain, T9.load_g1(SPACE), th, ts, 2, S.SelfSpace(th))
    p2, _ = S.propose_learned(ENV, MODEL, SPACE, lora, TF.gen_for(SPACE, "I1"), th, ts, 2, S.SelfSpace(th))
    assert torch.equal(S.flat(p1), S.flat(p2))                                          # I0 proposals unchanged by the adapter


def test_merged_edit_equivalence():
    lora = TF.gen_for(SPACE, "I2"); c2 = lora.coord2
    with torch.no_grad():
        c2.lora_B.copy_(torch.randn_like(c2.lora_B, dtype=torch.float64) * 0.05)
    x = torch.randn(7, 32, dtype=torch.float64)
    assert torch.allclose(c2(x), F.linear(x, c2.merged_weight(), c2.base.bias), rtol=0, atol=1e-12)
    merged = T9.load_g1(SPACE)
    with torch.no_grad():
        merged.coord2.weight.copy_(c2.merged_weight())
    t = tasks(("t9f_merge",), 1)[0]
    a, _ = L.adapt_linear(MODEL, SPACE, lora, t["support"], 8, DEV, tau=ENV.cfg.tau)
    b, _ = L.adapt_linear(MODEL, SPACE, merged, t["support"], 8, DEV, tau=ENV.cfg.tau)
    assert torch.allclose(SPACE.dense(a)[0], SPACE.dense(b)[0], rtol=0, atol=1e-11)


def test_lora_gradient_flow():
    g = TF.gen_for(SPACE, "I1"); iface = S.IFACES["I1"]; th = S.get_editable(g, iface); ts = tasks(("t9f_grad",), 2)
    gr, _, _ = S.performance_gradient(ENV, MODEL, SPACE, g, th, ts, iface=iface)
    assert all(torch.isfinite(x).all() for x in gr)
    assert float(gr[5].norm()) > 0                                                       # lora_B receives gradient at init
    assert float(gr[4].norm()) == 0.0                                                    # lora_A: zero while B = 0 (B^T dL/dW)
    th2 = [x.clone() for x in th]; th2[5] = th2[5] + 0.01 * torch.randn_like(th2[5])
    gr2, _, _ = S.performance_gradient(ENV, MODEL, SPACE, g, th2, ts, iface=iface)
    assert float(gr2[4].norm()) > 0                                                      # flows to A once B != 0


def test_only_interface_parameters_change():
    iface = S.IFACES["I1"]; obj = TF.gen_for(SPACE, "I1"); upd = TF.gen_for(SPACE, "I1")
    names = {e[0] for e in iface}
    before = {n: p.detach().clone() for n, p in obj.named_parameters() if n not in names}
    th = S.get_editable(obj, iface); ss = S.SelfSpace(th, iface, S.iface_ref_norms(obj, iface)); ts = tasks(("t9f_auth",), 2)
    d, _ = S.propose_learned(ENV, MODEL, SPACE, upd, obj, th, ts, 2, ss)
    S.set_editable(obj, [a + 0.03 * x for a, x in zip(th, d)], iface)
    for n, p in obj.named_parameters():
        if n in before:
            assert torch.equal(p, before[n]), n
    g = TF.gen_for(SPACE, "I1")
    TF.external_meta_train(ENV, MODEL, SPACE, g, iface, lambda s, j: T9D.mixed_task(ENV, ("t9f_ext",), s * 2 + j), 2, 1e-3, meta_batch=2)


def test_roundtrip_store_and_versions_retained(tmp_path):
    iface = S.IFACES["I2"]; g = TF.gen_for(SPACE, "I2"); th = S.get_editable(g, iface)
    assert [tuple(x.shape) for x in th][-2:] == [(4, 32), (32, 4)] and S.flat(th).numel() == 326
    v = S.unflat(S.flat(th), iface); assert all(torch.equal(a, b) for a, b in zip(v, th))
    arm = TF.Arm("D", "I1", SPACE, 0, root=tmp_path / "vs")
    cfg = S.GenConfig(n_batches=1, n_construct=2, n_select=3, n_accept=4, n_retain=2, iface="I1")
    TF.generation(arm, 0, ENV, MODEL, SPACE, S.FrozenVerifier(), cfg, 0)
    s2 = S.GenVersionStore.load(tmp_path / "vs")
    assert set(s2.versions) == set(arm.store.versions) and all((tmp_path / "vs" / f"{vid}.pt").exists() for vid in s2.versions)


def test_reference_norm_for_lora_B():
    g = TF.gen_for(SPACE, "I1"); r = S.iface_ref_norms(g, S.IFACES["I1"])
    assert abs(r[5] - float(g.coord2.base.weight.norm())) < 1e-12 and abs(r[4] - float(g.coord2.lora_A.norm())) < 1e-12


def test_I0_unchanged_defaults():
    assert S.IFACES["I0"] is S.SELF_TENSORS and GL.prepare(T9.load_g1(SPACE), "I0").coord2.__class__.__name__ == "Linear"


def test_gd_calibration_rule_and_gating():
    r = TF.calibrate_gd(ENV, MODEL, SPACE, "I0", S.FrozenVerifier(), lrs=(1e-3, 10.0), n_batches=1, n_con=2, n_ho=2)
    ok = [lr for lr in (1e-3, 10.0) if r["per_lr"][str(lr)]["no_reversal"]]
    assert (r["selected_lr"] in ok) if ok else r["selected_lr"] is None
    assert TF.EXP_CAP == 0.0                                                             # substantive stages gated until approval


def test_functional_norm_matching():
    iface = S.IFACES["I1"]; g = TF.gen_for(SPACE, "I1"); th = S.get_editable(g, iface); probe = tasks(("t9f_fn",), 2)
    z = [torch.zeros_like(x) for x in th]
    assert TF.functional_norm(ENV, MODEL, SPACE, g, th, z, iface, probe) == 0.0
    d = [0.001 * torch.randn_like(x) for x in th]
    m, info = TF.match_functional(ENV, MODEL, SPACE, g, th, d, iface, probe, 0.01)
    assert abs(info["achieved"] - 0.01) < 0.002 and torch.equal(S.flat(S.get_editable(g, iface)), S.flat(th))
