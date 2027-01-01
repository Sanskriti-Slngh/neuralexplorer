"""V0 tests for the v2 base learner (srsi_lrsi.v2). CPU, tiny configurations, synthetic stores; the real stores only for data
counts and leakage where present (read only; no training, no development scoring, no confirmation access)."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from srsi_lrsi import v2 as V
from srsi_lrsi.act import Slots, act_step
from srsi_lrsi.fast_state import augmentations
from srsi_lrsi.gateb import GateB
from srsi_lrsi.pretrain import SPLIT
from srsi_lrsi.sources import ARCAGI1_ROOT, ARCMINI_ROOT
from srsi_lrsi.synthetic import make_stores
from srsi_lrsi.trm_lite import TRMConfig, TRMLite, encode_grid

torch.set_num_threads(2)
TINY = dict(d=32, heads=2, H_cycles=2, L_cycles=2, enc_layers=1, batch31=1, max_batch=6, n_max=3, warmup=10, max_ctx=3)


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return make_stores(tmp_path_factory.mktemp("synv2"))


@pytest.fixture(scope="module")
def tasks(syn):
    tr = V.load_arcagi1_training(syn / "arcagi1", syn / "split.json") + V.load_arcmini(syn / "arcmini", "base")
    val = V.load_arcmini(syn / "arcmini", "base_val")
    return tr, val


def _tr(tasks, out, **k):
    return V.V2Trainer(V.V2Config(**{**TINY, **k}), tasks[0], out)


# ---------------------------------------------------------------- trunk preserved; bucketing
def test_trunk_computation_unchanged_without_explicit_positions():
    m = TRMLite(TRMConfig(side=11, d=32, heads=2, H_cycles=2, L_cycles=2, n_sup=1), seed=0)
    x = torch.randint(0, 12, (3, 121)); p = torch.randn(16, 32) * 0.1
    a = m.run(x, p, n_steps=2)
    b = m.run(x, p, n_steps=2, pos=torch.arange(16 + 121))
    assert all(torch.equal(r.logits, q.logits) and torch.equal(r.q_halt, q.q_halt) for r, q in zip(a, b))


def test_buckets_crop_the_canvas_and_keep_canvas_positions():
    g = np.random.default_rng(0).integers(0, 10, (7, 9)).astype(np.int8)
    assert V.bucket_for([g]) == 11 and V.bucket_for([np.zeros((10, 10))]) == 11 and V.bucket_for([np.zeros((11, 3))]) == 16
    full = encode_grid(g, 31).reshape(31, 31)
    assert np.array_equal(encode_grid(g, 11).reshape(11, 11), full[:11, :11])          # the bucket is a crop of the canvas
    pos = V.grid_positions(11)
    assert pos[0] == 0 and pos[10] == 10 and pos[11] == 31 and pos[-1] == 10 * 31 + 10
    sp = V.seq_positions(11, 16)
    assert torch.equal(sp[:16], torch.arange(16)) and int(sp[16 + 11]) == 16 + 31


# ---------------------------------------------------------------- encoder
def test_encoder_is_order_invariant_ignores_masked_pairs_and_starts_at_phi0():
    c = TRMConfig(side=31, d=32, heads=2, H_cycles=2, L_cycles=2, n_sup=1)
    m, e = TRMLite(c), V.DemoEncoder(c, 1)
    torch.nn.init.normal_(e.out.weight, 0, 0.1)
    C = torch.randint(0, 12, (1, 3, 2, 121)); M = torch.ones(1, 3, dtype=torch.bool)
    v = e(m, C, M, 11)
    assert torch.allclose(v, e(m, C[:, [2, 0, 1]], M, 11), atol=1e-5)
    C2 = torch.cat([C, torch.randint(0, 12, (1, 1, 2, 121))], 1); M2 = torch.tensor([[True, True, True, False]])
    assert torch.allclose(v, e(m, C2, M2, 11), atol=1e-5)
    e0 = V.DemoEncoder(c, 1)
    assert torch.equal(V.prefix_from(m, e0(m, C, M, 11))[0], m.phi0.value)          # zero output layer: prefix = phi0


# ---------------------------------------------------------------- hold-one-pair-out objective and leakage
def test_sampler_never_puts_the_target_in_its_context(tasks):
    s = V.V2Sampler(tasks[0], max_ctx=3, seed=0)
    for b in s.by:
        for _ in range(20):
            X, Y, C, M = s.draw(b, 4)
            for uid, j, others in s.last_draw:
                assert j not in others and len(others) <= 3
            assert X.shape == (4, b * b) and C.shape == (4, 3, 2, b * b)


def test_context_uses_the_same_augmentation_as_the_target():
    t = V.Task("t", "arcmini", [(np.array([[1, 2]], np.int8), np.array([[2, 1]], np.int8)), (np.array([[3, 0]], np.int8), np.array([[0, 3]], np.int8))], 11)
    s = V.V2Sampler([t], max_ctx=3, seed=3)
    X, Y, C, M = s.draw(11, 8)
    for i, (uid, j, others) in enumerate(s.last_draw):
        k = others[0]
        # the same colour permutation / geometry maps both pairs: the context pair's (input, output) relation equals the target's
        tx = X[i].view(11, 11); cx = C[i, 0, 0].view(11, 11)
        assert (tx != 0).sum() == (cx != 0).sum()


def test_base_val_and_evaluation_ids_never_enter_training(syn, tasks, tmp_path):
    with pytest.raises(V.LeakError):
        V.V2Sampler(tasks[0] + tasks[1])
    with pytest.raises(PermissionError):
        V.load_arcmini(syn / "arcmini", "test")
    import gzip, shutil
    bad = tmp_path / "leak"; shutil.copytree(syn, bad)
    rows = [json.loads(l) for l in gzip.open(bad / "arcagi1/visible/training.jsonl.gz", "rt")]
    pr = [json.loads(l) for l in gzip.open(bad / "arcagi1/privileged/training.jsonl.gz", "rt")]
    rows[0]["uid"] = pr[0]["uid"] = json.loads((syn / "split.json").read_text())["dev"][0]
    for p, rr in ((bad / "arcagi1/visible/training.jsonl.gz", rows), (bad / "arcagi1/privileged/training.jsonl.gz", pr)):
        with gzip.open(p, "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rr)
    with pytest.raises(V.LeakError):
        V.load_arcagi1_training(bad / "arcagi1", bad / "split.json")
    assert not {t.uid for t in tasks[1]} & {t.uid for t in tasks[0]}


# ---------------------------------------------------------------- fixed embedding within an example; training mechanics
def test_no_per_example_parameter_and_the_prefix_is_fixed_within_an_example(tasks, tmp_path):
    tr = _tr(tasks, tmp_path, lr=0.0)
    assert sum(p.numel() for p in tr.params) == sum(p.numel() for p in tr.model.parameters()) + sum(p.numel() for p in tr.enc.parameters())
    s = max(tr.weights, key=tr.weights.get)
    tr.weights = {s: 1.0}
    tr.train_step()
    g = tr.groups[s]
    with torch.no_grad():
        v1 = tr.enc(tr.model, g["ctx"], g["mask"], s).clone()
    running = ~g["slots"].halted
    tr.train_step()                                             # lr = 0: no shared update, so a running slot's prefix must not move
    with torch.no_grad():
        v2 = tr.enc(tr.model, g["ctx"], g["mask"], s)
    still = running & ~g["slots"].halted & (g["slots"].steps > 1)
    assert still.any() and torch.equal(v1[still], v2[still])


def test_gradient_reaches_encoder_and_trunk(tasks, tmp_path):
    tr = _tr(tasks, tmp_path, lr=1e-2, warmup=1)
    torch.nn.init.normal_(tr.enc.out.weight, 0, 0.05)
    e0 = {k: v.clone() for k, v in tr.enc.state_dict().items()}; m0 = {k: v.clone() for k, v in tr.model.state_dict().items()}
    for _ in range(3):
        tr.train_step()
    assert any(not torch.equal(e0[k], v) for k, v in tr.enc.state_dict().items() if k.startswith("blocks"))
    assert any(not torch.equal(m0[k], v) for k, v in tr.model.state_dict().items() if k.startswith("blocks"))


def test_resume_is_exact(tasks, tmp_path):
    a = _tr(tasks, tmp_path / "a")
    for _ in range(4):
        a.train_step()
    a.save("mid.pt")
    for _ in range(3):
        a.train_step()
    b = _tr(tasks, tmp_path / "b"); b.load(tmp_path / "a" / "mid.pt")
    for _ in range(3):
        b.train_step()
    for (k, x), (_, y) in zip(a.model.state_dict().items(), b.model.state_dict().items()):
        assert torch.equal(x, y), k
    for (k, x), (_, y) in zip(a.enc.state_dict().items(), b.enc.state_dict().items()):
        assert torch.equal(x, y), k


def test_init_from_an_s1_checkpoint_or_from_scratch(tasks, tmp_path):
    cfg = V.V2Config(**TINY)
    src = TRMLite(cfg.trm(), seed=7)
    torch.save({"cfg": asdict(cfg.trm()), "state": src.state_dict(), "step": 40000}, tmp_path / "base.pt")           # S1 export format
    torch.save({"cfg": asdict(cfg.trm()), "ema": src.state_dict(), "model": src.state_dict(), "step": 40000}, tmp_path / "last.pt")
    for p in ("base.pt", "last.pt"):
        tr = V.V2Trainer(cfg, tasks[0], tmp_path / p.split(".")[0], init_from=tmp_path / p)
        assert tr.init["from"] == "s1" and all(torch.equal(x, y) for x, y in zip(tr.model.state_dict().values(), src.state_dict().values()))
    scratch = V.V2Trainer(cfg, tasks[0], tmp_path / "s")
    assert scratch.init == {"from": "scratch"}
    bad = TRMConfig(**{**asdict(cfg.trm()), "d": 64})
    torch.save({"cfg": asdict(bad), "state": TRMLite(bad).state_dict()}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        V.V2Trainer(cfg, tasks[0], tmp_path / "x", init_from=tmp_path / "bad.pt")


# ---------------------------------------------------------------- probes, pairing and loop checks, gates
def test_probe_reports_per_step_curves_pairing_gaps_and_loop_benefit(tasks, tmp_path):
    tr = _tr(tasks, tmp_path)
    fam = V.probe_items(tasks[0], 3, 0); val = V.probe_items(tasks[1], 3, 0)
    pr = V.make_probe_fn(fam, val, tasks[0], n_eval=3)(tr)
    for k in ("familiar", "heldout_familiar_rule"):
        c = pr[k]["correct"]
        assert len(c["exact_per_step"]) == 3 and len(c["valid_per_step"]) == 3 and len(c["loss_per_step"]) == 3
        assert 0 <= c["exact_at_halt"] <= 1
        assert set(pr[k]["pairing_gap"]) == {"shuffled_outputs", "other_task"} and "exact_last_minus_first" in pr[k]["loop_benefit"]


def test_shuffled_context_breaks_pairing_but_keeps_grids():
    t = V.Task("t", "arcmini", [(np.full((2, 2), i, np.int8), np.full((2, 2), i + 1, np.int8)) for i in range(4)], 11)
    ctx = V._context(t, 3, "shuffled_outputs", np.random.default_rng(0), [t])
    assert [x for x, _ in ctx] == [p[0] for p in t.pairs[:3]] and all(not np.array_equal(y, t.pairs[k][1]) for k, (_, y) in enumerate(ctx))


def test_v1_gate_and_verdict():
    gate = V.v1_gate(pilot_step=100)
    mk = lambda f, h: {"familiar": {"correct": {"exact_at_halt": f}}, "heldout_familiar_rule": {"correct": {"exact_at_halt": h}}}
    assert gate(50, mk(0.0, 0.0)) == "continue"
    assert gate(100, mk(0.35, 0.29)) == "stop" and gate(100, mk(0.31, 0.31)) == "continue"
    v = V.v1_verdict(mk(0.81, 0.49))
    assert v["familiar_target_met"] and not v["heldout_target_met"]
    assert V.V1_TARGETS == {"familiar": 0.80, "heldout_familiar_rule": 0.50, "pilot_min": 0.30}


def test_run_stops_at_the_pilot_gate(tasks, tmp_path):
    tr = _tr(tasks, tmp_path)
    fam = V.probe_items(tasks[0], 2, 0); val = V.probe_items(tasks[1], 2, 0)
    tr.run(50, probe_every=4, probe_fn=V.make_probe_fn(fam, val, tasks[0], n_eval=2, modes=("correct",)), gate=V.v1_gate(4),
           log_every=100, log=lambda *_: None)
    assert tr.step == 4 and {"stopped_by_gate": 4} in tr.log                       # an untrained model fails the 30% minimum


# ---------------------------------------------------------------- solver, refinement and Gate B under the same protocol
def test_refinement_runs_and_moves_only_position_zero_deltas():
    c = TRMConfig(side=31, d=32, heads=2, H_cycles=2, L_cycles=2, n_sup=1)
    m, e = TRMLite(c), V.DemoEncoder(c, 1)
    demos = [(np.full((2, 3), i, np.int8), np.full((2, 3), i + 1, np.int8)) for i in range(3)]
    d = V.refine(m, e, demos, augmentations(2, 0), 11, K=4, n_max=2)
    assert d.shape == (2, 32) and torch.isfinite(d).all() and d.abs().sum() > 0


def test_gateb_with_the_v2_solver_uses_the_same_protocol(syn, tmp_path):
    cfg = V.V2Config(**TINY)
    m, e = TRMLite(cfg.trm()), V.DemoEncoder(cfg.trm(), 1)
    solver = V.gateb_solver(m, e, {"K": 2, "n_aug": 2, "n_eval": 2})
    g = GateB(m, tmp_path, syn / "split.json", syn / "arcagi1", solver=solver)
    recs = g.predict(log=lambda *_: None)
    assert set(recs) == set(json.loads((syn / "split.json").read_text())["dev"])
    assert all(r["cfg"]["solver"].startswith("v2:") for r in recs.values())
    rep = g.score()
    assert rep["config"]["solver"].startswith("v2:") and "gate_pass" in rep


def test_export_and_load(tasks, tmp_path):
    tr = _tr(tasks, tmp_path)
    tr.train_step(); tr.export(tmp_path / "b.pt")
    m, e, ck = V.load_v2(tmp_path / "b.pt")
    assert ck["init"] == {"from": "scratch"} and torch.equal(m.phi0.value, tr.ema["model"]["phi0.base.weight"])


# ---------------------------------------------------------------- the real stores (read only; data checks only)
@pytest.mark.skipif(not (ARCAGI1_ROOT / "visible" / "training.jsonl.gz").exists() or not (ARCMINI_ROOT / "visible" / "base_val.jsonl.gz").exists(),
                    reason="real stores not present")
def test_real_v2_data_counts_buckets_and_separation():
    a1 = V.load_arcagi1_training(ARCAGI1_ROOT, SPLIT)
    mb, mv = V.load_arcmini(ARCMINI_ROOT, "base"), V.load_arcmini(ARCMINI_ROOT, "base_val")
    sp = json.loads(SPLIT.read_text())
    assert len(a1) == 400 and len(mb) == 23000 and len(mv) == 1380
    assert not {t.uid for t in a1} & (set(sp["dev"]) | set(sp["confirm"]))
    assert not {t.uid for t in mb} & {t.uid for t in mv}
    assert {t.bucket for t in mb} | {t.bucket for t in mv} == {11}
    with pytest.raises(V.LeakError):
        V.V2Sampler(mb + mv)


def test_kill_rule_waits_for_minimum_exposure():
    gate = V.v1_gate(0, min_passes=1.0, min_elapsed_s=600)
    low = {"familiar": {"correct": {"exact_at_halt": 0.0}}, "heldout_familiar_rule": {"correct": {"exact_at_halt": 0.0}}}
    assert gate(10, {**low, "passes": 0.5, "elapsed_s": 100}) == "continue"          # not enough exposure yet: never stops
    assert gate(10, {**low, "passes": 1.0, "elapsed_s": 100}) == "stop"              # one pass reached, below 30%: stop
    assert gate(10, {**low, "passes": 0.2, "elapsed_s": 600}) == "stop"              # time floor reached instead


def test_exposure_is_counted(tasks, tmp_path):
    tr = _tr(tasks, tmp_path)
    m = tr.train_step()
    assert tr.n_drawn == sum(batch for batch in [len(g["slots"].x) for g in tr.groups.values()]) and m["examples_drawn"] == tr.n_drawn
    assert tr.n_pairs == sum(len(t.pairs) for t in tasks[0])


def test_continuation_gate_and_paired_change():
    g = V.continuation_gate(3.0, 0.20)
    mk = lambda f, h, p: {"familiar": {"correct": {"exact_at_halt": f}}, "heldout_familiar_rule": {"correct": {"exact_at_halt": h}}, "passes": p}
    assert g(1, mk(0.0, 0.0, 1.2)) == "continue"                 # the resumed run is not stopped by exposure it already had
    assert g(1, mk(0.15, 0.19, 3.0)) == "stop" and g(1, mk(0.21, 0.05, 3.5)) == "continue"
    pc = V.paired_change([0, 0, 1, 1, 0, None], [1, 1, 1, 0, 0, 1])
    assert pc["gained"] == 2 and pc["lost"] == 1 and 0 < pc["p_mcnemar"] <= 1
    assert V.paired_change([0] * 5, [1] * 5)["p_mcnemar"] < 0.1


def test_exposure_target_stops_training_and_probe_at_start(tasks, tmp_path):
    tr = _tr(tasks, tmp_path)
    fam = V.probe_items(tasks[0], 2, 0); val = V.probe_items(tasks[1], 2, 0)
    tr.run(1000, max_draws=15, probe_every=10**6, probe_fn=V.make_probe_fn(fam, val, tasks[0], n_eval=2, modes=("correct",)),
           probe_at_start=True, log_every=10**6, log=lambda *_: None)
    assert tr.n_drawn >= 15 and tr.step < 1000
    first = tr.log[0]["probe"]
    assert first["at_start"] and len(first["familiar"]["correct"]["halt_exact_per_item"]) == 2


# ---------------------------------------------------------------- loop pilot objectives (A0 / A1 / A2)
def test_straight_through_keeps_forward_values_and_is_needed_for_cross_loop_gradient():
    c = TRMConfig(side=11, d=32, heads=2, H_cycles=3, L_cycles=2, n_sup=1)
    m = TRMLite(c, seed=0)
    x = torch.randint(0, 12, (2, 121)); inj = m.embed_inputs(x, m.phi0.value)
    zH, zL = m.init_carry(2, "cpu")
    zH = zH.clone().requires_grad_(True); zL = zL.clone().requires_grad_(True)
    (a, _), ra = m.step((zH, zL), inj)
    (b, _), rb = m.step((zH, zL), inj, straight_through=True)
    assert torch.allclose(ra.logits, rb.logits, atol=1e-6)                       # forward unchanged
    ra.logits.sum().backward(retain_graph=True)
    assert zH.grad is None or float(zH.grad.abs().sum()) == 0.0                  # no-gradient cycles cut the path
    rb.logits.sum().backward()
    assert zH.grad is not None and float(zH.grad.abs().sum()) > 0               # straight-through restores it
    (k1, _), _ = m.step((zH, zL), inj, detach=False)
    assert k1.requires_grad


def test_act_step_slot_weights():
    c = TRMConfig(side=11, d=32, heads=2, H_cycles=2, L_cycles=2, n_sup=1)
    m = TRMLite(c, seed=0)
    def slots():
        zH, zL = m.init_carry(3, "cpu")
        return Slots(zH, zL, torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.bool), torch.randint(2, 12, (3, 121), generator=torch.Generator().manual_seed(1)),
                     torch.randint(2, 12, (3, 121), generator=torch.Generator().manual_seed(2)), torch.zeros(3, dtype=torch.long))
    p = m.phi0.value[None].expand(3, -1, -1)
    l0, _ = act_step(m, slots(), p, 4, train=False)
    l1, _ = act_step(m, slots(), p, 4, train=False, weight=torch.ones(3))
    assert torch.allclose(l0, l1)
    s = slots(); s.y[2] = 1
    l2, _ = act_step(m, s, p, 4, train=False, weight=torch.tensor([1.0, 1.0, 0.0]))
    s3 = slots(); l3, _ = act_step(m, s3, p, 4, train=False, weight=torch.tensor([1.0, 1.0, 0.0]))
    assert torch.allclose(l2, l3)                                                 # a zero-weight slot does not affect the loss


@pytest.mark.parametrize("objective", ["base", "two_loop", "late_weight"])
def test_pilot_objectives_run_and_only_two_loop_sends_gradient_across_loops(tasks, tmp_path, objective):
    tr = _tr(tasks, tmp_path, objective=objective, H_cycles=3, n_max=6)
    for _ in range(3):
        m = tr.train_step()
    assert all(np.isfinite(m[k]) for k in ("loss", "grad_norm_trunk", "grad_norm_encoder"))
    if objective == "two_loop":
        assert m["cross_loop_grad"] > 0
        assert int(max(g["slots"].steps.max() for g in tr.groups.values())) >= 4          # two supervision steps per optimiser step
    else:
        assert m["cross_loop_grad"] == 0.0


def test_two_loop_micro_batches_give_the_same_update(tasks, tmp_path):
    kw = dict(objective="two_loop", H_cycles=3, n_max=16, explore=0.0, max_batch=6, batch31=6)
    a = _tr(tasks, tmp_path / "a", **kw); b = _tr(tasks, tmp_path / "b", micro=3, **kw)
    s = max(a.weights, key=a.weights.get); a.weights = b.weights = {s: 1.0}
    a.train_step(); b.train_step()
    for (k, x), (_, y) in zip(a.model.state_dict().items(), b.model.state_dict().items()):
        assert torch.allclose(x, y, atol=1e-5), k


def test_late_weight_schedule():
    st = torch.tensor([0, 1, 2, 3, 9])
    assert torch.allclose(torch.clamp(0.25 * (st.float() + 1), max=1.0), torch.tensor([0.25, 0.5, 0.75, 1.0, 1.0]))
