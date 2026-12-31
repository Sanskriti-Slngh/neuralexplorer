"""S1 implementation tests: pretraining recipe (carry, halting, Q-head, optimiser, resume, bf16), Gate B (identical protocol,
held-out isolation, determinism), grid decoding and scoring, data pipeline and access audit. CPU; synthetic stores, plus the
real ARC-AGI-1 / ARC-Mini stores where present (read only; no development scoring, no confirmation access)."""
import builtins
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from srsi_lrsi import act as ACT
from srsi_lrsi import evaluator as EV
from srsi_lrsi.gateb import GateB
from srsi_lrsi.pretrain import SPLIT, LeakError, PretrainData, SignSGDTable, Trainer, load_base
from srsi_lrsi.sources import ARCAGI1_ROOT, ARCMINI_ROOT
from srsi_lrsi.synthetic import make_stores
from srsi_lrsi.trm_lite import EOS, PAD, TRMConfig, TRMLite, decode_grid, encode_grid

torch.set_num_threads(2)
CFG = dict(side=11, d=32, heads=2, H_cycles=2, L_cycles=2, n_sup=1)
GB = {"K": 5, "batch": 8, "n_max": 4, "n_eval": 4, "n_aug_adapt": 2, "n_aug_vote": 2}


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return make_stores(tmp_path_factory.mktemp("syn"))


def data_of(syn, **k):
    return PretrainData(syn / "arcagi1", syn / "arcmini", syn / "split.json", aug_arcagi1=k.get("a1", 4), aug_arcmini=k.get("am", 2))


def trainer(syn, out, **k):
    return Trainer(TRMConfig(**CFG), data_of(syn), out, batch=8, n_max=k.get("n_max", 4), warmup=10, bf16=k.get("bf16", False))


# ---------------------------------------------------------------- loss
def test_stablemax_ce_matches_trm_and_ignores_pad():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 12)
    labels = torch.tensor([[2, 3, PAD, 1, PAD], [4, PAD, PAD, PAD, 5]])
    ce, mask = ACT.stablemax_ce(logits, labels)
    s = torch.where(logits < 0, 1 / (1 - logits), logits + 1).double()
    ref = -torch.log(s / s.sum(-1, keepdim=True)).gather(-1, labels.clamp_min(0)[..., None]).squeeze(-1)
    assert torch.allclose(ce[mask], ref[mask]) and (ce[~mask] == 0).all() and (mask == (labels != PAD)).all()


# ---------------------------------------------------------------- carry, gradient flow, halting
def _slots_with(model, B=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randint(2, 12, (B, model.c.seq), generator=g); Y = torch.randint(2, 12, (B, model.c.seq), generator=g)
    sl = ACT.init_slots(model, B, "cpu")
    ACT.refill(model, sl, lambda n: (X[:n], Y[:n], torch.zeros(n, dtype=torch.long)))
    return sl


def test_carry_persists_across_steps_with_gradient_only_within_the_step():
    m = TRMLite(TRMConfig(**CFG), seed=0)
    sl = _slots_with(m)
    z0 = sl.zH.clone()
    pre = m.phi0.value[None].expand(4, -1, -1).detach().clone().requires_grad_(True)
    loss1, _ = ACT.act_step(m, sl, pre, n_max=16, train=False)
    loss1.backward()
    assert pre.grad.abs().sum() > 0 and all(p.grad is not None for p in m.blocks.parameters())
    assert not sl.zH.requires_grad and not torch.equal(sl.zH, z0)                 # carry advanced and detached
    z1 = sl.zH.clone()
    # the next step starts FROM the carried state (not from the initial state): different output than a fresh start
    m.zero_grad()
    loss2, _ = ACT.act_step(m, sl, pre.detach(), n_max=16, train=False)
    fresh = _slots_with(m); fresh.zH, fresh.zL = z1.clone(), sl.zL.clone()     # sanity: carry is what is stored
    assert sl.steps.tolist() == [2, 2, 2, 2]
    sl_reset = _slots_with(m)
    l_reset, _ = ACT.act_step(m, sl_reset, pre.detach(), n_max=16, train=False)
    assert abs(float(loss2) - float(l_reset)) > 1e-6
    loss2.backward()                                                               # only the current step's graph exists
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_halting_rules_and_refill():
    m = TRMLite(TRMConfig(**CFG), seed=0)
    pre = m.phi0.value[None].expand(4, -1, -1).detach()
    sl = _slots_with(m)
    for t in range(3):                                                             # q bias -5 at init: halts only at n_max
        ACT.act_step(m, sl, pre, n_max=3, train=True, explore=0.0)
    assert sl.halted.all() and (sl.steps == 3).all()
    with torch.no_grad():
        m.q_head.bias.fill_(10.0)                                                  # q > 0: halts after one step (no exploration)
    sl = _slots_with(m)
    ACT.act_step(m, sl, pre, n_max=16, train=True, explore=0.0)
    assert sl.halted.all() and (sl.steps == 1).all()
    sl = _slots_with(m)
    g = torch.Generator().manual_seed(0)
    ACT.act_step(m, sl, pre, n_max=16, train=True, explore=1.0, gen=g)             # exploration: min-halt >= 2 for every slot
    assert not sl.halted.any()
    sl.halted[:] = True; sl.halted[0] = False
    zkeep = sl.zH[0].clone()
    Xn = torch.full((3, m.c.seq), 5, dtype=torch.long)
    n = ACT.refill(m, sl, lambda k: (Xn[:k], Xn[:k], torch.full((k,), 7, dtype=torch.long)))
    assert n == 3 and torch.equal(sl.zH[0], zkeep) and (sl.steps[1:] == 0).all() and (sl.pid[1:] == 7).all()
    H0, _ = m.init_carry(1, "cpu")
    assert torch.equal(sl.zH[1:], H0.expand(3, -1, -1)) and not sl.halted.any()


def test_q_head_learns_and_halting_shortens(syn, tmp_path):
    """On a repeated easy example the model gets it right; the Q-head learns it and slots halt before n_max."""
    m = TRMLite(TRMConfig(**CFG), seed=0)
    g = np.zeros((4, 4), dtype=np.int8); g[1, 2] = 3
    X = torch.tensor(encode_grid(g, 11))[None].repeat(8, 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)                                # 3e-3 diverges for this tiny model (checked)
    sl = ACT.init_slots(m, 8, "cpu")
    gen = torch.Generator().manual_seed(0)
    halts = []
    for step in range(300):
        ACT.refill(m, sl, lambda n: (X[:n], X[:n], torch.zeros(n, dtype=torch.long)))
        loss, met = ACT.act_step(m, sl, m.phi0.value[None].expand(8, -1, -1), n_max=8, train=True, explore=0.1, gen=gen)
        opt.zero_grad(); loss.backward(); opt.step()
        if met["n_halted"]:
            halts.append((met["steps_halted"] / met["n_halted"], met["q_acc_halted"] / met["n_halted"], met["exact_halted"] / met["n_halted"]))
    late = halts[-10:]
    assert np.mean([e for _, _, e in late]) == 1.0                                # solved
    assert np.mean([q for _, q, _ in late]) == 1.0                                 # Q-head predicts correctness
    assert np.mean([s for s, _, _ in late]) < 8                                    # halts before the cap


def test_signsgd_table_updates_only_used_rows():
    t = SignSGDTable(10, 4, 3, "cpu", lr=0.1, wd=0.1)
    t.W[:] = 1.0
    pid = torch.tensor([2, 2, 5])
    rows, prefix = t.gather(pid)
    assert prefix.shape == (3, 4, 3) and (prefix[:, 1:] == 0).all()
    (prefix.sum() * 1.0).backward()
    t.step(pid, rows)
    changed = (t.W != 1.0).any(1).nonzero().flatten().tolist()
    assert changed == [2, 5] and torch.allclose(t.W[2], torch.full((3,), 1.0 * (1 - 0.01) - 0.1))


# ---------------------------------------------------------------- optimiser and checkpoint resume
def test_resume_is_exact(syn, tmp_path):
    a = trainer(syn, tmp_path / "a"); a.run(12, ckpt_every=6, log_every=100)
    b = trainer(syn, tmp_path / "b"); b.run(6, ckpt_every=6, log_every=100)
    c = trainer(syn, tmp_path / "c"); c.load(tmp_path / "b" / "last.pt")
    assert c.step == 6
    c.run(12, ckpt_every=100, log_every=100)
    for (k, v), (_, w) in zip(a.model.state_dict().items(), c.model.state_dict().items()):
        assert torch.equal(v, w), k
    assert torch.equal(a.table.W, c.table.W)
    assert all(torch.equal(a.ema[k], c.ema[k]) for k in a.ema)
    assert all(torch.equal(getattr(a.slots, k), getattr(c.slots, k)) for k in ("zH", "zL", "steps", "halted", "x", "y", "pid"))
    sa, sc = a.opt.state_dict()["state"], c.opt.state_dict()["state"]
    assert all(torch.equal(sa[i]["exp_avg"], sc[i]["exp_avg"]) for i in sa)
    assert a.step == c.step == 12 and a.slots.steps.sum() > 0


def test_lr_warmup_and_ema(syn, tmp_path):
    t = trainer(syn, tmp_path / "w")
    w0 = {k: v.clone() for k, v in t.ema.items()}
    m = t.train_step()
    assert abs(m["lr"] - 1e-4 / 10) < 1e-12
    k = "blocks.0.qkv.base.weight"
    want = 0.999 * w0[k] + 0.001 * t.model.state_dict()[k]
    assert torch.allclose(t.ema[k], want, atol=1e-7)


# ---------------------------------------------------------------- bf16
def test_bf16_training_is_finite_and_tracks_fp32(syn, tmp_path):
    a = trainer(syn, tmp_path / "f32"); b = trainer(syn, tmp_path / "b16", bf16=True)
    la, lb = [], []
    for _ in range(25):
        la.append(a.train_step()["lm"]); lb.append(b.train_step()["lm"])
    assert all(np.isfinite(lb)) and all(torch.isfinite(p).all() for p in b.model.parameters())
    assert abs(np.mean(lb[-5:]) - np.mean(la[-5:])) / np.mean(la[-5:]) < 0.05


# ---------------------------------------------------------------- grids and scoring
def test_grid_decoding_round_trip_and_invalid_frames():
    rng = np.random.default_rng(0)
    for h in range(1, 31):
        for w in (1, h, 30):
            g = rng.integers(0, 10, (h, w)).astype(np.int8)
            assert np.array_equal(decode_grid(encode_grid(g, 31), 31), g)
    t = encode_grid(np.ones((3, 3), np.int8), 31).reshape(31, 31)
    bad = t.copy(); bad[0, 3] = PAD; bad[0, :] = np.where(bad[0] == EOS, PAD, bad[0])
    assert decode_grid(bad.reshape(-1), 31) is None                               # no EOS frame
    hole = t.copy(); hole[1, 1] = PAD
    assert decode_grid(hole.reshape(-1), 31) is None                               # non-colour inside the grid
    with pytest.raises(ValueError):
        encode_grid(np.zeros((31, 2), np.int8), 31)


def test_evaluator_exact_match_semantics(syn):
    port, ctl = EV.start([("arcagi1", syn / "arcagi1" / "privileged" / "dev.jsonl.gz")])
    rows = [json.loads(l) for l in gzip.open(syn / "arcagi1" / "privileged" / "dev.jsonl.gz", "rt")]
    r = next(x for x in rows if len(x["test_outputs"]) == 2)
    t0, t1 = (np.asarray(t, np.int8) for t in r["test_outputs"])
    wrong = t0.copy(); wrong[0, 0] = (wrong[0, 0] + 1) % 10
    port.checkpoint("right2nd", r["uid"], [[wrong, t0], [t1]])                     # correct as the second attempt counts
    port.checkpoint("shape", r["uid"], [[t0[:, :-1]], [t1]])                       # shape mismatch is wrong
    port.checkpoint("third", r["uid"], [[wrong, wrong, t0], [t1]])                  # only 2 attempts count
    ctl.close(); rep = ctl.report(); ctl.shutdown()
    cp = rep["checkpoints"]
    assert [x["pass2"] for x in cp["right2nd"][r["uid"]]] == [True, True]
    assert [x["pass2"] for x in cp["shape"][r["uid"]]] == [False, True]
    assert [x["pass2"] for x in cp["third"][r["uid"]]] == [False, True]


# ---------------------------------------------------------------- Gate B
def _gate(syn, out, model, protocol="heldout", split=None, root=None):
    return GateB(model, out, split or syn / "split.json", root or syn / "arcagi1", cfg=GB, protocol=protocol)


def test_gateb_same_protocol_deterministic_and_scored(syn, tmp_path):
    m = TRMLite(TRMConfig(**CFG), seed=0)
    g1 = _gate(syn, tmp_path / "g1", m); p1 = g1.predict(log=lambda *_: None)
    g2 = _gate(syn, tmp_path / "g2", m); p2 = g2.predict(log=lambda *_: None)
    for u in p1:
        assert p1[u]["A0"] == p2[u]["A0"] and p1[u]["A1"] == p2[u]["A1"] and p1[u]["e_sha256"] == p2[u]["e_sha256"]
    assert set(p1) == set(json.loads((syn / "split.json").read_text())["dev"])     # same tasks for A0 and A1
    r = g1.score()
    assert set(r["per_task"]) == set(p1) and {"A0", "A1"} <= set(r["pass2"]) and "gate_pass" in r
    m.phi0.base.weight.data.add_(1.0)                                              # resume: done tasks are not recomputed
    p3 = _gate(syn, tmp_path / "g1", m).predict(log=lambda *_: None)
    assert p3 == p1


def test_gateb_heldout_demonstration_never_used(syn, tmp_path):
    """Replace the last (reserved) demonstration of every dev task: A0, A1, the adapted prefix and its digest are unchanged.
    Positive control: replacing a NON-reserved demonstration changes A1's adaptation."""
    m = TRMLite(TRMConfig(**CFG), seed=0)
    base = _gate(syn, tmp_path / "base", m).predict(log=lambda *_: None)

    def variant(name, which):
        root = tmp_path / name
        shutil.copytree(syn / "arcagi1", root / "arcagi1")
        rows = [json.loads(l) for l in gzip.open(root / "arcagi1" / "visible" / "dev.jsonl.gz", "rt")]
        for r in rows:
            i = len(r["demos"]) - 1 if which == "reserved" else 0
            x, y = r["demos"][i]
            r["demos"][i] = [[[7] * len(x[0])] * len(x), [[8] * len(y[0])] * len(y)]
        with gzip.open(root / "arcagi1" / "visible" / "dev.jsonl.gz", "wt") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return _gate(syn, tmp_path / (name + "_out"), m, root=root / "arcagi1").predict(log=lambda *_: None)
    res = variant("reserved", "reserved")
    for u in base:
        assert res[u]["A1"] == base[u]["A1"] and res[u]["e_sha256"] == base[u]["e_sha256"] and res[u]["A0"] == base[u]["A0"]
        assert base[u]["n_demos_used"] == base[u]["categories"]["n_demos"] - 1
    ctl = variant("visible", "first")
    multi = [u for u in base if base[u]["n_demos_used"] >= 1]
    assert any(ctl[u]["e_sha256"] != base[u]["e_sha256"] for u in multi)


def test_gateb_refuses_confirmation_ids(syn, tmp_path):
    sp = json.loads((syn / "split.json").read_text())
    with pytest.raises(PermissionError):
        GateB(TRMLite(TRMConfig(**CFG)), tmp_path / "x", syn / "split.json", syn / "arcagi1", cfg=GB, uids=sp["confirm"][:1])


# ---------------------------------------------------------------- data pipeline and access audit
def _opens(fn):
    opened = []
    ro, rg = builtins.open, gzip.open

    def o(f, *a, **k):
        opened.append(str(f)); return ro(f, *a, **k)

    def g(f, *a, **k):
        opened.append(str(f)); return rg(f, *a, **k)
    builtins.open, gzip.open = o, g
    try:
        r = fn()
    finally:
        builtins.open, gzip.open = ro, rg
    return r, opened


def test_pipeline_leak_guard_and_access_audit_synthetic(syn, tmp_path):
    (d, opened) = _opens(lambda: data_of(syn))
    allowed = {str(syn / "split.json"), str(syn / "arcagi1/visible/training.jsonl.gz"), str(syn / "arcagi1/privileged/training.jsonl.gz"),
               str(syn / "arcmini/visible/base.jsonl.gz"), str(syn / "arcmini/privileged/base.jsonl.gz")}
    assert set(opened) <= allowed, set(opened) - allowed
    tr = Trainer(TRMConfig(**CFG), d, tmp_path / "t", batch=8, n_max=4, warmup=10)
    (_, opened2) = _opens(lambda: tr.run(4, ckpt_every=100, log_every=100))
    assert not [p for p in opened2 if "arcagi1" in p or "arcmini" in p]          # training touches no data file after building
    tr.export(tmp_path / "b.pt"); m, _ = load_base(tmp_path / "b.pt")
    g = _gate(syn, tmp_path / "gb", m)
    (_, opened3) = _opens(lambda: g.predict(log=lambda *_: None))
    assert not [p for p in opened3 if "/privileged/" in p or "/sealed/" in p]     # Gate B predictions: no targets in this process
    bad = tmp_path / "leak"; shutil.copytree(syn, bad)
    rows = [json.loads(l) for l in gzip.open(bad / "arcagi1/visible/training.jsonl.gz", "rt")]
    rows[0]["uid"] = json.loads((syn / "split.json").read_text())["dev"][0]
    with gzip.open(bad / "arcagi1/visible/training.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pr = [json.loads(l) for l in gzip.open(bad / "arcagi1/privileged/training.jsonl.gz", "rt")]; pr[0]["uid"] = rows[0]["uid"]
    with gzip.open(bad / "arcagi1/privileged/training.jsonl.gz", "wt") as f:
        for r in pr:
            f.write(json.dumps(r) + "\n")
    with pytest.raises(LeakError):
        PretrainData(bad / "arcagi1", bad / "arcmini", bad / "split.json", aug_arcagi1=1, aug_arcmini=1)


@pytest.mark.skipif(not (ARCAGI1_ROOT / "visible" / "training.jsonl.gz").exists() or not (ARCMINI_ROOT / "visible" / "base.jsonl.gz").exists(),
                    reason="real stores not present")
def test_real_pipeline_counts_disjointness_and_audit():
    """The actual stores: all 400 ARC-AGI-1 training tasks with all their pairs; all 23,000 ARC-Mini base tasks; no development
    or confirmation id; only the permitted files opened (the split file's id lists, training and base stores)."""
    (d, opened) = _opens(lambda: PretrainData(aug_arcagi1=1, aug_arcmini=1))
    sp = json.loads(SPLIT.read_text())
    assert len(d.manifest["arcagi1_training"]) == 400 and len(set(d.manifest["arcagi1_training"])) == 400
    assert len(d.manifest["arcmini_base"]) == 23000
    assert not set(d.manifest["arcagi1_training"]) & (set(sp["dev"]) | set(sp["confirm"]))
    vis = [json.loads(l) for l in gzip.open(ARCAGI1_ROOT / "visible/training.jsonl.gz", "rt")]
    assert d.manifest["n_examples"]["arcagi1"] == sum(len(r["demos"]) + len(r["test_inputs"]) for r in vis)
    assert d.manifest["n_examples"]["arcmini"] == 23000 * 4
    allowed = {str(SPLIT), str(ARCAGI1_ROOT / "visible/training.jsonl.gz"), str(ARCAGI1_ROOT / "privileged/training.jsonl.gz"),
               str(ARCMINI_ROOT / "visible/base.jsonl.gz"), str(ARCMINI_ROOT / "privileged/base.jsonl.gz")}
    assert set(opened) <= allowed, set(opened) - allowed
    assert not [p for p in opened if "/sealed/" in p or "dev.jsonl" in p or "lifetime" in p or "test.jsonl" in p]
    # content overlap between ARC-AGI-1 training and DEVELOPMENT inputs (visible data only; the sealed set is not inspected)
    dev = [json.loads(l) for l in gzip.open(ARCAGI1_ROOT / "visible/dev.jsonl.gz", "rt")]
    key = lambda g: json.dumps(g)
    tr_grids = {key(x) for r in vis for x, _ in r["demos"]} | {key(x) for r in vis for x in r["test_inputs"]}
    dv_tests = {key(x) for r in dev for x in r["test_inputs"]}
    overlap = tr_grids & dv_tests
    assert len(overlap) <= 2, len(overlap)                                         # (trivial grids aside) no shared test inputs
