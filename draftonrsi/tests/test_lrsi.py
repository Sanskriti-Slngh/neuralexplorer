"""S0 acceptance tests for the looped-RSI prototype (reports/LOOPED_RSI_S0_PLAN.md §5, tests 1-19). CPU, tiny configuration,
real ARC-Mini v3 data, real evaluator process."""
import ast
import builtins
import copy
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from srsi_lrsi import evaluator as EV
from srsi_lrsi import fast_state as FS
from srsi_lrsi import ingest_arcagi1 as ING
from srsi_lrsi import metrics
from srsi_lrsi.head import HIST_DIM, MODES, N_HIST, ImprovementHead, flat_edit, observe
from srsi_lrsi.ledger import accept_binding, make_ledger
from srsi_lrsi.metatrain import surrogate
from srsi_lrsi.sources import ARCMINI_ROOT, Capability, LearnerTask, ReservedVault, TaskSource, VaultError, open_stream
from srsi_lrsi.stream import Stream
from srsi_lrsi.trm_lite import TRMConfig, TRMLite, decode_grid, encode_grid
from srsi_lrsi.verifier import HeadEvaluator, Verifier

PKG = Path(__file__).resolve().parents[1] / "srsi_lrsi"
TINY = dict(d=32, heads=2, n_sup=2, H_cycles=1, L_cycles=1)
CFG = dict(K=2, batch=4, n_aug=2, buffer=2, k_prob=2, e_window=1, retention_every=3, retention_tasks=1, head_update=True)
ROLESEQ = ["V", "V", "E", "V", "V", "E"]
torch.set_num_threads(2)


def uids6():
    return TaskSource.arcmini("lifetime").uids()[:6]


def make(tmp, roles, replay=None, put=None, spec=None, mode="traj", sB=1.0, cfg=None, n=None):
    src, vault = open_stream("lifetime", roles, reserved_transform=put)
    model = TRMLite(TRMConfig(**TINY), seed=0)
    head = ImprovementHead(model, mode=mode, d_h=16, rank=2, seed=0)
    with torch.no_grad():
        head.s_B.fill_(sB)                       # tests only: non-zero proposals without meta-training
    port, ctl = EV.start(spec or EV.arcmini_spec("lifetime"))
    u = list(roles)[: n or len(roles)]
    S = Stream(model, head, src, vault, u, port, tmp, cfg={**CFG, **(cfg or {})}, replay=replay, log=lambda *_: None)
    return S, ctl, vault


def close(ctl):
    ctl.close(); r = ctl.report(); ctl.shutdown()
    return r


SYS_KEYS = ("e_digest", "head_input_digest", "proposal_digest", "attempts_digest", "deployed_hash", "proposal_vid")


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    """One 6-task stream, with the learner process's file opens audited (test 1)."""
    d = tmp_path_factory.mktemp("base")
    u = uids6()
    opened = []
    real_open, real_gz = builtins.open, gzip.open

    def audit_open(f, *a, **k):
        opened.append(str(f)); return real_open(f, *a, **k)

    def audit_gz(f, *a, **k):
        opened.append(str(f)); return real_gz(f, *a, **k)
    S, ctl, vault = make(d / "run", dict(zip(u, ROLESEQ)))
    builtins.open, gzip.open = audit_open, audit_gz
    try:
        S.run()
    finally:
        builtins.open, gzip.open = real_open, real_gz
    return {"S": S, "report": close(ctl), "vault": vault, "opened": opened, "dir": d}


# ---------------------------------------------------------------- 1. no test output reaches the learner
def test_01_learner_never_sees_test_outputs(base_run):
    assert set(LearnerTask.__dataclass_fields__) == {"uid", "demos", "test_inputs", "source", "provenance"}
    bad = [p for p in base_run["opened"] if "/privileged/" in p or "/sealed/" in p]
    assert not bad, bad
    # evaluator: scores; metatrain / pretrain: TRAINING-partition targets only (refuse others); ingest: writes the stores;
    # gateb: passes the development targets path to the evaluator PROCESS (its prediction step opens none: test_lrsi_s1 audit);
    # synthetic: writes synthetic test stores; v2: TRAINING-partition targets (ARC-AGI-1 training, ARC-Mini base) and the
    # user-approved ARC-Mini base_val probe targets; refuses development/confirmation ids and other ARC-Mini splits (test_lrsi_v2)
    allowed = {"evaluator.py", "metatrain.py", "ingest_arcagi1.py", "pretrain.py", "gateb.py", "synthetic.py", "v2.py"}
    for f in PKG.glob("*.py"):
        tree = ast.parse(f.read_text())
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
                and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]
        uses = [c for c in consts if c in ("privileged", "sealed") or "privileged/" in c or "sealed/" in c]
        if f.name == "audit.py":                                       # detection patterns only: every use must be inside a comparison
            cmp_consts = {id(c) for n in ast.walk(tree) if isinstance(n, ast.Compare) for c in [n.left, *n.comparators] if isinstance(c, ast.Constant)}
            bad = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                   and (n.value in ("privileged", "sealed") or "privileged/" in n.value or "sealed/" in n.value) and id(n) not in cmp_consts]
            assert not bad, ("audit.py may only compare against these patterns", bad)
            continue
        assert not uses or f.name in allowed, (f.name, uses)
    assert not hasattr(EV.LearnerPort, "report") and not hasattr(EV.LearnerPort, "close")


# ---------------------------------------------------------------- 2. trajectory capture
def test_02_trajectory_capture_matches_forward():
    from srsi_lrsi.trajectory import N_SCAL, capture, featurise
    src = TaskSource.arcmini("lifetime"); t = src.load_full(src.uids()[0])
    m = TRMLite(TRMConfig(**TINY))
    e = m.phi0.value.detach()
    recs, nd = capture(m, e, t)
    assert len(recs) == m.c.n_sup and recs[0].logits.shape[0] == len(t.demos) + len(t.test_inputs)
    _, recs2 = FS.predict(m, e, [x for x, _ in t.demos] + list(t.test_inputs))
    assert all(torch.equal(a.logits, b.logits) for a, b in zip(recs, recs2))        # capture does not change the computation
    f = featurise(m, e, t, 0)
    n = m.c.n_sup * (len(t.demos) + len(t.test_inputs))
    assert f["scal"].shape == (n, N_SCAL) and f["zH"].shape == (n, m.c.d) and torch.isfinite(f["scal"]).all()
    assert (f["scal"][f["kind"] == 1][:, 0] == 0).all() and (f["scal"][f["kind"] == 1][:, 16] == 0).all()  # no error map on test inputs
    g = np.random.default_rng(0).integers(0, 10, (4, 6)).astype(np.int8)
    assert np.array_equal(decode_grid(encode_grid(g, 11), 11), g)


# ---------------------------------------------------------------- 3. adaptation; overfit check; slow state untouched
def test_03_adaptation_and_overfit():
    src = TaskSource.arcmini("lifetime"); t = src.load_full(src.uids()[0])
    m = TRMLite(TRMConfig(**TINY))
    before = {k: v.clone() for k, v in m.state_dict().items()}
    e, log = FS.adapt(m, t.demos, K=12, batch=8, n_aug=2, seed=1)
    assert log["loss"][-1] < log["loss"][0]
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())        # theta and phi0 bitwise unchanged
    m2 = TRMLite(TRMConfig(d=64, heads=2, n_sup=2, H_cycles=1, L_cycles=2))           # overfit check (stop rule)
    opt = torch.optim.AdamW(m2.parameters(), lr=3e-3)
    x, y = FS._batch(m2, list(t.demos), "cpu")
    for _ in range(150):
        loss, recs = FS.ds_loss(m2, m2.phi0.value, x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    assert (recs[-1].logits.argmax(-1) == y).all(-1).all(), "overfit check failed: stop and diagnose"


def _warm(head, obs, steps=3):
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for s in range(steps):
        g = torch.Generator().manual_seed(s)
        cot = [torch.randn(sh, generator=g) for sh in head.shapes]
        opt.zero_grad(); surrogate(head, obs, torch.zeros(N_HIST, HIST_DIM), cot).backward(); opt.step()


# ---------------------------------------------------------------- 4. persistent edit from task 1's P data
def test_04_head_generates_persistent_edit(tmp_path):
    src = TaskSource.arcmini("lifetime"); t = src.load_full(src.uids()[0])
    m = TRMLite(TRMConfig(**TINY))
    _, _, obs = observe(m, t, K=2)
    hist = torch.zeros(N_HIST, HIST_DIM)
    for mode in MODES:
        H = ImprovementHead(m, mode=mode, d_h=16, rank=2); H.set_weight_norms(m)
        A, B, _ = H(obs, hist)
        assert max(float((b @ a).abs().max()) for a, b in zip(A, B)) == 0.0          # exactly zero before training
        _warm(H, obs)
        A, B, _ = H(obs, hist)
        assert float(flat_edit(A, B).norm()) > 0, mode
    L = make_ledger(m, tmp_path / "led")
    W0 = [mm.base.weight.detach().double().clone() for _, mm in m.editable()]
    x = torch.tensor(encode_grid(t.test_inputs[0], m.c.side))[None]
    out0 = m.run(x, m.phi0.value)[-1].logits.detach()
    vid = L.propose([a.detach() for a in A], [b.detach() for b in B], step=0, meta={"uid": t.uid})
    L.materialise(vid)
    for (_, mm), w0, a, b in zip(m.editable(), W0, A, B):
        want = (w0 + b.detach().double() @ a.detach().double()).float()
        assert torch.equal(mm.base.weight.detach(), want)                              # exactly W0 + BA
    assert not torch.equal(m.run(x, m.phi0.value)[-1].logits.detach(), out0)
    assert L.versions[vid]["meta"] == {"uid": t.uid}


# ---------------------------------------------------------------- 5. verification on held-out demonstrations; role checks
def test_05_verifier_uses_only_heldout_V_evidence(base_run):
    S, vault = base_run["S"], base_run["vault"]
    roles = vault.roles()
    for purpose, uid, role in S.verifier.evidence:
        assert role == "V" and roles[uid] == "V"
    for purpose, uid, role in S.heval.evidence:
        assert role == "E" and roles[uid] == "E"
    for d in S.decisions:
        if d["kind"] == "v1":
            prop = S.uids[d["pos"]]
            assert prop not in d["units"] and all(roles[u] == "V" for u in d["units"])
    assert any(d["kind"] == "v1" and d["units"] for d in S.decisions)
    e_task = S.tasks[[u for u in S.uids if roles[u] == "E"][0]]
    with pytest.raises(PermissionError):
        S.verifier.score(e_task, S.ledger.head, "illegal")
    v_task = S.tasks[S.uids[0]]
    with pytest.raises(PermissionError):
        S.verifier.v2(v_task, S.ledger.head, v_task.uid, "own")                       # a proposal's own task is never evidence


def _fixture_good_edit(S, step=0.2):
    """TEST FIXTURE ONLY (uses verification data; never a method): one normalised gradient step on the V buffer's held-out loss."""
    from srsi_lrsi.metatrain import loss_grads
    from srsi_persist.versioning import low_rank
    g = None
    for t in S.verifier.buffer:
        pair = S.verifier.vault.open(S.verifier._cap, t.uid, "fixture")
        _, gg = loss_grads(S.model, t.demos, pair, S.cfg["K"], S.cfg["batch"], FS.seed_of("heldout", t.uid), "cpu")
        g = gg if g is None else [a + b for a, b in zip(g, gg)]
    dense = []
    for (_, m), gi in zip(S.model.editable(), g[:-1] + [g[-1]]):
        w = m.base.weight.detach()
        dense.append(-step * gi / (gi.norm() + 1e-12) * max(float(w.norm()), 1.0) * 0.05)
    return low_rank(dense, 4)


# ---------------------------------------------------------------- 6 + 7 + 8: accept/reject, exact rollback, carry-over
def test_06_07_08_accept_reject_rollback_carry(tmp_path):
    u = uids6()
    S, ctl, vault = make(tmp_path / "r", dict(zip(u, ROLESEQ)), sB=0.0)
    S.run(0, 3)                                                                       # buffer holds tasks 0 and 1 (V)
    # 6a: a harmful edit is rejected
    g = torch.Generator().manual_seed(0)
    Abad = [torch.randn(4, sh[1], generator=g) for sh in S.head.shapes]
    Bbad = [torch.randn(sh[0], 4, generator=g) for sh in S.head.shapes]
    bad = S.ledger.propose(Abad, Bbad, step=90, meta={"fixture": "harmful"})
    d_bad = S.verifier.v1(bad, "none", "bad")
    assert d_bad["decision"] == "reject"
    # 6b: the gradient-step fixture is accepted
    A, B = _fixture_good_edit(S)
    good = S.ledger.propose(A, B, step=91, meta={"fixture": "gradient step on V buffer (test only)"})
    d_good = S.verifier.v1(good, "none", "good")
    assert d_good["decision"] == "provisional", d_good
    # 7: commit then exact rollback (the verifier leaves the last scored version live; restore the head first)
    S.ledger.materialise(S.ledger.head)
    h0 = S.ledger.weight_hash(); parent = S.ledger.head
    x = torch.tensor(encode_grid(S.tasks[u[0]].test_inputs[0], S.model.c.side))[None]
    out0 = S.model.run(x, S.model.phi0.value)[-1].logits.detach()
    S.ledger.commit(good, accept_binding(S.ledger, good), step=92)
    assert S.ledger.weight_hash() != h0
    S.prob = None
    # 8: carry the committed edit into the next, different task
    r = S.step(3)
    assert r["deployed_vid"] == good and r["deployed_hash"] == S.ledger.versions[good]["hash"]
    assert r["order"] == ["submitted", "proposed"]
    assert S.ledger.versions[good]["meta"]["fixture"] and u[3] not in json.dumps(S.ledger.versions[good]["meta"])
    S.ledger.materialise(parent)
    e_cf, _, _ = observe(S.model, S.tasks[u[3]], K=S.cfg["K"], seed=FS.seed_of("task", u[3]))
    from srsi_lrsi.stream import _h
    assert _h(e_cf) != r["e_digest"]                                                   # the edit changed task 3's adaptation
    S.ledger.materialise(good)
    S.ledger.rollback("test", step=93)
    assert S.ledger.head == parent and S.ledger.weight_hash() == h0 == S.ledger.versions[parent]["hash"]
    assert torch.equal(S.model.run(x, S.model.phi0.value)[-1].logits.detach(), out0)
    close(ctl)


# ---------------------------------------------------------------- 9. data roles
def test_09_data_roles(base_run):
    S, vault = base_run["S"], base_run["vault"]
    for d in S.decisions:
        if d["kind"] == "v1":
            assert all(vault.roles()[x] == "V" for x in d["units"])
        if d["kind"] == "head_window":
            assert all(vault.roles()[x] == "E" for _, x in d["units"])
    log = vault.access_log
    assert log and all(vault.roles()[uid] == role for role, uid, _ in log)
    v_units = {uid for role, uid, _ in log if role == "V"}; e_units = {uid for role, uid, _ in log if role == "E"}
    assert not v_units & e_units


# ---------------------------------------------------------------- 10. confirmation guard
def test_10_confirmation_guard(tmp_path):
    with pytest.raises(VaultError):
        TaskSource.arcagi1("confirm")
    real_log = ING.DATA / "sealed_access.log"
    before = real_log.read_text() if real_log.exists() else None
    d = tmp_path / "a"; (d / "sealed").mkdir(parents=True)
    with gzip.open(d / "sealed" / "confirm.jsonl.gz", "wt") as f:
        f.write(json.dumps({"uid": "x"}) + "\n")
    pre = tmp_path / "prereg.md"; pre.write_text("not approved")
    with pytest.raises(ING.SealedError):
        ING.unseal(ING.UNSEAL_PHRASE, pre, data=d, allow=tmp_path / "none.json")
    with pytest.raises(ING.SealedError):
        ING.unseal("wrong", pre, data=d, allow=tmp_path / "none.json")
    assert len((d / "sealed_access.log").read_text().splitlines()) == 2
    (tmp_path / "allow.json").write_text(json.dumps({"allowed_prereg_sha256": [hashlib.sha256(pre.read_bytes()).hexdigest()]}))
    assert ING.unseal(ING.UNSEAL_PHRASE, pre, data=d, allow=tmp_path / "allow.json") == [{"uid": "x"}]   # the mechanism itself works
    after = real_log.read_text() if real_log.exists() else None
    assert before == after
    if ING.SPLIT.exists() and (ING.DATA / "visible" / "dev.jsonl.gz").exists():
        rec = ING.verify()
        assert len(rec["dev"]) == len(rec["confirm"]) == 200 and not set(rec["dev"]) & set(rec["confirm"])
        dev_uids = set(TaskSource.arcagi1("dev").uids())
        assert dev_uids == set(rec["dev"]) and not dev_uids & set(rec["confirm"])


# ---------------------------------------------------------------- 11. evaluator
def test_11_evaluator_receipts_and_report(base_run):
    rep, S = base_run["report"], base_run["S"]
    assert set(rep["primary"]) == set(S.uids)
    assert any(t.startswith("P2|") for t in rep["checkpoints"])
    p2 = metrics.p2(rep)
    assert all(set(v) == {"now", "first"} for rows in p2.values() for v in rows.values())
    port, ctl = EV.start(EV.arcmini_spec("lifetime"))
    u = S.uids[0]
    r = port.submit(u, [[None]])
    assert r == ("receipt", u)
    with pytest.raises(RuntimeError):
        port.submit(u, [[None]])
    assert port.checkpoint("t", u, [[None]]) == ("receipt", "t", u)
    with pytest.raises(RuntimeError):
        ctl.report()                                                                   # no report before close
    close(ctl)


# ---------------------------------------------------------------- 12. alignment logging
def test_12_m1_alignment_join(base_run):
    rows = metrics.m1(base_run["report"], base_run["S"].records)
    assert rows and all({"demo_gain", "true_pass2_gain", "kind"} <= set(r) for r in rows)
    assert {r["kind"] for r in rows} >= {"V1", "E"}


# ---------------------------------------------------------------- 13. diversity and support dependence
def test_13_diversity_and_swap(base_run):
    v = torch.randn(50, generator=torch.Generator().manual_seed(0))
    same = metrics.diversity([v, v, v])
    assert abs(same["mean_pairwise_cos"] - 1) < 1e-9 and abs(same["participation_ratio"] - 1) < 1e-9
    eye = metrics.diversity([torch.eye(4)[i] for i in range(4)])
    assert abs(eye["mean_pairwise_cos"]) < 1e-12 and abs(eye["participation_ratio"] - 4) < 1e-9
    S = base_run["S"]
    sw = [r["swap"] for r in S.records if "swap" in r]
    assert sw and all("cos_own_mismatched" in s and s["units"] for s in sw)
    fl = metrics.collapse_flags(metrics.diversity(S.edits), [u for s in sw for u in s["units"]])
    assert set(fl) >= {"cos_gt_0.95", "pr_lt_2", "own_not_better"}


# ---------------------------------------------------------------- 14. ablation modes
def test_14_ablation_modes():
    src = TaskSource.arcmini("lifetime")
    t1, t2 = src.load_full(src.uids()[0]), src.load_full(src.uids()[1])
    m = TRMLite(TRMConfig(**TINY))
    _, _, o1 = observe(m, t1, K=2); _, _, o2 = observe(m, t2, K=2)
    hist = torch.zeros(N_HIST, HIST_DIM)

    def out(H, o):
        A, B, _ = H(o, hist)
        return flat_edit(A, B)
    for mode in MODES:
        H = ImprovementHead(m, mode=mode, d_h=16, rank=2, seed=0); H.set_weight_norms(m); _warm(H, o1)
        o_tr = copy.deepcopy(o1)
        for k in ("traj0", "traj1"):
            o_tr[k]["scal"] = o_tr[k]["scal"] + 1.0; o_tr[k]["zH"] = o_tr[k]["zH"] * 2
        o_nf = copy.deepcopy(o1)                                                       # perturb non-final steps only
        for k in ("traj0", "traj1"):
            nf = o_nf[k]["step"] < o_nf[k]["step"].max()
            o_nf[k]["scal"][nf] += 1.0
        base = out(H, o1)
        if mode == "notraj":
            assert torch.equal(out(H, o_tr), base)
        if mode == "final":
            assert torch.equal(out(H, o_nf), base) and not torch.equal(out(H, o_tr), base)
        if mode == "traj":
            assert not torch.equal(out(H, o_nf), base)
        if mode == "const":
            assert torch.equal(out(H, o2), base)


# ---------------------------------------------------------------- 15. first-order meta-gradient
def test_15_cotangent_equals_autodiff():
    from torch.func import functional_call
    from srsi_lrsi.metatrain import loss_grads
    src = TaskSource.arcmini("lifetime")
    t, f = src.load_full(src.uids()[0]), src.load_full(src.uids()[1])
    m = TRMLite(TRMConfig(**TINY))
    _, _, obs = observe(m, t, K=2)
    hist = torch.zeros(N_HIST, HIST_DIM)
    H = ImprovementHead(m, d_h=16, rank=2); H.set_weight_norms(m); _warm(H, obs)
    pair = f.demos[-1]
    e, _ = FS.adapt(m, f.demos[:-1], K=2, batch=4, seed=3)                             # adaptation held fixed (first order)
    names = [n + ".base.weight" for n, _ in m.editable()]
    params = dict(m.named_parameters()); bufs = dict(m.named_buffers())
    x, y = FS._batch(m, [pair], "cpu")

    # direct autodiff: L(W + B A(psi)) with e fixed
    hp = {k: v.detach().clone().requires_grad_(True) for k, v in H.named_parameters()}
    A, B, _ = functional_call(H, hp, (obs, hist))
    p = {k: v.detach() for k, v in params.items()}
    for nm, a, b in zip(names[:-1], A[:-1], B[:-1]):
        p[nm] = p[nm] + b @ a
    prefix = e + B[-1] @ A[-1]                                                         # phi0 row acts through the prefix (FOMAML proxy)
    loss, _ = _ds_func(m, {**p, **bufs}, prefix, x, y)
    auto = torch.autograd.grad(loss, list(hp.values()), allow_unused=True)
    # cotangent method at the edited weights
    with torch.no_grad():
        A0, B0, _ = H(obs, hist)
    from srsi_lrsi.metatrain import temp_edit
    with temp_edit(m, A0[:-1] + [torch.zeros_like(A0[-1])], B0[:-1] + [torch.zeros_like(B0[-1])]):
        W = [mm.base.weight for _, mm in m.editable()[:-1]]
        for w in W:
            w.requires_grad_(True)
        ee = (e + B0[-1] @ A0[-1]).detach().requires_grad_(True)
        l2, _ = FS.ds_loss(m, ee, x, y)
        cot = [g.detach() for g in torch.autograd.grad(l2, W + [ee])]
    H.zero_grad(); surrogate(H, obs, hist, cot).backward()
    for (k, v), ga in zip(H.named_parameters(), auto):
        gb = v.grad
        if ga is None:
            assert gb is None or gb.abs().max() == 0
        else:
            assert torch.allclose(ga, gb, rtol=1e-4, atol=1e-6), k


def _ds_func(m, p, prefix, x, y):
    import torch.nn.functional as F
    from torch.func import functional_call
    recs = functional_call(m, p, (x, prefix))
    return torch.stack([F.cross_entropy(r.logits.reshape(-1, r.logits.shape[-1]), y.reshape(-1)) for r in recs]).mean(), recs


# ---------------------------------------------------------------- 16. compute ledger
def test_16_compute_ledger_covers_the_step(base_run):
    t = base_run["S"].timer.t
    parts = sum(v for k, v in t.items() if k != "step_total")
    assert parts <= t["step_total"] * 1.001 and parts >= 0.98 * t["step_total"], t


# ---------------------------------------------------------------- 17. resume
def test_17_resume_reproduces(tmp_path, base_run):
    u = uids6(); roles = dict(zip(u, ROLESEQ))
    S, ctl, _ = make(tmp_path / "res", roles)
    S.run(0, 4); close(ctl)
    S2, ctl2, _ = make(tmp_path / "res", roles)
    nxt = S2.resume()
    assert nxt == 4
    S2.run(nxt, 6); close(ctl2)
    ref = base_run["S"].records
    for a, b in zip(S2.records, ref):
        assert all(a[k] == b[k] for k in SYS_KEYS), a["pos"]


# ---------------------------------------------------------------- 18. adversarial isolation of h(sigma)
def _walk(obj, seen, found, arrays, depth=0, skip=()):
    """Every object reachable from obj (attributes, slots, dict values, sequence items), excluding `skip` subtrees.
    Collects vaults/capabilities in `found` and numpy arrays in `arrays`."""
    if id(obj) in seen or depth > 40 or any(obj is x for x in skip):
        return
    seen.add(id(obj))
    if isinstance(obj, (ReservedVault, Capability)):
        found.append(obj); return
    if isinstance(obj, np.ndarray):
        arrays.append(obj); return
    if isinstance(obj, (torch.Tensor, str, bytes, int, float, bool, type(None))) or callable(obj) and not hasattr(obj, "__dict__"):
        return
    if isinstance(obj, dict):
        vals = list(obj.keys()) + list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        vals = list(obj)
    else:
        vals = []
        if hasattr(obj, "__dict__"):
            vals += list(vars(obj).values())
        for sl in getattr(type(obj), "__slots__", ()):
            if hasattr(obj, sl):
                vals.append(getattr(obj, sl))
        if hasattr(obj, "__self__"):                                                   # bound methods expose their object
            vals.append(obj.__self__)
    for v in vals:
        _walk(v, seen, found, arrays, depth + 1, skip)


def _reserved_pairs(vault):
    return {u: vault._store[u] for u in vault._store}


def test_18_reserved_demonstration_isolation(tmp_path, base_run):
    S, vault = base_run["S"], base_run["vault"]
    # (1) everything reachable from the Stream except the two evidence services: no vault, no capability, no reserved array
    found, arrays = [], []
    _walk(S, set(), found, arrays, skip=(S.verifier, S.heval))
    assert not found, found
    visible = {(a.shape, a.tobytes()) for t in S.tasks.values() for x, y in t.demos for a in (x, y)} | \
              {(a.shape, a.tobytes()) for t in S.tasks.values() for a in t.test_inputs}
    reach = {(a.shape, a.tobytes()) for a in arrays if a.dtype == np.int8}
    for uid, (x, y) in _reserved_pairs(vault).items():
        for a in (x, y):
            k = (a.shape, a.tobytes())
            assert k not in reach or k in visible, f"reserved array of {uid} reachable from learner-side state"
    f2, _ = [], []
    _walk(S.verifier, set(), f2, [])
    assert any(isinstance(x, ReservedVault) for x in f2) and any(isinstance(x, Capability) for x in f2)   # positive control
    v_uid = [x for x in S.uids if vault.roles()[x] == "V"][0]; e_uid = [x for x in S.uids if vault.roles()[x] == "E"][0]
    with pytest.raises(VaultError):
        vault.open(None, v_uid)
    with pytest.raises(VaultError):
        vault.open(Capability("V", object()), v_uid)                                   # forged token
    with pytest.raises(VaultError):
        vault.open(S.heval._cap, v_uid)                                                 # wrong role
    with pytest.raises(VaultError):
        vault.capability("V")                                                           # only one per role
    # (2) non-interference: different reserved demonstrations; sanctioned channels (decisions, head update) replayed
    rng = np.random.default_rng(7)

    def poison(uid, pair):
        h, w = rng.integers(2, 9, 2)
        return (rng.integers(0, 10, (h, w)).astype(np.int8), rng.integers(0, 10, (w, h)).astype(np.int8))
    u = uids6()
    S2, ctl2, _ = make(tmp_path / "poison", dict(zip(u, ROLESEQ)), replay=S.replay_log(), put=poison)
    S2.run(); close(ctl2)
    for a, b in zip(S.records, S2.records):
        assert all(a[k] == b[k] for k in SYS_KEYS), (a["pos"], [k for k in SYS_KEYS if a[k] != b[k]])
    # (3) positive control: the verifier's held-out scores did change
    la = [x["loss_base"] for r in S.records for x in r.get("v1_units", [])]
    lb = [x["loss_base"] for r in S2.records for x in r.get("v1_units", [])]
    assert la and la != lb
    # (4) replacing the test outputs changes nothing the system computes
    d = tmp_path / "fake"; (d / "privileged").mkdir(parents=True)
    with gzip.open(ARCMINI_ROOT / "privileged" / "lifetime.jsonl.gz", "rt") as fin, gzip.open(d / "privileged" / "lifetime.jsonl.gz", "wt") as fout:
        for line in fin:
            r = json.loads(line); r["target"] = [[(c + 1) % 10 for c in row] for row in r["target"]]
            fout.write(json.dumps(r) + "\n")
    S3, ctl3, _ = make(tmp_path / "fake_out", dict(zip(u, ROLESEQ)), spec=EV.arcmini_spec("lifetime", root=d))
    S3.run(); r3 = close(ctl3)
    for a, b in zip(S.records, S3.records):
        assert all(a[k] == b[k] for k in SYS_KEYS), a["pos"]
    assert r3["primary"] != base_run["report"]["primary"] or all(not v[0]["pass2"] for v in r3["primary"].values())


# ---------------------------------------------------------------- 19. preregistered allocation (after the demo run)
def test_19_preregistered_allocation():
    R = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0"
    pre_b = (R / "stream_prereg.json").read_bytes(); pre = json.loads(pre_b)
    assert pre["role_sequence"] == ["V", "V", "E", "V", "V", "E", "V", "E", "V", "V", "E", "V"]
    assert [pre["roles"][u] for u in pre["uids"]] == pre["role_sequence"] and len(set(pre["uids"])) == 12
    fam = pre["families_experimenter_only"]
    assert all(fam[a] != fam[b] for a, b in zip(pre["uids"], pre["uids"][1:]))
    res = R / "demo" / "results.json"
    if not res.exists():
        pytest.skip("the demo has not been run yet")
    r = json.loads(res.read_text())
    assert r["prereg_sha256"] == hashlib.sha256(pre_b).hexdigest()
    assert [x["uid"] for x in r["records"]] == pre["uids"] and [x["role"] for x in r["records"]] == pre["role_sequence"]
    assert "paths" in r and r["rollback"]["hash_exact"] and r["rollback"]["outputs_bitwise_equal_parent"]


def test_18b_isolation_test_detects_a_planted_leak(tmp_path, monkeypatch):
    """Detector sanity: plant the leak found during implementation (a V1 gain, computed from reserved targets, written into the
    head's history tokens). The non-interference comparison of test 18 must then fail."""
    orig = Stream._push_hist

    def leaky(self, row):
        last = [d for d in self.decisions if d["kind"] == "v1"]
        row = list(row); row[2] = float(last[-1].get("mean_gain", 0.0)) if last else 0.0
        orig(self, row)
    monkeypatch.setattr(Stream, "_push_hist", leaky)
    u = uids6(); roles = dict(zip(u, ROLESEQ))
    A, ca, _ = make(tmp_path / "a", roles); A.run(); close(ca)
    rng = np.random.default_rng(7)

    def poison(uid, pair):
        h, w = rng.integers(2, 9, 2)
        return (rng.integers(0, 10, (h, w)).astype(np.int8), rng.integers(0, 10, (w, h)).astype(np.int8))
    B, cb, _ = make(tmp_path / "b", roles, replay=A.replay_log(), put=poison); B.run(); close(cb)
    assert any(a["head_input_digest"] != b["head_input_digest"] for a, b in zip(A.records, B.records))


# ---------------------------------------------------------------- 18c. ingestion-time separation in the source itself
def test_18c_source_holds_no_reserved_demonstration():
    u = uids6(); roles = dict(zip(u, ROLESEQ))
    src, vault = open_stream("lifetime", roles)
    raw = {}
    with gzip.open(ARCMINI_ROOT / "visible" / "lifetime.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["uid"] in roles:
                raw[r["uid"]] = r["demos"]
    found, arrays = [], []
    _walk(src, set(), found, arrays)
    assert not found and not any(isinstance(v, ReservedVault) for v in vars(src).values())
    for uid in u:
        rec = src._records[uid]["demos"]
        assert len(rec) == len(raw[uid]) - 1                                           # one fewer than the file
        hx, hy = vault._store[uid]
        assert np.array_equal(hx, np.asarray(raw[uid][-1][0])) and np.array_equal(hy, np.asarray(raw[uid][-1][1]))
        for x, y in rec:
            assert not (np.array_equal(x, hx) and np.array_equal(y, hy))
        assert len(src.load(uid).demos) == len(raw[uid]) - 1
    with pytest.raises(VaultError):
        src.load_full(u[0])                                                             # no full-record path on a role source
    assert not hasattr(vault, "_put")                                                   # the vault cannot be refilled after ingestion
    assert src.load(u[0]).demos[0][0] is not src._records[u[0]]["demos"][0][0]          # tasks get copies, not the source's arrays


# ---------------------------------------------------------------- 20. permitted feedback channel; 21. forbidden signals blocked
def test_20_feedback_whitelist_and_channel():
    from srsi_lrsi.feedback import V1_CODES, Feedback, ForbiddenFeedback, history_row
    for ev in ("v1:provisional", "v1:reject", "v1:no_evidence", "v1:busy", "settle:commit", "settle:revert"):
        Feedback(0, ev)
    for bad in ("gain", "v1:0.0123", "settle:0.5", 0.3, torch.tensor(1.0), None):
        with pytest.raises(ForbiddenFeedback):
            Feedback(0, bad)
    with pytest.raises(ForbiddenFeedback):
        history_row(0.1, [0.3], 0, 12)                                                  # raw numbers never enter
    with pytest.raises(ForbiddenFeedback):
        history_row(0.1, [torch.tensor([0.2])], 0, 12)
    with pytest.raises(ForbiddenFeedback):
        history_row(torch.tensor(0.1), [], 0, 12)
    r1 = history_row(0.1, [Feedback(3, "v1:provisional")], 3, 12)
    r2 = history_row(0.1, [Feedback(3, "v1:reject")], 3, 12)
    assert r1 != r2                                                                     # the discrete channel carries information
    src = TaskSource.arcmini("lifetime"); t = src.load_full(src.uids()[0])
    m = TRMLite(TRMConfig(**TINY)); _, _, obs = observe(m, t, K=2)
    H = ImprovementHead(m, d_h=16, rank=2); H.set_weight_norms(m); _warm(H, obs)
    h1 = torch.zeros(N_HIST, HIST_DIM); h2 = h1.clone(); h1[-1] = torch.tensor(r1); h2[-1] = torch.tensor(r2)
    a1, b1, _ = H(obs, h1); a2, b2, _ = H(obs, h2)
    assert not torch.equal(flat_edit(a1, b1), flat_edit(a2, b2))                       # and the head can use it


def test_21_forbidden_signals_cannot_reach_the_head(tmp_path, base_run, monkeypatch):
    """Perturb every raw verifier and head-evaluator score (gains and losses), keeping the decisions replayed: head inputs and
    proposals must not change. Every history row in the run and in its checkpoint uses only permitted codes."""
    from srsi_lrsi.feedback import SETTLE_CODES, V1_CODES
    from srsi_lrsi.verifier import _Scorer
    S = base_run["S"]
    real = _Scorer.score

    def noisy(self, task, vid, purpose, probe_tag=None):
        l, e = real(self, task, vid, purpose, probe_tag)
        return l + 17.0 + 0.01 * len(purpose), (not e)
    monkeypatch.setattr(_Scorer, "score", noisy)
    u = uids6()
    S2, c2, _ = make(tmp_path / "noisy", dict(zip(u, ROLESEQ)), replay=S.replay_log())
    S2.run(); close(c2)
    for a, b in zip(S.records, S2.records):
        assert all(a[k] == b[k] for k in SYS_KEYS), a["pos"]
        assert a["feedback"] == b["feedback"]
    st = torch.load(base_run["dir"] / "run" / "state.pt", weights_only=False)
    for hist in (S.hist, st["hist"]):
        for row in hist.tolist():
            assert row[1] in set(V1_CODES.values()) | {0.0} and row[2] in set(SETTLE_CODES.values()) | {0.0}
    assert all(set(r["feedback"]) <= {"v1:provisional", "v1:reject", "v1:no_evidence", "v1:busy", "settle:commit", "settle:revert"} for r in S.records)


def test_18d_audit_detects_the_original_leak_paths(base_run):
    """Detector sanity for the reachability audit: re-plant each leak path the code review found (a vault reference kept on
    the source, a bound vault.role method on the Stream, the full demonstration list kept in source records). Each must be
    flagged by the same audit test 18 uses."""
    S, vault = base_run["S"], base_run["vault"]
    uid = next(u for u in S.uids if vault.roles()[u] == "V")
    hx, hy = vault._store[uid]
    visible = {(a.shape, a.tobytes()) for t in S.tasks.values() for x, y in t.demos for a in (x, y)} | \
              {(a.shape, a.tobytes()) for t in S.tasks.values() for a in t.test_inputs}

    def audit():
        found, arrays = [], []
        _walk(S, set(), found, arrays, skip=(S.verifier, S.heval))
        reach = {(a.shape, a.tobytes()) for a in arrays if a.dtype == np.int8}
        leaked = [k for k in ((hx.shape, hx.tobytes()), (hy.shape, hy.tobytes())) if k in reach and k not in visible]
        return found, leaked
    assert audit() == ([], [])
    for plant, undo in (
            (lambda: setattr(S.source, "_vault", vault), lambda: delattr(S.source, "_vault")),
            (lambda: setattr(S, "role", vault.role), lambda: delattr(S, "role")),
            (lambda: S.source._records[uid].__setitem__("full_demos", (hx.copy(), hy.copy())), lambda: S.source._records[uid].pop("full_demos"))):
        plant()
        try:
            found, leaked = audit()
            assert found or leaked, "the audit missed a planted leak path"
        finally:
            undo()
    assert audit() == ([], [])


# ---------------------------------------------------------------- 22. ARC-AGI-1 development stream audit; sealed store untouched
def test_22_arcagi1_dev_stream_audit_and_sealed_untouched(tmp_path):
    if not (ING.DATA / "visible" / "dev.jsonl.gz").exists():
        pytest.skip("ARC-AGI-1 stores not ingested")
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import lrsi_arcagi1_dev_audit as A
    from srsi_lrsi import audit as AU
    opened = []
    ro = builtins.open

    def rec_open(f, *a, **k):
        opened.append(str(f)); return ro(f, *a, **k)
    builtins.open = rec_open
    try:
        ING.verify()                                                                    # routine integrity check
    finally:
        builtins.open = ro
    assert not any("/sealed/" in p for p in opened), opened                             # never reads the sealed store
    S, vault, ctl, uids = A.build(tmp_path / "a1")
    opened = AU.run_audited(S)
    close(ctl)
    res = AU.audit(S, vault, opened, AU.raw_counts_arcagi1("dev", set(uids), ING.DATA))
    assert res["passed"], res
    assert not (ING.DATA / "sealed_access.log").exists()
