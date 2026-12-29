"""Task 5H: schedule, replay batches, fresh sets, exact resume, explicit-token control. CPU only."""
import numpy as np
import torch

import scripts.task5h as H
from scripts import task5e as E5, task5g as G5


def test_schedule_warmup_and_cosine():
    T = 8192
    assert abs(H.lr_mult(1, T) - 1 / 409) < 1e-9 and H.lr_mult(409, T) == 1.0
    assert abs(H.lr_mult(T, T) - H.FLOOR) < 1e-9
    assert all(H.lr_mult(s, T) >= H.lr_mult(s + 100, T) for s in range(410, T - 100, 500))   # monotone decay


def test_replay_batches_and_fresh_sets():
    sets, ex = H.all_sets()
    g5, _ = G5.all_sets()
    h5g = set().union(*(G5.hashes(v) for v in g5.values()))
    hs = {k: G5.hashes(v) for k, v in sets.items()}
    assert all(not (v & h5g) for v in hs.values())                               # 5G final / val never reused
    names = list(hs)
    assert all(not (hs[a] & hs[b]) for i, a in enumerate(names) for b in names[i + 1:])
    for replay, (n_new, n_fam) in H.REPLAY.items():
        bt = H.batch(replay, 3, ex)
        assert sum(e["op"] >= 4 for e in bt) == n_new and sum(e["op"] < 4 for e in bt) == n_fam
        assert [sum(e["op"] == o for e in bt) for o in G5.NEW] == [n_new // 4] * 4
        assert not (G5.hashes(bt) & set().union(*hs.values()))
    a, b = H.batch("balanced", 5, ex), H.batch("balanced", 5, ex)
    assert [H.ep_key(e) for e in a] == [H.ep_key(e) for e in b]                 # matched across arms


def test_resume_is_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "OUT", tmp_path); (tmp_path / "ckpt").mkdir()
    monkeypatch.setattr(H, "CHECKPOINTS", [0, 2, 4])
    ev = H.batch("balanced", 999, frozenset())[:4]
    evals = {"unfamiliar": [e for e in ev if e["op"] >= 4] or ev, "familiar": ev}
    probe = {"unfamiliar": evals["unfamiliar"]}
    full = H.run("lora", "balanced", 1e-3, 8, 4, torch.device("cpu"), frozenset(), evals, probe, "a", ckpt_every={2, 4})
    H.run("lora", "balanced", 1e-3, 8, 2, torch.device("cpu"), frozenset(), evals, probe, "b", ckpt_every={2})
    res = H.run("lora", "balanced", 1e-3, 8, 4, torch.device("cpu"), frozenset(), evals, probe, "b", resume=tmp_path / "ckpt" / "b_step00002.pt", ckpt_every={4})
    sa = torch.load(tmp_path / "ckpt" / "a_step00004.pt", weights_only=False); sb = torch.load(tmp_path / "ckpt" / "b_step00004.pt", weights_only=False)
    assert all(torch.allclose(sa["encoder"][k], sb["encoder"][k], atol=1e-6) for k in sa["encoder"])
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(sa["lora"], sb["lora"]))
    assert full["presentations"] == res["presentations"] == 4 * 32 and res["backbone_base_unchanged"]
    assert full["curve"]["4"]["unique"] == 128


def test_control_model_keeps_5d_weights():
    m = H.build_control("cpu"); ck = torch.load(E5.CKPT_5D, map_location="cpu", weights_only=False)["model"]
    sd = m.state_dict()
    assert all(torch.equal(sd[k], ck[k]) for k in ck if k != "op_embed.weight")
    assert torch.equal(sd["op_embed.weight"][:4], ck["op_embed.weight"]) and sd["op_embed.weight"].shape[0] == 8
    s, o = H.control_batch(1, frozenset())
    assert [o.count(k) for k in range(8)] == [4] * 8 and all(np.array_equal(x[4], G5.D4[op](x[3])) for x, op in zip(s, o))
