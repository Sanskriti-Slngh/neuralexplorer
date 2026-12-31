"""Amendment 4 (B1'): diagnosis v2, balanced families with held-out severities, pool isolation, analysis rule."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from srsi_gsm import diagnose as DG, faults as FT, regime_p as RP, selector as SEL, system as SY, verify as V  # noqa: E402

TINY = {"construct": 2, "diag": 2, "experience": 2, "select": 2, "accept": 2, "retain": 2}


@pytest.fixture(scope="module")
def ctx():
    return SY.Ctx("R2")


@pytest.fixture()
def tiny():
    old = dict(FT.SIZES_P); FT.SIZES_P.update(TINY)
    yield
    FT.SIZES_P.clear(); FT.SIZES_P.update(old)


def test_diagnosis_v1_unchanged_and_v2_adds_probes(ctx, tiny):
    assert DG.PROBES == ["p_lr_up", "p_lr_down", "p_backtrack", "p_early_stop_off", "p_linesearch", "p_workspace", "p_root_weights"]
    assert DG.PROBES_V2[-2:] == ["p_minibatch", "p_example_weight"] and len(DG.FULL_NAMES) == 19 + 18 + 9 + 9
    ep = FT.make_episode_b1p(ctx, "b1p_train", "minibatch_small", (0.25, 2.0), 0, 0, ROOT / "runs10")
    gv = V.generator_view(ep["data"])
    r1 = DG.diagnose(ctx, ep["start"], gv["diag"], gv["experience"], version=1)
    r2 = DG.diagnose(ctx, ep["start"], gv["diag"], gv["experience"], version=2)
    assert "p_minibatch" not in r1 and all(r1[k] == r2[k] for k in DG.FEATURES)
    assert r2["p_minibatch"] != 0.0 and r2["p_example_weight"] != 0.0          # both settings are faulted here, so both probes act
    f = DG.vector(r2, "full", ep["start"]); assert len(f) == len(DG.FULL_NAMES)
    pv = np.array([r2[k] for k in DG.PROBES_V2]); one_hot = f[-9:]
    assert (one_hot.sum() == 1 and one_hot[int(np.argmin(pv))] == 1) if pv.min() < 0 else one_hot.sum() == 0
    cfg = dict(zip(DG.FULL_NAMES, f))
    assert cfg["cfg:learning.minibatch_frac"] == pytest.approx(0.0) and cfg["cfg:learning.example_power"] == pytest.approx(1.0)
    assert np.allclose(f[37:46], pv * r2["score"])


def test_heldout_severities_and_types_are_never_trained():
    for f, (levels, held) in FT.B1P_FAMILIES.items():
        assert held not in levels and len(levels) == 3
    assert not set(FT.B1P_UNSEEN) & set(FT.B1P_FAMILIES)
    assert set(FT.B1P_REUSED) <= set(FT.TRAIN_TYPES)                              # reuse only Gate-2 TRAINING families
    assert all(tuple(FT.B1P_FAMILIES[f][0]) == tuple(FT.TRAIN_TYPES[f]) for f in FT.B1P_REUSED)
    assert set(FT.B1P_FAMILIES) >= {"workspace", "minibatch_small", "learning_low", "learning_high", "execution", "tools", "weights"}


def test_pools_disjoint_from_each_other_and_from_gate2_evaluation(ctx, tiny):
    eps = [FT.make_episode_b1p(ctx, p, "workspace", (1, 1.0), 0, 5, ROOT / "runs10") for p in ("b1p_train", "b1p_test_sev", "b1p_test_inst", "b1p_unseen")]
    eps.append(FT.make_episode(ctx, "b1", "workspace", 0, 5, ROOT / "runs10"))                 # Gate-2 evaluation pool
    eps.append(FT.make_episode(ctx, "pool", "learning_low", 0, 5, ROOT / "runs10"))
    names = [{t["split"] for t in ep["data"]["construct"] + ep["data"]["select"]} for ep in eps]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not names[i] & names[j]


def test_reused_episodes_are_rebuilt_exactly(ctx, tiny):
    a = FT.make_episode(ctx, "pool", "tools", 1, 2, ROOT / "runs10"); b = FT.make_episode(ctx, "pool", "tools", 1, 2, ROOT / "runs10")
    assert a["start"].hash() == b["start"].hash()
    assert all(torch.equal(x["support"]["X"], y["support"]["X"]) for x, y in zip(a["data"]["diag"], b["data"]["diag"]))


def _rec(fid, fault, ys, f):
    return {"id": fid, "fault": fault, "f_full": f, "f_bv2": f[:2], "f_score": [f[0]],
            "outcomes": {s: {"realised": {"aulc_gain": y}} for s, y in zip(SEL.STRATS, ys)}}


def test_b1prime_rule_requires_every_control():
    rng = np.random.default_rng(0); fams = {"a": (0, [0.3, 0, 0, 0, 0]), "b": (1, [0, 0.3, 0, 0, 0]), "c": (2, [0, 0, 0, 0.3, 0])}
    def make(prefix, n):
        out = []
        for name, (k, ys) in fams.items():
            for i in range(n):
                f = list(rng.normal(0, 0.1, 3)); f[k] += 3.0
                out.append(_rec(f"{prefix}:{name}:{i}", name, ys, f))
        return out
    train, test = make("b1p_train", 12), make("b1p_test_sev", 6) + make("b1p_test_inst", 6)
    r = RP.b1p_analysis(train, test, [], [0.0] * len(test), [])
    assert r["B1prime_pass"] and r["main"]["accuracy_vs_oracle"] > 0.9
    assert set(r["main"]["comparisons"]) == {"random", f"best_fixed_strategy_{r['best_fixed_strategy']}", "scores_only", "shuffled_diagnosis", "round_robin"}
    flat = [_rec(x["id"], x["fault"], [0.1] * 5, x["f_full"]) for x in test]                  # nothing to select between
    assert not RP.b1p_analysis(train, flat, [], [0.0] * len(flat), [])["B1prime_pass"]
