"""Task 5A: operation semantics, exact checker, dataset validity, splits, visibility, reproducibility."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from srsi_data import privileged
from srsi_data.evaluator import start_evaluator
from srsi_data.loader import ARCData, Episode
from srsi_env import identify, sample as SM
from srsi_env.ops import (CDEPTH, CMAPS, D4_DEPTH, SPATIAL_WORDS, apply_map, apply_program, apply_word, crop, d4_inverse_word,
                          d4_key, fliph, flipv, recol_map, rot90, shift_right)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "env_p0_v1"
rng0 = np.random.default_rng(0)


def rg(h, w, rng=rng0, k=4):
    return rng.integers(0, k, (h, w)).astype(np.int8)


# ---------------------------------------------------------------- operations
def test_operation_semantics_non_square():
    g = rg(3, 5)
    H, W = g.shape
    r = rot90(g)
    assert r.shape == (W, H) and all(r[i, j] == g[H - 1 - j, i] for i in range(W) for j in range(H))
    assert np.array_equal(fliph(g), g[:, ::-1]) and np.array_equal(flipv(g), g[::-1, :])
    s = shift_right(g)
    assert s.shape == g.shape and (s[:, 0] == 0).all() and np.array_equal(s[:, 1:], g[:, :-1])
    z = np.zeros((3, 4), np.int8); z[1, 2] = 5; z[2, 1] = 3
    assert np.array_equal(crop(z), np.array([[0, 5], [3, 0]], np.int8))
    assert crop(np.zeros((2, 2), np.int8)) is None
    m = recol_map(2, 7)
    assert (apply_map(m, g) == np.where(g == 2, 7, g)).all() and m[0] == 0


def test_colour_maps_commute_with_spatial_ops():
    rng = np.random.default_rng(1)
    for _ in range(200):
        g = rg(int(rng.integers(1, 8)), int(rng.integers(1, 8)), rng)
        phi = CMAPS[int(rng.integers(len(CMAPS)))]
        for w in SPATIAL_WORDS:
            a = apply_word(w, apply_map(phi, g)); b = apply_word(w, g)
            assert (a is None) == (b is None)
            if a is not None:
                assert np.array_equal(a, apply_map(phi, b))


def test_d4_algebra_exact():
    assert len(D4_DEPTH) == 8 and sorted(D4_DEPTH.values()) == [0, 1, 1, 1, 2, 2, 2, 3]
    assert d4_key(("R",) * 4) == d4_key(()) and d4_key(("R", "R")) == d4_key(("H", "V"))
    for w in [("R",), ("H",), ("V",), ("R", "H"), ("R", "R", "R")]:
        assert d4_key(w + d4_inverse_word(w)) == d4_key(())
    assert len(CMAPS) == 2341 and (CDEPTH == 0).sum() == 1 and (CDEPTH == 1).sum() == 72


# ---------------------------------------------------------------- checker
def brute_force_answers(demos, q):
    toks = list("RHVSC") + [("RECOL", a, b) for a in range(1, 10) for b in range(1, 10) if a != b]
    ans = set(); undefined = False
    for L in (0, 1, 2):
        for prog in itertools.product(toks, repeat=L):
            outs = [apply_program(prog, x) for x, _ in demos]
            if any(o is None or o.shape != y.shape or not np.array_equal(o, y) for o, (_, y) in zip(outs, demos)):
                continue
            a = apply_program(prog, q)
            if a is None:
                undefined = True
            else:
                ans.add((a.shape, a.tobytes()))
    return ans, undefined


def test_checker_matches_explicit_brute_force():
    rng = np.random.default_rng(5)
    cases = []
    for prog in [("R",), ("C",), (("RECOL", 2, 5),), ("S",), ("H",)]:
        xs = [SM.sample_grid(rng) for _ in range(3)]
        q = SM.sample_grid(rng)
        cases.append(([(x, apply_program(prog, x)) for x in xs], q))
    for demos, q in cases:
        res = identify.check(demos, q)
        bf, undef = brute_force_answers(demos, q)
        got = {k for k in res["answers"] if k != identify.UNDEF}
        assert got == bf and (identify.UNDEF in res["answers"]) == undef


def test_ambiguity_rejection():
    # demos that FLIPH and FLIPV both explain (inputs symmetric under rotation by 180 degrees)
    x = np.array([[1, 0], [0, 1]], np.int8)
    demos = [(x, fliph(x))]
    q = np.array([[2, 3, 0], [0, 0, 0]], np.int8)
    r = identify.check(demos, q)
    assert identify.verdict(r, fliph(q), 1) == "reject:ambiguous"
    # RECOL where the query holds a colour never shown in the demos -> ambiguous
    xs = [np.array([[1, 0, 2]], np.int8), np.array([[0, 1, 1]], np.int8)]
    demos = [(x, apply_map(recol_map(1, 4), x)) for x in xs]
    q = np.array([[1, 3, 0]], np.int8)
    assert identify.verdict(identify.check(demos, q), apply_map(recol_map(1, 4), q), 1) == "reject:ambiguous"
    # identity explains the demos -> a shorter program is consistent
    demos = [(x, x.copy()) for x in xs]
    assert identify.check(demos, q)["min_depth"] == 0


def test_pairing_construction_identical_unordered_demos():
    rng = np.random.default_rng(3)
    for _ in range(40):
        ms, why = SM.make_pairing(rng)
        if ms is None:
            continue
        A, B = ms
        assert all(np.array_equal(a, b) for (a, _), (b, _) in zip(A["demos"], B["demos"]))
        assert sorted((y.shape, y.tobytes()) for _, y in A["demos"]) == sorted((y.shape, y.tobytes()) for _, y in B["demos"])
        assert not (A["answer"].shape == B["answer"].shape and np.array_equal(A["answer"], B["answer"]))
        uo = identify.unordered_check([x for x, _ in A["demos"]], [y for _, y in A["demos"]], A["query"])
        assert len(uo["answers"]) >= 2
        return
    pytest.fail("no pairing group accepted in 40 attempts")


def test_generation_reproducible():
    from srsi_env.build import generate
    u1, _ = generate(0.01); u2, _ = generate(0.01)
    k = lambda units: [(u["unit"], u["split"], [m["answer"].tobytes() for m in u["members"]]) for u in units]
    assert k(u1) == k(u2)


# ---------------------------------------------------------------- stored dataset
@pytest.fixture(scope="module")
def d():
    return ARCData(DATA)


def test_counts_and_structure(d):
    man = d.manifest
    assert man["dataset"] == "srsi-env-p0-v1"
    tot = sum(s["n_episodes"] for s in man["splits"].values())
    assert 4900 <= tot <= 5100
    meta = {s: d.research_metadata(s) for s in d.splits}
    for s, rows in meta.items():
        for r in rows.values():
            assert r["min_consistent_depth"] == 1   # identity never consistent; generator depth 1
        units = {}
        for r in rows.values():
            units.setdefault(r["unit"], set()).add(r["split"])
        assert all(len(v) == 1 for v in units.values())
    us = [set(r["unit"] for r in rows.values()) for rows in meta.values()]
    assert not (us[0] & us[1]) and not (us[0] & us[2]) and not (us[1] & us[2])


def test_group_validity_all_splits(d):
    for s in d.splits:
        meta = d.research_metadata(s)
        tg = privileged.load_targets(d, s, unseal="final-transfer-evaluation", purpose="test")
        eps = {e.uid: e for e in d.episodes(s)}
        groups = {}
        for u, m in meta.items():
            if m["kind"] != "single":
                groups.setdefault(m["unit"], []).append(u)
        for unit, uids in groups.items():
            ms = [eps[u] for u in uids]
            assert all(np.array_equal(m.queries[0], ms[0].queries[0]) for m in ms)
            assert all(all(np.array_equal(a, b) for (a, _), (b, _) in zip(m.demos, ms[0].demos)) for m in ms)
            ans = {(tg[u][0].shape, tg[u][0].tobytes()) for u in uids}
            assert len(ans) == len(uids)
            if meta[uids[0]]["kind"] == "pairing":
                uo = [sorted((y.shape, y.tobytes()) for _, y in m.demos) for m in ms]
                assert uo[0] == uo[1]


def test_heldout_parameters_placement(d):
    ho = d.manifest["generation"]["heldout_pairs"]
    dev_p, eval_p = {tuple(p) for p in ho["dev"]}, {tuple(p) for p in ho["eval"]}
    for s in d.splits:
        for r in d.research_metadata(s).values():
            if r["recol"]:
                p = tuple(r["recol"])
                if s == "train":
                    assert p not in dev_p and p not in eval_p
                if s == "dev":
                    assert p not in eval_p
                if s == "eval":
                    assert p not in dev_p


def test_model_visible_fields_and_sealing(d):
    assert set(Episode.__dataclass_fields__) == {"uid", "demos", "queries"}
    for s in d.splits:
        z = np.load(DATA / "public" / f"{s}.npz", allow_pickle=False)
        assert not {"query_out", "program", "op_type", "kind", "unit", "recol"} & set(z.files)
        txt = " ".join(map(str, z["uid"][:50]))
        assert "RECOL" not in txt and "ROT" not in txt
    assert (DATA / "sealed" / "eval_targets.npz").exists() and not (DATA / "targets" / "eval.npz").exists()
    assert len(d.training_targets("train", "train")) == d.manifest["splits"]["train"]["n_episodes"]
    for s in ("dev", "eval"):
        with pytest.raises(PermissionError):
            d.training_targets(s, s)
    with pytest.raises(PermissionError):
        start_evaluator(DATA, "eval")
