"""Task 6B correction 6: semantic splits, exact equivalence where possible, well-posed episodes."""
import numpy as np

from srsi_meta import env as E
from tests.tiny6b import lib


def test_exact_equivalence_catches_d4_closure():
    assert E._exact_key(("FLIPH", "FLIPV")) == E._exact_key(("ROT180",))            # FLIPH o FLIPV = ROT180 exactly
    assert E._exact_key(("ROT90", "FLIPH")) == E._exact_key(("TRANSPOSE",)) or E._exact_key(("FLIPH", "ROT90")) == E._exact_key(("TRANSPOSE",))
    assert E._exact_key(("RECOL_12", "FLIPH")) == E._exact_key(("FLIPH", "RECOL_12"))  # colour maps commute with D4
    assert E._exact_key(("SHIFT_R1",)) is None                                        # not covered by the exact algebra


def test_splits_disjoint_and_d4_closure_excluded_from_training():
    L = lib()
    assert L.report["cross_split_collisions"] == [] and L.report["bank_disagreements"] == []
    train = L.classes["train"]
    assert not any(len(c.progs[0]) == 2 and all(n in E.D4_NAMES for n in c.progs[0]) for c in train)
    novel = {c.exact_key for c in L.classes["test_T3"]}
    assert novel and not any(c.exact_key in novel for s, cl in L.classes.items() if s != "test_T3" for c in cl)
    assert {c.name for c in L.classes["test_T3"]} == set(E.D4_NOVEL)


def test_episodes_are_well_posed_and_groups_preserved():
    L = lib(); rng = E._rng("envtest")
    for split in ("train", "val", "test_T1", "test_T2", "test_T4"):
        for c in L.classes[split][:6]:
            e = E.episode(L, c, rng, 3)
            assert e is not None
            cons = L.consistent(list(e["demos"]), L.space(split))
            assert any(x is c for x in cons) and len({E.ghash(x(e["query"])) for x in cons}) == 1   # answer-determinate
    g = E.counterfactual_group(L, L.classes["test_T3"], rng)
    assert g and len({E.ghash(e["target"]) for e in g}) == 4 and all(np.array_equal(e["query"], g[0]["query"]) for e in g)
    p = E.pairing_dependent(L, "COPY", "FLIPH", rng)
    assert p is not None and p["kind"] == "pairing"
