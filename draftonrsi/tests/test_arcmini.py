"""ARC-Mini v3 Gate-1 tests (CPU, fast)."""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from srsi_arcmini import build as B, episodes as E, families as F  # noqa: E402


def test_no_solver_import_outside_leak_audit():
    for p in list((ROOT / "srsi_arcmini").glob("*.py")) + list((ROOT / "scripts").glob("arcmini*.py")):
        if p.name in ("leak_audit.py", "arcmini_gate1.py"):
            continue
        tree = ast.parse(p.read_text())
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))
                and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
                assert not any("arc_dsl_audit" in x or "solvers" in x or "leak_audit" in x for x in names), (p, names)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                assert "arc_dsl_audit" not in n.value and not re.search(r"\bsolve_[0-9a-f]{8}\b", n.value), (p, n.value)
            if isinstance(n, ast.Name):
                assert not re.fullmatch(r"solve_[0-9a-f]{8}", n.id), (p, n.id)


def test_visible_record_has_only_grids_and_is_deterministic():
    r1 = E.make_episode("seq2", "base", ("t", 0)); r2 = E.make_episode("seq2", "base", ("t", 0))
    assert set(r1[0]) == E.VISIBLE_KEYS and E.content_hash(r1[0]) == E.content_hash(r2[0])
    assert "family" not in r1[0] and "program" not in r1[0] and "target" not in r1[0]


def test_identifiability_holds_by_construction():
    """Every enumerated hypothesis consistent with the demonstrations gives the same query output as the hidden program."""
    import json
    for fam, st in (("geom", "base"), ("seq2", "base"), ("cond_recolor", "base"), ("objwise2", "heldout"), ("exemplar", "heldout")):
        vis, priv = E.make_episode(fam, st, ("t_id", 1)); f = F.FAMILIES[fam]; sl = json.loads(priv["slots"])
        demos = [(np.array(a, np.int8), np.array(b, np.int8)) for a, b in vis["demos"]]
        q, t = np.array(vis["query"], np.int8), np.array(priv["target"], np.int8)
        hs = [h for h in f.hypotheses(sl, st, demos) if all(E._same(E._apply(f, h, a), b) for a, b in demos)]
        assert hs and all(E._same(E._apply(f, h, q), t) for h in hs), fam


def test_leak_exclusions_respected():
    F.FAMILIES["geom"].EXCLUDE.add("dmirror"); F.FAMILIES["objwise"].EXCLUDE.add(("recolor", 1))
    try:
        rng = np.random.default_rng(0)
        assert all(F.FAMILIES["geom"].sample_slots(rng, "base")["e"] != "dmirror" for _ in range(300))
        assert all(F.FAMILIES["objwise"].sample_slots(rng, "base") != {"op": "recolor", "c": 1} for _ in range(300))
    finally:
        F.FAMILIES["geom"].EXCLUDE.discard("dmirror"); F.FAMILIES["objwise"].EXCLUDE.discard(("recolor", 1))


def test_partitions_respect_holdout_rule():
    base = {fam for (fam, st), p in F.PARTITION.items() if p == "base"}
    for (fam, st), p in F.PARTITION.items():
        if p in ("lifetime", "test_only", "metatrain", "devval"):
            for pre in F.FAMILIES[fam].prereq:
                assert pre in base, (fam, pre)


def test_loader_guards():
    with pytest.raises(PermissionError):
        B.load_training_targets("lifetime")
    if (B.DATA / "sealed" / "test.jsonl.gz").exists() and not (B.DATA / "sealed" / "UNSEALED").exists():
        with pytest.raises(PermissionError):
            B.load_visible("test")
