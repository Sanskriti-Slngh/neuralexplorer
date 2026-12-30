"""ARC-Mini v3, Gate 1: dataset integrity and leakage (approved 20 CPU-min for ARC implementation + profiling; this gate charges
runs_arc/cpu_ledger.json, cap 1,200 CPU-s). Stops for review after the gate.

Stages:  leak        leakage audit vs the 12 Stage-2 ARC-AGI-1 tasks (solver code only; no ARC data) -> exclusions
         build       generate the dataset with the exclusions applied (data/arcmini_v3; visible / privileged / sealed)
         integrity   Gate-1 checks (schema, determinism, duplicates, held-out separation, demonstration necessity,
                     trivial heuristics, coverage, sealing) + ARC-AGI-2 tag-level overlap (no ARC-AGI-2 code or data read)
         postleak    re-run the 12 solvers on the built dataset (exclusions applied)
         tests       pytest tests/test_arcmini.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_arcmini import build as B, families as F, leak_audit as LA  # noqa: E402
from srsi_arcmini.episodes import make_episode  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs_arc"
LEDGER, CAP = OUT / "cpu_ledger.json", 1200.0
EXCLUDE_AT = 0.5                     # preregistered (TASK9B_DESIGN.md section 5): >= 50 % agreement / solve rate -> exclude or redesign
FLAG_AT = 0.2
ARC2_TAGS = {"move", "ray", "fill_region", "periodic", "frame", "sort", "crop", "compose"}    # from srsi_data/selection_v2.py (tags only)


def stage_leak():
    solvers, mod = LA.load_solvers()
    eps = {}
    for (fam, st) in F.PARTITION:
        eps[(fam, st)] = [r for r in (make_episode(fam, st, ("leakprobe", i)) for i in range(30)) if r]
    a = LA.test_a_episodes(solvers, eps)
    rp = LA.random_probes(60); b, b_slot = LA.agreement(solvers, {t: rp for t in solvers}, draws=4)
    sp = LA.structural_probes(solvers); c, c_slot = LA.agreement(solvers, sp, draws=6)
    d = LA.code_overlap(mod)
    excl = {"geom": sorted({k.split("|")[2] for k, v in c_slot.items() if k.startswith("geom|") and v >= EXCLUDE_AT}),
            "boolean": sorted({k.split("|")[2] for k, v in c_slot.items() if k.startswith("boolean|") and v >= EXCLUDE_AT})}
    res = {"tasks": LA.TASKS, "a_episode_solve_rate": a, "b_random_probe_agreement": b, "c_structural_probe_agreement": c,
           "c_by_slot": c_slot, "d_code_overlap": d, "structural_probe_counts": {t: len(v) for t, v in sp.items()},
           "flags": {"a": {k: v for k, v in a.items() if v > 0}, "b": {k: v for k, v in b.items() if v >= FLAG_AT},
                     "c": {k: v for k, v in c.items() if v >= FLAG_AT}, "c_slot": {k: v for k, v in c_slot.items() if v >= FLAG_AT}},
           "excluded_slots_raw": excl}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "leak_audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["flags"], indent=1, default=str)[:3000]); print("probe counts", res["structural_probe_counts"])


KEYS = {"geom": lambda sl: sl["e"], "boolean": lambda sl: (sl["op"], sl["oc"]), "objwise": lambda sl: (sl["op"], sl["c"])}


def apply_exclusions():
    """Preregistered rule: a (family, slot) whose solver agreement on structural probes, or whose episode solve rate, is >= 0.5
    is excluded from sampling (identifiability hypotheses unchanged). Families without a slot-exclusion hook must be redesigned."""
    import ast
    L = json.loads((OUT / "leak_audit.json").read_text()); ex = {}
    for k, v in L["c_by_slot"].items():
        fam, task, slot = k.split("|", 2)
        if v < EXCLUDE_AT:
            continue
        if fam not in KEYS:
            ex.setdefault("redesign_required", set()).add(k); continue
        key = KEYS[fam](ast.literal_eval(slot)); F.FAMILIES[fam].EXCLUDE.add(key); ex.setdefault(fam, set()).add((key, task))
    for k, v in L["a_episode_solve_rate"].items():
        fam = k.split("|")[0]
        if v >= EXCLUDE_AT:
            ex.setdefault("redesign_required", set()).add(k)
    return {k: sorted(map(str, v)) for k, v in ex.items()}


def stage_build():
    ex = apply_exclusions()
    m = B.build(ex); print(json.dumps({k: v["episodes"] for k, v in m["counts"].items()}), "exclusions", ex)


def stage_integrity():
    apply_exclusions()
    m = json.loads((B.DATA / "manifest.json").read_text()); rep = B.integrity(m)
    tags = {t for f in F.FAMILIES.values() for t in f.tags}
    rep["arc_agi_2_tag_overlap"] = {"shared_tags": sorted(tags & ARC2_TAGS), "note": "tag level only; no ARC-AGI-2 generator code or data was read"}
    (OUT / "gate1_integrity.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep["checks"], indent=1)); print("counts", rep["counts"])


def stage_postleak():
    """Re-run the 12 solvers on the BUILT dataset (after exclusions): up to 60 episodes per (family, struct, partition)."""
    import gzip
    solvers, _ = LA.load_solvers(); m = json.loads((B.DATA / "manifest.json").read_text()); eps = {}
    for part in m["counts"]:
        sub = "sealed" if part in B.SEALED else "visible"
        vis, priv = B.read_jsonl_gz(B.DATA / sub / f"{part}.jsonl.gz"), B.read_jsonl_gz(B.DATA / "privileged" / f"{part}.jsonl.gz")
        for v, p in zip(vis, priv):
            k = (f"{p['family']}@{part}", p["struct"])
            if len(eps.setdefault(k, [])) < 60:
                eps[k].append((v, p))
    a = LA.test_a_episodes(solvers, eps)
    res = {"solve_rate": a, "max": max(a.values()), "nonzero": {k: v for k, v in a.items() if v > 0}, "episodes_per_cell": 60}
    (OUT / "leak_postbuild.json").write_text(json.dumps(res, indent=1)); print("max", res["max"], "nonzero", res["nonzero"])


def stage_tests():
    import pytest
    rc = pytest.main(["-q", str(ROOT / "tests" / "test_arcmini.py"), "-p", "no:cacheprovider"])
    (OUT / "tests.txt").write_text(f"pytest return code {rc}\n")
    if rc:
        raise SystemExit(rc)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    st = sys.argv[1]
    with CPUBudget(LEDGER, CAP, f"arc_gate1:{st}"):
        {"leak": stage_leak, "build": stage_build, "integrity": stage_integrity, "postleak": stage_postleak, "tests": stage_tests}[st]()
