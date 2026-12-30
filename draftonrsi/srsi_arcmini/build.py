"""ARC-Mini v3 dataset build, storage, loader guards and Gate-1 integrity checks (TASK9B_DESIGN.md revision 2 sections 4, 5, 7)."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from srsi_arcmini import families as F
from srsi_arcmini.episodes import VISIBLE_KEYS, _apply, _same, content_hash, make_episode

DATASET_VERSION = "srsi-arcmini-v3"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "arcmini_v3"
SIZES = {"base": 1000, "base_val": 60, "metatrain": 1000, "devval": 400, "lifetime": 400, "test": 150, "test_only": 300}
TRAINABLE = {"base", "base_val", "metatrain"}                 # targets readable by trainers; lifetime / devval through the evaluator
SEALED = {"test"}


def plan():
    """[(partition, family, struct, n)] -- test (sealed) holds fresh draws of every lifetime structure plus the test-only family."""
    out = []
    for (fam, st), part in F.PARTITION.items():
        if part == "base":
            out += [("base", fam, st, SIZES["base"]), ("base_val", fam, st, SIZES["base_val"])]
        elif part == "lifetime":
            out += [("lifetime", fam, st, SIZES["lifetime"]), ("test", fam, st, SIZES["test"])]
        elif part == "test_only":
            out += [("test", fam, st, SIZES["test_only"])]
        else:
            out += [(part, fam, st, SIZES[part])]
    return out


def write_jsonl_gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:    # byte-reproducible
        f.write(data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def build(exclusions):
    parts = {}
    for part, fam, st, n in plan():
        for i in range(n):
            r = make_episode(fam, st, (part, i))
            if r is None:
                continue
            parts.setdefault(part, []).append(r)
    manifest = {"dataset_version": DATASET_VERSION, "exclusions": exclusions, "files": {}, "counts": {}}
    for part, rows in parts.items():
        vis = [v for v, _ in rows]; priv = [p for _, p in rows]
        sub = "sealed" if part in SEALED else "visible"
        manifest["files"][f"{sub}/{part}.jsonl.gz"] = write_jsonl_gz(DATA / sub / f"{part}.jsonl.gz", vis)
        manifest["files"][f"privileged/{part}.jsonl.gz"] = write_jsonl_gz(DATA / "privileged" / f"{part}.jsonl.gz", priv)
        manifest["counts"][part] = {"episodes": len(rows), "by_family_struct": dict(Counter(f"{p['family']}|{p['struct']}" for p in priv))}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------------------------------------------------------- loader guards (used by later stages)
def load_visible(part):
    if part in SEALED and not (DATA / "sealed" / "UNSEALED").exists():
        raise PermissionError(f"partition {part} is sealed")
    return read_jsonl_gz(DATA / ("sealed" if part in SEALED else "visible") / f"{part}.jsonl.gz")


def load_training_targets(part):
    if part not in TRAINABLE:
        raise PermissionError(f"targets of {part} are not readable by a trainer (evaluator only)")
    return {p["uid"]: p["target"] for p in read_jsonl_gz(DATA / "privileged" / f"{part}.jsonl.gz")}


# ---------------------------------------------------------------- Gate-1 integrity checks
RULE_HELDOUT = {"seq2", "objwise2", "sym_complete", "cond_recolor", "select_pred"}
# held-out ARGUMENT structures: the same hidden program with an argument value never seen in base (larger k / distance, or for
# exemplar a transform never shown by a base exemplar). Checked by disjointness of the argument's values, not by base rules.
EXTRAP = {"repeat_k": "k", "gravity": "max_fall", "propagate": "ray_len"}
ARG_HELDOUT = {"repeat_k": ("repeat_k", "meta", "k"), "gravity": ("gravity", "meta", "max_fall"),
               "propagate": ("propagate_short", "meta", "ray_len"), "exemplar": ("exemplar", "slots", "t"),
               "periodic": ("periodic", "meta", "period_max")}


def base_rule_hypotheses(fam_name, demos):
    fam = F.FAMILIES[fam_name]; base = fam.structs["base"]
    if fam_name in ("seq2", "objwise2"):
        return fam.hypotheses(None, "base", demos)
    if fam_name == "sym_complete":
        return [{"sym": x} for x in base["syms"]]
    if fam_name in ("cond_recolor",):
        return [h for h in fam.hypotheses(None, "base", demos) if h["p"] in base["preds"]]
    if fam_name == "select_pred":
        return [{"p": x} for x in base["preds"]]
    if fam_name == "exemplar":
        return [{"t": t, "side": sd, "fmt": f} for t in base["ts"] for sd in ("l2r", "r2l") for f in ("crop", "inplace")]
    return []
def heuristics(vis, target):
    q = np.array(vis["query"]); demos = [(np.array(a), np.array(b)) for a, b in vis["demos"]]; t = np.array(target); out = {}
    out["copy_input"] = _same(q, t)
    vals, cnt = np.unique(np.concatenate([b.reshape(-1) for _, b in demos]), return_counts=True)
    out["mode_colour_fill_query_shape"] = _same(np.full(q.shape, vals[cnt.argmax()]), t)
    out["last_demo_output"] = _same(demos[-1][1], t)
    if all(a.shape == b.shape for a, b in demos) and q.shape:
        cmap = {}
        ok = True
        for a, b in demos:
            for x, y in zip(a.reshape(-1), b.reshape(-1)):
                if cmap.setdefault(int(x), int(y)) != int(y):
                    ok = False
        out["colour_map_heuristic"] = ok and _same(np.vectorize(lambda x: cmap.get(int(x), int(x)))(q) if q.size else q, t)
    else:
        out["colour_map_heuristic"] = False
    shapes = Counter(b.shape for _, b in demos); out["most_common_demo_output"] = _same(demos[[b.shape for _, b in demos].index(shapes.most_common(1)[0][0])][1], t)
    return out


def integrity(manifest):
    rep = {"checks": {}}
    allv, allp = {}, {}
    for part in manifest["counts"]:
        sub = "sealed" if part in SEALED else "visible"
        allv[part] = read_jsonl_gz(DATA / sub / f"{part}.jsonl.gz"); allp[part] = read_jsonl_gz(DATA / "privileged" / f"{part}.jsonl.gz")
    # 1 schema: visible records carry only grids
    rep["checks"]["visible_schema_only_grids"] = all(set(v) == VISIBLE_KEYS for rows in allv.values() for v in rows)
    # 2 determinism: regenerate the first 3 episodes of every (partition, family, struct)
    regen_ok = True
    for part, fam, st, n in plan():
        rows = [(v, p) for v, p in zip(allv.get(part, []), allp.get(part, [])) if p["family"] == fam and p["struct"] == st][:3]
        for i in range(n):
            if not rows:
                break
            r = make_episode(fam, st, (part, i))
            if r is None:
                continue
            v, p = rows.pop(0)
            regen_ok &= content_hash(r[0]) == content_hash(v)
    rep["checks"]["deterministic_regeneration"] = bool(regen_ok)
    # 3 duplicates within and across partitions
    hs = Counter(content_hash(v) for rows in allv.values() for v in rows)
    rep["checks"]["no_duplicate_episodes"] = max(hs.values()) == 1; rep["duplicate_count"] = sum(c - 1 for c in hs.values() if c > 1)
    # 4a rule-held-out structures: no BASE-structure rule of the same family reproduces the episode (behavioural separation)
    leak = {}
    for part in ("lifetime", "test"):
        for v, p in zip(allv.get(part, []), allp.get(part, [])):
            if p["struct"] != "heldout" or p["family"] not in RULE_HELDOUT:
                continue
            fam = F.FAMILIES[p["family"]]
            demos = [(np.array(a, np.int8), np.array(b, np.int8)) for a, b in v["demos"]]; q = np.array(v["query"], np.int8); t = np.array(p["target"], np.int8)
            hit = any(all(_same(_apply(fam, h, a), b) for a, b in demos) and _same(_apply(fam, h, q), t) for h in base_rule_hypotheses(p["family"], demos))
            leak.setdefault(f"{p['family']}|{part}", []).append(hit)
    rep["heldout_solvable_by_base_rule_rate"] = {k: float(np.mean(x)) for k, x in leak.items()}
    rep["checks"]["heldout_rules_behaviourally_separated"] = all(r <= 0.05 for r in rep["heldout_solvable_by_base_rule_rate"].values())
    # 4b parameter-extrapolation structures (same rule, larger k / distance / period): report the parameter ranges per partition
    ext = {}
    for part in ("base", "lifetime", "test"):
        for p in allp.get(part, []):
            if p["family"] in EXTRAP and p["meta"]:
                k = EXTRAP[p["family"]]; ext.setdefault(f"{p['family']}|{p['struct']}|{part}", []).append(p["meta"].get(k))
    rep["extrapolation_parameter_ranges"] = {k: [min(x), max(x), float(np.mean(x))] for k, x in ext.items() if all(y is not None for y in x)}
    # 4c held-out argument values are disjoint from the values the base partition shows for the same program
    def arg(p, where, key):
        return (json.loads(p["slots"]) if where == "slots" else p["meta"]).get(key)
    disj = {}
    for fam, (base_fam, where, key) in ARG_HELDOUT.items():
        bv = {arg(p, where, key) for p in allp["base"] + allp.get("base_val", []) if p["family"] == base_fam}
        if fam == "periodic":                                  # every row's minimal period, not just the largest
            bv |= {p["meta"]["period_min"] for p in allp["base"] + allp.get("base_val", []) if p["family"] == base_fam}
        hv = {arg(p, where, key) for part in ("lifetime", "test") for p in allp.get(part, []) if p["family"] == fam and p["struct"] == "heldout"}
        if fam == "periodic":
            hv |= {p["meta"]["period_min"] for part in ("lifetime", "test") for p in allp.get(part, []) if p["family"] == fam and p["struct"] == "heldout"}
        disj[fam] = {"base_values": sorted(map(str, bv)), "heldout_values": sorted(map(str, hv)), "overlap": sorted(map(str, bv & hv))}
    rep["heldout_argument_values"] = disj
    rep["checks"]["heldout_arguments_disjoint_from_base"] = all(not d["overlap"] and d["heldout_values"] for d in disj.values())
    # 5 demonstration necessity per family
    nec = {}
    for part, rows in allp.items():
        for p in rows:
            nec.setdefault(f"{p['family']}|{p['struct']}", []).append(p["demos_needed"])
    rep["demos_needed_rate"] = {k: float(np.mean(x)) for k, x in nec.items()}
    rep["checks"]["demos_needed_ge_0.9_every_family"] = all(r >= 0.9 for r in rep["demos_needed_rate"].values())
    # 6 trivial heuristics on lifetime / test (<= 0.2 exact per family x struct)
    hs_ = {}
    for part in ("lifetime", "test", "devval"):
        for v, p in zip(allv.get(part, []), allp.get(part, [])):
            for name, ok in heuristics(v, p["target"]).items():
                hs_.setdefault(f"{p['family']}|{p['struct']}|{part}", {}).setdefault(name, []).append(ok)
    rep["heuristics_exact_rate"] = {k: {n: float(np.mean(x)) for n, x in d.items()} for k, d in hs_.items()}
    rep["checks"]["trivial_heuristics_le_0.2"] = all(r <= 0.2 for d in rep["heuristics_exact_rate"].values() for r in d.values())
    # 7 coverage: base family x query size band
    cov = {}
    for p, v in zip(allp["base"], allv["base"]):
        side = max(np.array(v["query"]).shape); band = "1-4" if side <= 4 else ("5-7" if side <= 7 else "8-10")
        cov.setdefault(p["family"], Counter())[band] += 1
    rep["coverage_base_family_by_size_band"] = {k: dict(c) for k, c in cov.items()}
    # 8 identifiability re-check on a sample (must hold by construction)
    rep["checks"]["sealed_partition_separate"] = (DATA / "sealed" / "test.jsonl.gz").exists() and not (DATA / "visible" / "test.jsonl.gz").exists()
    rep["counts"] = {k: v["episodes"] for k, v in manifest["counts"].items()}
    return rep
