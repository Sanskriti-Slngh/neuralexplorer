"""Build dataset srsi-arctgi-v1 from the pinned ARC-TGI checkout. CPU only; no models.

    .venv/bin/python -m srsi_data.prepare --version v2 [--scale 1.0] [--out data/arctgi_v2]
    (--version v1 rebuilds the Task 1 dataset bit-for-bit in content.)

Layout under --out:
  public/<split>.npz          model-visible: demos (in/out) + query inputs, ragged grids
  targets/<split>.npz         query targets for non-sealed splits
  sealed/transfer_targets.npz query targets of the final transfer split (sealed)
  sealed/transfer_seeds.json  seeds that regenerate the transfer split (sealed)
  privileged/<split>.jsonl    research-only metadata (generator, family, seed, taskvars,
                              rule text id, difficulty features); never model-visible
  streams.json                lifetime streams (blocked / interleaved, matched exposure)
  manifest.json               generators, families, counts, seeds, rejection stats, hashes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

from srsi_data import config
from srsi_data import tgi

ROOT = Path(__file__).resolve().parent.parent
MAXD, MAXQ = 6, 3  # upstream maxima (scan: 2-6 train pairs, 1-3 test pairs)


# ---------------------------------------------------------------- helpers
def grid_hash(g: np.ndarray) -> str:
    return hashlib.sha1(np.array(g.shape, np.int16).tobytes() + g.tobytes()).hexdigest()


def pair_hash(a, b) -> str:
    return hashlib.sha1((grid_hash(a) + grid_hash(b)).encode()).hexdigest()


def episode_hash(train, test) -> str:
    return hashlib.sha1("".join(pair_hash(a, b) for a, b in train + test).encode()).hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def n_objects(g: np.ndarray) -> int:
    """8-connected single-colour components of non-background cells (background = mode)."""
    vals, counts = np.unique(g, return_counts=True)
    bg = vals[np.argmax(counts)]
    tot = 0
    for v in vals:
        if v == bg:
            continue
        _, k = ndimage.label(g == v, structure=np.ones((3, 3), int))
        tot += k
    return int(tot)


def difficulty_features(train, test) -> dict:
    vis = [g for p in train for g in p] + [q for q, _ in test]
    changes = [float(np.mean(a != b)) if a.shape == b.shape else 1.0 for a, b in train]
    return {
        "max_side": int(max(max(g.shape) for p in train + test for g in p)),
        "visible_cells": int(sum(g.size for g in vis)),
        "query_cells": int(sum(q.size for q, _ in test)),
        "target_cells": int(sum(t.size for _, t in test)),
        "n_demo": len(train), "n_query": len(test),
        "n_colors_visible": int(len(np.unique(np.concatenate([g.ravel() for g in vis])))),
        "n_objects_query": int(np.mean([n_objects(q) for q, _ in test])),
        "demo_change_frac": float(np.mean(changes)),
        "shape_change": bool(any(a.shape != b.shape for a, b in train + test)),
    }


# ---------------------------------------------------------------- per-generator worker
def build_generator(job):
    """Generate `want` accepted episodes (plus a small surplus for cross-split dedupe).
    Optional job fields: [5] CPU-second cap (None = none), [6] seed namespace."""
    role, cat, gen_id, want, max_side = job[:5]
    cpu_cap = job[5] if len(job) > 5 else None
    seed_ns = job[6] if len(job) > 6 else "srsi-arctgi-v1"
    surplus = want + max(10, want // 20)
    max_attempts = 200 * surplus if cat == "ARC-Mini" else 5 * surplus
    out, rej, seen, seen_pairs, seen_qpairs = [], Counter(), set(), set(), set()
    t0 = time.process_time()
    a = 0
    while len(out) < surplus and a < max_attempts and (cpu_cap is None or time.process_time() - t0 < cpu_cap):
        seed = tgi.derive_seed(seed_ns, gen_id, a)
        attempt = a
        a += 1
        try:
            taskvars, train, test = tgi.generate_raw(gen_id, seed, timeout=5.0)
        except tgi.GenTimeout:
            rej["timeout"] += 1; continue
        except Exception:
            rej["exception"] += 1; continue
        grids = [g for p in train + test for g in p]
        if not train or not test or len(train) > MAXD or len(test) > MAXQ:
            rej["pair_count"] += 1; continue
        if any(g.size == 0 or g.min() < 0 or g.max() > 9 for g in grids):
            rej["invalid_values_or_empty"] += 1; continue
        if max(max(g.shape) for g in grids) > max_side:
            rej["too_large"] += 1; continue
        if all(x.shape == y.shape and np.array_equal(x, y) for x, y in train + test):
            rej["identity_episode"] += 1; continue
        if any(q.shape == t.shape and np.array_equal(q, t) for q, t in test):
            rej["query_target_equals_input"] += 1; continue
        demo_in = {grid_hash(x) for x, _ in train}
        if any(grid_hash(q) in demo_in for q, _ in test):
            rej["query_input_in_demos"] += 1; continue
        eh = episode_hash(train, test)
        if eh in seen:
            rej["duplicate_within_generator"] += 1; continue
        # instance-memorisation guard: no episode's query pair may occur as any pair (demo
        # or query) of another episode of the same generator, in either direction
        qph = [pair_hash(x, y) for x, y in test]
        dph = [pair_hash(x, y) for x, y in train]
        if any(h in seen_pairs for h in qph) or any(h in seen_qpairs for h in dph + qph):
            rej["query_pair_reused_within_generator"] += 1; continue
        seen.add(eh); seen_pairs.update(dph + qph); seen_qpairs.update(qph)
        out.append({"seed": seed, "attempt": attempt, "taskvars": jsonable(taskvars),
                    "train": train, "test": test, "ep_hash": eh,
                    "pair_hashes": [pair_hash(x, y) for x, y in train + test],
                    "query_pair_hashes": [pair_hash(x, y) for x, y in test],
                    "features": difficulty_features(train, test)})
    capped = bool(cpu_cap is not None and len(out) < surplus and a < max_attempts)
    return {"role": role, "gen_id": gen_id, "episodes": out, "attempts": a,
            "rejections": dict(rej), "cpu_s": time.process_time() - t0, "cpu_cap_hit": capped}


# ---------------------------------------------------------------- storage
class Ragged:
    def __init__(self):
        self.flat, self.shapes, self.offsets, self.n = [], [], [], 0

    def add(self, g):
        self.offsets.append(self.n); self.shapes.append(g.shape)
        self.flat.append(g.ravel()); self.n += g.size
        return len(self.shapes) - 1

    def arrays(self):
        return {"grids": np.concatenate(self.flat).astype(np.int8) if self.flat else np.zeros(0, np.int8),
                "shapes": np.array(self.shapes, np.int16).reshape(-1, 2),
                "offsets": np.array(self.offsets, np.int64)}


def uid_for(C, split, gen_id, attempt):
    return "e" + hashlib.sha256(f"{C.UID_NAMESPACE}|{split}|{gen_id}|{attempt}".encode()).hexdigest()[:12]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assign_partitions(C, split, n_per_gen, eps):
    """Deterministic within-generator partition by acceptance order."""
    if split in C.PRETRAIN_SPLITS:
        parts = [name for name, k in C.PRETRAIN_PARTS for _ in range(round(k * n_per_gen / 1000))]
        parts = (parts + ["train"] * n_per_gen)[:n_per_gen]
        return [(p, None) for p in parts][:len(eps)]
    L = C.N_LIFETIMES[split]
    per = max(1, n_per_gen // L)
    keys = list(C.LIFETIME_SHAPE)
    tot = sum(C.LIFETIME_SHAPE.values())
    counts = [round(per * C.LIFETIME_SHAPE[k] / tot) for k in keys[:-1]]
    counts.append(per - sum(counts))
    bounds = np.cumsum(counts)
    out = []
    for i in range(len(eps)):
        l, r = divmod(i, per)
        out.append((keys[int(np.searchsorted(bounds, r, side="right"))], min(l, L - 1)))
    return out


def tag_of(tags):
    return tags if isinstance(tags, str) else ", ".join(tags)


def size_bin(C, side):
    for lo, hi in C.SIZE_BINS:
        if lo <= side <= hi:
            return f"{lo}-{hi}"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2", help="v1 | v2")
    ap.add_argument("--scale", type=float, default=1.0, help="proportional episode-count scale")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    C = config.load(args.version)
    is_v1 = C.DATASET_VERSION == "srsi-arctgi-v1"
    out = Path(args.out or ROOT / "data" / ("arctgi_v1" if is_v1 else "arctgi_v2"))
    for sub in ("public", "targets", "sealed", "privileged"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    t_wall = time.time()
    jobs, n_per = [], {}
    for split in C.GEN_ORDER:
        cat, n, gens = C.SPLITS[split]
        n_per[split] = max(1, int(round(n * args.scale)))
        for g, _ in gens:
            jobs.append((split, cat, g, n_per[split], C.MAX_SIDE[cat], C.GEN_CPU_CAP_S, C.SEED_NAMESPACE))
    with ProcessPoolExecutor(args.workers) as ex:  # raises on a dead worker instead of hanging
        results = list(ex.map(build_generator, jobs))
    by_gen = {(r["role"], r["gen_id"]): r for r in results}
    gen_cpu = sum(r["cpu_s"] for r in results)

    v1_uids = {}
    if not is_v1:  # provenance: same generator + attempt => same episode as in v1
        for pth in (ROOT / "data" / "arctgi_v1" / "privileged").glob("*.jsonl"):
            for line in open(pth):
                r = json.loads(line)
                v1_uids[(r["gen_id"], r["attempt"])] = r["uid"]

    # cross-split dedupe in GEN_ORDER (sealed/eval first)
    seen_pairs_by_split: dict[str, set] = {}
    seen_eps: set = set()
    manifest = {"dataset": C.DATASET_VERSION, "upstream": {"repo": tgi.REPO_URL, "commit": tgi.PINNED_COMMIT},
                "seed_rule": "seed = derive_seed(MASTER_SEED, gen_id, attempt) = sha256('|'.join(...))[:4] LE & 0x7fffffff; "
                             "random.seed(seed); np.random.seed(seed); generator.create_grids()",
                "master_seed": C.MASTER_SEED, "max_side": C.MAX_SIDE, "scale": args.scale,
                "splits": {}, "file_sha256": {}}
    if not is_v1:
        manifest["seed_rule"] = manifest["seed_rule"].replace("MASTER_SEED", "SEED_NAMESPACE")
        manifest["seed_namespace"] = C.SEED_NAMESPACE
        manifest["gen_cpu_cap_s"] = C.GEN_CPU_CAP_S
    priv_rows = {}
    for split in C.GEN_ORDER:
        cat, _, gens = C.SPLITS[split]
        want = n_per[split]
        prior = set().union(*seen_pairs_by_split.values()) if seen_pairs_by_split else set()
        split_pairs = set()
        pub, tgt = Ragged(), Ragged()
        rows = {"uid": [], "partition": [], "lifetime": [], "n_demo": [], "n_query": [],
                "demo_in": [], "demo_out": [], "query_in": [], "query_out": []}
        priv, split_info = [], {"category": cat, "per_generator": want, "generators": []}
        sealed_seeds = {}
        for g, tags in gens:
            r = by_gen[(split, g)]
            kept, xrej = [], Counter()
            for e in r["episodes"]:
                if len(kept) >= want:
                    break
                if e["ep_hash"] in seen_eps:
                    xrej["duplicate_cross_split_episode"] += 1; continue
                if any(h in prior for h in e["pair_hashes"]):
                    xrej["pair_seen_in_earlier_split"] += 1; continue
                kept.append(e); seen_eps.add(e["ep_hash"]); split_pairs.update(e["pair_hashes"])
            parts = assign_partitions(C, split, want, kept)
            seeds = []
            for e, (part, life) in zip(kept, parts):
                uid = uid_for(C, split, g, e["attempt"])
                rows["uid"].append(uid); rows["partition"].append(part)
                rows["lifetime"].append(-1 if life is None else life)
                rows["n_demo"].append(len(e["train"])); rows["n_query"].append(len(e["test"]))
                di = [pub.add(a) for a, _ in e["train"]]; do = [pub.add(b) for _, b in e["train"]]
                qi = [pub.add(q) for q, _ in e["test"]]; qo = [tgt.add(t) for _, t in e["test"]]
                rows["demo_in"].append(di + [-1] * (MAXD - len(di)))
                rows["demo_out"].append(do + [-1] * (MAXD - len(do)))
                rows["query_in"].append(qi + [-1] * (MAXQ - len(qi)))
                rows["query_out"].append(qo + [-1] * (MAXQ - len(qo)))
                seeds.append(e["seed"])
                row = {"uid": uid, "split": split, "partition": part, "lifetime": life,
                       "category": cat, "gen_id": g, "family": tgi.family_of(g), "primitive_tag": tag_of(tags),
                       "seed": e["seed"], "attempt": e["attempt"], "taskvars": e["taskvars"],
                       "difficulty": e["features"]}
                if not is_v1:
                    vis = max(max(x.shape) for p in e["train"] for x in p)
                    vis = max(vis, max(max(q.shape) for q, _ in e["test"]))
                    row["difficulty"] = {**e["features"], "visible_max_side": int(vis)}
                    row["primitive_tags"] = list(tags)
                    row["v1_uid"] = v1_uids.get((g, e["attempt"]))
                priv.append(row)
            info = {"gen_id": g, "family": tgi.family_of(g), "primitive_tag": tag_of(tags), "n": len(kept),
                    "shortfall": want - len(kept), "attempts": r["attempts"],
                    "rejections": {**r["rejections"], **dict(xrej)}, "gen_cpu_s": round(r["cpu_s"], 2)}
            if not is_v1:
                info["cpu_cap_hit"] = r["cpu_cap_hit"]
                info["episodes_identical_to_v1"] = sum(v1_uids.get((g, e["attempt"])) is not None for e in kept)
            if split in C.SEALED_SPLITS:
                sealed_seeds[g] = seeds
            else:
                info["seeds"] = seeds
            split_info["generators"].append(info)
        seen_pairs_by_split[split] = split_pairs

        # per-generator size tertiles (difficulty bins within category)
        for g, _ in gens:
            sub = [p for p in priv if p["gen_id"] == g]
            v = np.array([p["difficulty"]["visible_cells"] for p in sub])
            if len(v):
                q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
                for p in sub:
                    x = p["difficulty"]["visible_cells"]
                    p["difficulty"]["size_tertile_in_gen"] = int(x > q1) + int(x > q2)

        # shuffle episode order in the public file (no generator blocks)
        perm = np.random.RandomState(tgi.derive_seed(C.UID_NAMESPACE, "order", split)).permutation(len(rows["uid"]))
        pa, ta = pub.arrays(), tgt.arrays()
        public = {"uid": np.array(rows["uid"])[perm], "partition": np.array(rows["partition"])[perm],
                  "lifetime": np.array(rows["lifetime"], np.int16)[perm],
                  "n_demo": np.array(rows["n_demo"], np.int8)[perm], "n_query": np.array(rows["n_query"], np.int8)[perm],
                  "demo_in": np.array(rows["demo_in"], np.int32)[perm], "demo_out": np.array(rows["demo_out"], np.int32)[perm],
                  "query_in": np.array(rows["query_in"], np.int32)[perm], **pa}
        targets = {"uid": public["uid"], "query_out": np.array(rows["query_out"], np.int32)[perm], **ta}
        np.savez_compressed(out / "public" / f"{split}.npz", **public)
        tpath = out / ("sealed" if split in C.SEALED_SPLITS else "targets") / (
            f"{split}_targets.npz" if split in C.SEALED_SPLITS else f"{split}.npz")
        np.savez_compressed(tpath, **targets)
        if sealed_seeds:
            (out / "sealed" / f"{split}_seeds.json").write_text(json.dumps(sealed_seeds))
        with open(out / "privileged" / f"{split}.jsonl", "w") as f:
            for p in priv:
                f.write(json.dumps(p) + "\n")
        split_info["n_episodes"] = len(rows["uid"])
        split_info["partitions"] = dict(Counter(rows["partition"]))
        manifest["splits"][split] = split_info
        priv_rows[split] = priv

    streams = build_streams(C, priv_rows)
    (out / "streams.json").write_text(json.dumps(streams, indent=1))
    if not is_v1:
        (out / "eval_subsets.json").write_text(json.dumps(eval_subsets(C, priv_rows), indent=1))
    manifest["streams"] = {k: len(v) for k, v in streams["lifetimes"].items()}
    manifest["totals"] = {"episodes": sum(s["n_episodes"] for s in manifest["splits"].values()),
                          "target": int(sum(round(n * args.scale) * len(g) for _, n, g in C.SPLITS.values()))}
    manifest["compute"] = {"generation_cpu_s": round(gen_cpu, 1), "wall_s": round(time.time() - t_wall, 1)}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            manifest["file_sha256"][str(p.relative_to(out))] = sha256_file(p)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"totals": manifest["totals"], "compute": manifest["compute"],
                      "shortfalls": {s: {g["gen_id"]: g["shortfall"] for g in v["generators"] if g["shortfall"]}
                                     for s, v in manifest["splits"].items()}}, indent=1))


def build_streams(C, priv_rows):
    """Lifetime streams with matched exposure.

    Each lifetime = prefix (familiar: held-back pretraining-family episodes) ->
    adaptation (unfamiliar held-out families; targets revealed only after each prediction)
    -> evaluation (fresh instances of the same families; no feedback).
    'blocked' and 'interleaved' contain exactly the same episodes; they differ only in how
    generator families are interleaved in the adaptation segment (within-family order kept).
    """
    pool = [p["uid"] for s in C.PRETRAIN_SPLITS for p in priv_rows[s] if p["partition"] == "lifetime_prefix"]
    pool.sort()
    protocol = getattr(C, "STREAM_PROTOCOL", None) or build_streams.__doc__.strip()
    after = [k for k in C.LIFETIME_SHAPE if k != "adapt"]  # v1: ["eval"]; v2: ["update_val", "eval"]
    out = {"protocol": protocol, "lifetimes": {}}
    for split in C.LIFETIME_SPLITS:
        L = C.N_LIFETIMES[split]
        lives = []
        for l in range(L):
            rng = random.Random(tgi.derive_seed(C.UID_NAMESPACE, "stream", split, l))
            prefix = rng.sample(pool, min(C.PREFIX_PER_LIFETIME, len(pool)))
            rows = [p for p in priv_rows[split] if p["lifetime"] == l]
            gens = sorted({p["gen_id"] for p in rows})
            rng.shuffle(gens)
            per_gen = {g: [p["uid"] for p in rows if p["gen_id"] == g and p["partition"] == "adapt"] for g in gens}
            blocked = [u for g in gens for u in per_gen[g]]
            # interleave: random merge preserving each family's internal order
            labels = [g for g in gens for _ in per_gen[g]]
            rng.shuffle(labels)
            it = {g: iter(per_gen[g]) for g in gens}
            interleaved = [next(it[g]) for g in labels]
            life = {"lifetime": l, "prefix": prefix, "adapt": {"blocked": blocked, "interleaved": interleaved}}
            for part in after:
                seg = [p["uid"] for p in rows if p["partition"] == part]
                rng.shuffle(seg)
                life[part] = seg
            life["n_families"] = len(gens)
            lives.append(life)
        out["lifetimes"][split] = lives
    return out


CURRICULUM_V2 = ["base", "metatrain", "devval", "rsi", "inter_transfer", "final_transfer"]


def eval_subsets(C, priv_rows):
    """v2: matched-grid-size evaluation subsets and near/far transfer classes (uids only)."""
    ev = [p for s in CURRICULUM_V2 for p in priv_rows[s] if p["partition"] in C.EVAL_PARTITIONS]
    by = defaultdict(lambda: defaultdict(list))  # bin -> category -> uids
    fam_bin = defaultdict(lambda: defaultdict(list))  # family -> bin -> uids
    split_bin_fam = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for p in ev:
        b = size_bin(C, p["difficulty"]["visible_max_side"])
        by[b][p["category"]].append(p["uid"])
        fam_bin[p["family"]][b].append(p["uid"])
        split_bin_fam[p["split"]][b][p["family"]].append(p["uid"])
    rng = random.Random(tgi.derive_seed(C.UID_NAMESPACE, "matched"))
    cross = {}
    for b, cats in sorted(by.items()):
        ok = {c: sorted(u) for c, u in cats.items() if len(u) >= 20}
        if len(ok) >= 2:
            k = min(min(len(u) for u in ok.values()), 300)
            cross[b] = {"n_per_category": k, "uids": {c: sorted(rng.sample(u, k)) for c, u in ok.items()}}
    within = {}
    for s, bins in split_bin_fam.items():
        within[s] = {}
        for b, fams in sorted(bins.items()):
            ok = {f: sorted(u) for f, u in fams.items() if len(u) >= 10}
            if len(ok) >= 2:
                k = min(len(u) for u in ok.values())
                within[s][b] = {"n_per_family": k, "uids": {f: sorted(rng.sample(u, k)) for f, u in ok.items()}}
    ladder = {f: {b: sorted(u) for b, u in sorted(bins.items())} for f, bins in fam_bin.items()}
    # near / far transfer: primary primitive of a family vs primary primitives of earlier families
    tags = {(s, g): t for s, (_, _, gens) in C.SPLITS.items() for g, t in gens}
    classes = {}
    for s in ("rsi",) + tuple(C.TRANSFER_SPLITS):
        earlier = CURRICULUM_V2[:CURRICULUM_V2.index(s)]
        prim = defaultdict(list); anyt = defaultdict(list)
        for (s2, g2), t2 in tags.items():
            if s2 in earlier:
                prim[t2[0]].append(g2)
                for t in t2:
                    anyt[t].append(g2)
        for g, t in C.SPLITS[s][2]:
            near_by = sorted(prim.get(t[0], []))
            classes[g] = {"split": s, "primary_primitive": t[0], "tags": list(t),
                          "class": "near" if near_by else "far",
                          "shares_primary_with": near_by,
                          "shares_secondary_tags": sorted({x for x in t[1:] if x in anyt}),
                          "earlier_splits": earlier, "informational_only": s == "rsi"}
    counts = {b: {c: len(u) for c, u in cats.items()} for b, cats in sorted(by.items())}
    return {"size_bins": [f"{lo}-{hi}" for lo, hi in C.SIZE_BINS], "basis": "model-visible max side (demos + query inputs)",
            "eval_partitions": list(C.EVAL_PARTITIONS), "counts_by_bin_category": counts,
            "matched_cross_category": cross, "matched_within_split_across_families": within,
            "within_family_size_ladder": ladder, "transfer_classes": classes}


if __name__ == "__main__":
    sys.exit(main())
