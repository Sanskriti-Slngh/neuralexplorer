"""Build dataset srsi-arctgi-v1 from the pinned ARC-TGI checkout. CPU only; no models.

    .venv/bin/python -m srsi_data.prepare [--scale 1.0] [--out data/arctgi_v1]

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
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

from srsi_data import selection as S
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
    """Generate `want` accepted episodes (plus a small surplus for cross-split dedupe)."""
    role, cat, gen_id, want, max_side = job
    surplus = want + max(10, want // 20)
    max_attempts = 200 * surplus if cat == "ARC-Mini" else 5 * surplus
    out, rej, seen, seen_pairs, seen_qpairs = [], Counter(), set(), set(), set()
    t0 = time.process_time()
    a = 0
    while len(out) < surplus and a < max_attempts:
        seed = tgi.derive_seed(S.MASTER_SEED, gen_id, a)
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
    return {"role": role, "gen_id": gen_id, "episodes": out, "attempts": a,
            "rejections": dict(rej), "cpu_s": time.process_time() - t0}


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


def uid_for(split, gen_id, attempt):
    return "e" + hashlib.sha256(f"{S.MASTER_SEED}|{split}|{gen_id}|{attempt}".encode()).hexdigest()[:12]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assign_partitions(split, n_per_gen, eps):
    """Deterministic within-generator partition by acceptance order."""
    if split in ("foundational", "advanced"):
        parts = [name for name, k in S.PRETRAIN_PARTS for _ in range(round(k * n_per_gen / 1000))]
        parts = (parts + ["train"] * n_per_gen)[:n_per_gen]
        return [(p, None) for p in parts][:len(eps)]
    per = S.LIFETIME_SHAPE["adapt"] + S.LIFETIME_SHAPE["eval"]
    L = S.N_LIFETIMES[split]
    per = max(1, n_per_gen // L)
    n_adapt = round(per * S.LIFETIME_SHAPE["adapt"] / (S.LIFETIME_SHAPE["adapt"] + S.LIFETIME_SHAPE["eval"]))
    out = []
    for i in range(len(eps)):
        l, r = divmod(i, per)
        out.append(("adapt" if r < n_adapt else "eval", min(l, L - 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="proportional episode-count scale")
    ap.add_argument("--out", default=str(ROOT / "data" / "arctgi_v1"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("public", "targets", "sealed", "privileged"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    t_wall = time.time()
    jobs, n_per = [], {}
    for split in S.GEN_ORDER:
        cat, n, gens = S.SPLITS[split]
        n_per[split] = max(1, int(round(n * args.scale)))
        for g, _ in gens:
            jobs.append((split, cat, g, n_per[split], S.MAX_SIDE[cat]))
    with Pool(args.workers) as pool:
        results = pool.map(build_generator, jobs, chunksize=1)
    by_gen = {(r["role"], r["gen_id"]): r for r in results}
    gen_cpu = sum(r["cpu_s"] for r in results)

    # cross-split dedupe in GEN_ORDER (sealed/eval first)
    seen_pairs_by_split: dict[str, set] = {}
    seen_eps: set = set()
    manifest = {"dataset": S.DATASET_VERSION, "upstream": {"repo": tgi.REPO_URL, "commit": tgi.PINNED_COMMIT},
                "seed_rule": "seed = derive_seed(MASTER_SEED, gen_id, attempt) = sha256('|'.join(...))[:4] LE & 0x7fffffff; "
                             "random.seed(seed); np.random.seed(seed); generator.create_grids()",
                "master_seed": S.MASTER_SEED, "max_side": S.MAX_SIDE, "scale": args.scale,
                "splits": {}, "file_sha256": {}}
    priv_rows, streams_src = {}, {}
    for split in S.GEN_ORDER:
        cat, _, gens = S.SPLITS[split]
        want = n_per[split]
        prior = set().union(*seen_pairs_by_split.values()) if seen_pairs_by_split else set()
        split_pairs = set()
        pub, tgt = Ragged(), Ragged()
        rows = {"uid": [], "partition": [], "lifetime": [], "n_demo": [], "n_query": [],
                "demo_in": [], "demo_out": [], "query_in": [], "query_out": []}
        priv, split_info = [], {"category": cat, "per_generator": want, "generators": []}
        sealed_seeds = {}
        for g, tag in gens:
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
            parts = assign_partitions(split, want, kept)
            seeds = []
            for e, (part, life) in zip(kept, parts):
                uid = uid_for(split, g, e["attempt"])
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
                priv.append({"uid": uid, "split": split, "partition": part, "lifetime": life,
                             "category": cat, "gen_id": g, "family": tgi.family_of(g), "primitive_tag": tag,
                             "seed": e["seed"], "attempt": e["attempt"], "taskvars": e["taskvars"],
                             "difficulty": e["features"]})
            info = {"gen_id": g, "family": tgi.family_of(g), "primitive_tag": tag, "n": len(kept),
                    "shortfall": want - len(kept), "attempts": r["attempts"],
                    "rejections": {**r["rejections"], **dict(xrej)}, "gen_cpu_s": round(r["cpu_s"], 2)}
            if split in S.SEALED_SPLITS:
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
        perm = np.random.RandomState(tgi.derive_seed(S.MASTER_SEED, "order", split)).permutation(len(rows["uid"]))
        pa, ta = pub.arrays(), tgt.arrays()
        public = {"uid": np.array(rows["uid"])[perm], "partition": np.array(rows["partition"])[perm],
                  "lifetime": np.array(rows["lifetime"], np.int16)[perm],
                  "n_demo": np.array(rows["n_demo"], np.int8)[perm], "n_query": np.array(rows["n_query"], np.int8)[perm],
                  "demo_in": np.array(rows["demo_in"], np.int32)[perm], "demo_out": np.array(rows["demo_out"], np.int32)[perm],
                  "query_in": np.array(rows["query_in"], np.int32)[perm], **pa}
        targets = {"uid": public["uid"], "query_out": np.array(rows["query_out"], np.int32)[perm], **ta}
        np.savez_compressed(out / "public" / f"{split}.npz", **public)
        tpath = out / ("sealed" if split in S.SEALED_SPLITS else "targets") / (
            f"{split}_targets.npz" if split in S.SEALED_SPLITS else f"{split}.npz")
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

    streams = build_streams(priv_rows)
    (out / "streams.json").write_text(json.dumps(streams, indent=1))
    manifest["streams"] = {k: len(v) for k, v in streams["lifetimes"].items()}
    manifest["totals"] = {"episodes": sum(s["n_episodes"] for s in manifest["splits"].values()),
                          "target": int(sum(round(n * args.scale) * len(g) for _, n, g in S.SPLITS.values()))}
    manifest["compute"] = {"generation_cpu_s": round(gen_cpu, 1), "wall_s": round(time.time() - t_wall, 1)}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            manifest["file_sha256"][str(p.relative_to(out))] = sha256_file(p)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"totals": manifest["totals"], "compute": manifest["compute"],
                      "shortfalls": {s: {g["gen_id"]: g["shortfall"] for g in v["generators"] if g["shortfall"]}
                                     for s, v in manifest["splits"].items()}}, indent=1))


def build_streams(priv_rows):
    """Lifetime streams with matched exposure.

    Each lifetime = prefix (familiar: held-back pretraining-family episodes) ->
    adaptation (unfamiliar held-out families; targets revealed only after each prediction)
    -> evaluation (fresh instances of the same families; no feedback).
    'blocked' and 'interleaved' contain exactly the same episodes; they differ only in how
    generator families are interleaved in the adaptation segment (within-family order kept).
    """
    pool = [p["uid"] for s in ("foundational", "advanced") for p in priv_rows[s] if p["partition"] == "lifetime_prefix"]
    pool.sort()
    out = {"protocol": build_streams.__doc__.strip(), "lifetimes": {}}
    for split in ("validation", "lifetime", "transfer"):
        L = S.N_LIFETIMES[split]
        lives = []
        for l in range(L):
            rng = random.Random(tgi.derive_seed(S.MASTER_SEED, "stream", split, l))
            prefix = rng.sample(pool, min(S.PREFIX_PER_LIFETIME, len(pool)))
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
            ev = [p["uid"] for p in rows if p["partition"] == "eval"]
            rng.shuffle(ev)
            lives.append({"lifetime": l, "prefix": prefix,
                          "adapt": {"blocked": blocked, "interleaved": interleaved},
                          "eval": ev, "n_families": len(gens)})
        out["lifetimes"][split] = lives
    return out


if __name__ == "__main__":
    sys.exit(main())
