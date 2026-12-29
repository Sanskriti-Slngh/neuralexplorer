"""Build dataset srsi-env-p0-v1 (Task 5A pilot, Levels 1-2). CPU only.

    .venv/bin/python -m srsi_env.build [--out data/env_p0_v1] [--scale 1.0]

Units (a single episode, a contrastive group or a pairing group) are assigned to train / dev /
eval before sampling (70 / 15 / 15), so groups never straddle splits. Held-out RECOL parameters:
14 of the 72 ordered colour pairs; 7 appear only in dev, 7 only in eval, none in train.
Writes the v2 storage layout (public / targets / sealed / privileged / manifest), so the existing
ARCData loader and out-of-process evaluator work unchanged (config srsi_env.config_p0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from srsi_data.prepare import Ragged
from srsi_env import sample as SM
from srsi_env.config_p0 import DATASET_VERSION, SEALED_SPLITS
from srsi_env.ops import program_str
from srsi_model.budget import CPUBudget

ROOT = Path(__file__).resolve().parent.parent
SEED = "srsi-env-p0-v1"
TARGETS = {"single": 2000, "contrastive_episodes": 2000, "pairing_groups": 500}
SPLIT_P = [("train", 0.70), ("dev", 0.15), ("eval", 0.15)]
MAXD, MAXQ = 6, 3


def h(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:8], "little")


def heldout_pairs():
    rng = np.random.default_rng(h(SEED, "heldout") % 2 ** 32)
    idx = rng.permutation(len(SM.ALL_PAIRS))
    pairs = [SM.ALL_PAIRS[i] for i in idx[:14]]
    return pairs[:7], pairs[7:]


def split_of(unit_id):
    u = (h(SEED, "split", unit_id) % 10 ** 6) / 10 ** 6
    acc = 0.0
    for name, p in SPLIT_P:
        acc += p
        if u < acc:
            return name
    return "eval"


def ep_hash(demos, q):
    m = hashlib.sha1()
    for a, b in demos:
        for g in (a, b):
            m.update(np.array(g.shape, np.int16).tobytes()); m.update(g.tobytes())
    m.update(np.array(q.shape, np.int16).tobytes()); m.update(q.tobytes())
    return m.hexdigest()


def qa_hash(q, a):
    return hashlib.sha1(np.array(q.shape + a.shape, np.int16).tobytes() + q.tobytes() + a.tobytes()).hexdigest()


def generate(scale=1.0, log_every=0):
    ho_dev, ho_eval = heldout_pairs()
    ho_all = set(ho_dev) | set(ho_eval)
    train_pool = [p for p in SM.ALL_PAIRS if p not in ho_all]
    pools = {"train": train_pool, "dev": train_pool + ho_dev, "eval": train_pool + ho_eval}
    want = {k: int(round(v * scale)) for k, v in TARGETS.items()}
    have = Counter()
    rej = defaultdict(Counter)
    units, seen_ep, seen_qa = [], set(), {}
    t0 = time.process_time(); attempts = Counter(); check_time = 0.0
    uid_counter = 0
    while (have["single"] < want["single"] or have["contrastive_episodes"] < want["contrastive_episodes"]
           or have["pairing_groups"] < want["pairing_groups"]):
        if have["single"] < want["single"]:
            kind = "single"
        elif have["contrastive_episodes"] < want["contrastive_episodes"]:
            kind = "contrastive"
        else:
            kind = "pairing"
        unit = uid_counter; uid_counter += 1
        split = split_of(unit)
        rng = np.random.default_rng(h(SEED, "unit", unit) % 2 ** 63)
        # held-out parameters: half of dev/eval RECOL units draw from their split's held-out pairs
        pool = pools[split]
        heldout_used = None
        if split in ("dev", "eval") and rng.random() < 0.5:
            pool = ho_dev if split == "dev" else ho_eval
            heldout_used = split
        attempts[kind] += 1
        tc = time.process_time()
        if kind == "single":
            members, why = SM.make_single(rng, pool)
        elif kind == "contrastive":
            members, why = SM.make_contrastive(rng, pool)
        else:
            members, why = SM.make_pairing(rng)
        check_time += time.process_time() - tc
        if members is None:
            rej[kind][why] += 1
            continue
        uses_recol = any(isinstance(t, tuple) for m in members for t in m["program"])
        if heldout_used and not uses_recol:
            heldout_used = None
        if not heldout_used and uses_recol:
            if any(t[1:] in ho_all for m in members for t in m["program"] if isinstance(t, tuple)):
                rej[kind]["heldout_pair_outside_its_split"] += 1
                continue
        # cross-split duplicate protection
        hs = [ep_hash(m["demos"], m["query"]) for m in members]
        qas = [qa_hash(m["query"], m["answer"]) for m in members]
        if any(x in seen_ep for x in hs) or any(seen_qa.get(x, split) != split for x in qas):
            rej[kind]["duplicate_or_shared_query_answer_across_splits"] += 1
            continue
        seen_ep.update(hs)
        for x in qas:
            seen_qa.setdefault(x, split)
        units.append({"unit": unit, "kind": kind, "split": split, "members": members, "heldout_param": heldout_used,
                      "subkind": why.split(":", 1)[1] if ":" in why else None, "seed_unit": unit})
        if kind == "single":
            have["single"] += 1
        elif kind == "contrastive":
            have["contrastive_episodes"] += len(members)
        else:
            have["pairing_groups"] += 1
        if log_every and len(units) % log_every == 0:
            print(len(units), dict(have), round(time.process_time() - t0, 1), flush=True)
    stats = {"attempts": dict(attempts), "accepted_units": dict(Counter(u["kind"] for u in units)),
             "accepted_episodes": dict(have), "rejections": {k: dict(v) for k, v in rej.items()},
             "acceptance_rate": {k: Counter(u["kind"] for u in units)[k] / attempts[k] for k in attempts},
             "cpu_s_generation": round(time.process_time() - t0, 2), "cpu_s_in_builders_incl_checks": round(check_time, 2),
             "heldout_pairs": {"dev": ho_dev, "eval": ho_eval}}
    return units, stats


def write(units, stats, out):
    for sub in ("public", "targets", "sealed", "privileged"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": DATASET_VERSION, "seed": SEED, "splits": {}, "file_sha256": {}, "generation": stats,
                "identifiability_bound": ("unique answer among ALL programs of <= 2 operations over {ROT90, FLIPH, FLIPV, "
                                          "SHIFT(right), CROP, RECOL(a->b) for all 72 ordered colour pairs} plus identity, "
                                          "checked exhaustively on the actual demonstrations and query (srsi_env.identify); "
                                          "no claim beyond this vocabulary or beyond depth 2"),
                "vocabulary": ["ROT90", "FLIPH", "FLIPV", "SHIFT(right)", "CROP", "RECOL(a->b)"], "max_side": 8}
    by_split = defaultdict(list)
    for u in units:
        by_split[u["split"]].append(u)
    for split, us in by_split.items():
        pub, tgt = Ragged(), Ragged()
        rows = defaultdict(list); priv = []
        for u in us:
            for k, m in enumerate(u["members"]):
                uid = "p" + hashlib.sha256(f"{SEED}|{u['unit']}|{k}".encode()).hexdigest()[:12]
                di = [pub.add(a) for a, _ in m["demos"]]; do = [pub.add(b) for _, b in m["demos"]]
                rows["uid"].append(uid); rows["partition"].append(split); rows["lifetime"].append(-1)
                rows["n_demo"].append(len(m["demos"])); rows["n_query"].append(1)
                rows["demo_in"].append(di + [-1] * (MAXD - len(di))); rows["demo_out"].append(do + [-1] * (MAXD - len(do)))
                rows["query_in"].append([pub.add(m["query"])] + [-1] * (MAXQ - 1))
                rows["query_out"].append([tgt.add(m["answer"])] + [-1] * (MAXQ - 1))
                prog = m["program"]
                priv.append({"uid": uid, "split": split, "partition": split, "kind": u["kind"], "subkind": u["subkind"],
                             "unit": u["unit"], "member": k, "group_size": len(u["members"]),
                             "program": program_str(prog),
                             "op_type": "RECOL" if isinstance(prog[0], tuple) else prog[0],
                             "recol": list(prog[0][1:]) if isinstance(prog[0], tuple) else None,
                             "heldout_param": u["heldout_param"] if isinstance(prog[0], tuple) else None,
                             "level": 1 if u["kind"] == "single" else 2,
                             "n_consistent_programs": int(m["n_consistent"]), "min_consistent_depth": int(m["min_depth"]),
                             "unordered_answers": m.get("unordered_answers"),
                             "query_shape": list(m["query"].shape), "answer_shape": list(m["answer"].shape)})
        perm = np.random.RandomState(h(SEED, "order", split) % 2 ** 32).permutation(len(rows["uid"]))
        pa, ta = pub.arrays(), tgt.arrays()
        public = {"uid": np.array(rows["uid"])[perm], "partition": np.array(rows["partition"])[perm],
                  "lifetime": np.array(rows["lifetime"], np.int16)[perm], "n_demo": np.array(rows["n_demo"], np.int8)[perm],
                  "n_query": np.array(rows["n_query"], np.int8)[perm], "demo_in": np.array(rows["demo_in"], np.int32)[perm],
                  "demo_out": np.array(rows["demo_out"], np.int32)[perm], "query_in": np.array(rows["query_in"], np.int32)[perm], **pa}
        targets = {"uid": public["uid"], "query_out": np.array(rows["query_out"], np.int32)[perm], **ta}
        np.savez_compressed(out / "public" / f"{split}.npz", **public)
        tp = out / ("sealed" if split in SEALED_SPLITS else "targets") / (f"{split}_targets.npz" if split in SEALED_SPLITS else f"{split}.npz")
        np.savez_compressed(tp, **targets)
        with open(out / "privileged" / f"{split}.jsonl", "w") as f:
            for p in priv:
                f.write(json.dumps(p) + "\n")
        manifest["splits"][split] = {"n_episodes": len(rows["uid"]), "partitions": {split: len(rows["uid"])},
                                     "units": dict(Counter(u["kind"] for u in us)),
                                     "episodes_by_kind": dict(Counter(p["kind"] for p in priv)),
                                     "heldout_param_episodes": int(sum(1 for p in priv if p["heldout_param"]))}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            manifest["file_sha256"][str(p.relative_to(out))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "env_p0_v1"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--ledger", default=str(ROOT / "runs5a" / "cpu_ledger.json"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    Path(args.ledger).parent.mkdir(parents=True, exist_ok=True)
    with CPUBudget(args.ledger, 900, f"env_build:{out.name}"):
        t0 = time.process_time()
        units, stats = generate(args.scale, log_every=500)
        stats["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        man = write(units, stats, out)
        man["generation"]["cpu_s_total_incl_write"] = round(time.process_time() - t0, 2)
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        print(json.dumps({k: man["generation"][k] for k in ("accepted_episodes", "acceptance_rate", "cpu_s_generation",
                                                            "peak_rss_MB", "cpu_s_total_incl_write")}, indent=1))
        print({s: v["n_episodes"] for s, v in man["splits"].items()})


if __name__ == "__main__":
    sys.exit(main())
