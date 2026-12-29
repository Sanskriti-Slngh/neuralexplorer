"""Task 4A experimenter-side setup (privileged; CPU). Writes runs4/setup.json with uid lists and
the changed rule only - no targets.

Setting 1 (changed colour rule, familiar base families): one fixed colour derangement pi
(pi(c) != c for c = 1..9, pi(0) = 0) applied to demonstration outputs and the expected answer
(the Task 3 cf_output methodology). The same rule is used for adaptation, dev and evaluation.
An episode is kept only if it is identifiable: every target colour appears among the demo
outputs, pi(target) != target, and at least one demo output changes. Adaptation episodes come
from the base internal training subset; dev and evaluation episodes come from instval (instances
the backbone never trained on).
Setting 2 (unfamiliar families): the 12 ARC-Mini metatrain families, metatrain/train partition;
per family, sha256 order gives 64 adaptation, 16 dev and 40 evaluation episodes.
Retention: instval episodes of the 19 other familiar base families (2 per family).
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data import privileged  # noqa: E402
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
S1_FAMILIES = ["task9NqP9sGUmXHdA69KKT9gGF", "taskQfFKb3t2kUaEQQBKerMhjt", "taskgVmQ7zacFDL7HzJtWpbPLH",
               "taskWXFqRz6U2kgzcaugRKMaKn", "taskcLpAqHMFgGScEdjba3Qv84"]  # Task 3 instval original exact >= 0.70
N_ADAPT, S1_DEV, S1_EVAL, S2_DEV, S2_EVAL, N_RET = 64, 12, 28, 16, 40, 2


def order(uids, salt):
    return sorted(uids, key=lambda u: hashlib.sha256(f"{salt}|{u}".encode()).hexdigest())


def derangement(seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(np.arange(1, 10))
        if (p != np.arange(1, 10)).all():
            return [0] + p.tolist()


def identifiable(ep, targets, pi):
    pi = np.array(pi)
    outs = set(np.unique(np.concatenate([b.ravel() for _, b in ep.demos])).tolist())
    for t in targets:
        if not set(np.unique(t).tolist()) <= outs or np.array_equal(pi[t], t):
            return False
    return any(not np.array_equal(pi[b], b) for _, b in ep.demos)


def main():
    d = ARCData(V2_ROOT)
    fam = {u: g.split("/")[-1] for u, g in json.loads((ROOT / "configs/experimenter_family_map_v2.json").read_text()).items()}
    split = json.loads((ROOT / "configs/backbone_splits_v2.json").read_text())
    pi = derangement(4)
    tb = privileged.load_targets(d, "base", purpose="setup")
    by_train, by_val = defaultdict(list), defaultdict(list)
    for u in split["train"]:
        by_train[fam[u]].append(u)
    for u in split["instval"]:
        by_val[fam[u]].append(u)
    s1, skipped = {}, {}
    for f in S1_FAMILIES:
        tr = [u for u in order(by_train[f], "t4a-s1-adapt") if identifiable(d.episodes("base", uids=[u])[0], tb[u], pi)]
        va = [u for u in order(by_val[f], "t4a-s1-val") if identifiable(d.episodes("base", uids=[u])[0], tb[u], pi)]
        s1[f] = {"split": "base", "adapt": tr[:N_ADAPT], "dev": va[:S1_DEV], "eval": va[S1_DEV:S1_DEV + S1_EVAL]}
        skipped[f] = {"instval_identifiable": len(va), "instval_total": len(by_val[f])}
    del tb
    mt = d.research_metadata("metatrain")
    by_mt = defaultdict(list)
    for u in d.uids("metatrain", "train"):
        by_mt[mt[u]["gen_id"].split("/")[-1]].append(u)
    s2 = {}
    for f in sorted(by_mt):
        o = order(by_mt[f], "t4a-s2")
        s2[f] = {"split": "metatrain", "adapt": o[:N_ADAPT], "dev": o[N_ADAPT:N_ADAPT + S2_DEV],
                 "eval": o[N_ADAPT + S2_DEV:N_ADAPT + S2_DEV + S2_EVAL]}
    ret = []
    for f in sorted(by_val):
        if f not in S1_FAMILIES:
            ret += order(by_val[f], "t4a-ret")[:N_RET]
    out = {"pi": pi, "setting1": s1, "setting2": s2, "retention": sorted(ret), "s1_identifiability": skipped,
           "notes": "uid lists and the changed rule only; no targets"}
    all_u = [u for S in (s1, s2) for v in S.values() for k in ("adapt", "dev", "eval") for u in v[k]] + ret
    assert len(all_u) == len(set(all_u)), "subsets must be disjoint"
    (ROOT / "runs4").mkdir(exist_ok=True)
    (ROOT / "runs4/setup.json").write_text(json.dumps(out, indent=1))
    print("pi", pi)
    print({f: {k: len(v[k]) for k in ("adapt", "dev", "eval")} for f, v in s1.items()}, skipped)
    print({f[4:12]: {k: len(v[k]) for k in ("adapt", "dev", "eval")} for f, v in s2.items()}, "retention", len(ret))


if __name__ == "__main__":
    main()
