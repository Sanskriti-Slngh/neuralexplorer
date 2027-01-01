"""Synthetic stores in the exact layouts the S1 pipeline reads (engineering tests only; no ARC data).

make_stores(root) writes:
  root/arcagi1/visible/{training,dev}.jsonl.gz, root/arcagi1/privileged/{training,dev}.jsonl.gz
  root/arcmini/visible/{base,base_val}.jsonl.gz, root/arcmini/privileged/{base,base_val}.jsonl.gz, root/arcmini/manifest.json
  root/split.json  (dev ids, plus confirm ids that exist in no store)
Tasks are simple rules on random grids: identity, horizontal flip, transpose, colour swap 1 <-> 2, recolour non-zero to 3.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

RULES = {
    "identity": lambda g: g,
    "fliph": lambda g: g[:, ::-1],
    "transpose": lambda g: g.T,
    "swap12": lambda g: np.where(g == 1, 2, np.where(g == 2, 1, g)),
    "recolor3": lambda g: np.where(g > 0, 3, 0),
}


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _task(rng, rule, n_demo, n_test, lo=3, hi=8):
    pairs = []
    for _ in range(n_demo + n_test):
        h, w = rng.integers(lo, hi + 1, 2)
        g = rng.integers(0, 4, (h, w))
        pairs.append((g.tolist(), np.ascontiguousarray(RULES[rule](g)).tolist()))
    return pairs[:n_demo], pairs[n_demo:]


def make_stores(root, n_train=20, n_dev=6, n_mini=40, seed=0):
    root = Path(root); rng = np.random.default_rng(seed); names = list(RULES)
    for split, n in (("training", n_train), ("dev", n_dev)):
        vis, priv = [], []
        for i in range(n):
            demos, tests = _task(rng, names[i % len(names)], int(rng.integers(2, 5)), int(rng.integers(1, 3)))
            uid = f"{split[:3]}{i:04d}"
            vis.append({"uid": uid, "demos": demos, "test_inputs": [x for x, _ in tests]})
            priv.append({"uid": uid, "test_outputs": [y for _, y in tests]})
        _w(root / "arcagi1" / "visible" / f"{split}.jsonl.gz", vis)
        _w(root / "arcagi1" / "privileged" / f"{split}.jsonl.gz", priv)
    vis, priv = [], []
    for i in range(n_mini):
        demos, tests = _task(rng, names[i % len(names)], 3, 1)
        uid = f"mini{i:04d}"
        vis.append({"uid": uid, "demos": demos, "query": tests[0][0]})
        priv.append({"uid": uid, "target": tests[0][1]})
    _w(root / "arcmini" / "visible" / "base.jsonl.gz", vis)
    _w(root / "arcmini" / "privileged" / "base.jsonl.gz", priv)
    vis, priv = [], []                                   # base_val: new instances of the same rules (v2 probe split)
    for i in range(max(1, n_mini // 4)):
        demos, tests = _task(rng, names[i % len(names)], 3, 1)
        uid = f"mval{i:04d}"
        vis.append({"uid": uid, "demos": demos, "query": tests[0][0]})
        priv.append({"uid": uid, "target": tests[0][1], "family": names[i % len(names)]})
    _w(root / "arcmini" / "visible" / "base_val.jsonl.gz", vis)
    _w(root / "arcmini" / "privileged" / "base_val.jsonl.gz", priv)
    man = {"files": {f"{k}/base.jsonl.gz": hashlib.sha256((root / "arcmini" / k / "base.jsonl.gz").read_bytes()).hexdigest()
                     for k in ("visible", "privileged")}}
    (root / "arcmini" / "manifest.json").write_text(json.dumps(man))
    split = {"dev": [f"dev{i:04d}" for i in range(n_dev)], "confirm": [f"cnf{i:04d}" for i in range(n_dev)]}
    (root / "split.json").write_text(json.dumps(split))
    return root
