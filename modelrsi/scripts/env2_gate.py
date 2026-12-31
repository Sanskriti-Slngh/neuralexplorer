"""Applies the written verdict rule of the v2 difficulty check. Exit 1: revise the environment first. Otherwise writes the kinds to use (null = all)."""
import json
import sys

from mrsi import tasks2 as T

r = json.load(open("../results/modelrsi/env_v2/difficulty/report.json"))
C = r["criteria"]
ok, kinds = all(C[k][-1] for k in ("D0", "D2", "D4")), None
if ok and not (C["D1"][-1] and C["D3"][-1]):
    out = set(() if C["D1"][-1] else C["D1"][0]) | set(() if C["D3"][-1] else C["D3"][0])
    kinds = [c.kind for v in T.KINDS.values() for c in v if c.kind not in out]
    ok = len(kinds) >= 4 and all(any(c.kind in kinds for c in v) for v in T.KINDS.values())
print({k: v[-1] for k, v in C.items()}, "| verdict:", "revise first" if not ok else "validated, all kinds" if kinds is None else f"validated for {kinds}")
if not ok:
    sys.exit(1)
for p in ("h2/diagnosis", "h3/validation"):
    json.dump(kinds, open(f"../results/modelrsi/{p}/kinds.json", "w"))
