"""Experimenter-side: deterministic, disjoint train / instance-validation subsets of
ARC-Mini base/train (dataset v2). Per generator, uids are ordered by sha256(salt|uid) and the
first N_VAL go to instval. Writes configs/backbone_splits_v2.json (uid lists only; the
generator map is kept separately for per-family analysis and never given to the model)."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402

N_VAL, SALT = 40, "backbone-split-v2"
ROOT = Path(__file__).resolve().parent.parent
d = ARCData(V2_ROOT)
meta = d.research_metadata("base")
byg = defaultdict(list)
for u in d.uids("base", "train"):
    byg[meta[u]["gen_id"]].append(u)
train, val = [], []
for g in sorted(byg):
    us = sorted(byg[g], key=lambda u: hashlib.sha256(f"{SALT}|{u}".encode()).hexdigest())
    val += us[:N_VAL]; train += us[N_VAL:]
assert not set(train) & set(val) and len(train) + len(val) == 21000
out = {"dataset": d.manifest["dataset"], "source": ["base", "train"], "rule": f"per generator, sha256('{SALT}|uid') order, first {N_VAL} -> instval",
       "train": sorted(train), "instval": sorted(val)}
(ROOT / "configs" / "backbone_splits_v2.json").write_text(json.dumps(out))
fam = {u: meta[u]["gen_id"] for u in train + val}
fam.update({u: m["gen_id"] for u, m in meta.items()})
dv = d.research_metadata("devval")
fam.update({u: m["gen_id"] for u, m in dv.items()})
(ROOT / "configs" / "experimenter_family_map_v2.json").write_text(json.dumps(fam))
print(len(train), len(val), len(byg))
