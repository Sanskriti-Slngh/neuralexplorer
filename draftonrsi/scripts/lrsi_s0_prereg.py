"""Experimenter-side preregistration of the S0 12-task stream (S0 plan §3.3). Reads ARC-Mini family labels, which the system
never sees. Writes runs_lrsi/s0/stream_prereg.json, which is committed BEFORE the run."""
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
from srsi_lrsi.stream import DEFAULTS  # noqa: E402

ROLES = ["V", "V", "E", "V", "V", "E", "V", "E", "V", "V", "E", "V"]
SEED = 20261231

fam = {}
with gzip.open(ARCMINI_ROOT / "privileged" / "lifetime.jsonl.gz", "rt") as f:
    for line in f:
        r = json.loads(line)
        fam.setdefault(r["family"], []).append(r["uid"])
rng = random.Random(SEED)
families = sorted(rng.sample(sorted(fam), 4))
picks = {f: rng.sample(sorted(fam[f]), 3) for f in families}
uids = [picks[families[i % 4]][i // 4] for i in range(12)]            # A B C D A B C D A B C D: neighbours differ in family
cfg = {**DEFAULTS, "K": 16, "batch": 8, "n_aug": 8}
out = {"seed": SEED, "partition": "arcmini_v3/lifetime", "uids": uids, "roles": dict(zip(uids, ROLES)), "role_sequence": ROLES,
       "families_experimenter_only": {u: families[i % 4] for i, u in enumerate(uids)}, "config": cfg,
       "rules": {"V1": "retention: min loss gain >= -delta_r and no held-out exact lost; mean loss gain > 0 -> provisional",
                 "V2": f"probation on the next k_prob={cfg['k_prob']} V tasks: mean gain >= 0 and no exact lost -> commit, else revert",
                 "head": f"E window {cfg['e_window']}: window 1 -> one J_dep update; window 2 keeps it iff mean gain >= window 1",
                 "probation_limit": "at most one open probation; proposals during probation are rejected (probation busy)"}}
p = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0" / "stream_prereg.json"
p.write_text(json.dumps(out, indent=1))
print(p, families)
