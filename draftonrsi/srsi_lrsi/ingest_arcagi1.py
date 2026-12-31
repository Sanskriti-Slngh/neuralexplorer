"""ARC-AGI-1 ingestion and the recorded 200/200 split of the evaluation set (design D1; S0 plan §3.1).

Source: github.com/fchollet/ARC-AGI (Apache-2.0), data/training and data/evaluation, at a recorded commit.

Stores (data files gitignored; regenerable from the recorded commit):
- data/arcagi1/visible/{training,dev}.jsonl.gz      demonstrations and test inputs only
- data/arcagi1/privileged/{training,dev}.jsonl.gz   test outputs (evaluator; meta-trainer for training only)
- data/arcagi1/sealed/confirm.jsonl.gz              ENTIRE confirmation tasks, visible parts included

Committed: data/reference/arcagi1_eval_split.json, holding the seed, both id lists, the source commit, and sha256 of every source
file and store.

Unsealing needs the phrase and a preregistration file whose sha256 is listed in
data/reference/arcagi1_confirm_unseal.json. That file has no entries until a confirmation run is approved. Every attempt is
logged to data/arcagi1/sealed_access.log.

Run:  python -m srsi_lrsi.ingest_arcagi1 [--zip PATH]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "arcagi1"
REF = ROOT / "data" / "reference"
SPLIT = REF / "arcagi1_eval_split.json"
ALLOW = REF / "arcagi1_confirm_unseal.json"
SEED = 20261231
UNSEAL_PHRASE = "arc-agi-1-confirmation-run"
REPO = "fchollet/ARC-AGI"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as f:     # mtime 0: byte-identical rebuilds
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + "\n").encode())
    path.write_bytes(buf.getvalue())
    return _sha(buf.getvalue())


def fetch(zip_path=None):
    """-> (commit sha, {"training/<id>.json": bytes, "evaluation/<id>.json": bytes})."""
    with urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/commits/master", timeout=30) as r:
        commit = json.load(r)["sha"]
    if zip_path is None:
        with urllib.request.urlopen(f"https://codeload.github.com/{REPO}/zip/{commit}", timeout=120) as r:
            blob = r.read()
    else:
        blob = Path(zip_path).read_bytes()
    files = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for n in z.namelist():
            parts = n.split("/")
            if len(parts) >= 4 and parts[-3] == "data" and parts[-2] in ("training", "evaluation") and n.endswith(".json"):
                files[f"{parts[-2]}/{parts[-1]}"] = z.read(n)
    return commit, files


def build(commit, files, data=DATA, split_path=SPLIT):
    tr = sorted(k for k in files if k.startswith("training/"))
    ev = sorted(k for k in files if k.startswith("evaluation/"))
    if len(tr) != 400 or len(ev) != 400:
        raise RuntimeError(f"expected 400 + 400 tasks, got {len(tr)} + {len(ev)}")
    ids = [Path(k).stem for k in ev]
    order = list(ids); random.Random(SEED).shuffle(order)
    dev, confirm = sorted(order[:200]), sorted(order[200:])

    def task(k):
        t = json.loads(files[k])
        return Path(k).stem, t

    vis = {"training": [], "dev": []}; priv = {"training": [], "dev": []}; sealed = []
    for k in tr + ev:
        uid, t = task(k)
        part = "training" if k.startswith("training/") else ("dev" if uid in dev else "confirm")
        v = {"uid": uid, "demos": [[p["input"], p["output"]] for p in t["train"]], "test_inputs": [p["input"] for p in t["test"]]}
        if part == "confirm":
            sealed.append({**v, "test_outputs": [p["output"] for p in t["test"]]})
        else:
            vis[part].append(v); priv[part].append({"uid": uid, "test_outputs": [p["output"] for p in t["test"]]})
    stores = {}
    for part in ("training", "dev"):
        stores[f"visible/{part}.jsonl.gz"] = _write(Path(data) / "visible" / f"{part}.jsonl.gz", vis[part])
        stores[f"privileged/{part}.jsonl.gz"] = _write(Path(data) / "privileged" / f"{part}.jsonl.gz", priv[part])
    stores["sealed/confirm.jsonl.gz"] = _write(Path(data) / "sealed" / "confirm.jsonl.gz", sealed)
    rec = {"source": f"github.com/{REPO}", "commit": commit, "seed": SEED, "method": "sorted evaluation ids, random.Random(seed).shuffle, first 200 = dev",
           "dev": dev, "confirm": confirm, "source_sha256": {k: _sha(files[k]) for k in tr + ev}, "store_sha256": stores,
           "license": "Apache-2.0", "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(split_path).parent.mkdir(parents=True, exist_ok=True)
    Path(split_path).write_text(json.dumps(rec, indent=1, sort_keys=True))
    return rec


class SealedError(PermissionError):
    pass


def unseal(phrase, prereg_path, data=DATA, allow=ALLOW):
    """The only reader of sealed/. Requires the phrase AND a preregistration whose sha256 is allow-listed."""
    log = Path(data) / "sealed_access.log"
    pre = Path(prereg_path).read_bytes() if prereg_path and Path(prereg_path).exists() else b""
    ok_hashes = json.loads(Path(allow).read_text()).get("allowed_prereg_sha256", []) if Path(allow).exists() else []
    granted = phrase == UNSEAL_PHRASE and _sha(pre) in ok_hashes
    with open(log, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "prereg_sha256": _sha(pre), "granted": granted}) + "\n")
    if not granted:
        raise SealedError("confirmation tasks are sealed: phrase and an allow-listed preregistration are required")
    with gzip.open(Path(data) / "sealed" / "confirm.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]


def verify(split_path=SPLIT, data=DATA):
    """Check the non-sealed stores against the recorded split. The sealed store is NOT read here: its bytes are touched only by
    `unseal`, after an approved preregistration. (Until 2026-12-31 this also hashed sealed/confirm.jsonl.gz; corrected.)"""
    rec = json.loads(Path(split_path).read_text())
    bad = [k for k, h in rec["store_sha256"].items() if not k.startswith("sealed/") and _sha((Path(data) / k).read_bytes()) != h]
    if bad:
        raise RuntimeError(f"stores do not match the recorded split: {bad}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip")
    a = ap.parse_args()
    commit, files = fetch(a.zip)
    rec = build(commit, files)
    print(f"ARC-AGI-1 at {commit}: training 400, dev {len(rec['dev'])}, confirm {len(rec['confirm'])} (sealed)")
