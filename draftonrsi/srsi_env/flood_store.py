"""Task 7B: storage of validation and sealed flood-fill splits (TASK7B_PREREG.md section 2.4).

Each split is written as
    <name>.inputs.pkl.gz      model-visible: per episode the support (grid, target) pairs and the QUERY GRIDS only
    <name>.targets.pkl.gz     query targets (validation splits)        or
    <name>.targets.SEALED.pkl.gz   query targets of a sealed test split: readable only through
                              FloodData.targets(name, unseal=True); every access (and every refused attempt) is logged
    <name>.meta.json          research-only metadata (family, theta, distances); never read by model code
plus manifest.json with the sha256 of every file, the grid-hash lists and the exclusion sources. Loading verifies the
sha256 against the manifest (integrity).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import time
from pathlib import Path

from srsi_env.flood_families import Episode, ghash


class SealedError(PermissionError):
    pass


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(obj, p):
    with open(p, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as f:   # mtime=0: byte-reproducible
        pickle.dump(obj, f, protocol=4)


def _load(p):
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def write_split(root, name, episodes, sealed, manifest):
    """episodes: list of Episode (retention splits: Episode with empty support)."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    inputs = [{"support": ep.support, "query_grids": [g for g, _ in ep.query]} for ep in episodes]
    targets = [[y for _, y in ep.query] for ep in episodes]
    files = {"inputs": root / f"{name}.inputs.pkl.gz", "targets": root / (f"{name}.targets.SEALED.pkl.gz" if sealed else f"{name}.targets.pkl.gz"),
             "meta": root / f"{name}.meta.json"}
    _dump(inputs, files["inputs"]); _dump(targets, files["targets"])
    files["meta"].write_text(json.dumps([ep.meta for ep in episodes]))
    hashes = sorted({ghash(g) for ep in episodes for g, _ in ep.support + ep.query})
    manifest["splits"][name] = {"sealed": sealed, "n_episodes": len(episodes), "n_support": sum(len(e.support) for e in episodes),
                                "n_query": sum(len(e.query) for e in episodes), "n_unique_grids": len(hashes),
                                "files": {k: {"path": p.name, "sha256": _sha(p)} for k, p in files.items()},
                                "grid_hashes_sha256": hashlib.sha256("\n".join(hashes).encode()).hexdigest()}
    return hashes


class FloodData:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.access_log = self.root / "sealed_access_log.jsonl"

    def _file(self, name, kind):
        e = self.manifest["splits"][name]["files"][kind]
        p = self.root / e["path"]
        if _sha(p) != e["sha256"]:
            raise ValueError(f"integrity check failed: {p.name}")
        return p

    def is_sealed(self, name):
        return self.manifest["splits"][name]["sealed"]

    def inputs(self, name):
        return _load(self._file(name, "inputs"))

    def targets(self, name, unseal=False, reason=""):
        sealed = self.is_sealed(name)
        if sealed:
            with self.access_log.open("a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": name, "granted": bool(unseal), "reason": reason}) + "\n")
            if not unseal:
                raise SealedError(f"{name} is sealed: its query targets are not readable during the pilot")
        return _load(self._file(name, "targets"))

    def episodes(self, name):
        """Validation splits only: [(support pairs, query pairs)]."""
        if self.is_sealed(name):
            raise SealedError(f"{name} is sealed")
        X, Y = self.inputs(name), self.targets(name)
        return [(x["support"], list(zip(x["query_grids"], y))) for x, y in zip(X, Y)]

    def meta(self, name):
        return json.loads(self._file(name, "meta").read_text())

    def sealed_accesses(self):
        return [json.loads(l) for l in self.access_log.read_text().splitlines()] if self.access_log.exists() else []


def retention_episode(items, meta):
    return Episode([], [(g, y) for g, y, *_ in items], meta)
