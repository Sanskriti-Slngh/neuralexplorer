"""Learner-visible task sources, the reserved-demonstration vault, and role capabilities (S0 plan §3.2).

Isolation by construction:
- `TaskSource.load(uid)` returns a `LearnerTask`. Its demos EXCLUDE the reserved demonstration h(sigma), which goes into the
  `ReservedVault`. The LearnerTask holds no reference to the vault.
- `ReservedVault.open(cap, uid)` returns h(sigma) only for a capability of the task's own role. Exactly one capability per
  role is issued, to the verifier (V) or the head evaluator (E). Every access is logged.
- Test OUTPUTS are never read here. Only the evaluator process (srsi_lrsi.evaluator) and the meta-trainer, for training
  partitions only (srsi_lrsi.metatrain), open privileged files.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ARCMINI_ROOT = Path(__file__).resolve().parents[3] / "draftonrsi_arc" / "draftonrsi" / "data" / "arcmini_v3"
ARCAGI1_ROOT = Path(__file__).resolve().parents[1] / "data" / "arcagi1"
ROLES = ("V", "E")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _grid(g):
    return np.asarray(g, dtype=np.int8)


@dataclass(frozen=True)
class LearnerTask:
    """What the learning system may see: demonstrations (reserved one removed) and test inputs. No outputs, no vault."""
    uid: str
    demos: tuple                  # ((x, y), ...) as int8 arrays
    test_inputs: tuple            # (x, ...)
    source: str
    provenance: str = ""          # sha256 of the visible record

    def digest(self):
        h = hashlib.sha256(self.uid.encode())
        for x, y in self.demos:
            h.update(x.tobytes()); h.update(str(x.shape).encode()); h.update(y.tobytes()); h.update(str(y.shape).encode())
        for x in self.test_inputs:
            h.update(x.tobytes()); h.update(str(x.shape).encode())
        return h.hexdigest()


class Capability:
    """Issued once per role by the vault. Holds its role and an unforgeable token (compared by identity)."""
    __slots__ = ("role", "_token")

    def __init__(self, role, token):
        self.role, self._token = role, token

    def __repr__(self):
        return f"Capability({self.role})"


class VaultError(PermissionError):
    pass


class ReservedVault:
    def __init__(self, roles: dict):
        self._roles = dict(roles)                     # uid -> "V" | "E"
        self._store = {}
        self._tokens = {r: object() for r in ROLES}
        self._issued = set()
        self.access_log = []

    def capability(self, role):
        if role not in ROLES:
            raise VaultError(f"unknown role {role}")
        if role in self._issued:
            raise VaultError(f"capability for role {role} already issued")
        self._issued.add(role)
        return Capability(role, self._tokens[role])

    def _put(self, uid, pair):
        self._store[uid] = pair

    def open(self, cap, uid, purpose=""):
        if not isinstance(cap, Capability) or cap._token is not self._tokens.get(cap.role):
            raise VaultError("invalid capability")
        if self._roles.get(uid) != cap.role:
            raise VaultError(f"capability {cap.role} cannot open {uid} (role {self._roles.get(uid)})")
        if uid not in self._store:
            raise VaultError(f"{uid} not loaded")
        self.access_log.append((cap.role, uid, purpose))
        x, y = self._store[uid]
        return x.copy(), y.copy()

    def role(self, uid):
        return self._roles.get(uid)


class TaskSource:
    """Reads ONLY visible records. For a task with a role, the last demonstration is moved into the vault."""

    def __init__(self, records: dict, source: str, vault: ReservedVault | None):
        self._records, self.source, self._vault = records, source, vault

    @classmethod
    def arcmini(cls, partition, vault=None, root=ARCMINI_ROOT, check_manifest=True):
        path = Path(root) / "visible" / f"{partition}.jsonl.gz"
        if check_manifest:
            man = json.loads((Path(root) / "manifest.json").read_text())
            want = man["files"].get(f"visible/{partition}.jsonl.gz")
            if want is None or _sha(path) != want:
                raise RuntimeError(f"ARC-Mini v3 {partition}: file does not match manifest.json")
        recs = {}
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                recs[r["uid"]] = {"demos": r["demos"], "test_inputs": [r["query"]], "sha": hashlib.sha256(line.encode()).hexdigest()}
        return cls(recs, f"arcmini_v3/{partition}", vault)

    @classmethod
    def arcagi1(cls, split, vault=None, root=ARCAGI1_ROOT):
        if split not in ("training", "dev"):
            raise VaultError("ARC-AGI-1 confirmation tasks are sealed (srsi_lrsi.ingest_arcagi1.unseal)")
        recs = {}
        with gzip.open(Path(root) / "visible" / f"{split}.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                recs[r["uid"]] = {"demos": r["demos"], "test_inputs": r["test_inputs"], "sha": hashlib.sha256(line.encode()).hexdigest()}
        return cls(recs, f"arcagi1/{split}", vault)

    def uids(self):
        return list(self._records)

    def load(self, uid) -> LearnerTask:
        r = self._records[uid]
        demos = [(_grid(a), _grid(b)) for a, b in r["demos"]]
        if self._vault is not None and self._vault.role(uid) is not None:
            if len(demos) < 2:
                raise ValueError(f"{uid}: a role task needs >= 2 demonstrations")
            self._vault._put(uid, demos[-1])
            demos = demos[:-1]
        return LearnerTask(uid=uid, demos=tuple(demos), test_inputs=tuple(_grid(x) for x in r["test_inputs"]),
                           source=self.source, provenance=r["sha"])

    def load_full(self, uid):
        """Training partitions only (pretraining / meta-training): all demonstrations, no vault involvement."""
        if self._vault is not None:
            raise VaultError("load_full is for training partitions without roles")
        r = self._records[uid]
        return LearnerTask(uid=uid, demos=tuple((_grid(a), _grid(b)) for a, b in r["demos"]),
                           test_inputs=tuple(_grid(x) for x in r["test_inputs"]), source=self.source, provenance=r["sha"])
