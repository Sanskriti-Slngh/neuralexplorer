"""Learner-visible task sources, the reserved-demonstration vault, and role capabilities (S0 plan §3.2).

Isolation is enforced at INGESTION (revision after the S0 code review):
- `open_stream(partition, roles)` reads the visible file once. For every role task it splits the last demonstration h(sigma)
  off BEFORE anything is stored. The `TaskSource` keeps only the learner-visible demonstrations; the reserved pairs go only into
  a new `ReservedVault`.
- The source holds no reference to the vault and no raw file lines (a sha256 provenance tag only).
- A training source (`TaskSource.arcmini(partition)`, no roles) has no vault at all.
- `ReservedVault.open(cap, uid)` returns h(sigma) only for a capability of the task's own role.
  - Exactly one capability per role is issued, to the Verifier (V) or the HeadEvaluator (E).
  - Every access is logged.
- This is in-process isolation, enforced by construction and audited by tests (srsi_lrsi.audit, tests 18-22). It is NOT a
  security sandbox: code that deliberately reaches into the evidence services' private attributes could read reserved data.
  Separate-process verification is required before S2 (reports/LOOPED_RSI_VERIFIER_SERVICE_DESIGN.md).
- Test OUTPUTS are never read here. Only the evaluator process (srsi_lrsi.evaluator) and, for training partitions only, the
  meta-trainer (srsi_lrsi.metatrain) open privileged files.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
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
    """Holds the reserved demonstrations, filled once at ingestion. There is no method to add pairs later."""

    def __init__(self, roles: dict, reserved: dict):
        self._roles = dict(roles)                     # uid -> "V" | "E"
        self._store = {u: (x.copy(), y.copy()) for u, (x, y) in reserved.items()}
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

    def open(self, cap, uid, purpose=""):
        if not isinstance(cap, Capability) or cap._token is not self._tokens.get(cap.role):
            raise VaultError("invalid capability")
        if self._roles.get(uid) != cap.role:
            raise VaultError(f"capability {cap.role} cannot open {uid} (role {self._roles.get(uid)})")
        if uid not in self._store:
            raise VaultError(f"{uid} has no reserved demonstration")
        self.access_log.append((cap.role, uid, purpose))
        x, y = self._store[uid]
        return x.copy(), y.copy()

    def roles(self):
        """A plain copy of the public role table (holding it gives no access to the vault)."""
        return dict(self._roles)

    def role(self, uid):
        """For the evidence services, which hold the vault; the Stream uses its own copy of the table instead."""
        return self._roles.get(uid)


class TaskSource:
    """Learner-visible records only. Built by `open_stream` (with roles) or `TaskSource.arcmini/arcagi1` (training, no roles)."""

    def __init__(self, records: dict, source: str, has_roles: bool):
        self._records, self.source, self.has_roles = records, source, has_roles

    @staticmethod
    def _read_arcmini(partition, root, check_manifest):
        path = Path(root) / "visible" / f"{partition}.jsonl.gz"
        if check_manifest:
            man = json.loads((Path(root) / "manifest.json").read_text())
            want = man["files"].get(f"visible/{partition}.jsonl.gz")
            if want is None or _sha(path) != want:
                raise RuntimeError(f"ARC-Mini v3 {partition}: file does not match manifest.json")
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                yield r["uid"], r["demos"], [r["query"]], hashlib.sha256(line.encode()).hexdigest()

    @staticmethod
    def _read_arcagi1(split, root):
        if split not in ("training", "dev"):
            raise VaultError("ARC-AGI-1 confirmation tasks are sealed (srsi_lrsi.ingest_arcagi1.unseal)")
        with gzip.open(Path(root) / "visible" / f"{split}.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                yield r["uid"], r["demos"], r["test_inputs"], hashlib.sha256(line.encode()).hexdigest()

    @classmethod
    def _build(cls, rows, name, roles=None, reserved_transform=None):
        recs, reserved = {}, {}
        for uid, demos, tests, sha in rows:
            demos = [(_grid(a), _grid(b)) for a, b in demos]
            if roles is not None and uid in roles:
                if len(demos) < 2:
                    raise ValueError(f"{uid}: a role task needs >= 2 demonstrations")
                pair = demos[-1]
                if reserved_transform is not None:                 # isolation tests only: substitute the reserved content
                    pair = reserved_transform(uid, pair)
                reserved[uid] = pair
                demos = demos[:-1]                                  # the reserved pair never enters the source
            recs[uid] = {"demos": tuple(demos), "test_inputs": tuple(_grid(x) for x in tests), "sha": sha}
        src = cls(recs, name, roles is not None)
        return (src, ReservedVault(roles, reserved)) if roles is not None else src

    @classmethod
    def arcmini(cls, partition, root=ARCMINI_ROOT, check_manifest=True):
        """A training source (no roles, no vault): all demonstrations are visible."""
        return cls._build(cls._read_arcmini(partition, root, check_manifest), f"arcmini_v3/{partition}")

    @classmethod
    def arcagi1(cls, split, root=ARCAGI1_ROOT):
        return cls._build(cls._read_arcagi1(split, root), f"arcagi1/{split}")

    def uids(self):
        return list(self._records)

    def load(self, uid) -> LearnerTask:
        r = self._records[uid]
        return LearnerTask(uid=uid, demos=tuple((x.copy(), y.copy()) for x, y in r["demos"]),
                           test_inputs=tuple(x.copy() for x in r["test_inputs"]), source=self.source, provenance=r["sha"])

    def load_full(self, uid):
        """Training sources only (pretraining / meta-training): every demonstration."""
        if self.has_roles:
            raise VaultError("load_full is for training sources without roles")
        return self.load(uid)


def open_stream(partition, roles, root=ARCMINI_ROOT, reserved_transform=None):
    """A stream source and its vault. The reserved demonstration of each role task is split off at ingestion."""
    rows = TaskSource._read_arcmini(partition, root, True)
    rows = [r for r in rows if r[0] in roles]                       # only the stream's tasks are ingested
    return TaskSource._build(rows, f"arcmini_v3/{partition}", roles=roles, reserved_transform=reserved_transform)


def open_stream_arcagi1(split, roles, root=ARCAGI1_ROOT, reserved_transform=None):
    rows = [r for r in TaskSource._read_arcagi1(split, root) if r[0] in roles]
    return TaskSource._build(rows, f"arcagi1/{split}", roles=roles, reserved_transform=reserved_transform)
