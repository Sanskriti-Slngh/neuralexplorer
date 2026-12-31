"""Isolation audit for a stream run (S0; repeated on the first ARC-AGI-1 development stream before S1).

Checks, on a real run:
1. File access: the learner process opens no `privileged/` or `sealed/` path.
2. Data roles:
   - every vault access matches its role;
   - verifier evidence is role V, head-evaluation evidence is role E, and the two are disjoint;
   - no V1 decision uses its own proposer.
3. Reachability: nothing reachable from the Stream, except the two evidence services, is a vault, a capability, or an array equal
   to a reserved input or target (unless that grid also appears in visible data).
4. Ingestion: each role task's source record has exactly one demonstration fewer than the visible file.

This is in-process isolation: it audits the components as written. It is NOT a security sandbox: code that deliberately reaches
into the evidence services' private attributes could read reserved data. Separate-process verification is required from S2
on (reports/LOOPED_RSI_VERIFIER_SERVICE_DESIGN.md).
"""
from __future__ import annotations

import builtins
import gzip
import json

import numpy as np
import torch

from srsi_lrsi.sources import Capability, ReservedVault


def walk(obj, seen, found, arrays, depth=0, skip=()):
    if id(obj) in seen or depth > 40 or any(obj is x for x in skip):
        return
    seen.add(id(obj))
    if isinstance(obj, (ReservedVault, Capability)):
        found.append(type(obj).__name__); return
    if isinstance(obj, np.ndarray):
        arrays.append(obj); return
    if isinstance(obj, (torch.Tensor, str, bytes, int, float, bool, type(None))) or callable(obj) and not hasattr(obj, "__dict__"):
        return
    if isinstance(obj, dict):
        vals = list(obj.keys()) + list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        vals = list(obj)
    else:
        vals = list(vars(obj).values()) if hasattr(obj, "__dict__") else []
        vals += [getattr(obj, s) for s in getattr(type(obj), "__slots__", ()) if hasattr(obj, s)]
        if hasattr(obj, "__self__"):
            vals.append(obj.__self__)
    for v in vals:
        walk(v, seen, found, arrays, depth + 1, skip)


def run_audited(stream):
    """Run the stream with every file open in this (learner) process recorded."""
    opened = []
    ro, rg = builtins.open, gzip.open

    def o(f, *a, **k):
        opened.append(str(f)); return ro(f, *a, **k)

    def g(f, *a, **k):
        opened.append(str(f)); return rg(f, *a, **k)
    builtins.open, gzip.open = o, g
    try:
        stream.run()
    finally:
        builtins.open, gzip.open = ro, rg
    return opened


def audit(stream, vault, opened, raw_demo_counts):
    roles = vault.roles()
    res = {}
    res["privileged_or_sealed_opens"] = [p for p in opened if "/privileged/" in p or "/sealed/" in p]
    res["vault_access_role_mismatch"] = [a for a in vault.access_log if roles.get(a[1]) != a[0]]
    ver = {u for _, u, r in stream.verifier.evidence}; hev = {u for _, u, r in stream.heval.evidence}
    res["verifier_non_V"] = sorted(u for u in ver if roles[u] != "V")
    res["head_eval_non_E"] = sorted(u for u in hev if roles[u] != "E")
    res["V_E_overlap"] = sorted(ver & hev)
    res["v1_uses_proposer"] = [d["pos"] for d in stream.decisions if d["kind"] == "v1" and stream.uids[d["pos"]] in d["units"]]
    found, arrays = [], []
    walk(stream, set(), found, arrays, skip=(stream.verifier, stream.heval))
    res["reachable_vault_or_capability"] = found
    visible = {(a.shape, a.tobytes()) for t in stream.tasks.values() for x, y in t.demos for a in (x, y)} | \
              {(a.shape, a.tobytes()) for t in stream.tasks.values() for a in t.test_inputs}
    reach = {(a.shape, a.tobytes()) for a in arrays if a.dtype == np.int8}
    res["reachable_reserved_arrays"] = [u for u, (x, y) in vault._store.items()
                                        for a in (x, y) if (a.shape, a.tobytes()) in reach and (a.shape, a.tobytes()) not in visible]
    res["ingestion_count_mismatch"] = [u for u in stream.uids if len(stream.source._records[u]["demos"]) != raw_demo_counts[u] - 1]
    res["n_tasks"], res["n_vault_accesses"] = len(stream.uids), len(vault.access_log)
    res["passed"] = not any(v for k, v in res.items() if isinstance(v, list))
    return res


def raw_counts_arcagi1(split, uids, root):
    out = {}
    with gzip.open(root / "visible" / f"{split}.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["uid"] in uids:
                out[r["uid"]] = len(r["demos"])
    return out
