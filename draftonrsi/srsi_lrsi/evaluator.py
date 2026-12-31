"""Out-of-process evaluator for looped-RSI streams (pattern of srsi_data/evaluator.py).

The evaluator process is the only process that opens test outputs (privileged files).

Learner port:
- `submit(uid, attempts)`: the primary score. At most 2 attempts; once per uid; returns a receipt only.
- `checkpoint(tag, uid, attempts)`: retention re-solves and alignment probes. Receipt only; repeatable per (tag, uid).

Control port:
- `close()` stops the learner channel; `report()` then returns the scores; `shutdown()` ends the process.
"""
from __future__ import annotations

import gzip
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np


def _load_targets(spec):
    """spec: list of (kind, path). kind 'arcmini' (privileged jsonl with 'target') or 'arcagi1' (privileged jsonl, 'test_outputs')."""
    out = {}
    for kind, path in spec:
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if kind == "arcmini":
                    out[r["uid"]] = [np.asarray(r["target"], dtype=np.int8)]
                else:
                    out[r["uid"]] = [np.asarray(t, dtype=np.int8) for t in r["test_outputs"]]
    return out


def _serve(spec, conn_l, conn_c):
    targets = _load_targets(spec)
    primary, checkpoints, closed = {}, {}, False

    def score(uid, attempts):
        """attempts: per test input, a list of <= 2 candidate grids (or None). pass@2 per test input."""
        tg = targets[uid]
        if len(attempts) != len(tg):
            raise ValueError(f"{uid}: {len(tg)} test inputs, got {len(attempts)}")
        res = []
        for cands, t in zip(attempts, tg):
            ok = [c is not None and np.asarray(c).shape == t.shape and np.array_equal(np.asarray(c), t) for c in cands[:2]]
            res.append({"pass2": bool(any(ok)), "first": bool(ok[0]) if ok else False})
        return res

    while True:
        for conn, side in ((conn_l, "l"), (conn_c, "c")):
            if not conn.poll(0.01):
                continue
            msg = conn.recv()
            op = msg[0]
            try:
                if side == "l":
                    if closed:
                        conn.send(("error", "closed")); continue
                    if op == "submit":
                        _, uid, att = msg
                        if uid in primary:
                            conn.send(("error", f"{uid} already submitted")); continue
                        if uid not in targets:
                            conn.send(("error", f"unknown uid {uid}")); continue
                        primary[uid] = score(uid, att)
                        conn.send(("receipt", uid))
                    elif op == "checkpoint":
                        _, tag, uid, att = msg
                        checkpoints.setdefault(tag, {})[uid] = score(uid, att)
                        conn.send(("receipt", tag, uid))
                    else:
                        conn.send(("error", f"learner port cannot {op}"))
                else:
                    if op == "close":
                        closed = True; conn.send(("ok",))
                    elif op == "report":
                        conn.send(("report", {"primary": primary, "checkpoints": checkpoints}) if closed else ("error", "close first"))
                    elif op == "shutdown":
                        conn.send(("ok",)); return
            except Exception as e:                     # noqa: BLE001 - errors go back to the caller
                conn.send(("error", repr(e)))


class LearnerPort:
    """Submit-only. Holds no targets and no reports."""

    def __init__(self, conn):
        self._c = conn

    def _ask(self, *msg):
        self._c.send(msg)
        r = self._c.recv()
        if r[0] == "error":
            raise RuntimeError(r[1])
        return r

    @staticmethod
    def _enc(attempts):
        return [[None if c is None else np.asarray(c, dtype=np.int8) for c in cands] for cands in attempts]

    def submit(self, uid, attempts):
        return self._ask("submit", uid, self._enc(attempts))

    def checkpoint(self, tag, uid, attempts):
        return self._ask("checkpoint", tag, uid, self._enc(attempts))


class ControlPort:
    def __init__(self, conn, proc):
        self._c, self._p = conn, proc

    def _ask(self, *msg):
        self._c.send(msg)
        r = self._c.recv()
        if r[0] == "error":
            raise RuntimeError(r[1])
        return r

    def close(self):
        return self._ask("close")

    def report(self):
        return self._ask("report")[1]

    def shutdown(self):
        self._ask("shutdown")
        self._p.join(timeout=10)


def start(spec):
    """spec: [(kind, privileged_path)]. Returns (LearnerPort, ControlPort). Uses 'spawn': the child starts from a clean interpreter."""
    ctx = mp.get_context("spawn")
    l_a, l_b = ctx.Pipe(); c_a, c_b = ctx.Pipe()
    p = ctx.Process(target=_serve, args=([(k, str(Path(x))) for k, x in spec], l_b, c_b), daemon=True)
    p.start()
    return LearnerPort(l_a), ControlPort(c_a, p)


def arcmini_spec(partition, root=None):
    from srsi_lrsi.sources import ARCMINI_ROOT
    return [("arcmini", Path(root or ARCMINI_ROOT) / "privileged" / f"{partition}.jsonl.gz")]
