"""Out-of-process evaluator: the learning mechanism never holds evaluation targets.

    from srsi_data.evaluator import start_evaluator
    learner, control = start_evaluator(root, "rsi")          # experimenter side
    # hand `learner` (submit-only) to the learning mechanism
    r = learner.submit(uid, [pred, ...])                     # feedback per partition
    r = learner.submit(uid, {"loops=4": [pred], "loops=16": [pred]})   # named variants
    control.close()                                          # learner port stops working
    report = control.report()                                # scores, only after close
    control.shutdown()

The evaluator runs in its own process (spawn) and is the only process that loads the
target file of its split. The learner port can only send `submit`; it has no log, no
targets and no report. Feedback per partition comes from the dataset config:
'targets' (correctness + targets), 'score' (correctness only) or 'none' (receipt only).
Each uid may be submitted once. The control port, kept by the experimenter, closes the
learner channel and then releases the per-uid results.
"""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np

UNSEAL_PHRASE = "final-transfer-evaluation"


def _serve(root, split, unseal, learner_conn, control_conn):
    from srsi_data import privileged  # only the evaluator process loads targets
    from srsi_data.loader import ARCData
    d = ARCData(root)
    targets = privileged.load_targets(d, split, unseal=unseal, purpose="evaluator")
    part = d.partitions(split)
    fb, default = d.C.FEEDBACK, d.C.DEFAULT_FEEDBACK
    results, closed = {}, False

    from srsi_data.metrics import dim_preserving, query_metrics
    qshape = {e.uid: [q.shape for q in e.queries] for e in d.episodes(split)}  # public data

    def unpack(p):
        """A prediction is a grid, or {'grid': grid, 'canvas': uncropped canvas}."""
        if isinstance(p, dict):
            return np.asarray(p["grid"]), (None if p.get("canvas") is None else np.asarray(p["canvas"]))
        return np.asarray(p), None

    def score(uid, preds):
        tg = targets[uid]
        if len(preds) != len(tg):
            raise ValueError(f"{uid}: expected {len(tg)} predictions, got {len(preds)}")
        return [bool(g.shape == t.shape and np.array_equal(g, t)) for (g, _), t in zip(map(unpack, preds), tg)]

    def metrics(uid, preds):
        """Report-only detail, srsi_data.metrics definitions (target-dependent; evaluator only)."""
        return [query_metrics(g, t, c, extended=True) for (g, c), t in zip(map(unpack, preds), targets[uid])]

    def query_info(uid):
        return [{"dim_preserving": dim_preserving(s, t), "target_shape": list(t.shape)}
                for s, t in zip(qshape[uid], targets[uid])]

    while True:
        conns = [control_conn] + ([] if closed else [learner_conn])
        for c in mp.connection.wait(conns):
            try:
                msg = c.recv()
            except EOFError:
                if c is control_conn:
                    return
                closed = True
                continue
            if c is learner_conn:
                if msg[0] != "submit":
                    c.send(("error", "learner port may only submit")); continue
                _, uid, preds = msg
                try:
                    if uid not in targets:
                        raise KeyError(f"unknown uid {uid} for split {split}")
                    if uid in results:
                        raise PermissionError(f"{uid} already scored; resubmission is not allowed")
                    variants = preds if isinstance(preds, dict) else {"_": preds}
                    sc = {k: score(uid, v) for k, v in variants.items()}
                    results[uid] = {"partition": part[uid], "correct": sc, "queries": query_info(uid),
                                    "metrics": {k: metrics(uid, v) for k, v in variants.items()}}
                    mode = fb.get(part[uid], default)
                    if mode == "none":
                        out = {"recorded": True}
                    else:
                        out = {"correct": sc if isinstance(preds, dict) else sc["_"]}
                        if mode == "targets":
                            out["targets"] = tuple(t.copy() for t in targets[uid])
                    c.send(("ok", out))
                except Exception as e:  # report the error, keep serving
                    c.send(("error", f"{type(e).__name__}: {e}"))
            else:
                if msg[0] == "close":
                    closed = True; learner_conn.close(); c.send(("ok", True))
                elif msg[0] == "report":
                    if not closed:
                        c.send(("error", "close() before report()"))
                    else:
                        c.send(("ok", results))
                elif msg[0] == "shutdown":
                    c.send(("ok", True)); return


class LearnerPort:
    """Submit-only handle given to the learning mechanism."""
    __slots__ = ("_conn",)

    def __init__(self, conn):
        self._conn = conn

    def submit(self, uid, predictions):
        def enc(p):
            if isinstance(p, dict):
                return {"grid": np.asarray(p["grid"], np.int8),
                        "canvas": None if p.get("canvas") is None else np.asarray(p["canvas"], np.int8)}
            return np.asarray(p, np.int8)
        self._conn.send(("submit", uid, [enc(p) for p in predictions] if not isinstance(predictions, dict)
                         else {k: [enc(p) for p in v] for k, v in predictions.items()}))
        status, out = self._conn.recv()
        if status != "ok":
            raise PermissionError(out) if "already" in out or "may only" in out else RuntimeError(out)
        return out


class ControlPort:
    """Experimenter-side handle: close the learner channel, then read results."""

    def __init__(self, conn, proc):
        self._conn, self._proc = conn, proc

    def _ask(self, *msg):
        self._conn.send(msg)
        status, out = self._conn.recv()
        if status != "ok":
            raise PermissionError(out)
        return out

    def close(self):
        return self._ask("close")

    def report(self):
        return self._ask("report")

    def shutdown(self):
        try:
            self._ask("shutdown")
        finally:
            self._proc.join(timeout=10)


def start_evaluator(root, split, unseal: str | None = None):
    from srsi_data.loader import ARCData
    d = ARCData(root, verify=False)
    if split in d.C.SEALED_SPLITS and unseal != UNSEAL_PHRASE:
        raise PermissionError(f"'{split}' is sealed; pass unseal='{UNSEAL_PHRASE}' only for the final run")
    ctx = mp.get_context("spawn")
    l_parent, l_child = ctx.Pipe()
    c_parent, c_child = ctx.Pipe()
    p = ctx.Process(target=_serve, args=(str(Path(root)), split, unseal, l_child, c_child), daemon=True)
    p.start()
    l_child.close(); c_child.close()
    return LearnerPort(l_parent), ControlPort(c_parent, p)
