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

    def score(uid, preds):
        tg = targets[uid]
        if len(preds) != len(tg):
            raise ValueError(f"{uid}: expected {len(tg)} predictions, got {len(preds)}")
        return [bool(np.asarray(p).shape == t.shape and np.array_equal(np.asarray(p), t)) for p, t in zip(preds, tg)]

    def metrics(uid, preds):
        """Report-only detail: exact, dims match, and cell accuracy (fraction of target cells
        reproduced at the same position; cells outside the predicted grid count as wrong)."""
        out = []
        for p, t in zip(preds, targets[uid]):
            p = np.asarray(p)
            h, w = (min(p.shape[0], t.shape[0]), min(p.shape[1], t.shape[1])) if p.ndim == 2 else (0, 0)
            hit = int((p[:h, :w] == t[:h, :w]).sum()) if p.ndim == 2 else 0
            out.append({"exact": bool(p.shape == t.shape and np.array_equal(p, t)), "dims": p.shape == t.shape,
                        "cell": hit / t.size})
        return out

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
                    results[uid] = {"partition": part[uid], "correct": sc,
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
        self._conn.send(("submit", uid, [np.asarray(p, np.int8) for p in predictions]
                         if not isinstance(predictions, dict) else
                         {k: [np.asarray(p, np.int8) for p in v] for k, v in predictions.items()}))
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
