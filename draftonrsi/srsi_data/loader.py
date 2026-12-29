"""Loader for srsi-arctgi-v1 with enforced separation of model-visible and privileged data.

    from srsi_data.loader import ARCData
    d = ARCData()                                   # data/arctgi_v2 (ARCData(V1_ROOT) for v1)
    eps = d.episodes("base", "train")               # model-visible Episode objects
    batch = d.padded(eps, canvas=10)                # arrays + padding masks
    y = d.training_targets("base", "train")         # only for TRAINABLE partitions
    oracle = d.oracle("rsi")                        # predict-then-reveal for everything else
    res = oracle.submit(uid, [pred_grid, ...])      # feedback depends on the partition:
        # v2: adapt/lifetime_prefix -> correctness + targets; update_val -> correctness only;
        #     eval/heldout_instances -> receipt only (scores via oracle.close(); oracle.report())
        # v1: adapt/lifetime_prefix -> correctness + targets; everything else -> correctness
    sealed = d.oracle("final_transfer", unseal="final-transfer-evaluation")

Model-visible: demonstration input/output grids, query input grids, grid shapes and masks.
Never in Episode: query targets or their shapes, generator id, family, seed, taskvars,
rule text, partition labels, difficulty features.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from srsi_data import config

V1_ROOT = Path(__file__).resolve().parent.parent / "data" / "arctgi_v1"
V2_ROOT = Path(__file__).resolve().parent.parent / "data" / "arctgi_v2"
DEFAULT_ROOT = V2_ROOT
UNSEAL_PHRASE = "final-transfer-evaluation"
PAD = -1


@dataclass(frozen=True)
class Episode:
    """Model-visible view of one episode. Grids are read-only int8 arrays."""
    uid: str
    demos: tuple          # ((input, output), ...)
    queries: tuple        # (input, ...)

    def __post_init__(self):
        for g in [x for p in self.demos for x in p] + list(self.queries):
            g.setflags(write=False)


class _Ragged:
    def __init__(self, z):
        self.grids, self.shapes, self.offsets = z["grids"], z["shapes"], z["offsets"]

    def get(self, i):
        h, w = self.shapes[i]
        o = self.offsets[i]
        return self.grids[o:o + h * w].reshape(h, w).copy()


class ARCData:
    def __init__(self, root: str | Path = DEFAULT_ROOT, verify: bool = True):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.C = config.load(self.manifest["dataset"])
        if verify:
            self.verify_hashes()
        self._pub = {}

    # ------------------------------------------------------------- integrity
    def verify_hashes(self):
        for rel, h in self.manifest["file_sha256"].items():
            p = self.root / rel
            if hashlib.sha256(p.read_bytes()).hexdigest() != h:
                raise RuntimeError(f"hash mismatch: {rel}")

    @property
    def splits(self):
        return list(self.manifest["splits"])

    # ------------------------------------------------------------- model-visible
    def _public(self, split):
        if split not in self._pub:
            z = np.load(self.root / "public" / f"{split}.npz", allow_pickle=False)
            self._pub[split] = {k: z[k] for k in z.files}
        return self._pub[split]

    def uids(self, split, partition=None):
        z = self._public(split)
        m = np.ones(len(z["uid"]), bool) if partition is None else z["partition"] == partition
        return [str(u) for u in z["uid"][m]]

    def episodes(self, split, partition=None, uids=None) -> list[Episode]:
        z = self._public(split)
        rg = _Ragged(z)
        index = {str(u): i for i, u in enumerate(z["uid"])}
        sel = uids if uids is not None else self.uids(split, partition)
        out = []
        for u in sel:
            i = index[u]
            nd, nq = int(z["n_demo"][i]), int(z["n_query"][i])
            demos = tuple((rg.get(z["demo_in"][i, j]), rg.get(z["demo_out"][i, j])) for j in range(nd))
            queries = tuple(rg.get(z["query_in"][i, k]) for k in range(nq))
            out.append(Episode(u, demos, queries))
        return out

    @staticmethod
    def padded(episodes, canvas: int = 30, max_demo: int = 6, max_query: int = 3):
        """Pad to a fixed canvas. Returns grids filled with PAD=-1 outside each grid, boolean
        cell masks, true shapes, and slot masks. Query *target* shapes are not included."""
        E = len(episodes)
        di = np.full((E, max_demo, canvas, canvas), PAD, np.int8); do = di.copy()
        qi = np.full((E, max_query, canvas, canvas), PAD, np.int8)
        dish = np.zeros((E, max_demo, 2), np.int16); dosh = dish.copy(); qish = np.zeros((E, max_query, 2), np.int16)
        dslot = np.zeros((E, max_demo), bool); qslot = np.zeros((E, max_query), bool)
        for e, ep in enumerate(episodes):
            for j, (a, b) in enumerate(ep.demos):
                for arr, sh, g in ((di, dish, a), (do, dosh, b)):
                    if max(g.shape) > canvas:
                        raise ValueError(f"{ep.uid}: grid {g.shape} exceeds canvas {canvas}")
                    arr[e, j, :g.shape[0], :g.shape[1]] = g; sh[e, j] = g.shape
                dslot[e, j] = True
            for k, q in enumerate(ep.queries):
                if max(q.shape) > canvas:
                    raise ValueError(f"{ep.uid}: grid {q.shape} exceeds canvas {canvas}")
                qi[e, k, :q.shape[0], :q.shape[1]] = q; qish[e, k] = q.shape; qslot[e, k] = True
        return {"uid": [ep.uid for ep in episodes],
                "demo_in": di, "demo_out": do, "query_in": qi,
                "demo_in_mask": di != PAD, "demo_out_mask": do != PAD, "query_in_mask": qi != PAD,
                "demo_in_shape": dish, "demo_out_shape": dosh, "query_in_shape": qish,
                "demo_slot": dslot, "query_slot": qslot}

    # ------------------------------------------------------------- targets
    def _targets(self, split):
        sealed = split in self.C.SEALED_SPLITS
        p = self.root / ("sealed" if sealed else "targets") / (f"{split}_targets.npz" if sealed else f"{split}.npz")
        z = np.load(p, allow_pickle=False)
        rg = _Ragged(z)
        out = {}
        for i, u in enumerate(z["uid"]):
            out[str(u)] = tuple(rg.get(j) for j in z["query_out"][i] if j >= 0)
        return out

    def training_targets(self, split, partition):
        """Query targets for supervised training. Allowed only for TRAINABLE partitions."""
        if (split, partition) not in self.C.TRAINABLE:
            raise PermissionError(f"targets of ({split}, {partition}) are evaluation-only; use oracle()")
        t = self._targets(split)
        return {u: t[u] for u in self.uids(split, partition)}

    def oracle(self, split, unseal: str | None = None):
        if split in self.C.SEALED_SPLITS and unseal != UNSEAL_PHRASE:
            raise PermissionError(f"'{split}' is sealed; pass unseal='{UNSEAL_PHRASE}' only for the final run")
        z = self._public(split)
        part = {str(u): str(p) for u, p in zip(z["uid"], z["partition"])}
        return Oracle(split, self._targets(split), part, self.C.FEEDBACK, self.C.DEFAULT_FEEDBACK)

    # ------------------------------------------------------------- privileged
    def research_metadata(self, split):
        """Research-only metadata (generator, family, seed, taskvars, difficulty). Never feed to a model."""
        rows = [json.loads(line) for line in open(self.root / "privileged" / f"{split}.jsonl")]
        return {r["uid"]: r for r in rows}

    def streams(self):
        return json.loads((self.root / "streams.json").read_text())


class Oracle:
    """Predict-then-reveal scorer. Each episode may be submitted once.

    Feedback per partition comes from the dataset config: 'targets' (correctness + targets),
    'score' (correctness only) or 'none' (receipt only; per-partition accuracy is released by
    report() once close() has been called, i.e. after the learning mechanism is done)."""

    def __init__(self, split, targets, partitions, feedback=None, default="score"):
        self.split, self._t, self._part = split, targets, partitions
        self.feedback = dict(feedback or {"adapt": "targets", "lifetime_prefix": "targets"})
        self.default = default
        self.log, self._seen, self.closed = [], set(), False

    def mode(self, uid):
        return self.feedback.get(self._part[uid], self.default)

    def close(self):
        self.closed = True

    def report(self):
        if not self.closed:
            raise PermissionError("close() the oracle before reading evaluation scores")
        by = {}
        for r in self.log:
            by.setdefault(r["partition"], []).extend(r["correct"])
        return {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in by.items()}

    def submit(self, uid, predictions):
        if self.closed:
            raise PermissionError("oracle closed")
        if uid in self._seen:
            raise PermissionError(f"{uid} already scored; resubmission is not allowed")
        tg = self._t[uid]
        if len(predictions) != len(tg):
            raise ValueError(f"{uid}: expected {len(tg)} predictions")
        correct = [bool(np.asarray(p).shape == t.shape and np.array_equal(np.asarray(p), t))
                   for p, t in zip(predictions, tg)]
        rec = {"uid": uid, "correct": correct, "partition": self._part[uid]}
        self.log.append(rec); self._seen.add(uid)
        m = self.mode(uid)
        if m == "none":
            return {"recorded": True}
        out = {"correct": correct}
        if m == "targets":
            out["targets"] = tuple(t.copy() for t in tg)
        return out

    def accuracy(self):
        if any(self.mode(r["uid"]) == "none" for r in self.log) and not self.closed:
            raise PermissionError("close() the oracle before reading evaluation scores")
        c = [x for r in self.log for x in r["correct"]]
        return float(np.mean(c)) if c else float("nan")
