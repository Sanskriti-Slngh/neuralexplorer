"""Full record of a lifetime: every training example, update, generated answer and check,
plus the adapter at the end of each concept. Recording only reads; it never changes a run."""
import gzip
import json
import os

import mlx.core as mx
from mlx.utils import tree_flatten


class NullRecorder:
    def concept(self, *a): pass
    def evaluation(self, *a): pass
    def update(self, *a): pass
    def adapter(self, *a): pass


class Recorder(NullRecorder):
    def __init__(self, trace_path, adapter_dir=None):
        self.path, self.dir = trace_path, adapter_dir
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
        open(trace_path, "wb").close()  # a rerun after a crash starts a clean trace

    def _w(self, row):
        with gzip.open(self.path, "at") as f:  # one gzip member per row: readable after a crash
            f.write(json.dumps(row) + "\n")

    def concept(self, ci, c, train, iid, ood):
        ex = lambda e: {"prompt": e.prompt, "target": e.target, "answer": e.answer, "structure": e.structure,
                        "check": e.check}
        self._w({"type": "concept", "c": ci, "rule": c.fingerprint(), "names": c.names,
                 "train": [ex(e) for e in train], "eval": [ex(e) for e in iid + ood], "n_iid": len(iid)})

    def evaluation(self, ci, when, ok, outs):
        self._w({"type": "eval", "c": ci, "when": when, "ok": [int(o) for o in ok], "outputs": outs})

    def update(self, ci, step, idx, mem_prompts, weights, losses, lr, norm):
        self._w({"type": "update", "c": ci, "step": step, "idx": idx, "memory": mem_prompts, "weights": weights,
                 "losses": losses, "lr": lr, "grad_norm": norm})

    def adapter(self, ci, reasoner):
        if self.dir:
            os.makedirs(self.dir, exist_ok=True)
            mx.save_safetensors(f"{self.dir}/c{ci}.safetensors", dict(tree_flatten(reasoner.adapter())))


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]
