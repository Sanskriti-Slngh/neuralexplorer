"""Online training stream for Task 5B (fresh episodes from the validated Task 5A builders).

Mixture by EPISODE count: 30% single, 30% contrastive, 40% pairing. Within kinds, choices
rotate (single: 6 op types; contrastive: geom / recol / mixed; pairing: 3 D4 pairs) and each
chosen type is retried until accepted, so the accepted mix stays balanced. Training seeds use a
namespace disjoint from the dataset build; all 14 held-out RECOL pairs are excluded; any episode
whose (demos + query) or query input occurs in the dev / eval public files is rejected (computed
from public data only - no target access).

A unit is a list of model-visible samples (uid, k, demos, query, target) plus experimenter-only
metadata kept separately (never passed to the model).
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from srsi_env import sample as SM
from srsi_env.build import ep_hash, heldout_pairs

NAMESPACE = "srsi-env-p0-v1|train5b"
MIX = {"single": 0.30, "contrastive": 0.30, "pairing": 0.40}


def q_hash(q):
    return hashlib.sha1(np.array(q.shape, np.int16).tobytes() + q.tobytes()).hexdigest()


def exclusion_sets(data_root):
    from srsi_data.loader import ARCData
    d = ARCData(Path(data_root), verify=True)
    eps, qs = set(), set()
    for s in ("dev", "eval"):
        for e in d.episodes(s):
            eps.add(ep_hash(list(e.demos), e.queries[0])); qs.add(q_hash(e.queries[0]))
    return eps, qs


class Stream:
    def __init__(self, data_root, seed_offset=0):
        ho_dev, ho_eval = heldout_pairs()
        self.pool = [p for p in SM.ALL_PAIRS if p not in set(ho_dev) | set(ho_eval)]
        self.ex_eps, self.ex_q = exclusion_sets(data_root)
        self.seen = set()
        self.counts = Counter(); self.op_counts = Counter(); self.param_counts = Counter(); self.rejects = Counter()
        self.unit = 0; self.seed_offset = seed_offset
        self.rot = {"single": 0, "contrastive": 0, "pairing": 0}

    def _kind(self):
        tot = sum(self.counts.values()) or 1
        return min(MIX, key=lambda k: self.counts[k] / tot - MIX[k])

    def next_unit(self):
        kind = self._kind()
        r = self.rot[kind]; self.rot[kind] += 1
        while True:
            self.unit += 1
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{NAMESPACE}|{self.seed_offset}|{self.unit}".encode()).digest()[:8], "little"))
            if kind == "single":
                op = SM.OPTYPES[r % 6]
                ms, why = self._single(rng, op)
            elif kind == "contrastive":
                ms, why = self._contrastive(rng, ["geom", "recol", "mixed"][r % 3])
            else:
                ms, why = self._pairing(rng, SM.PAIRING_PAIRS[r % 3])
            if ms is None:
                self.rejects[f"{kind}:{why}"] += 1
                continue
            hs = [ep_hash(m["demos"], m["query"]) for m in ms]
            if any(h in self.ex_eps or h in self.seen for h in hs) or any(q_hash(m["query"]) in self.ex_q for m in ms):
                self.rejects[f"{kind}:dev_eval_or_duplicate"] += 1
                continue
            self.seen.update(hs)
            self.counts[kind] += len(ms)
            for m in ms:
                t = m["program"][0]
                self.op_counts[t[0] if isinstance(t, tuple) else t] += 1
                if isinstance(t, tuple):
                    self.param_counts[f"{t[1]}->{t[2]}"] += 1
            uid0 = f"t{self.seed_offset}-{self.unit}"
            samples = [(f"{uid0}-{k}", 0, tuple(m["demos"]), m["query"], m["answer"]) for k, m in enumerate(ms)]
            meta = {"kind": kind, "programs": [m["program"] for m in ms]}
            return samples, meta

    def _single(self, rng, op):
        xs = [SM.sample_grid(rng) for _ in range(int(rng.integers(3, 5)))]
        q = SM.sample_grid(rng)
        if op == "RECOL":
            ab = SM.recol_choice(rng, set(np.unique(q).tolist()) - {0}, self.pool)
            if ab is None:
                return None, "no_param"
            prog = (("RECOL",) + ab,)
        else:
            prog = (op,)
        ep, why = SM.accept_member(prog, xs, q)
        return ([ep] if ep else None), why

    def _contrastive(self, rng, kind):
        for _ in range(50):
            ms, why = SM.make_contrastive_kind(rng, self.pool, kind)
            if ms is not None:
                return ms, why
        return None, "contrastive_exhausted"

    def _pairing(self, rng, pair):
        for _ in range(50):
            ms, why = SM.make_pairing(rng, pair)
            if ms is not None:
                return ms, why
        return None, "pairing_exhausted"

    def report(self):
        return {"episodes_by_kind": dict(self.counts), "op_counts": dict(self.op_counts),
                "recol_param_counts": dict(self.param_counts), "rejections": dict(self.rejects), "units": self.unit}


def producer(data_root, q, n_shards, shard_episodes, seed_offset, stop_event):
    """Background process: put lists of units (each a list of samples) onto q."""
    import time
    st = Stream(data_root, seed_offset)
    for _ in range(n_shards):
        if stop_event.is_set():
            break
        shard, n = [], 0
        while n < shard_episodes:
            s, _ = st.next_unit()
            shard.append(s); n += len(s)
        q.put(("shard", shard, {**st.report(), "producer_cpu": time.process_time()}))
    q.put(("done", None, {**st.report(), "producer_cpu": time.process_time()}))
