"""Task 5B training machinery (CPU, no GPU, no eval-pool access)."""
import random
from collections import Counter

import numpy as np
import torch

from scripts.task5b_train import loss_per_example, lr_at, pack_units
from srsi_env.build import ep_hash, heldout_pairs
from srsi_env.stream import Stream, exclusion_sets, q_hash
from srsi_model.data import collate, sample_length

DATA = "data/env_p0_v1"


def test_per_example_loss_normalisation():
    big = ("a", 0, (), np.zeros((2, 2), np.int8), np.ones((8, 8), np.int8))
    small = ("b", 0, (), np.zeros((2, 2), np.int8), np.ones((1, 1), np.int8))
    b = collate([big, small], 10, "cpu")
    cells = torch.zeros(2, 10, 10, 10); cells[0, ..., 1] = 5.0   # example 0 nearly right, example 1 uniform
    hl = torch.zeros(2, 30); wl = torch.zeros(2, 30)
    loss, cell, size = loss_per_example((cells, hl, wl), b)
    ce0 = torch.nn.functional.cross_entropy(cells[0, :8, :8].reshape(-1, 10), torch.ones(64, dtype=torch.long))
    ce1 = torch.nn.functional.cross_entropy(cells[1, :1, :1].reshape(-1, 10), torch.ones(1, dtype=torch.long))
    assert torch.allclose(cell, (ce0 + ce1) / 2, atol=1e-5)          # each example weighs the same
    assert torch.allclose(size, torch.tensor(2 * np.log(30.0), dtype=torch.float32), atol=1e-4)


def test_lr_schedule():
    assert abs(lr_at(0, 1000, 1e-3, 1e-4, 0.05) - 1e-3 / 50) < 1e-12
    assert abs(lr_at(1000, 1000, 1e-3, 1e-4, 0.05) - 1e-4) < 1e-12


def test_stream_and_packing():
    st = Stream(DATA, seed_offset=99)
    units = [st.next_unit() for _ in range(120)]
    rep = st.report()
    tot = sum(rep["episodes_by_kind"].values())
    shares = {k: v / tot for k, v in rep["episodes_by_kind"].items()}
    assert abs(shares["single"] - 0.3) < 0.05 and abs(shares["contrastive"] - 0.3) < 0.06 and abs(shares["pairing"] - 0.4) < 0.06
    ho = set(map(tuple, heldout_pairs()[0])) | set(map(tuple, heldout_pairs()[1]))
    ex_eps, ex_q = exclusion_sets(DATA)
    for samples, meta in units:
        assert set(meta) == {"kind", "programs"}
        for s in samples:
            assert len(s) == 5 and isinstance(s[2], tuple)        # (uid, k, demos, query, target): no metadata
            assert ep_hash(list(s[2]), s[3]) not in ex_eps and q_hash(s[3]) not in ex_q
        for p in meta["programs"]:
            if isinstance(p[0], tuple):
                assert tuple(p[0][1:]) not in ho
    ops = Counter(k for k in rep["op_counts"])
    assert {"R", "H", "V", "S", "C", "RECOL"} <= set(rep["op_counts"])
    groups = [u for u, _ in units]
    batches = pack_units(groups, 8192, random.Random(0))
    flat = [s[0] for b in batches for s in b]
    assert sorted(flat) == sorted(s[0] for u in groups for s in u)       # every sample exactly once
    where = {s: i for i, b in enumerate(batches) for s in (x[0] for x in b)}
    assert all(len({where[s[0]] for s in u}) == 1 for u in groups)       # groups never split across batches
    for b in batches:
        L = max(sample_length(s, 10) for s in b)
        assert L * len(b) <= 8192 or len(b) <= 3
