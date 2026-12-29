"""Global exclusion of every earlier evaluation grid (Task 6B open item; required before procedural grid
meta-training resumes). Covers the Task 5B-review / 5D-R isolated-operation and flood sets, 5D, 5E monitor +
final, 5F monitor + final, 5G final + ADAPT-VAL and 5H final + ADAPT-VAL (scripts.task5h.all_sets() returns
all of them cumulatively). Grid hashes use the same function as every earlier task (shape + int8 bytes).
"""
from __future__ import annotations

import functools


@functools.lru_cache(maxsize=1)
def previous_eval_hashes():
    from scripts import task5h as H
    _, ex = H.all_sets()
    return frozenset(ex)


def task_with_exclusion(lib, cls, rng, n_S, n_Q, extra=frozenset()):
    """srsi_meta.env.make_task with every earlier evaluation grid excluded (plus any extra hashes)."""
    from srsi_meta.env import make_task
    return make_task(lib, cls, rng, n_S, n_Q, exclude=previous_eval_hashes() | frozenset(extra))
