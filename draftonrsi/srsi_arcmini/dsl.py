"""Adapter to the vendored generic arc-dsl primitives (third_party/arc_dsl, MIT, pinned 635de49).

Only the generic primitives module is imported here. The ARC-AGI-1 solver programs live in
third_party/arc_dsl_audit and are imported ONLY by srsi_arcmini/leak_audit.py (decision D2);
tests/test_arcmini.py enforces that no generator or training module imports them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_P = Path(__file__).resolve().parent.parent / "third_party" / "arc_dsl"
if str(_P) not in sys.path:
    sys.path.insert(0, str(_P))
import dsl as D  # noqa: E402  (generic primitives only)


def T(a) -> tuple:
    """numpy grid -> arc-dsl grid (tuple of tuples)."""
    return tuple(tuple(int(v) for v in r) for r in np.asarray(a))


def N(g) -> np.ndarray:
    """arc-dsl grid -> numpy int8 grid."""
    return np.array(g, dtype=np.int8)


def prim(name: str, *args):
    """Apply an arc-dsl primitive to numpy/args and return numpy (for grid-valued primitives)."""
    return N(getattr(D, name)(*args))
