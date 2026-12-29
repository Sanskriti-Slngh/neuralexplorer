"""Thin, seeded wrapper around the pinned ARC-TGI checkout (third_party/arc_tgi).

The upstream code is used unmodified. Every episode is produced by seeding
Python's `random` and NumPy's legacy global RNG with one integer and calling the
generator's own `create_grids()`. Nothing here resizes, crops or edits grids.
"""
from __future__ import annotations

import hashlib
import importlib.util
import random
import re
import signal
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TGI_ROOT = ROOT / "third_party" / "arc_tgi"
MINI_DIR = TGI_ROOT / "Generators" / "ARC-Mini"
PINNED_COMMIT = "a614132ff5b2cb3628063d541e7cbd74a2cd2edb"
REPO_URL = "https://github.com/Omega-Reasoning/ARC-Task-Generators-Inventory"

_CACHE: dict[str, object] = {}


def _ensure_path():
    p = str(TGI_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


GEN_DIR = TGI_ROOT / "Generators"
CATEGORY_DIRS = {"ARC-Mini": ["ARC-Mini"],
                 "ARC-AGI-1": ["ARC-AGI-1/Train", "ARC-AGI-1/Eval"],
                 "ARC-AGI-2": ["ARC-AGI-2/Train", "ARC-AGI-2/Eval"]}


def list_generators(category: str = "ARC-Mini") -> list[str]:
    """Generator ids are paths relative to Generators/ without .py, e.g. 'ARC-AGI-1/Train/task0b148d64'.
    For ARC-Mini the bare stem is also accepted by load_generator."""
    out = []
    for d in CATEGORY_DIRS[category]:
        out += [f"{d}/{p.stem}" for p in (GEN_DIR / d).glob("task*.py")]
    return sorted(out)


def category_of(gen_id: str) -> str:
    if "/" not in gen_id or gen_id.startswith("ARC-Mini/"):
        return "ARC-Mini"
    return gen_id.split("/")[0]


def family_of(gen_id: str) -> str:
    """Upstream variants (suffix _1, _new, -new, ...) of one task share a family."""
    stem = gen_id.split("/")[-1]
    base = re.split(r"[_-]", stem)[0]
    cat = category_of(gen_id)
    # ARC-AGI-1 and ARC-AGI-2 generators are named by the ARC task hash; the same hash in
    # both categories is the same underlying task, so they share one family.
    return f"ARC:{base}" if cat != "ARC-Mini" else f"ARC-Mini:{base}"


def load_generator(gen_id: str):
    """Instantiate the ARCTaskGenerator subclass defined in Generators/ARC-Mini/<gen_id>.py."""
    if gen_id in _CACHE:
        return _CACHE[gen_id]
    _ensure_path()
    from Framework.arc_task_generator import ARCTaskGenerator  # noqa: E402

    rel = gen_id if "/" in gen_id else f"ARC-Mini/{gen_id}"
    path = GEN_DIR / f"{rel}.py"
    modname = "tgi_gen_" + re.sub(r"\W", "_", rel)
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = [v for v in vars(mod).values()
           if isinstance(v, type) and issubclass(v, ARCTaskGenerator) and v is not ARCTaskGenerator
           and v.__module__ == mod.__name__]
    if len(cls) != 1:
        raise ValueError(f"{gen_id}: expected one generator class, found {len(cls)}")
    gen = cls[0]()
    _CACHE[gen_id] = gen
    return gen


class GenTimeout(Exception):
    pass


@contextmanager
def time_limit(seconds: float):
    def handler(signum, frame):
        raise GenTimeout()
    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def derive_seed(*parts) -> int:
    """Stable 31-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def to_grid(a) -> np.ndarray:
    g = np.asarray(a)
    if g.ndim != 2:
        raise ValueError(f"grid has ndim {g.ndim}")
    if not np.issubdtype(g.dtype, np.integer):
        if not np.all(np.equal(np.mod(g, 1), 0)):
            raise ValueError("non-integer grid values")
    return g.astype(np.int8)


def generate_raw(gen_id: str, seed: int, timeout: float = 5.0):
    """Run the upstream generator once under `seed`.

    Returns (taskvars, train_pairs, test_pairs) with pairs as lists of (input, output) int8 arrays.
    """
    gen = load_generator(gen_id)
    random.seed(seed)
    np.random.seed(seed)
    with time_limit(timeout):
        taskvars, data = gen.create_grids()
    train = [(to_grid(p["input"]), to_grid(p["output"])) for p in data["train"]]
    test = [(to_grid(p["input"]), to_grid(p["output"])) for p in data["test"]]
    return taskvars, train, test


def reasoning_templates(gen_id: str) -> dict:
    """Upstream natural-language rule description (privileged; never model-visible)."""
    gen = load_generator(gen_id)
    return {"input": list(gen.input_reasoning_chain),
            "transformation": list(gen.transformation_reasoning_chain)}
