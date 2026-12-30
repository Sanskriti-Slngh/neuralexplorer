"""Leakage audit against Stage-2 ARC-AGI-1 task logic (decision D2). The ONLY module that imports the audit-only arc-dsl
solvers (third_party/arc_dsl_audit/solvers.py); no generator, training or learner module imports it (tests/test_arcmini.py).
No ARC data is read: only solver CODE is executed, on our own grids and on synthetic probes.

Targets: the v2 Stage-2 lifetime tasks, rsi (8) + inter_transfer (4), all ARC-AGI-1 Train tasks.
Tests: (a) does a solver solve our episodes (all demos + query)? (b) random-probe agreement; (c) TARGETED structural probes:
inputs the solver itself accepts non-trivially (it runs and changes the grid), on which our programs and the solver are compared;
(d) code-level primitive overlap. Random-probe agreement alone is NOT proof of semantic non-equivalence (reviewer)."""
from __future__ import annotations

import importlib.util
import re
import signal
import sys
from pathlib import Path

import numpy as np

from srsi_arcmini import families as F
from srsi_arcmini.dsl import N, T
from srsi_arcmini.episodes import _apply, rng_for
from srsi_arcmini.sampling import colours, sparse

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["0520fde7", "ce4f8723", "08ed6ac7", "7fe24cdd", "d13f3404", "4093f84a", "f25fbde4", "f9012d9b",     # rsi
         "9dfd6313", "d2abd087", "e3497940", "a61ba2ce"]                                                      # inter_transfer


def load_solvers():
    p = str(ROOT / "third_party" / "arc_dsl")
    if p not in sys.path:
        sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("arc_dsl_audit_solvers", ROOT / "third_party" / "arc_dsl_audit" / "solvers.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return {t: getattr(mod, f"solve_{t}") for t in TASKS}, mod


class _TO(Exception):
    pass


def run_solver(fn, g, seconds=1):
    def h(*_):
        raise _TO()
    old = signal.signal(signal.SIGALRM, h); signal.alarm(seconds)
    try:
        o = N(fn(T(g)))
        return o if o.ndim == 2 and 0 < o.shape[0] <= 30 and 0 < o.shape[1] <= 30 else None
    except Exception:
        return None
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)


def same(a, b):
    return a is not None and b is not None and a.shape == b.shape and np.array_equal(a, b)


def test_a_episodes(solvers, episodes):
    """episodes: {(fam, struct): [(vis, priv), ...]} -> solve rate per (fam, struct, task)."""
    out = {}
    for (fam, st), eps in episodes.items():
        for t, fn in solvers.items():
            n = 0
            for vis, priv in eps:
                if all(same(run_solver(fn, np.array(a, np.int8)), np.array(b, np.int8)) for a, b in vis["demos"]) and \
                        same(run_solver(fn, np.array(vis["query"], np.int8)), np.array(priv["target"], np.int8)):
                    n += 1
            out[f"{fam}|{st}|{t}"] = n / max(1, len(eps))
    return out


def random_probes(n=150):
    rng = rng_for("leak", "random"); P = []
    for _ in range(n):
        h, w = int(rng.integers(2, 11)), int(rng.integers(2, 11))
        P.append(sparse(rng, h, w, rng.uniform(0.1, 0.8), colours(rng, int(rng.integers(1, 5)))))
    return P


def structural_probes(solvers, per_task=40, pool=1500):
    """Inputs each solver accepts non-trivially: drawn from every family's input sampler (and random grids), kept if the
    solver runs and its output differs from the input."""
    rng = rng_for("leak", "struct"); cands = []
    fams = list(F.FAMILIES.values())
    for i in range(pool):
        fam = fams[i % len(fams)]; st = next(iter(fam.structs)); sl = fam.sample_slots(rng, st); g = fam.sample_input(rng, sl, st)
        if g is not None:
            cands.append(g)
    cands += random_probes(300)
    out = {}
    for t, fn in solvers.items():
        keep = []
        for g in cands:
            o = run_solver(fn, g)
            if o is not None and not same(o, g):
                keep.append(g)
            if len(keep) >= per_task:
                break
        out[t] = keep
    return out


def agreement(solvers, probes_by_task, draws=6):
    """For every family: agreement rate between the family program (several slot draws) and each solver on the probes; also
    broken down by slot string so a single slot value (e.g. one geometric element) can be identified."""
    res, by_slot = {}, {}
    cache = {t: [(g, run_solver(fn, g)) for g in (probes_by_task[t] if isinstance(probes_by_task, dict) else probes_by_task)] for t, fn in solvers.items()}
    for fname, fam in F.FAMILIES.items():
        st = next(iter(fam.structs)); rng = rng_for("leak", "slots", fname)
        slots = [fam.sample_slots(rng, st) for _ in range(draws)]
        for t, fn in solvers.items():
            probes = cache[t]
            tot = agree = 0
            for sl in slots:
                k = 0
                for g, so in probes:
                    fo = _apply(fam, dict(sl), g)
                    if so is None or fo is None:
                        continue
                    tot += 1; a = same(so, fo); agree += a; k += a
                key = f"{fname}|{t}|{sl}"
                by_slot[key] = k / max(1, len(probes))
            res[f"{fname}|{t}"] = agree / max(1, tot)
    return res, by_slot


def code_overlap(mod):
    import inspect
    from srsi_arcmini import families as fam_mod
    dsl_names = {n for n in dir(sys.modules["dsl"]) if not n.startswith("_")}
    ours = set(re.findall(r"D\.(\w+)", inspect.getsource(fam_mod))) | set(F.GEOM)
    out = {}
    for t in TASKS:
        src = inspect.getsource(getattr(mod, f"solve_{t}")); used = set(re.findall(r"\b(\w+)\(", src)) & dsl_names
        out[t] = {"solver_primitives": sorted(used), "jaccard_with_ours": len(used & ours) / max(1, len(used | ours)), "shared": sorted(used & ours)}
    return out
