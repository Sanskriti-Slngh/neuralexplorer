"""Episode construction for ARC-Mini v3: validity, non-degeneracy, identifiability (bounded enumeration over the family's rule
hypotheses) and the demonstration-necessity flag. Output split into a MODEL-VISIBLE record (grids only) and a PRIVILEGED record
(family, struct, slots, program, metadata, target), so no privileged field can reach the model's data path."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from srsi_arcmini.families import FAMILIES, valid

VISIBLE_KEYS = {"uid", "demos", "query"}


def rng_for(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("srsi-arcmini-v3",) + key)).encode()).digest()[:8], "little"))


def _apply(fam, h, g):
    try:
        o = fam.apply(h, g)
    except (ValueError, IndexError, KeyError, TypeError):
        return None
    return o if valid(o) else None


def _same(a, b):
    return a is not None and b is not None and a.shape == b.shape and np.array_equal(a, b)


def make_episode(fam_name, struct, key, n_demo=3, tries=80):
    """Deterministic in `key`. Returns (visible, privileged) or None."""
    fam = FAMILIES[fam_name]; rng = rng_for(fam_name, struct, *key)
    for _ in range(tries):
        sl = fam.sample_slots(rng, struct); pairs = []
        for _i in range(n_demo + 1):
            for _j in range(25):
                g = fam.sample_input(rng, sl, struct)
                if g is None or not valid(g):
                    continue
                o = _apply(fam, sl, g)
                if o is None or (hasattr(fam, "accept_instance") and not fam.accept_instance(sl, struct, g, o)):
                    continue
                pairs.append((g.astype(np.int8), o.astype(np.int8))); break
            else:
                break
        if len(pairs) != n_demo + 1:
            continue
        demos, (q, t) = pairs[:-1], pairs[-1]
        if sum(_same(a, b) for a, b in pairs) > 1 or all(_same(demos[0][1], b) for _, b in demos[1:]):
            continue                                                   # degenerate: copies, or constant outputs
        if hasattr(fam, "identifiable"):
            if not fam.identifiable(sl, demos, q):
                continue
            needed = not fam.query_determined_by_family(sl, demos, q)
        else:
            ambiguous, needed = False, False
            for h in fam.hypotheses(sl, struct, demos):
                oq = _apply(fam, h, q)
                if not _same(oq, t):
                    needed = True                                      # family identity + query do not determine the answer
                    if all(_same(_apply(fam, h, a), b) for a, b in demos):
                        ambiguous = True; break                        # another rule fits every demo but answers differently
            if ambiguous:
                continue
        uid = hashlib.sha1(json.dumps([fam_name, struct, list(map(str, key))]).encode()).hexdigest()[:16]
        vis = {"uid": uid, "demos": [[a.tolist(), b.tolist()] for a, b in demos], "query": q.tolist()}
        meta = fam.meta(sl, q) if hasattr(fam, "meta") else {}
        priv = {"uid": uid, "family": fam_name, "level": fam.level, "struct": struct, "tags": list(fam.tags), "prereq": list(fam.prereq),
                "program": json.dumps(fam.program(sl), default=str), "slots": json.dumps(sl, default=str), "meta": json.loads(json.dumps(meta, default=float)),
                "target": t.tolist(), "demos_needed": bool(needed)}
        return vis, priv
    return None


def content_hash(vis):
    return hashlib.sha1(json.dumps([vis["demos"], vis["query"]]).encode()).hexdigest()
