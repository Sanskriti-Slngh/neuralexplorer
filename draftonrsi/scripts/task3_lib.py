"""Task 3 experimenter-side helpers: demonstration conditions and counterfactual rules.

Conditions are built deterministically from existing base-partition episodes (internal
train/val subsets only); the frozen dataset files are never modified.

Dependence tests (does the prediction depend on the demonstrations?):
  original     the episode as stored
  removed      no demonstrations at all
  shuffled     demonstration outputs deranged across inputs (inconsistent pairs)
  same_family  all demonstrations replaced by those of another episode of the same generator
  other_family all demonstrations replaced by those of an episode of a different generator
Adaptation tests (does the model follow a consistent, changed rule?):
  cf_relabel   one colour permutation pi (fixing 0) applied to every demo input/output and to
               the query input; the changed task is pi.f.pi^-1, expected output pi(target)
  cf_output    pi applied to demo outputs only; the changed rule is pi.f, expected output pi(target)
A counterfactual episode is kept only if it is verifiable and the change is visible:
every colour of the expected output (and, for cf_relabel, of the query input) appears in the
demonstrations, pi(target) != target, and at least one demonstration output changes.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

DEPENDENCE = ["original", "removed", "shuffled", "same_family", "other_family"]
ADAPTATION = ["cf_relabel", "cf_output"]
CONDITIONS = DEPENDENCE + ADAPTATION


def h32(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


def colour_perm(seed, must_move):
    """Permutation of 0..9 fixing 0, moving at least one colour in must_move."""
    rng = np.random.default_rng(seed)
    for _ in range(50):
        p = np.arange(10); p[1:] = rng.permutation(np.arange(1, 10))
        if any(p[c] != c for c in must_move if c != 0):
            return p
    return None


def apply(p, g):
    return p[np.asarray(g)].astype(np.int8)


def derange(n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(100):
        q = rng.permutation(n)
        if (q != np.arange(n)).all():
            return q
    return np.roll(np.arange(n), 1)


def build_conditions(eps, targets, fam):
    """eps: Episodes; targets: {uid: (target, ...)}; fam: {uid: generator}.
    Returns {condition: [(uid, k, demos, query, expected, original_target), ...]} and skip counts."""
    by_fam = defaultdict(list)
    for e in eps:
        by_fam[fam[e.uid]].append(e)
    fams = sorted(by_fam)
    for f in fams:
        by_fam[f].sort(key=lambda e: e.uid)
    out = {c: [] for c in CONDITIONS}
    skipped = defaultdict(int)
    for e in eps:
        f = fam[e.uid]
        same = by_fam[f]
        donor_same = same[(same.index(e) + 1) % len(same)]
        of = fams[(fams.index(f) + 1 + h32("of", e.uid) % (len(fams) - 1)) % len(fams)]
        donor_other = by_fam[of][h32("od", e.uid) % len(by_fam[of])]
        q_idx = derange(len(e.demos), h32("sh", e.uid)) if len(e.demos) >= 2 else None
        for k, (q, t) in enumerate(zip(e.queries, targets[e.uid])):
            out["original"].append((e.uid, k, e.demos, q, t, t))
            out["removed"].append((e.uid, k, (), q, t, t))
            if q_idx is not None:
                sh = tuple((e.demos[i][0], e.demos[q_idx[i]][1]) for i in range(len(e.demos)))
                out["shuffled"].append((e.uid, k, sh, q, t, t))
            else:
                skipped["shuffled:<2 demos"] += 1
            if donor_same.uid != e.uid:
                out["same_family"].append((e.uid, k, donor_same.demos, q, t, t))
            out["other_family"].append((e.uid, k, donor_other.demos, q, t, t))
            # counterfactual colour rules
            demo_cols = set(np.unique(np.concatenate([g.ravel() for p in e.demos for g in p])).tolist())
            out_cols = set(np.unique(np.concatenate([b.ravel() for _, b in e.demos])).tolist())
            t_cols = set(np.unique(t).tolist()); q_cols = set(np.unique(q).tolist())
            p = colour_perm(h32("cf", e.uid, k), sorted(t_cols))
            if p is None:
                skipped["cf:no permutation"] += 1
                continue
            new_t = apply(p, t)
            if np.array_equal(new_t, t):
                skipped["cf:change not visible in target"] += 1
                continue
            if t_cols | q_cols <= demo_cols:
                dm = tuple((apply(p, a), apply(p, b)) for a, b in e.demos)
                out["cf_relabel"].append((e.uid, k, dm, apply(p, q), new_t, t))
            else:
                skipped["cf_relabel:colour not demonstrated"] += 1
            if t_cols <= out_cols:
                dm = tuple((a, apply(p, b)) for a, b in e.demos)
                if any(not np.array_equal(b, nb) for (_, b), (_, nb) in zip(e.demos, dm)):
                    out["cf_output"].append((e.uid, k, dm, q, new_t, t))
                else:
                    skipped["cf_output:no demo output changes"] += 1
            else:
                skipped["cf_output:colour not demonstrated"] += 1
    return out, dict(skipped)


def verify_counterfactual(item, original_demos, kind):
    """Re-check a counterfactual sample: one injective colour map pi relates the original target to
    the expected answer and every original demo output to its counterfactual demo output (and, for
    cf_relabel, every demo input and the query); cf_output leaves demo inputs unchanged."""
    uid, k, demos, q, new_t, t = item
    pairs = [(t, new_t)] + [(b0, b1) for (_, b0), (_, b1) in zip(original_demos, demos)]
    if kind == "cf_relabel":
        pairs += [(a0, a1) for (a0, _), (a1, _) in zip(original_demos, demos)]
    mapping = {}
    for x, y in pairs:
        if x.shape != y.shape:
            return False
        for a, b in zip(x.ravel(), y.ravel()):
            if mapping.setdefault(int(a), int(b)) != int(b):
                return False
    if len(set(mapping.values())) != len(mapping) or mapping.get(0, 0) != 0:
        return False
    if kind == "cf_output" and any(not np.array_equal(a0, a1) for (a0, _), (a1, _) in zip(original_demos, demos)):
        return False
    return not np.array_equal(new_t, t)
