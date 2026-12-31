"""The generator's view of a learner (docs/UNIFIED_GENERATOR_DESIGN.md §4.2): rich evidence as text, numbers as arrays, and a fixed
feature vector for ranking and retrieval. Built only from the generator's own practice runs (Evaluator.run records); never from
verifier data.

Evidence (what a language model reads well), per concept, not averaged away:
  results per kind and concept; loss curve; retention; and, for the weakest concepts, failed answers shown next to the reference
  with the first wrong line marked.
Numbers (never rendered as text in the full design; consumed by the bridge, the weight operators and the value model):
  per-module gradient sketches and statistics from system.numeric_snapshot, saved by the evaluator (numeric.npz)."""
from dataclasses import dataclass, field
from statistics import mean

import numpy as np

from ..measure import SIGNED
from ..verify.spec import METRICS

KIND_ORDER = ("ops", "seq", "digits", "pipe", "graph", "dp", "kit")
MEASURES = METRICS                       # the verifier's five measurements, by its own names
N_FEATURES = len(MEASURES) + len(KIND_ORDER) + 4 + 8


@dataclass
class State:
    text: str
    features: np.ndarray
    numeric: dict = None              # {"names", "sketch" [n_snap, n_mod, 2, 64], "stats" [n_snap, n_mod, 6], "where"} or None
    summary: dict = field(default_factory=dict)


def _first_diff(output, target):
    got = [l.strip() for l in output.split("###")[0].strip().split("\n") if l.strip()]
    ref = [l.strip() for l in target.strip().split("\n") if l.strip()]
    for i, (a, b) in enumerate(zip(got, ref)):
        if a != b:
            return i, a, b
    if len(got) != len(ref):
        i = min(len(got), len(ref))
        return i, got[i] if i < len(got) else "(nothing)", ref[i] if i < len(ref) else "(nothing)"
    return None


def _valid(g):
    return mean(float(x["valid"]) for x in g) if g else 0.0


def _numeric_features(numeric):
    """8 numbers: gradient norm by layer third (early/middle/late) for attention and MLP modules, update/parameter ratio, moment norm."""
    out = np.zeros(8, np.float32)
    if not numeric:
        return out
    names, stats = list(numeric["names"]), numeric["stats"][-1]            # last snapshot
    layer = lambda n: int(n.split("layers.")[1].split(".")[0]) if "layers." in n else 0
    for j, third in enumerate((range(0, 10), range(10, 19), range(19, 1000))):
        for m, part in enumerate(("self_attn", "mlp")):
            sel = [i for i, n in enumerate(names) if layer(n) in third and part in n]
            out[2 * j + m] = float(np.log1p(stats[sel, 0:2].sum(1).mean())) if sel else 0.0
    out[6] = float(np.log1p(stats[:, 3].mean()))
    out[7] = float(np.log1p(stats[:, 4].mean()))
    return out


def build_state(runs, system, n_examples=2, n_weak=3):
    """runs: Evaluator.run records of the current system on the generator's practice units."""
    from ..checker import first_slip
    from ..evaluate import N, load_numeric
    L = []
    by = {k: [] for k in MEASURES}
    kinds = {}
    for u, r in enumerate(runs):
        for k in MEASURES:
            by[k].append(r["scores"][k])
        for i, (row, m) in enumerate(zip(r["concepts"], r["by_concept"])):
            kinds.setdefault(row["kind"], []).append((u, i, row, m, r["losses"][i] if i < len(r["losses"]) else []))
    L.append("Results on the practice streams (valid answers only; learning and transfer are changes from before training):")
    L.append("  " + ", ".join(f"{k} {mean(by[k]):+.2f}" if k in SIGNED else f"{k} {mean(by[k]):.2f}" for k in MEASURES))
    L.append("Per kind (familiar valid before -> after, unseen valid after, retention at end of stream, training loss at 0/1/2/3 quarters):")
    for kind in sorted(kinds, key=lambda k: KIND_ORDER.index(k) if k in KIND_ORDER else 99):
        for u, i, row, m, loss in kinds[kind]:
            fb, fa, ua = _valid(row["before"][:N]), _valid(row["plain_after"][:N]), _valid(row["after"][N:])
            q = [loss[int(j * (len(loss) - 1) / 3)] for j in range(4)] if loss else []
            ret = f"{_valid(row['end']):.2f}" if row.get("end") else "-"
            L.append(f"  {kind} (stream {u}, concept {i}): {fb:.2f} -> {fa:.2f}; unseen {ua:.2f}; retention {ret}; loss " + " ".join(f"{x:.3f}" for x in q))
    outs = [o for r in runs for row in r["concepts"] for o in row["outputs"]]
    slips = mean(float(first_slip(o) is not None) for o in outs) if outs else 0.0
    cut = mean(float("Answer:" not in o and "return" not in o) for o in outs) if outs else 0.0
    L.append(f"Answers with false arithmetic: {slips:.2f}; answers cut off before an answer: {cut:.2f}.")
    weak = sorted(((row, r["tests"][i], kind) for kind, xs in kinds.items() for u, i, row, m, _ in xs for r in [runs[u]]),
                  key=lambda t: _valid(t[0]["plain_after"][:N]))[:n_weak]
    if weak:
        L.append("Failed answers from the weakest concepts (reference vs the learner's answer, first wrong line marked):")
    for row, tests, kind in weak:
        shown = 0
        for e, o, g in zip(tests[:N], row["outputs"][:N], row["after"][:N]):
            if g["valid"] or shown >= n_examples:
                continue
            d = _first_diff(o, e["target"])
            prob = e["prompt"].rsplit("### Problem", 1)[-1].split("### Solution")[0].strip()[-240:]
            L.append(f"  [{kind}] Problem: {prob}")
            L.append("    reference: " + " | ".join(e["target"].strip().split("\n")[:6])[:400])
            L.append("    learner:   " + " | ".join(o.split("###")[0].strip().split("\n")[:6])[:400])
            if d:
                L.append(f"    first wrong line {d[0] + 1}: wrote '{d[1][:120]}', should be '{d[2][:120]}'")
            shown += 1
    applied = [a for r in runs for a in r.get("applied", [])]
    if applied:
        L.append(f"Components ran {len(applied)} times (" + ", ".join(sorted({a['op'] for a in applied})) + ").")
    if all("cost_train" in r for r in runs):          # older evaluator records (EVAL_VERSION 1) have only the total
        L.append(f"Compute per stream: training {mean(r['cost_train'] for r in runs):.1f}, answering {mean(r['cost_inference'] for r in runs):.1f} (same units as the verifier).")
    else:
        L.append(f"Compute per stream: {mean(r['cost'] for r in runs):.1f} in total (same units as the verifier).")

    numeric = next((load_numeric(r.get("numeric_path")) for r in runs if r.get("numeric_path")), None)
    kv = [mean(m[MEASURES[0]] for xs in [kinds.get(k, [])] for _, _, _, m, _ in xs) if kinds.get(k) else 0.0 for k in KIND_ORDER]
    losses = [l for r in runs for l in r["losses"] if l]
    f = np.array([mean(by[k]) for k in MEASURES] + kv + [slips, cut, mean(l[0] for l in losses) if losses else 0.0, mean(l[-1] for l in losses) if losses else 0.0],
                 np.float32)
    f = np.concatenate([f, _numeric_features(numeric)])
    assert f.shape == (N_FEATURES,)
    return State("\n".join(L), f, numeric, {"measures": {k: mean(v) for k, v in by.items()}, "slips": slips, "cut_off": cut})
