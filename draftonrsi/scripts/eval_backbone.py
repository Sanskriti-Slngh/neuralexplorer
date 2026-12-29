"""Experimenter-side evaluation of a trained backbone (Task 2). Not part of the learner.

    .venv/bin/python scripts/eval_backbone.py --run runs/pilot --device mps --seconds 420

Sets (all ARC-Mini):
  instval  - base/train instance-validation subset (familiar families; training-side targets)
  heldout  - base/heldout_instances (familiar families, new instances; out-of-process evaluator)
  devval   - devval/eval (unfamiliar families; out-of-process evaluator)
Predictions at every loop 1..16 and the trivial baselines are submitted as named variants
in one submission per episode. Scores come back only through the control port after close().
"""
import argparse
import json
import os
import signal
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.evaluator import start_evaluator  # noqa: E402
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402
from srsi_model.data import episode_samples  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig  # noqa: E402
from srsi_model.train import check_init, predict  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOOPS = list(range(1, 17))
REPORT_LOOPS = [1, 2, 4, 8, 16]


def colour_map(ep):
    m = {}
    for a, b in ep.demos:
        if a.shape != b.shape:
            return None
        for x, y in zip(a.ravel(), b.ravel()):
            if m.setdefault(int(x), int(y)) != int(y):
                return None
    out = []
    for q in ep.queries:
        if any(int(v) not in m for v in np.unique(q)):
            return None
        out.append(np.vectorize(lambda v: m[int(v)])(q).astype(np.int8))
    return out


def baselines(ep):
    outs = [b for _, b in ep.demos]
    key = lambda g: (g.shape, g.tobytes())
    common = Counter(key(b) for b in outs).most_common(1)[0][0]
    common_g = next(b for b in outs if key(b) == common)
    same = all(a.shape == b.shape for a, b in ep.demos)
    fill = Counter(np.concatenate([b.ravel() for b in outs]).tolist()).most_common(1)[0][0]
    nq = len(ep.queries)
    bad = [np.zeros((1, 1), np.int8)] * nq
    cm = colour_map(ep)
    return {"base:copy_input": list(ep.queries), "base:last_demo_output": [outs[-1]] * nq,
            "base:modal_demo_output": [common_g] * nq,
            "base:constant_fill": [np.full(q.shape if same else outs[-1].shape, fill, np.int8) for q in ep.queries],
            "base:colour_map": cm if cm is not None else bad}


def cell_metrics(p, t):
    h, w = min(p.shape[0], t.shape[0]), min(p.shape[1], t.shape[1])
    return {"exact": bool(p.shape == t.shape and np.array_equal(p, t)), "dims": p.shape == t.shape,
            "cell": int((p[:h, :w] == t[:h, :w]).sum()) / t.size}


def run_set(name, d, split, uids, model, device, fam, targets=None):
    eps = d.episodes(split, uids=uids)
    samples = [s for e in eps for s in episode_samples(e)]
    preds = predict(model, samples, LOOPS, 10, device, 16384)
    by_uid = defaultdict(list)
    for s, p in zip(samples, preds):
        by_uid[s[0]].append(p)
    variants = {}
    for e in eps:
        v = {f"loops={t}": [p[t] for p in by_uid[e.uid]] for t in LOOPS}
        v.update(baselines(e))
        variants[e.uid] = v
    if targets is not None:  # training-side subset: score here
        res = {u: {k: [cell_metrics(np.asarray(p), t) for p, t in zip(v, targets[u])] for k, v in vv.items()}
               for u, vv in variants.items()}
    else:  # out-of-process evaluator; this process never sees the targets
        learner, control = start_evaluator(V2_ROOT, split)
        try:
            for u, v in variants.items():
                learner.submit(u, v)
            control.close()
            rep = control.report()
        finally:
            control.shutdown()
        res = {u: r["metrics"] for u, r in rep.items()}
    return aggregate(name, res, fam)


def aggregate(name, res, fam):
    """Episode-level metrics (all queries of an episode must be exact for exact)."""
    keys = next(iter(res.values())).keys()
    ep = {k: {"exact": [], "cell": [], "dims": [], "fam": []} for k in keys}
    for u, r in res.items():
        for k in keys:
            ms = r[k]
            ep[k]["exact"].append(all(m["exact"] for m in ms)); ep[k]["dims"].append(all(m["dims"] for m in ms))
            ep[k]["cell"].append(float(np.mean([m["cell_pred"] for m in ms]))); ep[k]["fam"].append(fam[u])
    out = {"n_episodes": len(res), "overall": {}, "per_family": defaultdict(dict), "raw": {}}
    for k in keys:
        e = {m: np.array(v) for m, v in ep[k].items()}
        out["overall"][k] = {m: float(e[m].mean()) for m in ("exact", "cell", "dims")}
        for f in sorted(set(e["fam"])):
            sel = e["fam"] == f
            out["per_family"][f][k] = {m: float(e[m][sel].mean()) for m in ("exact", "cell", "dims")} | {"n": int(sel.sum())}
        if k.startswith("loops="):
            out["raw"][k] = {"exact": e["exact"].astype(int).tolist(), "fam": e["fam"].tolist()}
    out["per_family"] = dict(out["per_family"])
    out["loop_gain"] = loop_gain(out["raw"])
    del out["raw"]
    print(name, {k: round(v["exact"], 3) for k, v in out["overall"].items() if k in [f"loops={t}" for t in REPORT_LOOPS] or k.startswith("base:")})
    return out


def loop_gain(raw, n_boot=2000, seed=0):
    """Per family: exact@16 - exact@1 and best depth - exact@1, with paired bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    fams = np.array(raw["loops=1"]["fam"])
    E = np.stack([np.array(raw[f"loops={t}"]["exact"]) for t in LOOPS], 1)  # [n, 16]
    out = {}
    for f in ["ALL"] + sorted(set(fams)):
        sel = np.ones(len(fams), bool) if f == "ALL" else fams == f
        X = E[sel]
        n = len(X)
        idx = rng.integers(0, n, (n_boot, n))
        d16 = X[:, 15] - X[:, 0]
        boots = d16[idx].mean(1)
        acc = X.mean(0)
        out[f] = {"n": n, "exact_by_loop": acc.round(4).tolist(), "gain_16_vs_1": float(d16.mean()),
                  "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  "best_loop": int(np.argmax(acc) + 1), "gain_best_vs_1": float(acc.max() - acc[0]),
                  "n_fixed_by_more_loops": int(((X[:, 15] == 1) & (X[:, 0] == 0)).sum()),
                  "n_broken_by_more_loops": int(((X[:, 15] == 0) & (X[:, 0] == 1)).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seconds", type=int, default=420)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N episodes per set")
    args = ap.parse_args()
    signal.signal(signal.SIGALRM, lambda *a: os._exit(3)); signal.alarm(args.seconds)
    t0 = time.time()
    run = ROOT / args.run
    ck = torch.load(run / "final.pt", map_location="cpu")
    check_init(ck)
    model = LoopedReasoner(ModelConfig(**ck["model_config"])).to(args.device)
    model.load_state_dict(ck["model"]); model.eval()
    d = ARCData(V2_ROOT)
    fam = json.loads((ROOT / "configs/experimenter_family_map_v2.json").read_text())
    fam = {u: g.split("/")[-1] for u, g in fam.items()}
    split = json.loads((ROOT / "configs/backbone_splits_v2.json").read_text())
    tg = d.training_targets("base", "train")
    out = {"checkpoint": str((run / "final.pt").relative_to(ROOT)), "step": ck["step"], "device": args.device}
    lim = (lambda u: u[:args.limit]) if args.limit else (lambda u: u)
    out["instval"] = run_set("instval", d, "base", lim(split["instval"]), model, args.device, fam, targets=tg)
    out["heldout"] = run_set("heldout", d, "base", lim(d.uids("base", "heldout_instances")), model, args.device, fam)
    out["devval"] = run_set("devval", d, "devval", lim(d.uids("devval", "eval")), model, args.device, fam)
    out["wall_s"] = round(time.time() - t0, 1)
    (run / ("eval_smoke.json" if args.limit else "eval.json")).write_text(json.dumps(out, indent=1))
    print("wall", out["wall_s"])


if __name__ == "__main__":
    main()
