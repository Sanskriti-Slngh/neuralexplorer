"""Experiments 1-3 of the priority plan (reports/LOOPED_RSI_V2_PRIORITY_PLAN.md), read-only on the preserved 5-pass checkpoint
(runs_lrsi/v2/v1/base_v2_c.pt, EMA). No training. ARC-Mini base_val only (new instances of familiar rules).

Phase A (experiments 1 + 2), every one of the 1,380 base_val tasks: context = its 3 demonstrations, target = the query's output;
8 fixed views (augmentations seeded per task, the first the identity) x 16 loops; per view and loop: exact, valid, q.
Phase B (experiment 3): demonstration-based refinement (srsi_lrsi.v2.refine, K steps, identity view) on UNCERTAIN tasks
(identity-view q <= 0 at its halting loop), stratified by family, plus a CONFIDENT control set (q > 0); re-predict and compare.
Family and level labels come from the privileged research metadata and are used ONLY for the breakdown, never as model input.
Outputs: runs_lrsi/v2/eval_full/{phaseA.jsonl, phaseB.jsonl, summary.json}; resumable; ledger-guarded.
"""
import argparse
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.fast_state import apply_aug, augmentations, invert_aug, seed_of  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
from srsi_lrsi.trm_lite import decode_grid, encode_grid  # noqa: E402

OUT = ROOT / "runs_lrsi" / "v2" / "eval_full"
CKPT = ROOT / "runs_lrsi" / "v2" / "v1" / "base_v2_c.pt"
N_LOOPS, N_VIEWS = 16, 8


def mcnemar(g, l):
    n = g + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(g, l) + 1)) / 2 ** n)


def metadata():
    """Research-only labels for the breakdown (never model input)."""
    with gzip.open(Path(ARCMINI_ROOT) / "privileged" / "base_val.jsonl.gz", "rt") as f:
        return {r["uid"]: {"family": r["family"], "level": r["level"]} for r in map(json.loads, f)}


@torch.no_grad()
def run_views(model, enc, t, dev):
    demos, (x, y) = t.pairs[:-1], t.pairs[-1]
    augs = augmentations(N_VIEWS, seed_of("v2-eval-views", t.uid))
    r = V.predict_steps(model, enc, demos, [x], augs, t.bucket, N_LOOPS, dev)[0]
    ex = [[V._eq(g, y) for g in st] for st in r["steps"]]                    # [loop][view]
    va = [[g is not None for g in st] for st in r["steps"]]
    keys = [[None if g is None else (g.shape, g.tobytes()) for g in st] for st in r["steps"]]
    h = V.halting_index(r["q"])
    yk = (y.shape, np.asarray(y, np.int8).tobytes())

    def vote(ks):
        c = Counter(k for k in ks if k is not None)
        top = [k for k, _ in c.most_common(2)]
        return {"top1": bool(top) and top[0] == yk, "top2": yk in top}
    rec = {"uid": t.uid, "exact": ex, "valid": va, "q": [[round(v, 3) for v in row] for row in r["q"]], "halt": [int(i) + 1 for i in h],
           "vote_loop2": vote(keys[1]), "vote_loop16": vote(keys[-1]), "vote_halt": vote([keys[h[j]][j] for j in range(N_VIEWS)]),
           "any_view_halt": any(ex[h[j]][j] for j in range(N_VIEWS))}
    return rec


def phase_b(model, enc, t, K, dev):
    demos, (x, y) = t.pairs[:-1], t.pairs[-1]
    augs = [V.IDENTITY]
    t0 = time.time()
    delta = V.refine(model, enc, demos, augs, t.bucket, K, device=dev, seed=seed_of("v2-eval-refine", t.uid))
    r = V.predict_steps(model, enc, demos, [x], augs, t.bucket, N_LOOPS, dev, delta)[0]
    h = V.halting_index(r["q"])[0]
    return {"uid": t.uid, "exact_halt": V._eq(r["steps"][h][0], y), "exact_loop16": V._eq(r["steps"][-1][0], y),
            "valid_halt": r["steps"][h][0] is not None, "q_halt": round(r["q"][h][0], 3), "halt": h + 1, "seconds": round(time.time() - t0, 2)}


def done(path):
    return {json.loads(l)["uid"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()


def summarise(meta, A, B):
    S = {"n_tasks": len(A)}
    def rate(xs): return round(float(np.mean(xs)), 4) if xs else None
    id_halt = {a["uid"]: a["exact"][a["halt"][0] - 1][0] for a in A}
    by = defaultdict(list)
    for a in A:
        m = meta[a["uid"]]; by[("family", m["family"])].append(a); by[("level", m["level"])].append(a)
    rows = {}
    for (kind, key), L in sorted(by.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        rows[f"{kind}={key}"] = {"n": len(L), "identity_halt": rate([id_halt[a["uid"]] for a in L]),
                                 "identity_loop2": rate([a["exact"][1][0] for a in L]), "identity_loop16": rate([a["exact"][-1][0] for a in L]),
                                 "vote8_halt_top1": rate([a["vote_halt"]["top1"] for a in L]), "vote8_halt_top2": rate([a["vote_halt"]["top2"] for a in L]),
                                 "any_view_halt": rate([a["any_view_halt"] for a in L]),
                                 "valid_identity_halt": rate([a["valid"][a["halt"][0] - 1][0] for a in L])}
    S["breakdown"] = rows
    S["overall"] = {"identity_halt": rate(list(id_halt.values())), "identity_loop1": rate([a["exact"][0][0] for a in A]),
                    "identity_loop2": rate([a["exact"][1][0] for a in A]), "identity_loop16": rate([a["exact"][-1][0] for a in A]),
                    "vote8_loop2_top1": rate([a["vote_loop2"]["top1"] for a in A]), "vote8_loop16_top1": rate([a["vote_loop16"]["top1"] for a in A]),
                    "vote8_halt_top1": rate([a["vote_halt"]["top1"] for a in A]), "vote8_halt_top2": rate([a["vote_halt"]["top2"] for a in A]),
                    "any_view_halt_oracle": rate([a["any_view_halt"] for a in A])}
    def paired(f0, f1):
        g = sum(1 for a in A if not f0(a) and f1(a)); l = sum(1 for a in A if f0(a) and not f1(a))
        return {"gained": g, "lost": l, "p_mcnemar": round(mcnemar(g, l), 4)}
    S["exp2"] = {"loop16_vs_loop2_identity": paired(lambda a: a["exact"][1][0], lambda a: a["exact"][-1][0]),
                 "vote8_halt_vs_identity_halt": paired(lambda a: id_halt[a["uid"]], lambda a: a["vote_halt"]["top1"]),
                 "vote8_loop16_vs_vote8_loop2": paired(lambda a: a["vote_loop2"]["top1"], lambda a: a["vote_loop16"]["top1"])}
    qs = np.array([a["q"][a["halt"][0] - 1][0] for a in A]); ys = np.array([id_halt[a["uid"]] for a in A], bool)
    order = np.argsort(qs); ranks = np.empty(len(qs)); ranks[order] = np.arange(1, len(qs) + 1)
    S["q_auroc_identity_halt"] = round(float((ranks[ys].sum() - ys.sum() * (ys.sum() + 1) / 2) / (ys.sum() * (~ys).sum())), 4) if 0 < ys.sum() < len(ys) else None
    if B:
        out = {}
        for group in ("uncertain", "confident"):
            L = [b for b in B if b["group"] == group]
            c = sum(1 for b in L if not id_halt[b["uid"]] and b["exact_halt"]); r = sum(1 for b in L if id_halt[b["uid"]] and not b["exact_halt"])
            fam = defaultdict(lambda: [0, 0, 0])
            for b in L:
                f = meta[b["uid"]]["family"]; fam[f][0] += 1
                fam[f][1] += int(not id_halt[b["uid"]] and b["exact_halt"]); fam[f][2] += int(id_halt[b["uid"]] and not b["exact_halt"])
            out[group] = {"n": len(L), "before_exact": rate([id_halt[b["uid"]] for b in L]), "after_exact": rate([b["exact_halt"] for b in L]),
                          "corrections": c, "regressions": r, "p_mcnemar": round(mcnemar(c, r), 4),
                          "mean_seconds": rate([b["seconds"] for b in L]), "by_family": {f: {"n": v[0], "corrections": v[1], "regressions": v[2]} for f, v in sorted(fam.items())}}
        S["exp3"] = out
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--uncertain-per-family", type=int, default=15)
    ap.add_argument("--confident-per-family", type=int, default=5)
    ap.add_argument("--phases", default="A,B")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model, enc, ck = V.load_v2(CKPT, a.device)
    tasks = V.load_arcmini(ARCMINI_ROOT, "base_val"); meta = metadata()
    L = ROOT / "runs_lrsi" / "v2" / "mac_ledger.jsonl"
    pa, pb = OUT / "phaseA.jsonl", OUT / "phaseB.jsonl"
    if "A" in a.phases:
        with budget.guarded("eval_full_phaseA", L, a.cap_s, 1500.0, power_check=True) as x:
            seen = done(pa); t0 = time.time()
            with open(pa, "a") as f:
                for i, t in enumerate(tasks):
                    if t.uid in seen:
                        continue
                    f.write(json.dumps(run_views(model, enc, t, a.device)) + "\n"); f.flush()
                    if (i + 1) % 100 == 0:
                        print(f"[A] {i + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
            x["n"] = len(done(pa))
    A = [json.loads(l) for l in pa.read_text().splitlines() if l.strip()]
    if "B" in a.phases:
        idh = {r["uid"]: r for r in A}
        rng = np.random.default_rng(seed_of("v2-eval-refine-select"))
        fam_tasks = defaultdict(lambda: {"uncertain": [], "confident": []})
        for t in tasks:
            r = idh[t.uid]; q = r["q"][r["halt"][0] - 1][0]
            fam_tasks[meta[t.uid]["family"]]["uncertain" if q <= 0 else "confident"].append(t)
        sel = []
        for fam, d in sorted(fam_tasks.items()):
            for group, n in (("uncertain", a.uncertain_per_family), ("confident", a.confident_per_family)):
                L2 = d[group]; idx = rng.permutation(len(L2))[:n]
                sel += [(L2[i], group) for i in sorted(idx)]
        with budget.guarded("eval_full_phaseB", L, a.cap_s, 1500.0, power_check=True) as x:
            seen = done(pb); t0 = time.time()
            with open(pb, "a") as f:
                for i, (t, group) in enumerate(sel):
                    if t.uid in seen:
                        continue
                    rec = phase_b(model, enc, t, a.K, a.device); rec["group"] = group
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    if (i + 1) % 50 == 0:
                        print(f"[B] {i + 1}/{len(sel)} ({time.time() - t0:.0f}s)", flush=True)
            x["n"] = len(done(pb))
    B = [json.loads(l) for l in pb.read_text().splitlines() if l.strip()] if pb.exists() else []
    S = summarise(meta, A, B)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({"overall": S["overall"], "exp2": S["exp2"], "q_auroc": S["q_auroc_identity_halt"],
                      "exp3": {k: {kk: v[kk] for kk in ("n", "before_exact", "after_exact", "corrections", "regressions", "p_mcnemar", "mean_seconds")}
                               for k, v in S.get("exp3", {}).items()}}, indent=1))


if __name__ == "__main__":
    main()
