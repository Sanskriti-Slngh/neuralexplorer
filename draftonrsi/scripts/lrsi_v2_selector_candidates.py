"""Selector experiment: candidate generation with the FROZEN 5-pass base (reports/LOOPED_RSI_V2_SELECTOR_PREREG.md).
Parts (each ledger-guarded against the anchored selector budget; each stops itself before the cap; resumable by part):
  timing          24 selector_train tasks: seconds per task at N = 8, 16, 24, 28, 32, 35 views (2 loops, with representations)
  base_fresh      all 1,380 single-use evaluation tasks -- VISIBLE files only; no target is read here
  selector_train  the first K tasks per family of the fresh training partition (K from --per-family)
  selector_demo   demonstration pseudo-queries of the first K' tasks per family: each demonstration in turn is the query, the
                  other demonstrations the context (the demonstration being predicted is never in its own context)
  base_seen       the first M tasks per family of ARC-Mini `base` (seen in pretraining), for the distribution-mismatch check
Views: augmentations(35, seed_of("v2-eval-views", uid)), as in every earlier 35-view run."""
import argparse, gzip, json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget, v2 as V  # noqa: E402
from srsi_lrsi.fast_state import augmentations, seed_of  # noqa: E402
from srsi_lrsi.selector import gen_candidates  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
LEDGER = ROOT / "runs_lrsi/v2/mac_ledger.jsonl"; FRESH = ROOT / "data/arcmini_v3_fresh"; OUT = ROOT / "runs_lrsi/v2/selector"
CKPT = ROOT / "runs_lrsi/v2/v1/base_v2_c.pt"; NV, MARGIN = 35, 20.0


def cap():
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    return float([r for r in rows if r.get("stage") == "selector_budget"][-1]["cap_abs"])


def visible(path):
    with gzip.open(path, "rt") as f:
        rows = [json.loads(l) for l in f]
    g = lambda x: np.asarray(x, np.int8)
    return [{"uid": r["uid"], "demos": [(g(a), g(b)) for a, b in r["demos"]], "query": g(r["query"])} for r in rows]


def family_of(part):
    """Family labels for the ordering/stratification of training parts only (research metadata; never a model input)."""
    src = FRESH / "privileged" / f"{part}.jsonl.gz" if part != "base" else Path(ARCMINI_ROOT) / "privileged" / "base.jsonl.gz"
    with gzip.open(src, "rt") as f:
        return {r["uid"]: r["family"] for r in map(json.loads, f)}


def first_k(tasks, fam, k):
    seen, out = {}, []
    for t in tasks:
        f = fam[t["uid"]]
        if seen.get(f, 0) < k:
            out.append(t); seen[f] = seen.get(f, 0) + 1
    return out


def run(part, items, model, enc, dev, deadline, path):
    done = set()
    if path.exists():
        done = {(r["uid"], r.get("demo", -1)) for r in torch.load(path, weights_only=False)}
    recs = torch.load(path, weights_only=False) if path.exists() else []
    n0 = len(recs); t0 = time.time()
    for uid, demo_j, demos, query in items:
        if (uid, demo_j) in done:
            continue
        if time.time() > deadline:
            print(f"[{part}] budget reached; stopping (resumable)", flush=True); break
        augs = augmentations(NV, seed_of("v2-eval-views", uid))
        r = gen_candidates(model, enc, demos, query, augs, 11, dev); r["uid"] = uid; r["demo"] = demo_j
        recs.append(r)
        if len(recs) % 250 == 0:
            torch.save(recs, path); print(f"[{part}] {len(recs)} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(recs, path)
    return {"records": len(recs), "new": len(recs) - n0, "s_per_record": round((time.time() - t0) / max(1, len(recs) - n0), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--demo-per-family", type=int, default=12)
    ap.add_argument("--seen-per-family", type=int, default=10)
    ap.add_argument("--reserve-after", type=float, default=0.0, help="seconds of the budget to leave for later stages")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "mps"; C = cap()
    model, enc, _ = V.load_v2(CKPT, dev)
    for part in a.parts.split(","):
        rem = C - budget.spent(LEDGER) - a.reserve_after
        if rem <= MARGIN + 5:
            print(f"[{part}] skipped: {rem:.0f} s available after the reserve", flush=True); continue
        with budget.guarded(f"selector_cand_{part}", LEDGER, C, rem + 0.0, power_check=True) as x:
            deadline = time.time() + rem - MARGIN
            if part == "timing":
                tasks = visible(FRESH / "visible" / "selector_train.jsonl.gz")[:24]
                res = {}
                for n in (8, 16, 24, 28, 32, 35):
                    torch.mps.synchronize(); t0 = time.perf_counter()
                    for t in tasks:
                        gen_candidates(model, enc, t["demos"], t["query"], augmentations(n, seed_of("v2-eval-views", t["uid"])), 11, dev)
                    torch.mps.synchronize(); res[n] = round((time.perf_counter() - t0) / len(tasks), 4)
                (OUT / "timing.json").write_text(json.dumps({"s_per_task_by_views": res, "n_tasks": len(tasks)}, indent=1)); x["timing"] = res
                print("timing", res, flush=True); continue
            if part == "base_fresh":
                tasks = visible(FRESH / "visible" / "base_fresh.jsonl.gz")
                items = [(t["uid"], -1, t["demos"], t["query"]) for t in tasks]
            elif part == "selector_train":
                tasks = first_k(visible(FRESH / "visible" / "selector_train.jsonl.gz"), family_of("selector_train"), a.per_family)
                items = [(t["uid"], -1, t["demos"], t["query"]) for t in tasks]
            elif part == "selector_demo":
                tasks = first_k(visible(FRESH / "visible" / "selector_train.jsonl.gz"), family_of("selector_train"), a.demo_per_family)
                items = []
                for t in tasks:
                    for j in range(len(t["demos"])):
                        ctx = [t["demos"][k] for k in range(len(t["demos"])) if k != j]; assert len(ctx) == len(t["demos"]) - 1
                        items.append((t["uid"], j, ctx, t["demos"][j][0]))
            elif part == "base_seen":
                tasks = first_k(visible(Path(ARCMINI_ROOT) / "visible" / "base.jsonl.gz"), family_of("base"), a.seen_per_family)
                items = [(t["uid"], -1, t["demos"], t["query"]) for t in tasks]
            else:
                raise ValueError(part)
            r = run(part, items, model, enc, dev, deadline, OUT / f"cand_{part}.pt"); x.update(r); print(f"[{part}] {r}", flush=True)


if __name__ == "__main__":
    main()
