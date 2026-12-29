"""Stage 0d (Task 1B): leak-free capacity of candidate generators under the exact
production guards (srsi_data.prepare.build_generator, same seeds).

Writes data/scan/capacity.json: for each candidate, episodes achieved (target 1000 for
ARC-Mini at <=10x10, 500 for ARC-AGI at native size), attempts, rejections, CPU,
and the model-visible max-side distribution (for matched-size planning)."""
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data import tgi  # noqa: E402
from srsi_data.prepare import build_generator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def job(args):
    cat, g, want, side = args
    r = build_generator(("scan", cat, g, want, side, 25.0))
    vis = Counter(max(max(a.shape) for p in e["train"] for a in p) if True else 0 for e in r["episodes"])
    qside = Counter(max(e["test"][0][0].shape) for e in r["episodes"])
    return {"gen_id": g, "category": cat, "want": want, "n": len(r["episodes"]), "attempts": r["attempts"],
            "rejections": r["rejections"], "cpu_s": round(r["cpu_s"], 2),
            "query_input_max_side": dict(sorted(qside.items())), "rule": " ".join(tgi.reasoning_templates(g)["transformation"])[:400]}


if __name__ == "__main__":
    deep = json.loads((ROOT / "data/scan/deep_scan.json").read_text())
    mini = ["ARC-Mini/" + r["gen_id"] for r in deep if r["accept_rate"] >= 0.004]
    ref = json.loads((ROOT / "data/reference/arc_task_ids.json").read_text())
    arc1 = set(ref["arc_agi_1"]["tasks"])
    agi2 = [g for g in tgi.list_generators("ARC-AGI-2") if g.split("/")[-1][4:].split("_")[0] not in arc1]
    agi1 = ["ARC-AGI-1/Eval/task2072aba6"] + [f"ARC-AGI-1/Train/task{t}" for t in
            "0520fde7 08ed6ac7 7fe24cdd a61ba2ce d13f3404 4093f84a f25fbde4 9dfd6313 d2abd087 ce4f8723 e3497940 f9012d9b".split()]
    jobs = [("ARC-Mini", g, 1000, 10) for g in mini] + [("ARC-AGI-1", g, 500, 30) for g in agi1] + \
           [("ARC-AGI-2", g, 500, 30) for g in agi2]
    recs, log = [], open(ROOT / "data/scan/capacity.log", "w")
    with ProcessPoolExecutor(8) as ex:
        futs = {ex.submit(job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # dead worker / crash: record, do not hang
                r = {"gen_id": futs[f][1], "category": futs[f][0], "want": futs[f][2], "n": 0, "error": repr(e)[:300]}
            recs.append(r); log.write(json.dumps({k: r.get(k) for k in ("gen_id", "n", "cpu_s", "error")}) + "\n"); log.flush()
    (ROOT / "data/scan/capacity.json").write_text(json.dumps(recs, indent=1))
    print(len(recs), "cpu", round(sum(r.get("cpu_s", 0) for r in recs), 1))
