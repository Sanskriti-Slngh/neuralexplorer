"""Stage 0: scan all ARC-Mini generators (no training). Writes data/scan/scan.json.

For each generator: N seeded episodes -> error/timeout rate, time per episode,
grid-size distribution, fraction of episodes whose every grid is <= 10x10,
demo/test counts, identity / shape-change rates, and the upstream rule text
(privileged; used only for human selection and the overlap audit).
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data import tgi  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
BUDGET_S = 6.0


def scan(gen_id):
    rec = {"gen_id": gen_id, "ok": 0, "err": 0, "timeout": 0, "errors": [], "max_hw": [],
           "fits10": 0, "n_train": [], "n_test": [], "identity": 0, "shape_change": 0, "t": []}
    try:
        rec["templates"] = tgi.reasoning_templates(gen_id)
    except Exception as e:  # pragma: no cover
        rec["load_error"] = repr(e)
        return rec
    t_start = time.process_time()
    for i in range(N):
        if time.process_time() - t_start > BUDGET_S:
            rec["budget_hit"] = i
            break
        seed = tgi.derive_seed("scan", gen_id, i)
        t0 = time.process_time()
        try:
            _, train, test = tgi.generate_raw(gen_id, seed, timeout=5.0)
        except tgi.GenTimeout:
            rec["timeout"] += 1
            continue
        except Exception as e:
            rec["err"] += 1
            if len(rec["errors"]) < 3:
                rec["errors"].append(repr(e)[:200])
            continue
        rec["t"].append(time.process_time() - t0)
        rec["ok"] += 1
        grids = [g for p in train + test for g in p]
        hw = max(max(g.shape) for g in grids)
        rec["max_hw"].append(int(hw))
        rec.setdefault("min_hw", []).append(int(min(max(g.shape) for g in grids)))
        rec.setdefault("cells", []).append(int(sum(g.size for g in grids)))
        rec.setdefault("copy", []).append(int(all(a.shape == b.shape and np.array_equal(a, b) for a, b in test)))
        rec["fits10"] += int(hw <= 10)
        rec["n_train"].append(len(train))
        rec["n_test"].append(len(test))
        rec["identity"] += int(all(i_.shape == o.shape and np.array_equal(i_, o) for i_, o in train + test))
        rec["shape_change"] += int(any(i_.shape != o.shape for i_, o in train + test))
    rec["t_mean"] = float(np.mean(rec["t"])) if rec["t"] else None
    del rec["t"]
    return rec


if __name__ == "__main__":
    cats = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ARC-Mini"]
    gens = [g for c in cats for g in tgi.list_generators(c)]
    t0 = time.time()
    with Pool(8) as pool:
        recs = pool.map(scan, gens, chunksize=1)
    out = Path(__file__).resolve().parent.parent / "data" / "scan"
    out.mkdir(parents=True, exist_ok=True)
    name = "scan.json" if cats == ["ARC-Mini"] else "scan_agi.json"
    (out / name).write_text(json.dumps({"n_per_gen": N, "commit": tgi.PINNED_COMMIT,
                                               "records": recs}, indent=1))
    print(f"scanned {len(recs)} generators in {time.time() - t0:.1f}s wall")
