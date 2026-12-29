"""Stage 0b: for generators that can emit all-<=10x10 episodes, estimate under the
size filter: acceptance rate, uniqueness of episodes and query targets, grid-size
spread, degenerate rates and copy-input rate. Writes data/scan/deep_scan.json."""
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data import tgi  # noqa: E402

TARGET, MAX_ATTEMPTS, BUDGET_S, MAXHW = 400, 20000, 8.0, 10


def h(pairs):
    m = hashlib.sha1()
    for a, b in pairs:
        for g in (a, b):
            m.update(np.array(g.shape, np.int16).tobytes()); m.update(g.tobytes())
    return m.hexdigest()


def deep(gen_id):
    acc, att, ep_h, tgt_h, sides, copy, ident, const_out, n_test, n_train = 0, 0, set(), set(), [], 0, 0, 0, [], []
    t0 = time.process_time()
    while acc < TARGET and att < MAX_ATTEMPTS and time.process_time() - t0 < BUDGET_S:
        seed = tgi.derive_seed("deep", gen_id, att); att += 1
        try:
            _, train, test = tgi.generate_raw(gen_id, seed, timeout=2.0)
        except Exception:
            continue
        if max(max(g.shape) for p in train + test for g in p) > MAXHW:
            continue
        acc += 1
        ep_h.add(h(train + test)); tgt_h.add(h(test))
        sides += [max(g.shape) for p in train + test for g in p]
        qi, qo = test[0]
        copy += int(qi.shape == qo.shape and np.array_equal(qi, qo))
        ident += int(all(a.shape == b.shape and np.array_equal(a, b) for a, b in train + test))
        const_out += int(len(np.unique(qo)) == 1)
        n_test.append(len(test)); n_train.append(len(train))
    return {"gen_id": gen_id, "attempts": att, "accepted": acc, "accept_rate": acc / max(att, 1),
            "uniq_ep": len(ep_h), "uniq_tgt": len(tgt_h), "side_hist": np.bincount(sides, minlength=11).tolist() if sides else [],
            "copy_query": copy, "identity_ep": ident, "const_query_out": const_out,
            "n_test": sorted(set(n_test)), "n_train": sorted(set(n_train)),
            "cpu_s": time.process_time() - t0}


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "scan"
    scan = json.loads((out / "scan.json").read_text())["records"]
    gens = [r["gen_id"] for r in scan if r["fits10"] > 0]
    t0 = time.time()
    with Pool(8) as pool:
        recs = pool.map(deep, gens, chunksize=1)
    (out / "deep_scan.json").write_text(json.dumps(recs, indent=1))
    print(f"deep-scanned {len(recs)} in {time.time() - t0:.1f}s wall, cpu {sum(r['cpu_s'] for r in recs):.0f}s")
