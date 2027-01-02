"""Selection study, step 0 (reports/LOOPED_RSI_V2_SELECTION_STUDY.md section 7, approved 2027-01-01): per-view leave-one-out
demonstration consistency on all 1,380 base_val tasks. Read-only on the 5-pass checkpoint (EMA); no training.

For each task, each of its 3 visible demonstrations j is the target and the OTHER two are the context (j is excluded from its own
context by index; asserted). The demonstration is run under the same 8 seeded views as Phase A, for 2 loops (the 8x2 strategy).
Per view: leave-one-out exact and loss (stablemax CE) at loop 2, averaged over the 3 demonstrations. Also timed in the same run:
the 8x2 query pass and the 16x2 / 32x2 query passes on 32 tasks (to express the extra compute as an equivalent number of views).
Budget: cumulative cap anchored in the v2 Mac ledger (ledger total + 600 s); the phase stops itself before the cap; resumable.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_eval_full as E  # noqa: E402
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.fast_state import augmentations, seed_of  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402

OUT = ROOT / "runs_lrsi" / "v2" / "eval_full" / "demo_consistency.jsonl"
TIMING = ROOT / "runs_lrsi" / "v2" / "eval_full" / "demo_consistency_timing.json"
LEDGER = E.LEDGER
ADD_S, MARGIN = 600.0, 20.0
LOOPS = 2


def anchor():
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    a = [r for r in rows if r.get("stage") == "selection_step0_budget"]
    if a:
        return float(a[-1]["cap_abs"])
    cap = budget.spent(LEDGER) + ADD_S
    budget.charge("selection_step0_budget", 0.0, path=LEDGER, cap_abs=round(cap, 1), note="user-approved 600 Mac-s (step 0, read-only)")
    return cap


@torch.no_grad()
def task_dc(model, enc, t, dev):
    demos = t.pairs[:-1]
    augs = E.views(t.uid)
    ex = np.zeros((len(demos), len(augs))); lo = np.zeros((len(demos), len(augs)))
    for j in range(len(demos)):
        ctx_idx = [k for k in range(len(demos)) if k != j]
        assert j not in ctx_idx and len(ctx_idx) == len(demos) - 1           # the evaluated demonstration is not in its context
        ctx = [demos[k] for k in ctx_idx]
        x, y = demos[j]
        r = V.predict_steps(model, enc, ctx, [x], augs, t.bucket, LOOPS, dev)[0]
        for v, a in enumerate(augs):
            ex[j, v] = V._eq(r["steps"][-1][v], y)
            lo[j, v] = E.loss_of(r["logits"][-1][v:v + 1], y, a, t.bucket)
    return {"uid": t.uid, "dc_exact_per_view": ex.mean(0).tolist(), "dc_loss_per_view": lo.mean(0).tolist(),
            "dc_exact_per_demo_view": ex.tolist(), "dc_loss_per_demo_view": lo.tolist()}


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    cap = anchor()
    print(f"budget: cap {cap:.0f} s, ledger {budget.spent(LEDGER):.0f} s", flush=True)
    model, enc, _ = V.load_v2(E.CKPT, dev)
    tasks = V.load_arcmini(ARCMINI_ROOT, "base_val")
    rem = cap - budget.spent(LEDGER)
    if rem <= MARGIN + 5:
        print("no budget left"); return
    with budget.guarded("selection_step0", LEDGER, cap, rem, power_check=True) as x:
        deadline = time.time() + rem - MARGIN
        if not TIMING.exists():                                               # measured compute, same run and conditions
            order = np.random.default_rng(seed_of("v2-dc-timing")).permutation(len(tasks))[:32]
            tm = {}
            for name, fn in (("query_8x2", lambda t: V.predict_steps(model, enc, t.pairs[:-1], [t.pairs[-1][0]], E.views(t.uid), t.bucket, 2, dev)),
                             ("query_16x2", lambda t: V.predict_steps(model, enc, t.pairs[:-1], [t.pairs[-1][0]], augmentations(16, seed_of("v2-eval-views", t.uid)), t.bucket, 2, dev)),
                             ("query_32x2", lambda t: V.predict_steps(model, enc, t.pairs[:-1], [t.pairs[-1][0]], augmentations(32, seed_of("v2-eval-views", t.uid)), t.bucket, 2, dev)),
                             ("demo_consistency_8x2", lambda t: task_dc(model, enc, t, dev))):
                E.sync(dev); t0 = time.perf_counter()
                for i in order:
                    fn(tasks[i])
                E.sync(dev); tm[name] = round((time.perf_counter() - t0) / len(order), 4)
            TIMING.write_text(json.dumps({"s_per_task": tm, "n_tasks": len(order), "device": dev}, indent=1))
        seen = {json.loads(l)["uid"] for l in OUT.read_text().splitlines() if l.strip()} if OUT.exists() else set()
        n = 0; t0 = time.time()
        with open(OUT, "a") as f:
            for t in tasks:
                if t.uid in seen:
                    continue
                if time.time() > deadline:
                    print("budget reached; stopping (resumable)", flush=True); break
                f.write(json.dumps(task_dc(model, enc, t, dev)) + "\n"); f.flush(); n += 1
                if (len(seen) + n) % 200 == 0:
                    print(f"{len(seen) + n}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
        x["done"] = len(seen) + n
    print(f"done {len(seen) + n}/{len(tasks)}; ledger {budget.spent(LEDGER):.0f} of cap {cap:.0f}", flush=True)


if __name__ == "__main__":
    main()
