"""More-views control (reports/LOOPED_RSI_V2_SELECTION_STUDY.md): 35 views x 2 loops on all 1,380 base_val tasks, read-only
(5-pass checkpoint, EMA; no training). The compute matches the 8x2 query pass plus the demonstration-consistency pass (about 27
extra views). Views = augmentations(35, seed_of("v2-eval-views", uid)); its first 8 are exactly the Phase A views, so nested
subsets 8 / 16 / 24 / 35 are read from the same run. Per task: all loop-1 and loop-2 predictions (unique grids + indices),
unrounded q, target. Ledger-anchored cap; resumable."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_eval_full as E  # noqa: E402
from srsi_lrsi import budget, v2 as V  # noqa: E402
from srsi_lrsi.fast_state import augmentations, seed_of  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
OUT = ROOT / "runs_lrsi/v2/eval_full/views35.jsonl"; ADD_S, MARGIN, NV = 720.0, 20.0, 35

def anchor():
    rows = [json.loads(l) for l in E.LEDGER.read_text().splitlines() if l.strip()]
    a = [r for r in rows if r.get("stage") == "views35_budget"]
    if a:
        return float(a[-1]["cap_abs"])
    cap = budget.spent(E.LEDGER) + ADD_S
    budget.charge("views35_budget", 0.0, path=E.LEDGER, cap_abs=round(cap, 1), note="35-view comparison, read-only (user asked to run it; 720 s cap)")
    return cap

@torch.no_grad()
def task(model, enc, t, dev):
    augs = augmentations(NV, seed_of("v2-eval-views", t.uid))
    assert all(np.array_equal(a[2], b[2]) and a[:2] == b[:2] for a, b in zip(augs[:8], E.views(t.uid)))   # first 8 = Phase A views
    r = V.predict_steps(model, enc, t.pairs[:-1], [t.pairs[-1][0]], augs, t.bucket, 2, dev)[0]
    uniq, pred = [], []
    for st in r["steps"]:
        row = []
        for g in st:
            k = E.gkey(g)
            if k is None: row.append(-1); continue
            if k not in uniq: uniq.append(k)
            row.append(uniq.index(k))
        pred.append(row)
    return {"uid": t.uid, "target": E.gkey(t.pairs[-1][1]), "grids": uniq, "pred": pred, "q": r["q"]}

def main():
    dev = "mps"; cap = anchor()
    model, enc, _ = V.load_v2(E.CKPT, dev); tasks = V.load_arcmini(ARCMINI_ROOT, "base_val")
    rem = cap - budget.spent(E.LEDGER)
    print(f"budget: cap {cap:.0f}, remaining {rem:.0f} s", flush=True)
    with budget.guarded("views35", E.LEDGER, cap, rem, power_check=True) as x:
        deadline = time.time() + rem - MARGIN
        seen = {json.loads(l)["uid"] for l in OUT.read_text().splitlines() if l.strip()} if OUT.exists() else set()
        n = 0; t0 = time.time()
        with open(OUT, "a") as f:
            for t in tasks:
                if t.uid in seen: continue
                if time.time() > deadline: print("budget reached; stopping (resumable)", flush=True); break
                f.write(json.dumps(task(model, enc, t, dev)) + "\n"); f.flush(); n += 1
                if (len(seen) + n) % 200 == 0: print(f"{len(seen) + n}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
        x["done"] = len(seen) + n; x["s_per_task"] = round((time.time() - t0) / max(1, n), 4)
    print(f"done {len(seen) + n}; {(time.time() - t0) / max(1, n):.3f} s/task", flush=True)

if __name__ == "__main__":
    main()
