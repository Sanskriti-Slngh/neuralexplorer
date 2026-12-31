"""Step 5 driver (results/modelrsi/step5/README.md). One GPU ledger, hard cap 20,500 GPU-s (approved), and a hard cap per phase:
D0 400, D1 6,800, D2 9,100, T 4,200. Every phase begins with a smoke run (counted). Resumable; raw records are jsonl.

  d1 [n]     learner zoo on the gen_zoo pool: one practice stream per learner (Evaluator.run; numeric snapshots and hindsight)
  d1-smoke   one learner
Practice data only: pools gen_zoo (training data) and gen_select (model selection). Nothing here touches a verifier pool."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrsi.ledger import Ledger, OverBudget, append, rows  # noqa: E402
from mrsi.verify.spec import digest  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5")
CAP, PHASE = 20_500, {"D0": 400, "D1": 6_800, "D2": 9_100, "T": 4_200}


def ledger():
    return Ledger(f"{ROOT}/gpu_ledger.jsonl", CAP)


def spent(phase):
    return sum(r["s"] for r in rows(f"{ROOT}/gpu_ledger.jsonl") if r["stage"].startswith(phase + "/"))


def check(led, phase, need):
    led.check(need)
    if spent(phase) + need > PHASE[phase]:
        raise OverBudget(f"phase {phase}: {spent(phase):.0f} + {need} > {PHASE[phase]} GPU-s (approved phase cap)")


def evaluator(R=None):
    from mrsi.evaluate import Evaluator
    from mrsi.model import Reasoner
    return Evaluator(R or Reasoner(), f"{ROOT}/cache")


def d1(n=36, smoke=False):
    from mrsi.gen.zoo import zoo
    from mrsi.ops.builtin import default_registry
    led, path = ledger(), f"{ROOT}/d1_zoo.jsonl"
    done = {r["learner"] for r in rows(path)}
    ev = evaluator()
    todo = zoo(1 if smoke else n, default_registry())
    for i, system, changes in todo:
        if i in done:
            continue
        pool = "gen_select" if i % 6 == 5 else "gen_zoo"            # one learner in six is held out for model selection
        try:
            check(led, "D1", 260)
        except OverBudget as e:
            print("stopped:", e)
            break
        t = time.perf_counter()
        try:
            r = ev.run(system, pool, i)
            append(path, {"learner": i, "pool": pool, "unit": i, "changes": changes, "system": system, "system_digest": digest(system),
                          "scores": r["scores"], "cost": r["cost"], "numeric_path": r.get("numeric_path"), "seed": i,
                          "record": f"{pool}_{i}", "gpu_s": round(time.perf_counter() - t, 1)})
        finally:
            led.charge(f"D1/{'smoke' if smoke else 'zoo'}/{i}", time.perf_counter() - t)
        print(i, pool, round(time.perf_counter() - t), {k: round(v, 3) for k, v in r["scores"].items()}, flush=True)
    print("D1 spent", round(spent("D1")))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "d1-smoke":
        d1(smoke=True)
    elif cmd == "d1":
        d1(int(sys.argv[2]) if len(sys.argv) > 2 else 36)
