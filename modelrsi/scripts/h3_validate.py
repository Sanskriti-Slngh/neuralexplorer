"""Does the verifier name real changes correctly? Known cases, judged by the verifier process on the real model.
`run` needs the GPU. The verifier runs in its own process and holds the streams; this script only names the systems."""
import functools
import json
import sys
import time

from mrsi.evaluate import real_evaluator
from mrsi.improve import changed
from mrsi.ledger import Ledger
from mrsi.verify.spec import BASE
from mrsi.verify.verifier import start

OUT, N = "../results/modelrsi/h3/validation", 14


def make(*edits):
    s = BASE
    for p, v in edits:
        s = changed(s, p, v)
    return s


GOOD = [("memory.replay", 0.5), ("memory.per_concept", 64)]
SYSTEMS = {
    "slow": make(*GOOD, ("weights.lr", 3e-4)),
    "good": make(*GOOD),
    "good, calculator": make(*GOOD, ("execution.check", "arithmetic")),
    "good, no replay": make(("memory.per_concept", 64)),
    "good, short answers": make(*GOOD, ("execution.max_tokens", 110)),
    "good, 60 kept": make(*GOOD[:1], ("memory.per_concept", 60)),
}
PAIRS = {  # (new, old): labels that must appear, labels that must not
    ("good", "slow"): (["learns better"], ["executes better only", "forgets"]),
    ("good, calculator", "good"): (["executes better only"], ["learns better", "forgets"]),
    ("good, no replay", "good"): (["forgets"], ["executes better only"]),
    ("good, short answers", "slow"): (["learns better", "does not transfer"], ["executes better only", "forgets"]),
    ("good, 60 kept", "good"): ([], ["learns better", "executes better only", "forgets"]),
}
CAP = 7200

if __name__ == "__main__":
    if sys.argv[1] == "run":
        from mrsi.gate import open_experiment
        open_experiment("h3/validation")
        kinds = None
        led = Ledger(f"{OUT}/gpu_ledger.jsonl", CAP)
        led.check(600)
        t = time.perf_counter()
        _, exp, p = start(functools.partial(real_evaluator, f"{OUT}/cache", kinds), log_path=f"{OUT}/verifier_log.jsonl",
                          guarded=("mrsi/evaluate.py", "mrsi/measure.py", "mrsi/grade1.py", "mrsi/tasks2.py", "mrsi/splits_v2.json"))
        try:
            r = exp.call("compare", SYSTEMS, [list(k) for k in PAIRS], N)
        finally:
            led.charge("validation", time.perf_counter() - t)
            p.terminate()
        json.dump(r, open(f"{OUT}/result.json", "w"), indent=1)
    r, ok = json.load(open(f"{OUT}/result.json")), []
    for (a, b), (must, never) in PAIRS.items():
        x = r["pairs"][f"{a} vs {b}"]
        ok.append(set(must) <= set(x["kind_of_change"]) and not set(never) & set(x["kind_of_change"]) and x["kind_of_change"] != "inert")
        print("PASS" if ok[-1] else "FAIL", f"{a} vs {b}", x["kind_of_change"], json.dumps(x["change"]), "cost", x["cost_ratio"])
    print(sum(ok), "of", len(ok), "| means", {k: {m: round(sum(v) / len(v), 3) for m, v in s.items()} for k, s in r["scores"].items()})
