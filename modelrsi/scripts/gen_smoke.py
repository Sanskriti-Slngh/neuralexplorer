"""Smoke check of the unified generator with the REAL generator model (Qwen3-1.7B, thinking on): ONE generation on recorded practice
runs of H2's planted-fault learners (read-only; their cache lies in the main checkout's results). No learner is trained, no candidate
is evaluated, nothing is submitted to a verifier, and no H2 file is written. GPU ledger cap 300 GPU-s.
    python scripts/gen_smoke.py [fault name]      (default: "learning rate too low")"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from h2_diagnosis import LEARNERS  # noqa: E402  (system descriptions only)
from mrsi.gen.unified import UnifiedGenerator  # noqa: E402
from mrsi.ledger import Ledger  # noqa: E402
from mrsi.llm import LLMServer  # noqa: E402
from mrsi.ops.builtin import default_registry  # noqa: E402

CACHE = "/Users/sanskritisingh/experiments/exp2/results/modelrsi/h2/diagnosis/cache"
OUT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/gen_smoke")


def recorded_runs(fault):
    """(system, the two recorded practice-run records of this H2 learner), read-only."""
    system = LEARNERS[fault]
    slim = json.load(open(os.path.join(os.path.dirname(CACHE), "runs.json")))      # H2's record per "learner|unit"
    full = [json.load(open(f)) for f in glob.glob(f"{CACHE}/diagnosis_*.json")]
    runs = []
    for u in (0, 1):                                  # the full cached record of this learner: same unit and identical scores
        want = slim[f"{fault}|{u}"]["scores"]
        outs = [c["outputs"] for c in slim[f"{fault}|{u}"]["concepts"]]
        hit = sorted((r for r in full if r["unit"] == u and r["scores"] == want and [c["outputs"] for c in r["concepts"]] == outs), key=lambda r: json.dumps(r["scores"]) + str(len(r["tests"])))
        assert hit, f"no cached record for {fault}|{u}"
        runs.append(hit[0])                           # identical evidence whichever of the matching records is used
    return system, runs


def main(fault="learning rate too low"):
    system, runs = recorded_runs(fault)
    os.makedirs(OUT, exist_ok=True)
    led = Ledger(f"{OUT}/gpu_ledger.jsonl", 300)
    led.check(120)
    t = time.perf_counter()
    try:
        with LLMServer() as llm:
            gen = UnifiedGenerator(llm, default_registry(), K=4, explore=0.0)
            x = gen.propose(system, runs, [], seed=0)
    finally:
        led.charge(f"smoke/{fault}", time.perf_counter() - t)
    keep = {k: x[k] for k in ("thought", "replies", "valid_drafts", "refused", "gaps", "diversity", "generator_tokens", "generator_cost", "changes", "weakness") if k in x}
    keep["ranked"] = [{k: c[k] for k in ("source", "changes", "rationale", "mean", "sd", "lcb") if k in c} for c in x["ranked"]]
    keep["fault"], keep["seconds"] = fault, round(time.perf_counter() - t, 1)
    json.dump(keep, open(f"{OUT}/{fault.replace(' ', '_')}.json", "w"), indent=1, default=str)
    print(json.dumps({k: keep[k] for k in ("fault", "seconds", "valid_drafts", "changes", "weakness", "generator_tokens") if k in keep}, default=str))
    print("refused:", [r["reason"] for r in keep["refused"]][:6])
    print("gaps:", keep["gaps"][:3])


if __name__ == "__main__":
    main(*sys.argv[1:])
