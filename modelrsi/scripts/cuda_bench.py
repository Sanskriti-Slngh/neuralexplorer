"""Benchmark on the rented CUDA GPU against the Mac M5 (same code, same seeds). Writes results/modelrsi/cuda_bench/bench.json.
  generator  one generation, full precision, K=6, on a recorded zoo state (Mac: about 42 s, config G of the generator profile)
  learner    one practice stream of zoo learner 3 (Mac: 173 GPU-s; scores compared)
  verifier   the verifier's test suite (CPU)"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/cuda_bench")


def main(record, row):
    import mlx.core as mx

    from mrsi.evaluate import Evaluator
    from mrsi.gen.unified import UnifiedGenerator
    from mrsi.llm import LLMServer
    from mrsi.model import Reasoner
    from mrsi.ops.builtin import default_registry
    os.makedirs(OUT, exist_ok=True)
    rec, row, res = json.load(open(record)), json.load(open(row)), {}
    t = time.perf_counter()
    with LLMServer(log=f"{OUT}/server.log") as llm:
        info = llm.info()
        g = UnifiedGenerator(llm, default_registry(), K=6, explore=0.0)
        t1 = time.perf_counter()
        x = g.propose(row["system"], [rec], [], seed="bench")
        res["generator"] = {"load": info, "wall_s": round(time.perf_counter() - t1, 2), "model_timing": x["llm_timing"], "tokens": x["generator_tokens"],
                            "valid": x["valid_drafts"], "ranked": len(x["ranked"])}
    print("generator", json.dumps(res["generator"]), flush=True)
    mx.reset_peak_memory()
    ev = Evaluator(Reasoner(), f"{OUT}/cache", keep=20)
    t1 = time.perf_counter()
    r = ev.run(row["system"], row["pool"], row["unit"])
    res["learner"] = {"wall_s": round(time.perf_counter() - t1, 1), "scores": r["scores"], "mac_scores": row["scores"], "mac_gpu_s": row["gpu_s"],
                      "peak_memory_gb": round(mx.get_peak_memory() / 2 ** 30, 2)}
    print("learner", json.dumps(res["learner"]), flush=True)
    t1 = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_verify.py"], capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."),
                       env={**os.environ, "PYTHONPATH": "."})
    res["verifier"] = {"wall_s": round(time.perf_counter() - t1, 1), "result": p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-300:]}
    print("verifier", json.dumps(res["verifier"]), flush=True)
    res["total_s"] = round(time.perf_counter() - t, 1)
    json.dump(res, open(f"{OUT}/bench.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
