"""Measured cost of one generation, stage by stage (minimal smoke; inference only; no training, no evaluation, nothing submitted).
Model loaded once. Configurations, on recorded H2 practice runs (read-only):
  A  first implementation (llm.propose_job_v0), K=4, 3 proposals per reply   = the 46.5 GPU-s smoke check
  B  cached path (llm.propose_job), same configuration
  C  cached path, another learner right after B: the static beginning of the prompt is reused
  D  cached path, K=6, one proposal per reply
GPU ledger cap 600 GPU-s (raised from 400 after an out-of-memory crash forced configurations A-C to run twice; reported).
    python scripts/gen_profile.py"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from gen_smoke import recorded_runs  # noqa: E402
from mrsi.gen.unified import UnifiedGenerator  # noqa: E402
from mrsi.ledger import Ledger  # noqa: E402
from mrsi.llm import LLMServer  # noqa: E402
from mrsi.ops.builtin import default_registry  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/gen_profile")
CONFIGS = [("A", "learning rate too low", dict(K=4, per_reply=3, llm_mode="propose_v0"), 0),
           ("B", "learning rate too low", dict(K=4, per_reply=3), 0),
           ("C", "wrong optimizer", dict(K=4, per_reply=3), 0),
           ("D", "learning rate too low", dict(K=6, per_reply=1), 0),          # out of GPU memory with all 6 decoding at once (fixed: batch 4)
           ("E", "learning rate too low", dict(K=6, per_reply=1), 8),          # generator weights quantized to 8 bits in memory
           ("F", "learning rate too low", dict(K=6, per_reply=1), 4),          # 4 bits
           ("G", "learning rate too low", dict(K=6, per_reply=1), 0),          # after the fixes: current values shown, per-candidate focus,
           ("H", "learning rate too low", dict(K=6, per_reply=1), 8)]          #   prefill without vocabulary projection; G full precision, H 8 bits


def main():
    os.makedirs(OUT, exist_ok=True)
    led = Ledger(f"{OUT}/gpu_ledger.jsonl", 600)
    led.check(60)
    path = f"{OUT}/profile.jsonl"
    done = {json.loads(l)["config"] for l in open(path)} if os.path.exists(path) else set()
    out, t = {}, time.perf_counter()
    try:
        for bits in sorted({b for *_, b in CONFIGS}):
            todo = [c for c in CONFIGS if c[3] == bits and c[0] not in done]
            if not todo:
                continue
            t0 = time.perf_counter()
            with LLMServer(log=f"{OUT}/server_q{bits}.log", quant_bits=bits) as llm:
                info = {**llm.info(), "process_start_to_ready_s": round(time.perf_counter() - t0, 2)}
                with open(path, "a") as f:
                    f.write(json.dumps({"config": f"server_q{bits}", **info}) + "\n")
                for name, fault, kw, _ in todo:
                    run_one(llm, name, fault, kw, path, out)
    finally:
        led.charge("profile", time.perf_counter() - t)


def run_one(llm, name, fault, kw, path, out):
    system, runs = recorded_runs(fault)
    gen = UnifiedGenerator(llm, default_registry(), explore=0.0, **kw)
    t1 = time.perf_counter()
    x = gen.propose(system, runs, [], seed=0)
    wall = time.perf_counter() - t1
    refused_tokens = sum(len(json.dumps(r["proposal"])) for r in x["refused"]) // 4          # rough: 4 characters per token
    out[name] = {"fault": fault, **kw, "wall_s": round(wall, 2), "outer": {k: round(v, 3) for k, v in x["timing"].items()},
                 "model": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x["llm_timing"].items()},
                 "tokens": x["generator_tokens"], "valid_proposals": x["valid_drafts"], "refused": len(x["refused"]),
                 "refused_reasons": sorted({r["reason"][:60] for r in x["refused"]}), "approx_tokens_in_refused": refused_tokens,
                 "candidates_ranked": len(x["ranked"]), "chosen": x.get("changes")}
    print(name, json.dumps(out[name]))
    with open(path, "a") as f:
        f.write(json.dumps({"config": name, **out[name]}, default=str) + "\n")


if __name__ == "__main__":
    main()
