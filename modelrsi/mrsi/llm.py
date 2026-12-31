"""Qwen3-1.7B as proposal model, in its own short-lived process, so its memory is free again before the next training run.
    echo '{"prompts": [...], "temperature": 0.7, "seed": 0}' | python -m mrsi.llm"""
import hashlib
import json
import subprocess
import sys
import time

from .ledger import append, rows

MODEL = "Qwen/Qwen3-1.7B"


class LocalLLM:
    def __init__(self, max_tokens=160):
        self.max_tokens = max_tokens

    def __call__(self, prompts, temperature, seed):
        return self.batch([{"prompts": prompts, "temperature": temperature, "seed": seed}])[0]

    def batch(self, jobs):
        """Several calls with one model load."""
        r = subprocess.run([sys.executable, "-m", "mrsi.llm"], input="\n".join(json.dumps({**j, "max_tokens": self.max_tokens}) for j in jobs), capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
        return [json.loads(l) for l in r.stdout.splitlines() if l.startswith("[")]

    def saved_batches(self, jobs, path, led, stage):
        """The same calls, but every finished job is saved and charged at once, so a stop loses at most one. Continues where it left off.
        Raises OverBudget before a job that might not fit (1.3 times the slowest so far). -> all replies, in order"""
        done = rows(path)
        assert [r["key"] for r in done] == [_key(j) for j in jobs[:len(done)]], "saved replies belong to other prompts"
        if len(done) < len(jobs):
            led.check()
            with subprocess.Popen([sys.executable, "-m", "mrsi.llm"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
                try:
                    slowest = max((r["s"] for r in done), default=0)
                    for j in jobs[len(done):]:
                        led.check(1.3 * slowest)
                        t = time.perf_counter()
                        p.stdin.write(json.dumps({**j, "max_tokens": self.max_tokens}) + "\n")
                        p.stdin.flush()
                        line = p.stdout.readline()
                        s = time.perf_counter() - t  # the first one includes loading the model
                        led.charge(stage, s)
                        slowest = max(slowest, s)
                        if not line.startswith("["):
                            raise RuntimeError("the model process stopped")
                        append(path, {"key": _key(j), "s": round(s, 1), "texts": json.loads(line)})
                finally:
                    p.stdin.close()
                    p.terminate()
        return [t for r in rows(path) for t in r["texts"]]


def _key(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


if __name__ == "__main__":
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    model, tok = load(MODEL)
    mx.set_cache_limit(512 << 20)
    for line in sys.stdin:
        j = json.loads(line)
        ids = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False) for p in j["prompts"]]
        mx.random.seed(j["seed"])
        t = j["temperature"]
        kw = {"sampler": lambda lp: mx.random.categorical(lp / t)} if t else {}
        print(json.dumps(batch_generate(model, tok, ids, max_tokens=j["max_tokens"], completion_batch_size=16, prefill_batch_size=8, **kw).texts), flush=True)
