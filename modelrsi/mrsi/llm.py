"""Qwen3-1.7B as proposal model, in its own short-lived process, so its memory is free again before the next training run.
    echo '{"prompts": [...], "temperature": 0.7, "seed": 0}' | python -m mrsi.llm"""
import json
import subprocess
import sys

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
        kw = {"fallback_sampler": lambda lp: mx.random.categorical(lp / t)} if t else {}
        print(json.dumps(batch_generate(model, tok, ids, max_tokens=j["max_tokens"], completion_batch_size=16, prefill_batch_size=8, **kw).texts), flush=True)
