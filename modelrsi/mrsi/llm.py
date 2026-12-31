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


class LLMServer:
    """One resident model process for many requests (no reload per call). Requests with "mode" use the functions below; requests
    without it are the original batch format, unchanged."""

    def __init__(self, model=None):
        env = None
        if model:
            import os
            env = {**os.environ, "MRSI_LLM_MODEL": model}
        self.p = subprocess.Popen([sys.executable, "-m", "mrsi.llm"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

    def request(self, job):
        self.p.stdin.write(json.dumps(job) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the model process stopped")
        return json.loads(line)

    def propose(self, prompt, n, temperature, seed, thinking=True, think_tokens=768, answer_tokens=384):
        return self.request({"mode": "propose", "prompt": prompt, "n": n, "temperature": temperature, "seed": seed, "thinking": thinking,
                             "think_tokens": think_tokens, "answer_tokens": answer_tokens})

    def embed(self, prefix, candidates):
        return self.request({"mode": "embed", "prefix": prefix, "candidates": candidates})["hidden"]

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.terminate()
            self.p.wait()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _sampler(t):
    import mlx.core as mx
    return {"sampler": lambda lp: mx.random.categorical(lp / t)} if t else {}


def propose_job(model, tok, j):
    """Think once (optional), then decode n candidate answers in ONE batch from ONE shared prefilled cache.
    -> {"thought", "texts", "tokens": {"prefill", "thought", "answers"}}"""
    import copy as _copy

    import mlx.core as mx
    from mlx_lm.generate import batch_generate
    from mlx_lm.models.cache import make_prompt_cache
    ids = tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], add_generation_prompt=True, enable_thinking=bool(j.get("thinking")))
    mx.random.seed(j["seed"])
    thought, n_thought = "", 0
    if j.get("thinking"):
        r = batch_generate(model, tok, [ids], max_tokens=j["think_tokens"], return_token_ids=True, **_sampler(j["temperature"]))
        thought = r.texts[0].split("</think>")[0]
        n_thought = len(r.token_ids[0]) if getattr(r, "token_ids", None) else len(tok.encode(thought))
        thought = thought.replace("<think>", "").strip()
        suffix = tok.encode(("" if "<think>" in tok.decode(ids[-3:]) else "<think>\n") + thought + "\n</think>\n\n", add_special_tokens=False)
        prefix = list(ids) + suffix
    else:
        prefix = list(ids)
    cache = make_prompt_cache(model)
    model(mx.array(prefix[:-1])[None], cache=cache)
    mx.eval([c.state for c in cache])
    r = batch_generate(model, tok, [[prefix[-1]]] * j["n"], prompt_caches=[_copy.deepcopy(cache) for _ in range(j["n"])], max_tokens=j["answer_tokens"],
                       return_token_ids=True, **_sampler(j["temperature"]))
    n_ans = sum(len(t) for t in r.token_ids) if getattr(r, "token_ids", None) else sum(len(tok.encode(t)) for t in r.texts)
    return {"thought": thought, "texts": list(r.texts), "tokens": {"prefill": len(prefix), "thought": n_thought, "answers": n_ans}}


def embed_job(model, tok, j):
    """Final hidden state after [prefix ; candidate] for each candidate, the prefix prefilled once. -> {"hidden": [[float]]}"""
    import copy as _copy

    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    pre = tok.apply_chat_template([{"role": "user", "content": j["prefix"]}], add_generation_prompt=True, enable_thinking=False)
    cache = make_prompt_cache(model)
    model.model(mx.array(pre)[None], cache=cache)
    out = []
    for c in j["candidates"]:
        cc = _copy.deepcopy(cache)
        h = model.model(mx.array(tok.encode(c, add_special_tokens=False) or [tok.eos_token_id])[None], cache=cc)[0, -1].astype(mx.float32)
        out.append([round(float(x), 5) for x in h.tolist()])
    return {"hidden": out}


def _key(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


if __name__ == "__main__":
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    import os
    model, tok = load(os.environ.get("MRSI_LLM_MODEL", MODEL))
    mx.set_cache_limit(512 << 20)
    for line in sys.stdin:
        j = json.loads(line)
        if j.get("mode") in ("propose", "embed"):
            print(json.dumps((propose_job if j["mode"] == "propose" else embed_job)(model, tok, j)), flush=True)
            continue
        ids = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False) for p in j["prompts"]]
        mx.random.seed(j["seed"])
        t = j["temperature"]
        kw = {"sampler": lambda lp: mx.random.categorical(lp / t)} if t else {}
        print(json.dumps(batch_generate(model, tok, ids, max_tokens=j["max_tokens"], completion_batch_size=16, prefill_batch_size=8, **kw).texts), flush=True)
