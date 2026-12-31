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

    def __init__(self, model=None, log=None, quant_bits=0, bridge=None, adapter=None):
        import os
        import tempfile
        env = {**os.environ, **({"MRSI_LLM_MODEL": model} if model else {}), **({"MRSI_LLM_QUANT": str(quant_bits)} if quant_bits else {}),
               **({"MRSI_LLM_BRIDGE": bridge} if bridge else {}), **({"MRSI_LLM_ADAPTER": adapter} if adapter else {})}
        self.log = log or tempfile.mktemp(prefix="mrsi_llm_", suffix=".log")
        self._err = open(self.log, "w")
        self.p = subprocess.Popen([sys.executable, "-m", "mrsi.llm"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, text=True, env=env)

    def request(self, job):
        self.p.stdin.write(json.dumps(job) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            self._err.flush()
            tail = open(self.log).read()[-3000:]
            raise RuntimeError(f"the model process stopped (exit {self.p.poll()}); its log ends with:\n{tail}")
        return json.loads(line)

    def propose(self, prompt, n, temperature, seed, thinking=True, think_tokens=768, answer_tokens=384, mode="propose", starts=None, numeric=None):
        """starts: optional per-candidate beginnings of the answer (structural diversity after one shared thought).
        numeric: {"sketch", "stats"} of one snapshot, encoded by the server's bridge at the prompt's MARK."""
        return self.request({"mode": mode, "prompt": prompt, "n": n, "temperature": temperature, "seed": seed, "thinking": thinking,
                             "think_tokens": think_tokens, "answer_tokens": answer_tokens, "starts": starts, "numeric": numeric})

    def info(self):
        return self.request({"mode": "info"})

    def embed(self, prefix, candidates, numeric=None, with_tokens=False):
        r = self.request({"mode": "embed", "prefix": prefix, "candidates": candidates, "numeric": numeric})
        return (r["hidden"], r.get("tokens", 0)) if with_tokens else r["hidden"]

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.terminate()
            self.p.wait()
        self._err.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _sampler(t):
    import mlx.core as mx
    return {"sampler": lambda lp: mx.random.categorical(lp / t)} if t else {}


def _sync_time(t0):
    import mlx.core as mx
    mx.synchronize()
    return time.perf_counter() - t0


def propose_job_v0(model, tok, j):
    """The first implementation, kept (instrumented) only to measure it: thinking generated from scratch, then the WHOLE prefix
    (prompt + thought) prefilled AGAIN, then K deep copies of that cache."""
    import copy as _copy

    import mlx.core as mx
    from mlx_lm.generate import batch_generate
    from mlx_lm.models.cache import make_prompt_cache
    T, t0 = {}, time.perf_counter()
    ids = tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], add_generation_prompt=True, enable_thinking=bool(j.get("thinking")))
    T["template_s"] = _sync_time(t0)
    mx.random.seed(j["seed"])
    thought, n_thought = "", 0
    if j.get("thinking"):
        t0 = time.perf_counter()
        r = batch_generate(model, tok, [ids], max_tokens=j["think_tokens"], return_token_ids=True, **_sampler(j["temperature"]))
        T["thinking_s"], T["thinking_prompt_tokens"], T["thinking_prompt_s"] = _sync_time(t0), r.stats.prompt_tokens, r.stats.prompt_time
        thought = r.texts[0].split("</think>")[0]
        n_thought = len(r.token_ids[0])
        thought = thought.replace("<think>", "").strip()
        suffix = tok.encode(("" if "<think>" in tok.decode(ids[-3:]) else "<think>\n") + thought + "\n</think>\n\n", add_special_tokens=False)
        prefix = list(ids) + suffix
    else:
        prefix = list(ids)
    t0 = time.perf_counter()
    cache = make_prompt_cache(model)
    model(mx.array(prefix[:-1])[None], cache=cache)
    mx.eval([c.state for c in cache])
    T["second_prefill_s"], T["second_prefill_tokens"] = _sync_time(t0), len(prefix) - 1
    t0 = time.perf_counter()
    caches = [_copy.deepcopy(cache) for _ in range(j["n"])]
    T["cache_copies_s"] = _sync_time(t0)
    t0 = time.perf_counter()
    r = batch_generate(model, tok, [[prefix[-1]]] * j["n"], prompt_caches=caches, max_tokens=j["answer_tokens"], return_token_ids=True, **_sampler(j["temperature"]))
    T["candidates_s"] = _sync_time(t0)
    n_ans = sum(len(t) for t in r.token_ids)
    return {"thought": thought, "texts": list(r.texts), "tokens": {"prefill": len(prefix), "thought": n_thought, "answers": n_ans}, "timing": T}


class PrefixCache:
    """KV cache of the previous prompt, so the next prompt prefills only what differs after their common beginning (the generator puts
    its static parts, i.e. instructions and the operator library, first). One cache is kept; it is never modified, only copied and trimmed."""

    def __init__(self):
        self.tokens, self.cache = [], None

    def prefill(self, model, ids):
        """-> (cache holding ids, number of tokens reused)."""
        import copy as _copy

        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        n = 0
        while n < min(len(ids), len(self.tokens)) and ids[n] == self.tokens[n]:
            n += 1
        n = min(n, len(ids) - 1)                       # always compute at least the last token
        if self.cache is not None and n > 0:
            cache = _copy.deepcopy(self.cache)
            trim_prompt_cache(cache, len(self.tokens) - n)
        else:
            cache, n = make_prompt_cache(model), 0
        model.model(mx.array(ids[n:])[None], cache=cache)     # the transformer body only: no vocabulary projection for every prompt token
        mx.eval([c.state for c in cache])
        self.tokens, self.cache = list(ids), _copy.deepcopy(cache)
        return cache, n


BATCH = int(__import__("os").environ.get("MRSI_LLM_BATCH", "4"))   # at most this many sequences decode at once: each carries its own
                                                                  # copy of the (~4k-token) prompt cache, so memory grows with the batch


def _generate(model, tok, prompts, caches, max_tokens, temperature, stop):
    """Batched generation continuing from given caches; stops at any of `stop` (token ids) or max_tokens.
    -> (token lists, finish reasons, final caches, stats)"""
    from mlx_lm.generate import BatchGenerator
    g = BatchGenerator(model, stop_tokens=[[t] for t in stop], completion_batch_size=BATCH, prefill_batch_size=BATCH, **_sampler(temperature))
    uids = g.insert(prompts, [max_tokens] * len(prompts), caches=caches)
    out, why, fin = {u: [] for u in uids}, {}, {}
    with g.stats() as stats:
        while rs := g.next_generated():
            for r in rs:
                if r.finish_reason != "stop":
                    out[r.uid].append(r.token)
                if r.finish_reason is not None:
                    why[r.uid], fin[r.uid] = r.finish_reason, r.prompt_cache
    g.close()
    return [out[u] for u in uids], [why[u] for u in uids], [fin[u] for u in uids], stats


MARK = "@@NUMERIC@@"                     # where the bridge's soft tokens go in the prompt (gen.unified puts it before the evidence)
BRIDGE = [None]                           # the server's trained numeric bridge, if one is loaded (MRSI_LLM_BRIDGE)


def _ids(tok, prompt, thinking):
    """Chat-template the prompt; if it holds MARK and a bridge is loaded, -> (ids before, ids after) around the soft tokens."""
    if MARK in prompt and BRIDGE[0] is not None:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=thinking, tokenize=False)
        a, b = text.split(MARK, 1)
        return tok.encode(a, add_special_tokens=False), tok.encode(b, add_special_tokens=False)
    prompt = prompt.replace(MARK, "")
    return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=thinking), None


def _prefill_soft(model, prefix_cache, before, soft, after):
    """Prefill [before ; soft tokens ; after[:-1]]: `before` reuses the previous prompt's prefill; the rest goes in as embeddings."""
    import copy as _copy

    import mlx.core as mx
    pc = prefix_cache or PrefixCache()
    cache, reused = pc.prefill(model, before)
    emb = model.model.embed_tokens
    x = mx.concatenate([soft.astype(emb.weight.dtype), emb(mx.array(after[:-1]))], axis=0)[None]
    model.model(None, cache=cache, input_embeddings=x)
    mx.eval([c.state for c in cache])
    pc.tokens, pc.cache = list(before) + [-1] * soft.shape[0] + list(after[:-1]), _copy.deepcopy(cache)   # sentinels: never reused past here
    return cache, reused


def think(model, tok, j, prefix_cache=None):
    """Prefill (reusing the common beginning with the previous prompt), then think from that cache until </think>.
    -> (cache, nxt, ids, thought_tokens, info): `cache` holds exactly the tokens fed so far and `nxt` the tokens still to feed before
    the answer, so cache offset + len(nxt) == len(prompt + thought + "</think>\n\n")."""
    import mlx.core as mx
    T, t0 = {}, time.perf_counter()
    ids, after = _ids(tok, j["prompt"], bool(j.get("thinking")))
    T["template_s"] = _sync_time(t0)
    mx.random.seed(j["seed"])
    t0 = time.perf_counter()
    if after is not None and j.get("numeric"):
        num = {k: __import__("numpy").array(v, dtype="float32")[None] for k, v in j["numeric"].items()}
        from mrsi.gen.bridge import soft_tokens
        soft = soft_tokens(BRIDGE[0], model.model.embed_tokens, tok, num, 0)
        cache, reused = _prefill_soft(model, prefix_cache, ids, soft, after)
        T["soft_tokens"] = int(soft.shape[0])
        ids = list(ids) + [0] * int(soft.shape[0]) + list(after)          # positions only (for the accounting below)
    else:
        if after is not None:                                              # marker but no numbers: plain prompt
            ids = list(ids) + list(after)
        cache, reused = (prefix_cache or PrefixCache()).prefill(model, ids[:-1])
    T["prefill_s"], T["prefill_tokens"], T["prefill_reused_tokens"] = _sync_time(t0), len(ids) - 1 - reused, reused
    nxt, thought = [ids[-1]], []
    if j.get("thinking"):
        end = tok.convert_tokens_to_ids("</think>")
        t0 = time.perf_counter()
        toks, why, fin, _ = _generate(model, tok, [nxt], [cache], j["think_tokens"], j["temperature"], list(tok.eos_token_ids) + [end])
        T["thinking_s"], thought, cache = _sync_time(t0), toks[0], fin[0]
        # Do not rely on the generator's internal pipelining: the cache must hold exactly prompt + thought. Generation may already
        # have fed the last sampled token (and, at a stop, the stop token itself), so trim whatever lies beyond, then continue with
        # the closing tag and the blank line in every case.
        from mlx_lm.models.cache import trim_prompt_cache
        extra = cache[0].offset - (len(ids) + len(thought))
        if extra < 0:
            raise RuntimeError(f"thinking cache is missing {-extra} tokens")
        if extra:
            trim_prompt_cache(cache, extra)
        nxt = [end] + tok.encode("\n\n", add_special_tokens=False)
        T["thinking_trimmed_tokens"] = extra
        T["thinking_closed_by_model"] = why[0] == "stop"
    return cache, nxt, ids, thought, T


def propose_job(model, tok, j, prefix_cache=None):
    """One prefill, thinking continued from that cache, then n candidate answers decoded in one batch from the thinking's own final
    cache: nothing is computed twice and no cache is deep-copied per candidate (batching merges caches without modifying them).
    -> {"thought", "texts", "tokens": {"prefill", "prefill_reused", "thought", "answers"}, "timing"}"""
    import mlx.core as mx
    cache, nxt, ids, thought, T = think(model, tok, j, prefix_cache)
    starts = (j.get("starts") or [""] * j["n"])[:j["n"]]
    starts += [""] * (j["n"] - len(starts))
    t0 = time.perf_counter()
    prompts, toks = [nxt + tok.encode(s0, add_special_tokens=False) for s0 in starts], []
    for i in range(0, len(prompts), BATCH):      # separate groups: a running batch is never extended (that copies every cache in it)
        g, _, _, _ = _generate(model, tok, prompts[i:i + BATCH], [cache] * len(prompts[i:i + BATCH]), j["answer_tokens"], j["temperature"], list(tok.eos_token_ids))
        toks += g
        mx.clear_cache()
    T["candidates_s"] = _sync_time(t0)
    return {"thought": tok.decode(thought).replace("<think>", "").strip(), "texts": [s0 + tok.decode(t) for s0, t in zip(starts, toks)],
            "tokens": {"prefill": T["prefill_tokens"], "prefill_reused": T["prefill_reused_tokens"], "thought": len(thought), "answers": sum(len(t) for t in toks)},
            "timing": T}


def embed_job(model, tok, j):
    """Final hidden state after [prefix ; candidate] for each candidate, the prefix prefilled once. -> {"hidden": [[float]]}"""
    import copy as _copy

    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    pre, after = _ids(tok, j["prefix"], False)
    if after is not None and j.get("numeric"):                         # the same numbers, through the bridge, as in the proposal
        num = {k: __import__("numpy").array(v, dtype="float32")[None] for k, v in j["numeric"].items()}
        from mrsi.gen.bridge import soft_tokens
        cache, _ = _prefill_soft(model, None, pre, soft_tokens(BRIDGE[0], model.model.embed_tokens, tok, num, 0), after + [after[-1]])
    else:
        pre = list(pre) + list(after or [])
        cache = make_prompt_cache(model)
        model.model(mx.array(pre)[None], cache=cache)
    out, n = [], cache[0].offset
    for c in j["candidates"]:
        cc = _copy.deepcopy(cache)
        ids = tok.encode(c, add_special_tokens=False) or [tok.eos_token_id]
        n += len(ids)
        h = model.model(mx.array(ids)[None], cache=cc)[0, -1].astype(mx.float32)
        out.append([round(float(x), 5) for x in h.tolist()])
    return {"hidden": out, "tokens": n}                 # forward tokens computed (prefix once + every candidate), for compute accounting


def _key(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


if __name__ == "__main__":
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    import os
    t_load = time.perf_counter()
    model, tok = load(os.environ.get("MRSI_LLM_MODEL", MODEL))
    if os.environ.get("MRSI_LLM_ADAPTER"):                 # optional generator adapter phi (Step 5), LoRA weights from a pinned file
        from mlx_lm.tuner.utils import linear_to_lora_layers
        cfg = json.load(open(os.environ["MRSI_LLM_ADAPTER"] + ".json"))
        linear_to_lora_layers(model, cfg["layers"], cfg["lora"])
        model.load_weights(os.environ["MRSI_LLM_ADAPTER"], strict=False)
        model.eval()
    if os.environ.get("MRSI_LLM_BRIDGE"):                  # optional trained numeric bridge (Step 5)
        from mrsi.gen.bridge import NumericBridge
        b = NumericBridge(model.model.embed_tokens.weight.shape[1])
        b.load_weights(os.environ["MRSI_LLM_BRIDGE"])
        b.enabled = True
        BRIDGE[0] = b
    bits = int(os.environ.get("MRSI_LLM_QUANT", "0"))      # optional in-memory weight quantization of the GENERATOR (never the learner)
    if bits:
        import mlx.nn as nn
        nn.quantize(model, group_size=64, bits=bits)
        mx.eval(model.parameters())
    mx.set_cache_limit(512 << 20)
    t_load = time.perf_counter() - t_load
    prefix = PrefixCache()
    for line in sys.stdin:
        j = json.loads(line)
        if j.get("mode") == "info":
            print(json.dumps({"load_s": round(t_load, 2), "model": os.environ.get("MRSI_LLM_MODEL", MODEL), "quant_bits": bits, "batch": BATCH,
                              "peak_memory_gb": round(mx.get_peak_memory() / 2 ** 30, 2)}), flush=True)
            continue
        if j.get("mode") in ("propose", "propose_v0", "embed"):
            f = {"propose": lambda: propose_job(model, tok, j, prefix), "propose_v0": lambda: propose_job_v0(model, tok, j), "embed": lambda: embed_job(model, tok, j)}
            mx.reset_peak_memory()
            r = f[j["mode"]]()
            r.setdefault("timing", {})["peak_memory_gb"] = round(mx.get_peak_memory() / 2 ** 30, 2)
            mx.clear_cache()
            print(json.dumps(r), flush=True)
            continue
        ids = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False) for p in j["prompts"]]
        mx.random.seed(j["seed"])
        t = j["temperature"]
        kw = {"sampler": lambda lp: mx.random.categorical(lp / t)} if t else {}
        print(json.dumps(batch_generate(model, tok, ids, max_tokens=j["max_tokens"], completion_batch_size=16, prefill_batch_size=8, **kw).texts), flush=True)
