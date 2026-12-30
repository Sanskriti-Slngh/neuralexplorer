"""Memory diagnosis: replay the first recorded updates under different memory settings. Stops itself under pressure."""
import subprocess, sys, time
import mlx.core as mx
from mlx_lm.tuner.trainer import grad_checkpoint
from mrsi import tasks as T
from mrsi.learner import BASELINE, Learner
from mrsi.ledger import Ledger
from mrsi.model import Reasoner
from mrsi.record import read

t00 = time.perf_counter()
led = Ledger("../results/modelrsi/h1/gpu_ledger.jsonl", 5400); led.check()
free = lambda: int(subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.split("percentage:")[1].split("%")[0])
mx.set_cache_limit(512 << 20)
tr = [r for r in read(sys.argv[1]) if r["type"] == "update"]
c = T.make_concept("math", "train", 100, "ops")
train, iid, ood = T.make_data(c, 0, 16, 24, 24)
R = Reasoner(); R.model  # weights
print("loaded: active GB", round(mx.get_active_memory() / 1e9, 2), "free%", free(), flush=True)
try:
    for ck in (False, True):
        if ck:
            grad_checkpoint(R.model.layers[0])
        R.reset(0); L = Learner(BASELINE, 0); L.begin_concept(); mx.reset_peak_memory()
        for r in tr:
            t = time.perf_counter()
            per, g = R.grads([train[i] for i in r["idx"]], r["weights"])
            new, norm = L.update_weights(R.adapter(), g, r["lr"]); R.set_adapter(new)
            print("ckpt" if ck else "plain", r["step"], f"{time.perf_counter()-t:.2f}s peak {mx.get_peak_memory()/1e9:.2f} cache {mx.get_cache_memory()/1e9:.2f} free% {free()}",
                  "max loss diff", max(abs(a - b) for a, b in zip(per, r["losses"])), flush=True)
            if free() < 12: print("PRESSURE, stopping this setting"); break
    mx.clear_cache(); mx.reset_peak_memory()
    for n in (16, 48):
        t = time.perf_counter(); outs = R.generate([e.prompt for e in (iid + ood)[:n]])
        print("generate", n, f"{time.perf_counter()-t:.1f}s peak {mx.get_peak_memory()/1e9:.2f} free% {free()} tokens {R.counters['gen_tokens']}", flush=True)
        if free() < 12: break
finally:
    led.charge("memory_diagnosis", time.perf_counter() - t00)
