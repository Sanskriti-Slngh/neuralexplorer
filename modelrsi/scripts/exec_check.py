"""Execution-checking baseline on the 21 H1 stream concepts, using the adapters saved right after each was learned.
No training. The plain answers were recorded in H1; one concept is regenerated first to prove the adapters reproduce them."""
import json
import os
import time

import mlx.core as mx
from mlx.utils import tree_unflatten

from mrsi import tasks as T
from mrsi.checker import generate_checked
from mrsi.ledger import Ledger, append, rows
from mrsi.model import Reasoner
from mrsi.record import read

H1, OUT = "../results/modelrsi/h1", "../results/modelrsi/exec_check"
os.makedirs(OUT, exist_ok=True)
led = Ledger(f"{OUT}/gpu_ledger.jsonl", 900)
led.check()
R, path = Reasoner(), f"{OUT}/runs.jsonl"
done = {(r["seed"], r["c"]) for r in rows(path)}
verified = False
for s in map(json.loads, open(f"{H1}/stream.jsonl")):
    tr = read(f"{H1}/traces/stream_s{s['seed']}_lr0.001.jsonl.gz")
    for ci, c0 in enumerate(s["concepts"]):
        if (s["seed"], ci) in done:
            continue
        led.check(40)
        t = time.perf_counter()
        x = next(r for r in tr if r["type"] == "concept" and r["c"] == ci)
        plain = next(r for r in tr if r["type"] == "eval" and r["c"] == ci and r["when"] == 24)
        c = T.make_concept(c0["family"], "train", c0["concept_seed"], c0["kind"])
        exs = [T.Example(q["prompt"], q["target"], q["answer"], q["structure"], q["check"]) for q in x["eval"]]
        R.set_adapter(tree_unflatten(list(mx.load(f"{H1}/adapters/stream_s{s['seed']}_lr0.001/c{ci}.safetensors").items())))
        if not verified:
            again = R.generate([e.prompt for e in exs])
            assert again == plain["outputs"], "saved adapter does not reproduce H1's answers"
            verified = True
            print("adapter reproduces H1 answers exactly")
        t1, tok = time.perf_counter(), R.counters["gen_tokens"]
        outs, fixes = generate_checked(R, [e.prompt for e in exs])
        ok = [int(c.verify(e, o)) for e, o in zip(exs, outs)]
        append(path, {"seed": s["seed"], "c": ci, "kind": f"{c0['family']}/{c0['kind']}", "plain_ok": plain["ok"], "ok": ok, "fixes": fixes,
                      "outputs": outs, "seconds": time.perf_counter() - t1, "tokens": R.counters["gen_tokens"] - tok})
        m = lambda v: f"{sum(v[:24]) / 24:.2f}/{sum(v[24:]) / 24:.2f}"
        print(s["seed"], c0["kind"], "plain", m(plain["ok"]), "checked", m(ok), "fixes", sum(fixes), f"{time.perf_counter() - t1:.0f}s", flush=True)
        led.charge(f"s{s['seed']}c{ci}", time.perf_counter() - t)
