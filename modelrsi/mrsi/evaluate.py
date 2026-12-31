"""Runs a system on short real learning streams and measures it. One `unit` is a stream of 3 concepts, one per family, chosen by the unit
number alone, so every system meets the same concepts, examples, order and tests.

Pools draw from separate parts of environment v2 and never share a concept:
  diagnosis   what a generator may see in detail
  practice    where generators are compared with each other
  screen, probation   the verifier's own part of `train`
  certify     `selection` split"""
import hashlib
import json
import os
import random
import shutil

from . import tasks2 as T
from .curriculum import Env
from .grade1 import grade
from .lifetime import Budget, run_lifetime
from .measure import measure
from .record import Recorder, read
from .system import RankLimited, SystemLearner, answer

POOLS = {"diagnosis": ("train", 10_000), "practice": ("train", 20_000), "screen": ("train", 30_000), "probation": ("train", 40_000), "certify": ("selection", 0)}
PER_FAMILY = {"math": ("ops", "seq", "digits"), "algo": ("pipe", "graph", "dp"), "code": ("kit",)}
N = 16                       # familiar tests and unseen tests per concept
TRAINING = ("weights", "memory", "learning")
MS_TRAIN, MS_GEN = 1.05, 2.1  # measured in H1 per token; a fixed price keeps cost identical on every rerun


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def concepts_for(pool, unit, kinds=None):
    split, base = POOLS[pool]
    rng = random.Random(f"unit/{pool}/{unit}")
    pick = {f: [k for k in ks if kinds is None or k in kinds] for f, ks in PER_FAMILY.items()}
    ks = [(f, v[(unit + (unit // len(v) if f == "algo" else 0)) % len(v)]) for f, v in pick.items() if v]
    rng.shuffle(ks)
    return [(f, split, base + 10 * unit + i, k) for i, (f, k) in enumerate(ks)]


def training_part(system):
    """The settings that change training. Systems that agree on them share trained adapters."""
    s = {f: dict(system[f]) for f in TRAINING}
    s["memory"] = {k: v for k, v in s["memory"].items() if not k.startswith("retrieve")}
    return s


class Evaluator:
    """evaluator(system, pool, unit) -> five measurements (stream averages and per concept), cost and a hash of all answers. Deterministic; results and adapters are cached."""

    def __init__(self, reasoner, cache_dir, kinds=None, keep=400, pilot=False):
        """pilot: transfer is judged on FAR problems and the learner may ask for longer examples (mrsi/curriculum.py)."""
        self.pilot = pilot
        self.R, self.dir, self.kinds, self.keep, self.last = reasoner, cache_dir, kinds, keep, None
        os.makedirs(f"{cache_dir}/adapters", exist_ok=True)

    # ---- training, once per distinct training description
    def _train(self, system, pool, unit):
        part = training_part(system)
        if system["learning"]["harder"] and not self.pilot:
            raise ValueError("longer examples would spoil the transfer tests of plain v2")
        d = f"{self.dir}/adapters/{digest([part, pool, unit, self.kinds] + ["pilot"] * self.pilot)}"
        if not os.path.exists(f"{d}/done.json"):
            shutil.rmtree(d, ignore_errors=True)
            L = SystemLearner({**system, **part}, seed=unit)
            before, stores = dict(self.R.counters), []
            keep_memory = L.update_memory

            def note(pool_, history):  # which examples stay available after each concept
                keep_memory(pool_, history)
                stores.append([e.prompt for e in L.memory])
            L.update_memory = note
            run_lifetime(RankLimited(self.R, system["weights"]["rank"]), L, concepts_for(pool, unit, self.kinds), unit, Budget(n_iid=N, n_ood=N), retention=False, log=lambda *_: None,
                         recorder=Recorder(f"{d}/trace.jsonl.gz", d), env=Env(system["learning"]) if self.pilot else T, scoring=False)
            json.dump({"train_tokens": self.R.counters["train_tokens"] - before["train_tokens"], "stores": stores}, open(f"{d}/done.json", "w"))
            self._trim()
        os.utime(d)
        return d, json.load(open(f"{d}/done.json"))

    def _trim(self):
        """Adapters are 14 MB each and can be rebuilt; drop the least recently used."""
        root = f"{self.dir}/adapters"
        for name in sorted(os.listdir(root), key=lambda n: os.path.getmtime(f"{root}/{n}"))[:-self.keep]:
            shutil.rmtree(f"{root}/{name}")

    def _load(self, path):
        import mlx.core as mx
        from mlx.utils import tree_unflatten
        self.R.set_adapter(tree_unflatten(list(mx.load(path).items())))

    # ---- scoring
    def run(self, system, pool, unit):
        """-> everything about one stream, including answers. Callers outside the diagnosis pool must not pass this on."""
        key = digest([{f: system[f] for f in (*TRAINING, "execution")}, pool, unit, self.kinds] + ["pilot"] * self.pilot)
        path = f"{self.dir}/{pool}_{unit}_{key}.json"
        if os.path.exists(path):
            return json.load(open(path))
        d, info = self._train(system, pool, unit)
        trace = read(f"{d}/trace.jsonl.gz")
        C = [x for x in trace if x["type"] == "concept"]
        ex = lambda e: T.Example(e["prompt"], e["target"], e["answer"], e["structure"], e["check"])
        by_prompt = {e["prompt"]: ex(e) for x in C for e in x["train"]}
        cons, taken = [], set()
        for f, split, s, k in concepts_for(pool, unit, self.kinds):
            cons.append(T.make_concept(f, split, s, k, tuple(sorted(taken))))
            taken |= set(cons[-1].names)
        tests = [x["eval"] for x in C]
        plain_x = {"check": "none", "max_fixes": 8, "max_tokens": 224, "samples": 1, "retries": 0}
        plain, same = {**system, "execution": plain_x}, system["execution"] == plain_x
        spent = 0

        def ask(sys_, exs, store, own):
            nonlocal spent
            g = self.R.counters["gen_tokens"]
            out = answer(self.R, [e["prompt"] for e in exs], sys_, store, seed=unit)
            spent += (self.R.counters["gen_tokens"] - g) * own
            return out
        judge = lambda i, exs, outs: [grade(e, o, cons[i].verify(ex(e), o)) for e, o in zip(exs, outs)]
        rows = []
        for i, x in enumerate(C):
            self._load(f"{d}/c{i}.safetensors")
            store = [by_prompt[e["prompt"]] for e in x["train"]] + [by_prompt[p] for p in (info["stores"][i - 1] if i else [])]
            out = ask(system, tests[i], store, True)
            po = out if same else ask(plain, tests[i], store, False)
            rows.append({"kind": cons[i].kind, "outputs": out, "after": judge(i, tests[i], out), "plain_after": judge(i, tests[i], po), "end": None, "before": self._before(pool, unit, i, tests[i], judge)})
        self._load(f"{d}/c{len(C) - 1}.safetensors")
        store = [by_prompt[p] for p in info["stores"][-1]]
        for i in range(len(C) - 1):
            out = ask(system, tests[i][:N], store, True)
            rows[i].update(end=judge(i, tests[i][:N], out), end_outputs=out)
        ups = [x for x in trace if x["type"] == "update"]
        scores, each = measure(rows, N)
        r = {"system": digest(system), "pool": pool, "unit": unit, "scores": scores, "by_concept": [{"kind": x["kind"], **e} for x, e in zip(rows, each)], "cost": (MS_TRAIN * info["train_tokens"] + MS_GEN * spent) / 1000,
             "behaviour": digest([[x["outputs"], x.get("end_outputs")] for x in rows]), "concepts": rows,
             "losses": [[round(sum(u["losses"]) / len(u["losses"]), 4) for u in ups if u["c"] == i] for i in range(len(C))], "tests": tests}
        with open(path + ".tmp", "w") as f:
            json.dump(r, f)
        os.replace(path + ".tmp", path)
        return r

    def _before(self, pool, unit, i, exs, judge):
        path = f"{self.dir}/before_{pool}_{unit}_{i}_{digest([self.kinds] + ["pilot"] * self.pilot)}.json"
        if not os.path.exists(path):
            import mlx.core as mx
            from mlx.utils import tree_flatten, tree_unflatten
            now = {k: mx.array(v) for k, v in tree_flatten(self.R.adapter())}
            self.R.reset(0)
            json.dump(judge(i, exs, self.R.generate([e["prompt"] for e in exs])), open(path, "w"))
            self.R.set_adapter(tree_unflatten(list(now.items())))
        return json.load(open(path))

    def __call__(self, system, pool, unit):
        r = self.run(system, pool, unit)
        return {**r["scores"], "cost": r["cost"], "behaviour": r["behaviour"], "by_concept": r["by_concept"]}


def real_evaluator(cache_dir=None, kinds=None, pilot=False):
    """Built inside the process that uses it."""
    from .model import Reasoner
    return Evaluator(Reasoner(), cache_dir, kinds, pilot=pilot)
