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
from .grade1 import grade
from .lifetime import Budget, run_lifetime
from .measure import measure
from .record import Recorder, read
from .reference import ShuffledTrainEnv, learner_for, training_part as ref_training_part
from .system import RankLimited, SystemLearner, answer

POOLS = {"diagnosis": ("train", 10_000), "practice": ("train", 20_000), "screen": ("train", 30_000), "probation": ("train", 40_000), "certify": ("selection", 0),
         "headroom": ("train", 60_000),  # H1b-headroom only (hand-designed systems; never seen by a generator)
         # Step 5 (results/modelrsi/step5/README.md): training data, model selection, the generators' pilot practice, sealed unfamiliar
         "gen_zoo": ("train", 70_000), "gen_select": ("train", 80_000), "gen_pilot": ("train", 90_000), "gen_unfamiliar": ("selection", 50_000),
         "gen_sealed": ("train", 95_000)}    # Step 5 pilot: sealed familiar-rule evaluation of final systems (experimenter side only)
PER_FAMILY = {"math": ("ops", "seq", "digits"), "algo": ("pipe", "graph", "dp"), "code": ("kit",)}
N = 16                       # familiar tests and unseen tests per concept
TRAINING = ("weights", "memory", "learning")
MS_TRAIN, MS_GEN = 1.05, 2.1  # measured in H1 per token; a fixed price keeps cost identical on every rerun
EVAL_VERSION = 2              # v2: attribution (weights-only learning, retrieval, execution), cost split, out-of-menu references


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
    if system.get("components"):          # mrsi/ops components act on training hooks; absent: the same description (and keys) as before
        s["components"] = system["components"]
    return s


def save_numeric(path, snaps, hindsight=()):
    """Numeric learner state per chunk (system.numeric_snapshot) and hindsight coefficients (system.hindsight) as one compressed file."""
    if not snaps:
        return
    import numpy as np
    extra = {}
    if hindsight:
        extra = {"hs_coef": np.stack([h["coef"] for h in hindsight]), "hs_r2": np.stack([h["r2"] for h in hindsight]),
                 "hs_gram": np.stack([h["gram"] for h in hindsight]), "hs_b": np.stack([h["b"] for h in hindsight]), "hs_dd": np.stack([h["dd"] for h in hindsight]),
                 "hs_where": np.array([[h["concept"], h["chunk"]] for h in hindsight]), "hs_basis": np.array(hindsight[0]["basis"])}
    np.savez_compressed(path, names=np.array(snaps[0]["names"]), sketch=np.stack([x["sketch"] for x in snaps]), stats=np.stack([x["stats"] for x in snaps]),
                        where=np.array([[x["concept"], x["chunk"], x["step"]] for x in snaps]), **extra)


def load_numeric(path):
    import numpy as np
    if not path or not os.path.exists(path):
        return None
    z = np.load(path)
    return {k: z[k] for k in z.files}


class Evaluator:
    """evaluator(system, pool, unit) -> five measurements (stream averages and per concept), cost and a hash of all answers. Deterministic; results and adapters are cached."""

    def __init__(self, reasoner, cache_dir, kinds=None, keep=None, env=None):
        """env: the task environment module (default tasks2, as before; H1b-headroom uses tasks3)."""
        keep = keep if keep is not None else int(os.environ.get("MRSI_KEEP_ADAPTERS", "400"))   # rebuildable cache only (disk), not results
        self.R, self.dir, self.kinds, self.keep, self.last = reasoner, cache_dir, kinds, keep, None
        self.T = env or T
        self.env_tag = [] if self.T is T else [self.T.__name__]
        os.makedirs(f"{cache_dir}/adapters", exist_ok=True)

    # ---- training, once per distinct training description
    def _train(self, system, pool, unit, ref=None):
        part = training_part(system); rl = ref_training_part(ref)
        d = f"{self.dir}/adapters/{digest([part, pool, unit, self.kinds] + ([rl] if rl else []) + self.env_tag)}"
        if not os.path.exists(f"{d}/done.json"):
            shutil.rmtree(d, ignore_errors=True)
            L = learner_for({**system, **part}, rl if rl and rl.get("learner") else None, unit)
            before, stores = dict(self.R.counters), []
            keep_memory = L.update_memory

            def note(pool_, history):  # which examples stay available after each concept
                keep_memory(pool_, history)
                stores.append([e.prompt for e in L.memory])
            L.update_memory = note
            bud = Budget(n_iid=N, n_ood=N, **({"updates": rl["updates"]} if rl and "updates" in rl else {}))
            env = ShuffledTrainEnv(self.T) if rl and rl.get("train_shuffle") else self.T
            run_lifetime(RankLimited(self.R, system["weights"]["rank"]), L, concepts_for(pool, unit, self.kinds), unit, bud, retention=False, log=lambda *_: None,
                         recorder=Recorder(f"{d}/trace.jsonl.gz", d), env=env, scoring=False)
            save_numeric(f"{d}/numeric.npz", getattr(L, "numeric", []), getattr(L, "hindsight", []))
            json.dump({"train_tokens": self.R.counters["train_tokens"] - before["train_tokens"], "stores": stores,
                       "conditions": getattr(L, "trace", []), "applied": getattr(L.components, "log", []) if getattr(L, "components", None) else []},
                      open(f"{d}/done.json", "w"))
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
    def run(self, system, pool, unit, ref=None):
        """-> everything about one stream, including answers. Callers outside the diagnosis pool must not pass this on.
        ref: out-of-menu reference mechanism (mrsi/reference.py), or None for the system exactly as described."""
        key = digest([{f: system[f] for f in (*TRAINING, "execution", *(("components",) if system.get("components") else ()))}, pool, unit, self.kinds, EVAL_VERSION]
                     + ([ref] if ref else []) + self.env_tag)
        path = f"{self.dir}/{pool}_{unit}_{key}.json"
        if os.path.exists(path):
            return json.load(open(path))
        d, info = self._train(system, pool, unit, ref)
        gate = (ref or {}).get("answer", {}).get("gate"); placebo = bool((ref or {}).get("answer", {}).get("shuffle_targets"))
        trace = read(f"{d}/trace.jsonl.gz")
        C = [x for x in trace if x["type"] == "concept"]
        T_ = self.T
        ex = lambda e: T_.Example(e["prompt"], e["target"], e["answer"], e["structure"], e["check"])
        by_prompt = {e["prompt"]: ex(e) for x in C for e in x["train"]}
        cons, taken = [], set()
        for f, split, s, k in concepts_for(pool, unit, self.kinds):
            cons.append(T_.make_concept(f, split, s, k, tuple(sorted(taken))))
            taken |= set(cons[-1].names)
        tests = [x["eval"] for x in C]
        plain_x = {"check": "none", "max_fixes": 8, "max_tokens": 224, "samples": 1, "retries": 0}
        plain, same = {**system, "execution": plain_x}, system["execution"] == plain_x
        # weights only: the fixed plain procedure AND no retrieval, so neither better execution nor looked-up examples count
        bare = {**plain, "memory": {**system["memory"], "retrieve": 0}}
        retrieves = bool(system["memory"]["retrieve"])
        spent = 0

        def ask(sys_, exs, store, own, g_=None, pl=False):
            nonlocal spent
            g = self.R.counters["gen_tokens"]
            out = answer(self.R, [e["prompt"] for e in exs], sys_, store, seed=unit, gate=g_, placebo=pl)
            spent += (self.R.counters["gen_tokens"] - g) * own
            return out
        judge = lambda i, exs, outs: [grade(e, o, cons[i].verify(ex(e), o)) for e, o in zip(exs, outs)]
        rows = []
        for i, x in enumerate(C):
            self._load(f"{d}/c{i}.safetensors")
            store = [by_prompt[e["prompt"]] for e in x["train"]] + [by_prompt[p] for p in (info["stores"][i - 1] if i else [])]
            out = ask(system, tests[i], store, True, gate, placebo)
            po = out if same else ask(plain, tests[i], store, False, gate, placebo)
            bo = po if not retrieves else ask(bare, tests[i], store, False)
            rows.append({"kind": cons[i].kind, "outputs": out, "after": judge(i, tests[i], out), "plain_after": judge(i, tests[i], po),
                         "bare_after": judge(i, tests[i], bo), "end": None, "before": self._before(pool, unit, i, tests[i], judge)})
        self._load(f"{d}/c{len(C) - 1}.safetensors")
        store = [by_prompt[p] for p in info["stores"][-1]]
        for i in range(len(C) - 1):
            out = ask(system, tests[i][:N], store, True, gate, placebo)
            rows[i].update(end=judge(i, tests[i][:N], out), end_outputs=out)
        ups = [x for x in trace if x["type"] == "update"]
        scores, each = measure(rows, N)
        from .measure import attribution
        attr = attribution(rows, N)
        r = {"system": digest(system), "pool": pool, "unit": unit, "scores": scores, "by_concept": [{"kind": x["kind"], **e} for x, e in zip(rows, each)], "cost": (MS_TRAIN * info["train_tokens"] + MS_GEN * spent) / 1000,
             "cost_train": MS_TRAIN * info["train_tokens"] / 1000, "cost_inference": MS_GEN * spent / 1000, "attribution": attr, "ref": ref,
             "conditions": info.get("conditions", []), "applied": info.get("applied", []),
             "numeric_path": f"{d}/numeric.npz" if os.path.exists(f"{d}/numeric.npz") else None,
             "behaviour": digest([[x["outputs"], x.get("end_outputs")] for x in rows]), "concepts": rows,
             "losses": [[round(sum(u["losses"]) / len(u["losses"]), 4) for u in ups if u["c"] == i] for i in range(len(C))], "tests": tests}
        with open(path + ".tmp", "w") as f:
            json.dump(r, f)
        os.replace(path + ".tmp", path)
        return r

    def _before(self, pool, unit, i, exs, judge):
        path = f"{self.dir}/before_{pool}_{unit}_{i}_{digest([self.kinds] + self.env_tag) if self.env_tag else digest(self.kinds)}.json"
        if not os.path.exists(path):
            import mlx.core as mx
            from mlx.utils import tree_flatten, tree_unflatten
            now = {k: mx.array(v) for k, v in tree_flatten(self.R.adapter())}
            self.R.reset(0)
            json.dump(judge(i, exs, self.R.generate([e["prompt"] for e in exs])), open(path, "w"))
            self.R.set_adapter(tree_unflatten(list(now.items())))
        return json.load(open(path))

    def __call__(self, system, pool, unit, ref=None):
        r = self.run(system, pool, unit, ref)
        return {**r["scores"], "cost": r["cost"], "cost_train": r["cost_train"], "cost_inference": r["cost_inference"],
                "attribution": r["attribution"], "behaviour": r["behaviour"], "by_concept": r["by_concept"]}


def real_evaluator(cache_dir=None, kinds=None):
    """Built inside the process that uses it."""
    from .model import Reasoner
    return Evaluator(Reasoner(), cache_dir, kinds)
