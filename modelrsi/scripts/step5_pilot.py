"""Step 5 integrated pilot (results/modelrsi/step5_pilot/PREREG.md). Approved cap 12,000 GPU-s, hard. Resumable; one jsonl row per
(arm, learner) with every round, the final system, sealed evaluations and versions.
    python scripts/step5_pilot.py run [arm ...]      (default: all arms, in the preregistered order)
    python scripts/step5_pilot.py smoke              (one cheap arm on one learner, counted)"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from mrsi.ledger import Ledger, OverBudget, append, rows  # noqa: E402
from mrsi.verify.spec import digest  # noqa: E402

os.environ.setdefault("STEP5_ROOT", os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5_cuda"))
ROOT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5_pilot")
S5 = os.environ["STEP5_ROOT"]                    # the Step 5 training reports and priors of the machine that runs the pilot (CUDA)
ART = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/gen_artifacts")
CAP, BUDGET, LEARNERS = 12_000, 400.0, (100, 101)
ORDER = ["G2", "R-only", "N-only", "G3", "B-tpe", "B-sh", "B-rand", "G1", "B-default", "G2-8", "G4"]   # Amendment 1


class TransientLLM:
    """A generator server per proposal (released after it), so the generator and the learner never hold GPU memory at the same time
    for longer than one proposal. Loading costs about 1-2 s."""

    def __init__(self, **kw):
        self.kw, self.s = kw, None

    def _srv(self):
        from mrsi.llm import LLMServer
        if self.s is None:
            self.s = LLMServer(log=f"{ROOT}/server_{abs(hash(json.dumps(self.kw, sort_keys=True))) % 10 ** 6}.log", **self.kw)
        return self.s

    def propose(self, *a, **k):
        return self._srv().propose(*a, **k)

    def embed(self, *a, **k):
        return self._srv().embed(*a, **k)

    def release(self):
        if self.s is not None:
            self.s.close()
            self.s = None


class Released:
    def __init__(self, gen):
        self.g = gen

    def propose(self, *a, **k):
        try:
            return self.g.propose(*a, **k)
        finally:
            getattr(self.g, "llm", None) and hasattr(self.g.llm, "release") and self.g.llm.release()

    def learn(self, *a, **k):
        return self.g.learn(*a, **k) if hasattr(self.g, "learn") else None


def gates():
    load = lambda f: json.load(open(f"{S5}/{f}")) if os.path.exists(f"{S5}/{f}") else {}
    b, a, r = load("t_bridge.json"), load("t_adapter.json"), load("t_residual.json")
    return {"G3": bool(b.get("passes")), "G4_adapter": bool(a.get("passes")), "G4_residual": bool(r.get("passes")), "bridge": b.get("weights"),
            "adapter": a.get("weights"), "residual": r.get("weights")}


def value_prior(kind):
    import numpy as np
    from mrsi.gen.value import BayesRidge
    p = f"{S5}/t_value_{kind}.json"
    if not os.path.exists(p):
        return BayesRidge(), None
    d = json.load(open(p))
    proj = (np.array(d["projection"], np.float32), np.array(d["mean"], np.float32)) if d.get("projection") else None
    return BayesRidge.from_dict(d["prior"]), proj


def make_arm(name, R, ev, G):
    from mrsi import tasks2
    from mrsi.gen.policies import FixedBundle, LegacyAdapter, NumericOnly, RandomSearch
    from mrsi.gen.probe import CostedProbe, ShortRunProbe
    from mrsi.gen.unified import UnifiedGenerator
    if name == "B-rand":
        return RandomSearch(R), {}
    if name == "B-sh":                                   # successive halving (was "B-hpo")
        return RandomSearch(R, n=8), {"probe_first": True, "n_probe": 8, "probe": CostedProbe(ShortRunProbe(ev.R, tasks2))}
    if name == "B-tpe":                                  # Amendment 1: conventional optimiser (TPE) over the same operator space
        from mrsi.gen.policies import TPE
        return TPE(R), {}
    if name == "B-default":
        return FixedBundle(R), {}
    if name == "G1":
        from mrsi.generator import ModelGenerator
        from mrsi.llm import LocalLLM
        return LegacyAdapter(ModelGenerator(LocalLLM()), R), {}
    if name == "N-only":
        return NumericOnly(R, value=value_prior("features")[0]), {}
    if name == "R-only":
        return Released(UnifiedGenerator(TransientLLM(), R, K=6, rank="model")), {}
    if name in ("G2", "G2-8"):
        return Released(UnifiedGenerator(TransientLLM(quant_bits=8 if name == "G2-8" else 0), R, K=6, value=value_prior("features")[0])), {}
    if name in ("G3", "G4"):
        v, proj = value_prior("hidden")
        llm = TransientLLM(bridge=G["bridge"], **({"adapter": G["adapter"]} if name == "G4" and G["G4_adapter"] else {}))
        return Released(UnifiedGenerator(llm, R, K=6, numeric_tokens=True, use_hidden=True, value=v, value_proj=proj)), {}
    raise KeyError(name)


def registry_for(name, G):
    from mrsi.ops.builtin import default_registry, register_residual_step
    from mrsi.ops.registry import OperatorRegistry
    from mrsi.system import BUILT
    if name != "G4" or not G["G4_residual"]:
        return default_registry()
    R = OperatorRegistry(BUILT)
    for d in default_registry().view():
        R.register(d, default_registry().entries[d.key]["impl"], "built_in")
    register_residual_step(R, G["residual"], 1, note="Step 5 T2 head")
    return R


def run(arms=None, smoke=False):
    from step5 import generator_version
    from mrsi.evaluate import Evaluator
    from mrsi.gen.zoo import healthy, zoo_learner
    from mrsi.improve import improve_budget, utility
    from mrsi.model import Reasoner
    from mrsi.ops.builtin import default_registry, use_registry
    os.makedirs(ROOT, exist_ok=True)
    led, path, G = Ledger(f"{ROOT}/gpu_ledger.jsonl", CAP), f"{ROOT}/arms.jsonl", gates()
    done = {(r["arm"], r["learner"]) for r in rows(path)}
    ev = Evaluator(Reasoner(), f"{ROOT}/cache")
    base_R = default_registry()
    learners = {i: zoo_learner(i, base_R, base=None if i % 2 == 0 else healthy(base_R)) for i in LEARNERS[:1 if smoke else None]}
    for name in (arms or (["B-default"] if smoke else ORDER)):
        if name == "G3" and not G["G3"]:
            append(path, {"arm": name, "learner": None, "status": "not run: gate failed (bridge did not beat its controls)", "gates": G}); continue
        if name == "G4" and not (G["G3"] and (G["G4_adapter"] or G["G4_residual"])):
            append(path, {"arm": name, "learner": None, "status": "not run: gate failed (no trained adaptation passed)", "gates": G}); continue
        R = registry_for(name, G)
        use_registry(R)
        for u, (i, (start, changes)) in enumerate(learners.items()):
            if (name, i) in done:
                continue
            try:                                         # the wall-clock SAFETY cap is checked only between whole arm-learner runs:
                led.check(900)                           # an arm is never cut short, so matched experimental budgets (BUDGET, in the
            except OverBudget as e:                      # evaluator's units) stay identical across arms
                print("stopped at the cap:", e); use_registry(None); return
            t = time.perf_counter()
            try:
                gen, kw = make_arm(name, R, ev, G)
                run_ = lambda s, unit: ev.run(s, "gen_pilot", unit)
                final, log, spent = improve_budget(start, gen, run_, [u], BUDGET, seed=f"pilot/{name}/{i}", **kw)
                sealed = {p: {"start": ev.run(start, p, u)["scores"], "final": ev.run(final, p, u)["scores"]} for p in ("gen_sealed", "gen_unfamiliar")}
                gain = {p: utility(v["final"]) - utility(v["start"]) for p, v in sealed.items()}
                append(path, {"arm": name, "learner": i, "unit": u, "start_changes": changes, "start_digest": digest(start), "final": final,
                              "final_digest": digest(final), "rounds": log, "spent_units": spent, "sealed": sealed, "sealed_gain": gain,
                              "full_checks": sum(len(e["checked"]) for e in log), "gpu_s": round(time.perf_counter() - t, 1),
                              "generator_version": generator_version(R, quant=8 if name == "G2-8" else 0,
                                                                     extra={k: G.get(k) for k in ("bridge", "adapter", "residual")} if name in ("G3", "G4") else None),
                              "status": "ok"})
                print(name, i, "spent", round(spent), "gain", {k: round(v, 3) for k, v in gain.items()}, round(time.perf_counter() - t), "s", flush=True)
            finally:
                led.charge(f"pilot/{'smoke' if smoke else name}/{i}", time.perf_counter() - t)
        use_registry(None)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        run(smoke=True)
    else:
        run(sys.argv[2:] or None)
