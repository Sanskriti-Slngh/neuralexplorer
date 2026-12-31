"""Step 5 driver (results/modelrsi/step5/README.md). One GPU ledger, hard cap 20,500 GPU-s (approved), and a hard cap per phase:
D0 400, D1 6,800, D2 9,100, T 4,200. Every phase begins with a smoke run (counted). Resumable; raw records are jsonl.

  d1 [n]     learner zoo on the gen_zoo pool: one practice stream per learner (Evaluator.run; numeric snapshots and hindsight)
  d1-smoke   one learner
Practice data only: pools gen_zoo (training data) and gen_select (model selection). Nothing here touches a verifier pool."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrsi.ledger import Ledger, OverBudget, append, rows  # noqa: E402
from mrsi.verify.spec import digest  # noqa: E402

ROOT = os.environ.get("STEP5_ROOT", os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5"))       # this machine's records
D1ROOT = os.environ.get("STEP5_D1", os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5"))      # the Mac zoo (read only here)
CAP, PHASE = 20_500, {"D0": 400, "D1": 6_800, "D2": 9_100, "T": 4_200}


def ledger():
    return Ledger(f"{ROOT}/gpu_ledger.jsonl", CAP)


def spent(phase):
    return sum(r["s"] for r in rows(f"{ROOT}/gpu_ledger.jsonl") if r["stage"].startswith(phase + "/"))


def check(led, phase, need):
    led.check(need)
    if spent(phase) + need > PHASE[phase]:
        raise OverBudget(f"phase {phase}: {spent(phase):.0f} + {need} > {PHASE[phase]} GPU-s (approved phase cap)")


def evaluator(R=None):
    from mrsi.evaluate import Evaluator
    from mrsi.model import Reasoner
    return Evaluator(R or Reasoner(), f"{ROOT}/cache")


def d1(n=36, smoke=False):
    from mrsi.gen.zoo import zoo
    from mrsi.ops.builtin import default_registry
    led, path = ledger(), f"{ROOT}/d1_zoo.jsonl"
    done = {r["learner"] for r in rows(path)}
    ev = evaluator()
    todo = zoo(1 if smoke else n, default_registry())
    for i, system, changes in todo:
        if i in done:
            continue
        pool = "gen_select" if i % 6 == 5 else "gen_zoo"            # one learner in six is held out for model selection
        try:
            check(led, "D1", 260)
        except OverBudget as e:
            print("stopped:", e)
            break
        t = time.perf_counter()
        try:
            r = ev.run(system, pool, i)
            append(path, {"learner": i, "pool": pool, "unit": i, "changes": changes, "system": system, "system_digest": digest(system),
                          "scores": r["scores"], "cost": r["cost"], "numeric_path": r.get("numeric_path"), "seed": i,
                          "record": f"{pool}_{i}", "gpu_s": round(time.perf_counter() - t, 1)})
        finally:
            led.charge(f"D1/{'smoke' if smoke else 'zoo'}/{i}", time.perf_counter() - t)
        print(i, pool, round(time.perf_counter() - t), {k: round(v, 3) for k, v in r["scores"].items()}, flush=True)
    print("D1 spent", round(spent("D1")))


def _d1_rows():
    return [r for r in rows(f"{D1ROOT}/d1_zoo.jsonl") if r["pool"] == "gen_zoo"]


def cached_record(row, root=None):
    import glob
    hits = [json.load(open(p)) for p in glob.glob(f"{root or D1ROOT}/cache/{row['pool']}_{row['unit']}_*.json")]
    from mrsi.evaluate import digest as record_digest   # evaluator records store the evaluator's own (short) digest of the system
    hits = [h for h in hits if h.get("system") == record_digest(row["system"])]
    assert hits, f"no cached record for learner {row['learner']}"
    return hits[0]


def _record(ev, row):
    return ev.run(row["system"], row["pool"], row["unit"])          # cached from D1: no training, no charge beyond reading


def generator_version(registry, model="Qwen/Qwen3-1.7B", quant=0, extra=None):
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    v = {"model": model, "quant_bits": quant, "code_commit": commit, "registry": sorted(d.digest() for d in registry.view()), **(extra or {})}
    return {**v, "digest": digest(v)}


def d2a(n=10, smoke=False):
    """Generations for the first n gen_zoo learners (generator server only; no learner on the GPU at the same time)."""
    from mrsi.gen.unified import UnifiedGenerator
    from mrsi.llm import LLMServer
    from mrsi.ops.builtin import default_registry
    R, led, path = default_registry(), ledger(), f"{ROOT}/d2_generations.jsonl"
    done = {r["learner"] for r in rows(path)}
    todo = [r for r in _d1_rows()[:1 if smoke else n] if r["learner"] not in done]
    if not todo:
        return
    # Baselines: the learner's own practice run ON THIS MACHINE (d2-base), never a Mac record (cross-backend results are not paired)
    recs = {r["learner"]: cached_record(r, ROOT) for r in todo}
    check(led, "D2", 120)
    t = time.perf_counter()
    try:
        with LLMServer(log=f"{ROOT}/d2_server.log") as llm:
            gen = UnifiedGenerator(llm, R, K=6, explore=0.0)
            for row in todo:
                check(led, "D2", 60)
                t1 = time.perf_counter()
                x = gen.propose(row["system"], [recs[row["learner"]]], [], seed=f"d2/{row['learner']}")
                append(path, {"learner": row["learner"], "seed": f"d2/{row['learner']}", "generator": generator_version(R), "prompt": x["prompt"], "thought": x["thought"],
                              "replies": x["replies"], "refused": x["refused"], "gaps": x["gaps"], "tokens": x["generator_tokens"], "timing": x["timing"],
                              "llm_timing": x["llm_timing"], "generator_cost": x["generator_cost"],
                              "candidates": [{"changes": c["changes"], "source": c["source"], "rationale": c.get("rationale", "")} for c in x["ranked"] if c["changes"]],
                              "gpu_s": round(time.perf_counter() - t1, 1)})
                print("gen", row["learner"], round(time.perf_counter() - t1), len(x["ranked"]), flush=True)
    finally:
        led.charge(f"D2/{'smoke' if smoke else 'generate'}", time.perf_counter() - t)


def d2_base(n=10, smoke=False):
    """Recompute the D2 learners' baseline practice runs on this machine (same systems, pools, units as the Mac zoo)."""
    led, ev = ledger(), evaluator()
    for row in _d1_rows()[:1 if smoke else n]:
        check(led, "D2", 200)
        t = time.perf_counter()
        try:
            r = ev.run(row["system"], row["pool"], row["unit"])
            append(f"{ROOT}/d2_base.jsonl", {"learner": row["learner"], "scores": r["scores"], "mac_scores": row["scores"], "gpu_s": round(time.perf_counter() - t, 1)})
        finally:
            led.charge(f"D2/base/{row['learner']}", time.perf_counter() - t)
        print("base", row["learner"], round(time.perf_counter() - t), flush=True)


def heldout(learners=(40, 41, 42, 43, 44, 45)):
    """Held-out learners run on THIS machine, for testing whether the bridge and weight head trained on Mac data TRANSFER.
    Pool gen_select, learner indices never used by the Mac zoo (it stops at 36). Charged to phase T."""
    from mrsi.gen.zoo import healthy, zoo_learner
    from mrsi.ops.builtin import default_registry
    R, led, ev = default_registry(), ledger(), evaluator()
    done = {r["learner"] for r in rows(f"{ROOT}/heldout.jsonl")}
    for i in learners:
        if i in done:
            continue
        system, changes = zoo_learner(i, R, base=None if i % 2 == 0 else healthy(R))
        check(led, "T", 200)
        t = time.perf_counter()
        try:
            r = ev.run(system, "gen_select", i)
            append(f"{ROOT}/heldout.jsonl", {"learner": i, "pool": "gen_select", "unit": i, "changes": changes, "system": system,
                                             "system_digest": digest(system), "scores": r["scores"], "numeric_path": r.get("numeric_path"), "gpu_s": round(time.perf_counter() - t, 1)})
        finally:
            led.charge(f"T/heldout/{i}", time.perf_counter() - t)
        print("heldout", i, round(time.perf_counter() - t), flush=True)


def _streams_split():
    """Mac zoo streams (training: gen_zoo; selection: gen_select learners at even positions; Mac report: odd positions) and the
    CUDA held-out streams (transfer report; the gates use these)."""
    from mrsi.gen import numeric_qa as Q
    mac = Q.load_streams(D1ROOT)
    sel = sorted(l for l, p, _, _ in mac if p == "gen_select")
    role = {l: ("select" if k % 2 == 0 else "report") for k, l in enumerate(sel)}
    out = {"train": [], "select": [], "report": [], "cuda": []}
    for st_ in mac:
        out["train" if st_[1] == "gen_zoo" else role[st_[0]]].append(st_)
    out["cuda"] = Q.load_streams(ROOT, "heldout.jsonl") if os.path.exists(f"{ROOT}/heldout.jsonl") else []
    return out


def d2b(smoke=False):
    """Outcomes: every candidate probed (short run, charged); the generator's first two and one random candidate fully checked on the
    learner's own D1 unit (paired with its D1 record). Practice pool gen_zoo only."""
    import random as _r

    from mrsi import tasks2
    from mrsi.gen.policies import _legal, random_candidates
    from mrsi.gen.probe import CostedProbe, ShortRunProbe
    from mrsi.improve import utility
    from mrsi.ops.builtin import default_registry
    R, led, path = default_registry(), ledger(), f"{ROOT}/d2_outcomes.jsonl"
    done = {(r["learner"], json.dumps(r["changes"], sort_keys=True)) for r in rows(path)}
    gens = rows(f"{ROOT}/d2_generations.jsonl")[:1 if smoke else None]
    d1 = {r["learner"]: r for r in _d1_rows()}
    ev = evaluator()
    probe = CostedProbe(ShortRunProbe(ev.R, tasks2))
    for g in gens:
        row = d1[g["learner"]]
        base = _record(ev, row)                    # this machine's own baseline (computed by d2_base; cached)
        rng = _r.Random(f"d2b/{g['learner']}")
        model = [c for c in g["candidates"] if _legal(R, row["system"], [tuple(x) for x in c["changes"]]) is not None]
        extra = random_candidates(R, row["system"], rng, 2)
        cands = [{"changes": [tuple(x) for x in c["changes"]], "source": c["source"], "rank": i} for i, c in enumerate(model)] + \
                [{"changes": c["changes"], "source": c["source"], "rank": None} for c in extra]
        full = {json.dumps(c["changes"], sort_keys=True) for c in cands[:2] if c["source"] == "model"}
        rand = [c for c in cands if c["source"] != "model"]
        if rand:
            full.add(json.dumps(rng.choice(rand)["changes"], sort_keys=True))
        for c in cands:
            key = json.dumps(c["changes"], sort_keys=True)
            if (g["learner"], key) in done:
                continue
            s = _legal(R, row["system"], c["changes"])
            need = 30 + (230 if key in full else 0)
            try:
                check(led, "D2", need)
            except OverBudget as e:
                print("stopped:", e)
                return
            t = time.perf_counter()
            try:
                p = probe(s, row["system"])
                out = {"learner": g["learner"], "changes": c["changes"], "source": c["source"], "rank": c["rank"], "system_digest": digest(s),
                       "probe_score": p["score"], "probe_cost": p["cost"], "probe_same_answers": p["same_answers"]}
                if key in full:
                    got = ev.run(s, row["pool"], row["unit"])
                    out.update(full_change=utility(got["scores"]) - utility(base["scores"]), full_scores=got["scores"], full_cost=got["cost"],
                               by_measure={k: got["scores"][k] - base["scores"][k] for k in got["scores"]})
                out["gpu_s"] = round(time.perf_counter() - t, 1)
                append(path, out)
                print("out", g["learner"], c["source"], round(p["score"], 4), out.get("full_change"), out["gpu_s"], flush=True)
            finally:
                led.charge(f"D2/{'smoke' if smoke else 'evaluate'}/{g['learner']}", time.perf_counter() - t)


ART = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/gen_artifacts")   # = ops.builtin.ARTIFACT_ROOTS[0] (tensors; not in git)


def _sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def t_bridge(steps=1500, smoke=False):
    """B1 (Amendment 1): train on Mac gen_zoo learners; EARLY-STOP on Mac gen_select learners at even positions; report controls on the
    Mac report learners (odd positions) and on held-out CUDA learners. The gate uses the CUDA held-out learners (the pilot's backend):
    the bridge reads numbers for a predictive question if it beats majority, shuffled, text and logreg there."""
    import collections

    from mlx_lm import load

    from mrsi.evaluate import N
    from mrsi.gen import numeric_qa as Q
    from mrsi.gen.train_bridge import controls, train
    led, S = ledger(), _streams_split()
    def items(streams, base):
        tr, te, nums = Q.dataset(streams, N)
        return [{**x, "stream": x["stream"] + base} for x in tr + te], nums
    sets, nums = {}, []
    for k in ("train", "select", "report", "cuda"):
        it, ns = items(S[k], len(nums))
        sets[k], nums = it, nums + ns
    balance = {k: {q: dict(collections.Counter(x["answer"] for x in v if x["question"] == q)) for q in Q.QUESTIONS} for k, v in sets.items()}
    print("items", {k: len(v) for k, v in sets.items()}, flush=True)
    if not sets["cuda"]:
        raise SystemExit("no held-out CUDA learners: run `heldout` first")
    check(led, "T", 150 if smoke else 1200)
    os.makedirs(ART, exist_ok=True)
    out = f"{ART}/bridge_v1{'_smoke' if smoke else ''}.safetensors"
    t = time.perf_counter()
    try:
        model, tok = load("Qwen/Qwen3-1.7B")
        bridge, curve, best = train(model, tok, sets["train"], sets["select"], nums, steps=10 if smoke else steps, eval_every=5 if smoke else 250,
                                    out_path=out, log=lambda m: print(m, flush=True))
        rep = {k: controls(model, tok, bridge, sets["train"], sets[k], nums) for k in ("report", "cuda")}
    finally:
        led.charge(f"T/{'smoke' if smoke else 'bridge'}", time.perf_counter() - t)
    def reads(c):
        return {q: c["bridge"][q] > max(c[k].get(q, 0.0) for k in ("majority", "shuffled", "text", "logreg")) for q in c["bridge"]}
    pred = [q for q in ("falls", "solves", "keeps") if q in rep["cuda"]["bridge"]]
    r = {"items": {k: len(v) for k, v in sets.items()}, "balance": balance, "curve": curve, "best_step": best, "controls": rep,
         "reads_numbers": {k: reads(v) for k, v in rep.items()}, "passes": all(reads(rep["cuda"]).get(q, False) for q in pred),
         "passes_mac_report": all(reads(rep["report"]).get(q, False) for q in pred), "weights": out, "weights_sha256": _sha(out),
         "gpu_s": round(time.perf_counter() - t, 1)}
    json.dump(r, open(f"{ROOT}/t_bridge{'_smoke' if smoke else ''}.json", "w"), indent=1)
    print(json.dumps({k: r[k] for k in ("controls", "reads_numbers", "passes", "passes_mac_report")}, indent=1))


def t_residual(steps=2000, smoke=False):
    """Weight-edit head, imitation stage (initialisation only), Amendment 1: train on Mac gen_zoo transitions, early-stop on Mac select
    learners, report on Mac report learners and held-out CUDA learners. Usable (gate) only if its CUDA held-out relative error is below the
    CONSTANT edit's (it must use the state, and transfer)."""
    from mrsi.gen import residual as RS
    led, S = ledger(), _streams_split()
    T = {k: RS.transitions(v) for k, v in S.items()}
    check(led, "T", 60 if smoke else 400)
    os.makedirs(ART, exist_ok=True)
    out = f"{ART}/residual_v1{'_smoke' if smoke else ''}.safetensors"
    t = time.perf_counter()
    try:
        head, rep = RS.train(T["train"], T["select"], steps=20 if smoke else steps, eval_every=10 if smoke else 250, out_path=out, log=lambda m: print(m, flush=True))
        import mlx.core as mx
        import numpy as np
        err = lambda items: float(np.mean([float(RS.rel_error(head(RS.tokens_of(x["num"], x["s"])), *RS._arrays(x))) for x in items])) if items else None
        C = np.array(rep["c_const_train"], np.float32)
        rep["report"] = {k: {"learned": err(T[k]), **RS.references(T[k], C)[0]} for k in ("report", "cuda") if T[k]}
    finally:
        led.charge(f"T/{'smoke' if smoke else 'residual'}", time.perf_counter() - t)
    cu = rep["report"].get("cuda")
    rep.update(transitions={k: len(v) for k, v in T.items()}, weights=out, weights_sha256=_sha(out),
               passes=bool(cu) and cu["learned"] < cu["constant"])
    json.dump(rep, open(f"{ROOT}/t_residual{'_smoke' if smoke else ''}.json", "w"), indent=1)
    print(json.dumps({"report": rep["report"], "passes": rep["passes"]}, indent=1))


def _spearman(a, b):
    import numpy as np
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and np.std(ra) > 0 and np.std(rb) > 0 else None


def t_value(smoke=False):
    """Value model prior from D2 practice outcomes. Rows: candidates with a FULL practice outcome (target = utility gain); probe-only rows
    are used through the probe score as a reference predictor. Two models: features only (G2, N-only) and + hidden states of the generator
    (principal components fitted on D2, G3/G4). Judged leave-one-learner-out by within-learner Spearman against: probe score, constant."""
    import numpy as np

    from mrsi.gen.state import build_state
    from mrsi.gen.value import N_HIDDEN, BayesRidge, candidate_features, features
    from mrsi.llm import LLMServer
    from mrsi.ops.builtin import default_registry
    R, led = default_registry(), ledger()
    outs = [o for o in rows(f"{ROOT}/d2_outcomes.jsonl") if "full_change" in o]
    gens = {g["learner"]: g for g in rows(f"{ROOT}/d2_generations.jsonl")}
    d1 = {r["learner"]: r for r in _d1_rows()}
    states = {l: build_state([cached_record(d1[l])], d1[l]["system"]) for l in {o["learner"] for o in outs}}
    G = json.load(open(f"{ROOT}/t_bridge.json")) if os.path.exists(f"{ROOT}/t_bridge.json") else {}
    check(led, "T", 60 if smoke else 300)
    t = time.perf_counter()
    try:
        with LLMServer(log=f"{ROOT}/t_value_server.log", bridge=G.get("weights") if G.get("passes") else None) as llm:
            hid = {}
            for l in states:
                cs = [o for o in outs if o["learner"] == l]
                num = states[l].numeric
                kw = {"numeric": {"sketch": num["sketch"][-1].tolist(), "stats": num["stats"][-1].tolist()}} if (num is not None and G.get("passes")) else {}
                for o, h in zip(cs, llm.embed(gens[l]["prompt"], [json.dumps(o["changes"]) for o in cs], **kw)):
                    hid[id(o)] = np.array(h, np.float32)
    finally:
        led.charge(f"T/{'smoke' if smoke else 'value'}", time.perf_counter() - t)
    def fit_proj(rows_):                         # principal components of hidden states, fitted on the given rows only
        H = np.stack([hid[id(o)] for o in rows_])
        mu = H.mean(0)
        _, S, Vt = np.linalg.svd(H - mu, full_matrices=False)
        k = min(N_HIDDEN, len(S))
        P = np.zeros((H.shape[1], N_HIDDEN), np.float32)
        P[:, :k] = Vt[:k].T / (S[:k] / np.sqrt(len(H)) + 1e-6)
        return P, mu.astype(np.float32)
    P, mu = fit_proj(outs)                       # deployment projection: all D2 learners (none of them is a pilot learner)
    X = lambda o, proj: features(states[o["learner"]].features, candidate_features([tuple(c) for c in o["changes"]], R, d1[o["learner"]]["system"]),
                                 hid[id(o)] if proj is not None else None, proj)
    y = np.array([o["full_change"] for o in outs])
    rep = {"rows": len(outs), "learners": len(states)}
    for kind, proj in (("features", None), ("hidden", (P, mu))):
        sp = []
        for l in states:
            m = BayesRidge()
            if kind == "hidden":                 # NO leakage: the held-out learner's hidden states are not used to fit the projection
                proj = fit_proj([o for o in outs if o["learner"] != l])
            for o, yy in zip(outs, y):
                if o["learner"] != l:
                    m.update(X(o, proj), yy)
            te = [(o, yy) for o, yy in zip(outs, y) if o["learner"] == l]
            sp.append(_spearman([m.predict(X(o, proj))[0] for o, _ in te], [yy for _, yy in te]))
        proj = (P, mu) if kind == "hidden" else None
        full = BayesRidge()
        for o, yy in zip(outs, y):
            full.update(X(o, proj), yy)
        rep[kind] = {"loo_spearman": [v for v in sp], "mean": float(np.nanmean([v for v in sp if v is not None])) if any(v is not None for v in sp) else None}
        json.dump({"prior": full.state_dict(), **({"projection": P.tolist(), "mean": mu.tolist()} if kind == "hidden" else {}), "report": rep[kind]},
                  open(f"{ROOT}/t_value_{kind}.json", "w"))
    rep["probe_score"] = {"loo_spearman": [_spearman([o["probe_score"] for o in outs if o["learner"] == l], [o["full_change"] for o in outs if o["learner"] == l]) for l in states]}
    rep["outcome_sd"] = float(y.std())
    json.dump(rep, open(f"{ROOT}/t_value.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def t_adapter(steps=300, smoke=False):
    """Generator adapter phi on D2 practice pairs, held out by learner. Decision (fixed now): passes if held-out preference accuracy
    exceeds the base model's."""
    from mlx_lm import load

    from mrsi.gen import train_adapter as TA
    led = ledger()
    P = TA.pairs(rows(f"{ROOT}/d2_generations.jsonl"), rows(f"{ROOT}/d2_outcomes.jsonl"))
    ls = sorted({p["learner"] for p in P})
    test_l = set(ls[-2:])
    tr, te = [p for p in P if p["learner"] not in test_l], [p for p in P if p["learner"] in test_l]
    print("pairs", len(tr), len(te), flush=True)
    check(led, "T", 120 if smoke else 1300)
    os.makedirs(ART, exist_ok=True)
    out = f"{ART}/adapter_v1{'_smoke' if smoke else ''}.safetensors"
    t = time.perf_counter()
    try:
        model, tok = load("Qwen/Qwen3-1.7B")
        TA.attach_lora(model)
        rep = TA.train(model, tok, tr[:3] if smoke else tr, te[:2] if smoke else te, steps=4 if smoke else steps, eval_every=4 if smoke else 100,
                       out_path=out, log=lambda m: print(m, flush=True))
    finally:
        led.charge(f"T/{'smoke' if smoke else 'adapter'}", time.perf_counter() - t)
    last = rep["curve"][-1]
    rep.update(weights=out, weights_sha256=_sha(out), heldout_learners=sorted(test_l),
               passes=last["heldout_pref_acc"] is not None and last["heldout_pref_acc"] > last["base_pref_acc"])
    json.dump(rep, open(f"{ROOT}/t_adapter{'_smoke' if smoke else ''}.json", "w"), indent=1)
    print(json.dumps({"last": last, "passes": rep["passes"]}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "d1-smoke":
        d1(smoke=True)
    elif cmd == "d1":
        d1(int(sys.argv[2]) if len(sys.argv) > 2 else 36)
    elif cmd in ("d2a", "d2a-smoke"):
        d2a(smoke=cmd.endswith("smoke"))
    elif cmd in ("d2-base", "d2-base-smoke"):
        d2_base(smoke=cmd.endswith("smoke"))
    elif cmd == "heldout":
        heldout()
    elif cmd in ("d2b", "d2b-smoke"):
        d2b(smoke=cmd.endswith("smoke"))
    elif cmd in ("t-bridge", "t-bridge-smoke"):
        t_bridge(smoke=cmd.endswith("smoke"))
    elif cmd in ("t-residual", "t-residual-smoke"):
        t_residual(smoke=cmd.endswith("smoke"))
    elif cmd in ("t-value", "t-value-smoke"):
        t_value(smoke=cmd.endswith("smoke"))
    elif cmd in ("t-adapter", "t-adapter-smoke"):
        t_adapter(smoke=cmd.endswith("smoke"))
