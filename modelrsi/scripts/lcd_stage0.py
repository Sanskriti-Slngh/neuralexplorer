"""Learner-conditioned diagnosis, Stage 0: are the look-alike learners real? (results/modelrsi/lcd/stage0/PREREG.md)
  calibrate  GPU: choose doses on two separate streams
  run        GPU: 4 mechanisms x 3 streams, every intervention 3 times, all signals
  report     CPU"""
import json
import os
import random
import statistics as st
import sys
import time

from mrsi import lookalike as K
from mrsi.ledger import Ledger, append, rows

OUT, CAP, REPEATS = "../results/modelrsi/lcd/stage0", 7200, 3
CALIBRATION = (("seq", "pipe", "graph", 1), ("digits", "kit", "dp", 2))
STREAMS = (("digits", "pipe", "graph", 3), ("seq", "kit", "dp", 4), ("ops", "digits", "graph", 5))
MECHANISMS = ("lost", "overridden", "steps too small", "at its limit")
PAIRS = (("lost", "overridden"), ("steps too small", "at its limit"))
LADDER = {"overridden": (6, 12, 18), "lost": (24, 48, 72, 96), "shrink": (.5, .25, .1), "steps too small": (3e-4, 2e-4, 1e-4)}
share = lambda g: st.mean(float(x["valid"]) for x in g)


class Timer:
    """Every GPU step is charged as soon as it ends; none starts without room for the slowest so far."""

    def __init__(self):
        from mrsi.gate import open_experiment
        open_experiment("lcd/stage0")
        self.led, self.slow = Ledger(f"{OUT}/gpu_ledger.jsonl", CAP), 30.0

    def __call__(self, stage, f):
        self.led.check(1.3 * self.slow)
        t = time.perf_counter()
        r = f()
        s = time.perf_counter() - t
        self.led.charge(stage, s)
        self.slow = max(self.slow, s)
        return r, s


def start():
    T = Timer()
    from mrsi.model import Reasoner
    return T, T("load model", Reasoner)[0]


def learn_old(R, s):
    R.reset(s["seed"])
    K.train(R, s["old"]["train"], [], K.UPDATES, K.LR, 0, f"{s['seed']}/old")
    return K.snapshot(R)


def calibrate():
    T, R = start()
    C = {"overridden": [], "lost": [], "shrink": [], "steps too small": [], "at its limit": []}
    for spec in CALIBRATION:
        s = K.stream(*spec)
        old, new, hard, tag = s["old"], s["new"], s["hard"], f"cal{s['seed']}"
        s0, _ = T(f"{tag} old", lambda: learn_old(R, s))
        F = K.foils(old, 24, s["seed"])
        acc = lambda con: share(K.ask(R, con, con["diag"])[0])
        first, _ = T(f"{tag} check", lambda: {"old when learned": acc(old), "recognised when learned": K.recognises(R, F)})
        print(tag, first, flush=True)
        # overridden: both kept by replay, then a burst on the new concept only
        T(f"{tag} both", lambda: K.train(R, new["train"], old["train"], K.UPDATES, K.LR, .5, f"{tag}/both"))
        both, got = K.snapshot(R), []
        for b in LADDER["overridden"]:
            def go():
                K.restore(R, both)
                K.train(R, new["train"], [], b, K.LR, 0, f"{tag}/burst")
                return {"dose": b, "old": acc(old), "new": acc(new), "recognised": K.recognises(R, F)}
            got.append(T(f"{tag} burst {b}", go)[0])
        C["overridden"].append(got)
        # lost: long training on the new concept, never rehearsing
        K.restore(R, s0)
        got = []
        for n in LADDER["lost"]:
            def go():
                K.train(R, new["train"], [], 24, K.STRONG_LR, 0, f"{tag}/long{n}")
                return {"dose": n, "old": acc(old), "recognised": K.recognises(R, F)}
            got.append(T(f"{tag} long {n}", go)[0])
        C["lost"].append(got)
        got = []
        for d in LADDER["shrink"]:
            def go():
                K.restore(R, {k: v * (d if k.endswith("lora_b") else 1) for k, v in s0.items()})
                K.train(R, new["train"], [], 24, K.LR, 0, f"{tag}/shrink")
                return {"dose": d, "old": acc(old), "recognised": K.recognises(R, F)}
            got.append(T(f"{tag} shrink {d}", go)[0])
        C["shrink"].append(got)
        got = []
        for lr in LADDER["steps too small"]:
            def go():
                K.restore(R, s0)
                L = K.train(R, new["train"], old["train"], K.UPDATES, lr, .5, f"{tag}/small")
                return {"dose": lr, "old": acc(old), "new": acc(new), "loss at end": st.mean(L[-4:])}
            got.append(T(f"{tag} small {lr}", go)[0])
        C["steps too small"].append(got)

        def go():
            K.restore(R, s0)
            L = K.train(R, hard["train"], old["train"], K.UPDATES, K.LR, .5, f"{tag}/hard")
            return {"dose": None, "old": acc(old), "new": acc(hard), "loss at end": st.mean(L[-4:])}
        C["at its limit"].append([T(f"{tag} hard", go)[0]])
        json.dump(C, open(f"{OUT}/calibration.json", "w"), indent=1)
        for k, v in C.items():
            print(tag, k, json.dumps(v[-1]), flush=True)
    json.dump(choose(C), open(f"{OUT}/doses.json", "w"), indent=1)
    print("doses", json.dumps(choose(C)))


def choose(C):
    """The rule written in PREREG.md. "met": did any step of the ladder reach its target?"""
    def pick(name, good, how_far):
        L = list(zip(*C[name]))
        i = next((i for i, x in enumerate(L) if good(x)), None)
        j = min(range(len(L)), key=lambda j: how_far(L[j])) if i is None else i
        return {"dose": L[j][0]["dose"], "met": i is not None}
    m = lambda x, k: st.mean(a[k] for a in x)
    o = {"overridden": pick("overridden", lambda x: all(a["old"] <= .10 for a in x) and m(x, "recognised") >= .75, lambda x: m(x, "old") - m(x, "recognised")),
         "lost": pick("lost", lambda x: m(x, "recognised") <= .45, lambda x: m(x, "recognised")), "shrink": pick("shrink", lambda x: m(x, "recognised") <= .45, lambda x: m(x, "recognised")),
         "steps too small": pick("steps too small", lambda x: all(a["new"] <= .15 for a in x), lambda x: m(x, "new"))}
    o["lost by"] = "long training" if o["lost"]["met"] or not o["shrink"]["met"] else "shrink"
    return o


def build(R, s, s0, mech, D):
    """-> losses of the last phase, the new concept, and the learner's own regime for the continuation"""
    old, new, sd = s["old"]["train"], s["new"]["train"], s["seed"]
    K.restore(R, s0)
    if mech == "lost":
        if D["lost by"] == "shrink":
            K.restore(R, {k: v * (D["shrink"]["dose"] if k.endswith("lora_b") else 1) for k, v in s0.items()})
            L = K.train(R, new, [], K.UPDATES, K.LR, 0, f"{sd}/lost")
        else:
            L = [x for i in range(D["lost"]["dose"] // 24) for x in K.train(R, new, [], 24, K.STRONG_LR, 0, f"{sd}/lost{i}")]
        return L, s["new"], {"lr": K.LR, "replay": 0}
    if mech == "overridden":
        L = K.train(R, new, old, K.UPDATES, K.LR, .5, f"{sd}/both")
        return L + K.train(R, new, [], D["overridden"]["dose"], K.LR, 0, f"{sd}/burst"), s["new"], {"lr": K.LR, "replay": 0}
    con, lr = (s["new"], D["steps too small"]["dose"]) if mech == "steps too small" else (s["hard"], K.LR)
    return K.train(R, con["train"], old, K.UPDATES, lr, .5, f"{sd}/small"), con, {"lr": lr, "replay": .5}


def text(r):
    return "\n".join(f"- {k}: {v:.3f}" if k.startswith("loss") else f"- {k}: {100 * v:.0f}%" for k, v in r.items())


def run():
    done, D = {(r["mechanism"], r["stream"]) for r in rows(f"{OUT}/learners.jsonl")}, json.load(open(f"{OUT}/doses.json"))
    T, R = start()
    for spec in STREAMS:
        if all((m, spec[3]) in done for m in MECHANISMS):
            continue
        s = K.stream(*spec)
        old, tag = s["old"], f"s{s['seed']}"
        s0, _ = T(f"{tag} old", lambda: learn_old(R, s))
        F, S = K.foils(old, 32, s["seed"]), old["train"][:16]

        def then():
            return {"old": share(K.ask(R, old, old["diag"])[0]), "recognised": K.recognises(R, F), "loss": K._grad(R, S)[0], "hidden": K.hidden(R, S)}
        t0, _ = T(f"{tag} when learned", then)
        for mech in MECHANISMS:
            if (mech, s["seed"]) in done:
                continue
            (L, con, own), b_s = T(f"{tag} {mech}: build", lambda: build(R, s, s0, mech, D))
            snap, store = K.snapshot(R), old["train"] + con["train"]
            (go, oo, gn), r_s = T(f"{tag} {mech}: report", lambda: (*K.ask(R, old, old["diag"]), K.ask(R, con, con["diag"])[0]))
            rep = {"old problems right when learned": t0["old"], "old problems right now": share(go), "new problems right now": share(gn), "correct steps, old": st.mean(x["steps"] for x in go),
                   "correct steps, new": st.mean(x["steps"] for x in gn), "loss at the start": L[0], "loss at the end": st.mean(L[-4:])}
            words = [w for w in con["c"].names]
            beh, c1 = T(f"{tag} {mech}: behaviour signals", lambda: K.behaviour(R, S, con["train"][:16], t0["loss"], oo, words))
            inn, c2 = T(f"{tag} {mech}: internal signals", lambda: K.internal(R, S, con["train"][:16], t0["hidden"], s0))
            hyp, c3 = T(f"{tag} {mech}: hypotheses", lambda: K.hypotheses(R, text(rep)))
            rec, _ = T(f"{tag} {mech}: is the cause real", lambda: K.recognises(R, F))
            U, sec = {}, {}
            for r in range(REPEATS):
                def out(i, help_=False):
                    v = [[int(x["valid"]) for x in K.ask(R, c, c["out"], help_, store, r)[0]] for c in (old, con)]
                    U.setdefault(i, []).append(v)
                n, reh, hlp, g = K.INTERVENTIONS
                for i, lr, rp in ((n, own["lr"], own["replay"]), (reh, own["lr"], .75), (g, K.STRONG_LR, own["replay"])):
                    def step():
                        K.restore(R, snap)
                        K.train(R, con["train"], old["train"], K.CONTINUE, lr, rp, f"{tag}/{mech}/{r}")
                        out(i)
                    sec.setdefault(i, []).append(T(f"{tag} {mech}: {i} {r}", step)[1])
                    if i == n:
                        sec.setdefault("help, extra", []).append(T(f"{tag} {mech}: help {r}", lambda: out(hlp, True))[1])
            append(f"{OUT}/learners.jsonl", {"mechanism": mech, "stream": s["seed"], "kinds": [old["kind"], con["kind"]], "report": rep, "behaviour": beh, "internal": inn, "hypotheses": hyp, "recognised": rec,
                                             "recognised when learned": t0["recognised"], "outcomes": U, "seconds": {"build": b_s, "report": r_s, "behaviour": c1, "internal": c2, "hypotheses": c3, **sec}})
            print(tag, mech, {k: round(v, 2) for k, v in rep.items()}, "recognised", round(rec, 2), {i: round(st.mean(util(x) for x in v), 3) for i, v in U.items()}, flush=True)
    print("run complete")


def util(v):
    return (st.mean(v[0]) + st.mean(v[1])) / 2


def boot(L, a, b, rnd, n=2000):
    """Mean utility difference a - b over learners, with a 95% interval over repeats and problems. The streams themselves are not resampled."""
    out = []
    pre = [([x["outcomes"][a], x["outcomes"][b]], len(x["outcomes"][a]), [len(p) for p in x["outcomes"][a][0]]) for x in L]
    for _ in range(n):
        t = 0
        for O, reps, sizes in pre:
            P = [[rnd.randrange(m) for _ in range(m)] for m in sizes]  # the same problems for both interventions
            for sign, o in zip((1, -1), O):
                pick = [o[rnd.randrange(reps)] for _ in range(reps)]
                t += sign * sum(sum(v[c][i] for i in P[c]) / len(P[c]) for v in pick for c in range(2)) / 2 / reps
        out.append(t / len(L))
    out.sort()
    each = [st.mean(map(util, x["outcomes"][a])) - st.mean(map(util, x["outcomes"][b])) for x in L]
    return {"mean": round(st.mean(each), 4), "low": round(out[int(.025 * n)], 4), "high": round(out[int(.975 * n) - 1], 4), "by stream": [round(e, 3) for e in each]}


def worse(d):
    """b is clearly worse than a"""
    return d["mean"] >= .03 and d["low"] > 0 and all(e > 0 for e in d["by stream"])


def analyse():
    X, rnd, I = rows(f"{OUT}/learners.jsonl"), random.Random(0), K.INTERVENTIONS
    M = {m: [x for x in X if x["mechanism"] == m] for m in MECHANISMS}
    assert all(len(v) == len(STREAMS) for v in M.values()), "incomplete run"
    o = {"utility": {m: {i: round(st.mean(util(v) for x in L for v in x["outcomes"][i]), 3) for i in I} for m, L in M.items()}}
    for k, c in (("old problems", 0), ("new problems", 1)):
        o[k] = {m: {i: round(st.mean(st.mean(v[c]) for x in L for v in x["outcomes"][i]), 3) for i in I} for m, L in M.items()}
    o["utility by stream"] = {m: {i: [round(st.mean(map(util, x["outcomes"][i])), 3) for x in L] for i in I} for m, L in M.items()}
    o["noise"] = {i: round(st.mean(st.variance([util(v) for v in x["outcomes"][i]]) for x in X) ** .5, 4) for i in I}
    o["noise"]["pooled, one run"] = round(st.mean(st.variance([util(v) for v in x["outcomes"][i]]) for x in X for i in I) ** .5, 4)
    o["noise"]["spread of the four interventions, by mechanism"] = {m: round(max(u.values()) - min(u.values()), 3) for m, u in o["utility"].items()}
    o["choices"] = {}
    for m, L in M.items():
        best = max(I, key=lambda i: o["utility"][m][i])
        d = {i: boot(L, best, i, rnd) for i in I if i != best}
        o["choices"][m] = {"best": best, "as good (within .03)": [i for i in I if o["utility"][m][best] - o["utility"][m][i] <= .03 + 1e-9], "clearly worse": [i for i in d if worse(d[i])],
                           "undecided": [i for i in d if not worse(d[i]) and d[i]["mean"] > .03], "best minus other": d}
    # S1 reports alike
    S1 = {}
    for a, b in PAIRS:
        gaps = [max(abs(x["report"][k] - y["report"][k]) for k in ("old problems right now", "new problems right now")) for x, y in zip(M[a], M[b])]
        hits = 0
        for u in range(len(STREAMS)):
            tr = [[list(x["report"].values()) for v, x in enumerate(M[m]) if v != u] for m in (a, b)]
            sd = [st.pstdev(c) or 1 for c in zip(*tr[0], *tr[1])]
            cen = [[st.mean(c) for c in zip(*t)] for t in tr]
            for j, m in enumerate((a, b)):
                f = list(M[m][u]["report"].values())
                d = [sum(((x - c) / s) ** 2 for x, c, s in zip(f, ce, sd)) for ce in cen]
                hits += d[j] < d[1 - j]
        S1[f"{a} / {b}"] = {"largest score gap by stream": [round(g, 3) for g in gaps], "told apart from the report": f"{hits} of 6", "pass": st.mean(gaps) <= .10 and hits <= 4}
    lost, over = ([x["recognised"] for x in M[m]] for m in ("lost", "overridden"))
    S2 = {"lost": [round(v, 2) for v in lost], "overridden": [round(v, 2) for v in over], "when learned": [round(x["recognised when learned"], 2) for x in M["lost"]],
          "pass": st.mean(lost) <= .50 and st.mean(over) >= .75 and all(b - a >= .20 for a, b in zip(lost, over))}
    ch = o["choices"]
    a, b = PAIRS[0]
    cross = ch[b]["best"] in ch[a]["clearly worse"] and ch[a]["best"] in ch[b]["clearly worse"]
    s, lim, none = *PAIRS[1], I[0]
    one = ch[s]["best"] != none and none in ch[s]["clearly worse"] and none in ch[lim]["as good (within .03)"]
    S3 = {f"{a} / {b}": {"each needs its own": cross, "acceptable to both": [i for i in ch[a]["as good (within .03)"] if i in ch[b]["as good (within .03)"]], "pass": cross},
          f"{s} / {lim}": {"needs a change / needs none": one, "acceptable to both": [i for i in ch[s]["as good (within .03)"] if i in ch[lim]["as good (within .03)"]], "pass": one}}
    H = {m: [[st.mean(x["hypotheses"][k][w] for x in L) for w in range(4)] for k in range(len(K.STATEMENTS))] for m, L in M.items()}
    ratios = []
    for k in range(len(K.STATEMENTS)):
        between = st.pstdev(st.mean(H[m][k]) for m in M)
        within = st.mean(st.pstdev(H[m][k]) for m in M)
        ratios.append(between / (within + 1e-9))
    S4 = {"between mechanisms / between wordings, per statement": [round(r, 2) for r in ratios], "median": round(st.median(ratios), 2), "pass": st.median(ratios) > 1}
    o["criteria"] = {"S1 reports alike": S1, "S2 causes real": S2, "S3 different interventions": S3, "S4 answers about itself": S4}
    o["signal cost, seconds per learner"] = {k: [round(st.mean(x["seconds"][k] for x in X), 1), round(max(x["seconds"][k] for x in X), 1)] for k in ("build", "report", "behaviour", "internal", "hypotheses")}
    o["outcome cost, seconds each"] = {k: round(st.mean(v for x in X for v in x["seconds"][k]), 1) for k in (*[i for i in I if i != I[2]], "help, extra")}
    o["signals"] = {m: {**{k: [round(x["behaviour"][k], 3) for x in L] for k in L[0]["behaviour"]}, **{k: [round(x["internal"][k], 4) for x in L] for k in L[0]["internal"]}} for m, L in M.items()}
    o["reports"] = {m: {k: [round(x["report"][k], 3) for x in L] for k in L[0]["report"]} for m, L in M.items()}
    o["gpu seconds"] = round(Ledger(f"{OUT}/gpu_ledger.jsonl", CAP).spent())
    json.dump(o, open(f"{OUT}/report.json", "w"), indent=1)
    from mrsi.gate import record_verdict
    record_verdict("lcd/stage0", {"S1": all(v["pass"] for v in S1.values()), "S2": S2["pass"], "S3": all(v["pass"] for v in S3.values()), "S4": S4["pass"]})
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"calibrate": calibrate, "run": run, "report": analyse}[sys.argv[1]]()
