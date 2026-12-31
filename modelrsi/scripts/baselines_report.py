"""Analysis of the H1 diagnostic and the two new baselines (CPU only). Prints whatever is finished."""
import collections
import json
import os
import random
import statistics as st

from mrsi import tasks as T
from mrsi.errors import classify
from mrsi.record import read

D = "../results/modelrsi"
rnd = random.Random(0)
rows = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def ci(xs, n=5000):
    b = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return [round(st.mean(xs), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


def diag():
    R = rows(f"{D}/h1_diag/runs.jsonl")
    if len(R) < 7:
        return print("diagnostic: finished", len(R), "of 7")
    at = lambda r, arm, step, a: next(x[1 + a] for x in r["curves"][arm] if x[0] == step)
    both = lambda r, arm, step: (at(r, arm, step, 0) + at(r, arm, step, 1)) / 2
    o = {"kinds": [r["kind"] for r in R]}
    for name, f in {"both": both, "familiar": lambda r, m, s: at(r, m, s, 0), "unseen": lambda r, m, s: at(r, m, s, 1)}.items():
        o[name] = {"update24": round(st.mean(f(r, "shared", 24) for r in R), 3), "new48": round(st.mean(f(r, "new", 48) for r in R), 3),
                   "repeat48": round(st.mean(f(r, "repeat", 48) for r in R), 3),
                   "repeat48-update24": ci([f(r, "repeat", 48) - f(r, "shared", 24) for r in R]),
                   "new48-update24": ci([f(r, "new", 48) - f(r, "shared", 24) for r in R]),
                   "new48-repeat48": ci([f(r, "new", 48) - f(r, "repeat", 48) for r in R])}
    o["curves"] = {r["kind"]: {k: [[round(y, 2) for y in x[1:]] for x in v] for k, v in r["curves"].items()} for r in R}
    o["kinds_at_0.70"] = {a: sum(at(r, m, s, 0) >= .7 for r in R) for a, m, s in (("update24", "shared", 24), ("new48", "new", 48), ("repeat48", "repeat", 48))}
    import gzip
    err = collections.defaultdict(collections.Counter)
    con = {}
    for l in gzip.open(f"{D}/h1_diag/outputs.jsonl.gz", "rt"):
        x = json.loads(l)
        if (x["arm"], x["step"]) not in (("shared", 24), ("new", 48), ("repeat", 48)):
            continue
        if x["concept"] not in con:
            f, k, s = x["concept"].split("/")
            c = T.make_concept(f, "train", int(s), k)
            _, i, u = T.make_data(c, 0, 128, 24, 24)
            con[x["concept"]] = c, i + u
        c, ex = con[x["concept"]]
        for j, (e, ok, out) in enumerate(zip(ex, x["ok"], x["outputs"])):
            err[f"{x['arm']}{x['step']}/{'familiar' if j < 24 else 'unseen'}"]["correct" if ok else classify(c, e, out)] += 1
    o["errors"] = {k: dict(v) for k, v in err.items()}
    json.dump(o, open(f"{D}/h1_diag/report.json", "w"), indent=1)
    print("DIAGNOSTIC")
    for k, v in o.items():
        print("  ", k, json.dumps(v))


def execution():
    R = rows(f"{D}/exec_check/runs.jsonl")
    if len(R) < 21:
        return print("exec_check: finished", len(R), "of 21")
    m = lambda v, a: st.mean(v[24 * a:24 * a + 24])
    o = {"gain_both": ci([st.mean(r["ok"]) - st.mean(r["plain_ok"]) for r in R]), "gain_familiar": ci([m(r["ok"], 0) - m(r["plain_ok"], 0) for r in R]),
         "gain_unseen": ci([m(r["ok"], 1) - m(r["plain_ok"], 1) for r in R]),
         "right_to_wrong": sum(a > b for r in R for a, b in zip(r["plain_ok"], r["ok"])), "wrong_to_right": sum(a < b for r in R for a, b in zip(r["plain_ok"], r["ok"])),
         "were_right": sum(sum(r["plain_ok"]) for r in R), "seconds_per_round": round(st.mean(r["seconds"] for r in R), 1)}
    by = collections.defaultdict(list)
    for r in R:
        by[r["kind"]].append(r)
    o["by_kind"] = {k: {n: [round(st.mean(m(r[f], a) for r in v), 2) for f in ("plain_ok", "ok")] for a, n in enumerate(("familiar", "unseen"))} for k, v in sorted(by.items())}
    o["E1"], o["E2"] = o["gain_both"][1] > 0, o["right_to_wrong"] <= 0.01 * o["were_right"]
    json.dump(o, open(f"{D}/exec_check/report.json", "w"), indent=1)
    print("EXECUTION CHECKING")
    for k, v in o.items():
        print("  ", k, json.dumps(v))


def end_split(path, n_iid=24):
    """Per earlier concept: [familiar, unseen] when learned and at the end."""
    t, ev = read(path), collections.defaultdict(dict)
    for x in t:
        if x["type"] == "eval":
            ev[x["c"]][x["when"]] = x["ok"]
    f = lambda v: [sum(v[:n_iid]) / n_iid, sum(v[n_iid:]) / (len(v) - n_iid)]
    return {c: (f(v[24]), f(v["end"]) if "end" in v else None) for c, v in ev.items() if 24 in v}


def replay():
    tune, conf = rows(f"{D}/replay/tune.jsonl"), rows(f"{D}/replay/confirm.jsonl")
    for r in tune:
        e = end_split(f"{D}/replay/traces/tune_{r['key']}.jsonl.gz")
        k = [v for v in e.values() if v[1]]
        print("REPLAY tune", r["key"], "familiar learned/end", [round(st.mean(v[i][0] for v in k), 3) for i in (0, 1)], "unseen", [round(st.mean(v[i][1] for v in k), 3) for i in (0, 1)], r["wall_s"], "s")
    if len(conf) < 3:
        return print("replay confirm: finished", len(conf), "of 3")
    P, H = {}, {}
    for r in conf:
        s = r["seed"]
        P[s], H[s] = end_split(f"{D}/replay/traces/confirm_{r['key']}.jsonl.gz"), end_split(f"{D}/h1/traces/stream_s{s}_lr0.001.jsonl.gz")
    k = [(s, c) for s in P for c in P[s] if P[s][c][1]]
    g = lambda M, i, a: st.mean(M[s][c][i][a] for s, c in k)
    al = [(s, c) for s in P for c in P[s]]
    o = {"share": conf[0]["share"], "familiar": {"replay_learned": g(P, 0, 0), "replay_end": g(P, 1, 0), "h1_learned": g(H, 0, 0), "h1_end": g(H, 1, 0)},
         "unseen": {"replay_learned": g(P, 0, 1), "replay_end": g(P, 1, 1), "h1_learned": g(H, 0, 1), "h1_end": g(H, 1, 1)},
         "retained_gain_familiar": ci([P[s][c][1][0] - H[s][c][1][0] for s, c in k]), "loss_familiar": ci([P[s][c][0][0] - P[s][c][1][0] for s, c in k]),
         "learning_vs_h1_familiar": ci([P[s][c][0][0] - H[s][c][0][0] for s, c in al]), "learning_vs_h1_unseen": ci([P[s][c][0][1] - H[s][c][0][1] for s, c in al]),
         "each": [[s, c, *P[s][c]] for s, c in k], "seconds_per_stream": [r["wall_s"] for r in conf]}
    e, l = o["familiar"]["replay_end"], o["familiar"]["replay_learned"]
    o["R1"], o["R2"], o["R3"] = [round(e, 3), e >= .30], [round(e / l, 3), e / l >= .60], [o["learning_vs_h1_familiar"][0], o["learning_vs_h1_familiar"][0] >= -.10]
    json.dump(o, open(f"{D}/replay/report.json", "w"), indent=1)
    print("REPLAY CONFIRM")
    for a, v in o.items():
        print("  ", a, json.dumps(v))


diag()
execution()
replay()
