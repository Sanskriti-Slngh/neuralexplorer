"""H1 analysis of the preregistered streams (CPU only)."""
import collections
import json
import random
import statistics as st
import sys

from mrsi import tasks as T
from mrsi.errors import CATS, classify
from mrsi.record import read

D = "../results/modelrsi/h1"
rows = [json.loads(l) for l in open(f"{D}/stream.jsonl")]
rnd = random.Random(0)


def ci(xs, n=4000):
    b = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return [round(st.mean(xs), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


out, kinds = {"streams": [r["seed"] for r in rows]}, [f"{f}/{c.kind}" for f in T.FAMILIES for c in T.KINDS[f]]
C = [(r, i, c) for r in rows for i, c in enumerate(r["concepts"])]
by = collections.defaultdict(list)
for r, i, c in C:
    by[f"{c['family']}/{c['kind']}"].append(c)
out["by_kind"] = {k: {"zero_shot": round(st.mean((c["curve"][0][1] + c["curve"][0][2]) / 2 for c in v), 3),
                      "iid_curve": [round(st.mean(c["curve"][j][1] for c in v), 3) for j in range(5)],
                      "ood_curve": [round(st.mean(c["curve"][j][2] for c in v), 3) for j in range(5)],
                      "iid_final_each": [round(c["curve"][-1][1], 2) for c in v], "ood_final_each": [round(c["curve"][-1][2], 2) for c in v],
                      "aulc": round(st.mean((c["aulc_iid"] + c["aulc_ood"]) / 2 for c in v), 3)} for k, v in ((k, by[k]) for k in kinds)}
K = out["by_kind"]
passed = [k for k in kinds if st.mean(c["curve"][-1][1] for c in by[k]) >= 0.70]
aul, ood = st.mean(v["aulc"] for v in K.values()), st.mean(v["ood_curve"][-1] for v in K.values())
zero = st.mean(v["zero_shot"] for v in K.values())
out["criteria"] = {"C0": [round(zero, 3), zero <= .15], "C1": [f"{len(passed)}/7", passed, len(passed) >= 6],
                   "C2": [round(aul, 3), round(ood, 3), .2 <= aul <= .85 and ood <= .9], "C3": all("acc_at_end" in c for r in rows for c in r["concepts"][:-1])}

# still improving at update 24? paired per concept, last interval against the earlier ones
gain = lambda c, j, a: c["curve"][j][a] - c["curve"][j - 1][a]
out["gain_per_interval"] = {n: {f"{6 * (j - 1)}-{6 * j}": ci([gain(c, j, a) for _, _, c in C]) for j in range(1, 5)} for n, a in (("iid", 1), ("ood", 2))}
out["last_gain_both"] = ci([(gain(c, 4, 1) + gain(c, 4, 2)) / 2 for _, _, c in C])
out["concepts_up_same_down_last_interval"] = [sum(f(gain(c, 4, 1) + gain(c, 4, 2)) for _, _, c in C) for f in (lambda x: x > 0, lambda x: x == 0, lambda x: x < 0)]
out["last_gain_by_kind"] = {k: [round(st.mean(gain(c, 4, a) for c in by[k]), 3) for a in (1, 2)] for k in kinds}

# traces: loss on examples never trained on before, failures, retention
fresh, fail, prog, keep = collections.defaultdict(list), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), []
for r in rows:
    t = read(f"{D}/traces/stream_s{r['seed']}_lr0.001.jsonl.gz")
    con, seen, evs = {}, collections.defaultdict(set), collections.defaultdict(dict)
    for x in t:
        if x["type"] == "concept":
            con[x["c"]] = x
        elif x["type"] == "update":
            for i, l in zip(x["idx"], x["losses"]):
                if i not in seen[x["c"]]:
                    fresh[(x["c"], r["seed"], x["step"] // 6)].append(l)
                    seen[x["c"]].add(i)
        else:
            evs[x["c"]][x["when"]] = x
    for ci_, x in con.items():
        c0 = r["concepts"][ci_]
        kind = f"{c0['family']}/{c0['kind']}"
        c = T.make_concept(c0["family"], "train", c0["concept_seed"], c0["kind"])
        assert c.fingerprint() == x["rule"] and c.names == x["names"]
        for when in (6, 12, 18, 24, "end"):
            e = evs[ci_].get(when)
            if not e:
                continue
            for q, ok, o in zip(x["eval"], e["ok"], e["outputs"]):
                ex = T.Example(q["prompt"], q["target"], q["answer"], q["structure"], q["check"])
                assert c.verify(ex, o) == bool(ok)
                lab = "correct" if ok else classify(c, ex, o)
                prog[f"{when}/{q['structure']}"][lab] += 1
                if when == 24:
                    fail[f"{kind}/{q['structure']}"][lab] += 1
        if "end" in evs[ci_]:
            a, b, n = evs[ci_][24]["ok"], evs[ci_]["end"]["ok"], x["n_iid"]
            keep.append({"seed": r["seed"], "kind": kind, "later_concepts": 6 - ci_, "iid": [sum(a[:n]) / n, sum(b[:n]) / n],
                         "ood": [sum(a[n:]) / n, sum(b[n:]) / n]})
out["fresh_example_loss_by_chunk"] = [round(st.mean(st.mean(v) for k, v in fresh.items() if k[2] == j), 4) for j in range(4)]
cs = sorted({k[:2] for k in fresh})
out["fresh_loss_drop_last"] = ci([st.mean(fresh[(*k, 2)]) - st.mean(fresh[(*k, 3)]) for k in cs])
out["failures_at_24"] = {k: dict(v) for k, v in sorted(fail.items())}
out["failures_over_time"] = {k: dict(v) for k, v in prog.items()}
out["retention"] = {"n": len(keep), **{f"{a}_{w}": round(st.mean(k[a][i] for k in keep), 3) for a in ("iid", "ood") for i, w in enumerate(("learned", "end"))},
                    "loss_iid": ci([k["iid"][0] - k["iid"][1] for k in keep]), "loss_ood": ci([k["ood"][0] - k["ood"][1] for k in keep]),
                    "by_later_concepts": {j: [round(st.mean(k["iid"][i] for k in keep if k["later_concepts"] == j), 2) for i in (0, 1)] for j in range(1, 7)}, "each": keep}
out["seconds"] = {"per_stream": [r["wall_s"] for r in rows], "train": [r["compute"]["train_s"] for r in rows], "eval": [r["compute"]["eval_s"] for r in rows]}
json.dump(out, open(f"{D}/report.json", "w"), indent=1)
for k, v in out.items():
    if k != "retention":
        print(k, json.dumps(v, indent=None if not isinstance(v, dict) or k in ("criteria", "seconds") else 0).replace("\n", " ") if not isinstance(v, dict) else "")
        if isinstance(v, dict):
            for a, b in v.items():
                print("   ", a, json.dumps(b))
print("retention", json.dumps({k: v for k, v in out["retention"].items() if k != "each"}))
