"""Why did the environment-v2 difficulty check fail (D3, D4)? CPU only, recorded traces only; no model, no training.

For every one of the 28 recorded concepts, the FINAL evaluation (after 24 updates) is regraded with mrsi.grade1 against
mrsi.tasks2's verifier, and broken down by kind and structure (iid / pair / long). Writes
results/modelrsi/env_v2/investigation/report.json. Read-only on everything else."""
import collections
import gzip
import json
import os
import statistics as st

from mrsi import tasks2 as T
from mrsi.checker import first_slip
from mrsi.grade1 import grade

SRC = "../results/modelrsi/env_v2/difficulty"
OUT = "../results/modelrsi/env_v2/investigation"


def main():
    runs = {json.loads(l)["key"]: json.loads(l) for l in open(f"{SRC}/runs.jsonl")}
    per = collections.defaultdict(lambda: collections.defaultdict(list)); lucky = collections.Counter(); right = collections.Counter()
    fail = collections.defaultdict(collections.Counter)
    for key, r in sorted(runs.items()):
        kind, seed = r["kind"], r["seed"]
        recs = [json.loads(l) for l in gzip.open(f"{SRC}/traces/{key}.jsonl.gz", "rt")]
        con = next(x for x in recs if x["type"] == "concept"); last = max((x for x in recs if x["type"] == "eval"), key=lambda x: x["when"])
        fam = next(f for f, ks in T.KINDS.items() if any(c.kind == kind for c in ks))
        c = T.make_concept(fam, "train", seed, kind)
        for e, out in zip(con["eval"], last["outputs"]):
            ex = T.Example(e["prompt"], e["target"], e["answer"], e["structure"], e["check"])
            g = grade(e, out, c.verify(ex, out))
            s = e["structure"]
            per[kind][s].append(float(g["valid"])); per[kind][s + "_answer"].append(float(g["answer"])); per[kind][s + "_steps"].append(float(g["steps"]))
            if g["answer"]:
                right[kind] += 1; lucky[kind] += int(not g["valid"])
            if s != "iid" and not g["valid"]:
                n_ref = e["target"].count("\n"); n_out = out.split("Answer:")[0].count("\n") if "Answer:" in out else out.count("\n")
                why = ("no answer" if "Answer:" not in out and kind not in ("kit",) else
                       "arithmetic slip" if first_slip(out) is not None else
                       "stopped early (fewer lines than the reference)" if n_out < n_ref else "wrong working, no slip")
                fail[kind][why] += 1
    rep = {"by_kind": {}, "lucky": {}, "unseen_failure_modes": {k: dict(v) for k, v in fail.items()}}
    for kind, d in per.items():
        rep["by_kind"][kind] = {k: round(st.mean(v), 3) for k, v in sorted(d.items())}
    tot_r, tot_l = sum(right.values()), sum(lucky.values())
    rep["lucky"] = {"by_kind": {k: [lucky[k], right[k]] for k in right}, "total": [tot_l, tot_r], "share": tot_l / max(1, tot_r)}
    for drop in (("dp",), ("dp", "graph")):
        r_, l_ = sum(v for k, v in right.items() if k not in drop), sum(v for k, v in lucky.items() if k not in drop)
        rep["lucky"][f"share_without_{'_'.join(drop)}"] = l_ / max(1, r_)
    unseen = {k: st.mean(per[k]["pair"] + per[k]["long"]) for k in per}
    rep["D3_unseen_valid_by_kind"] = {k: round(v, 3) for k, v in unseen.items()}
    rep["D3_kinds_at_least_0.05"] = sorted(k for k, v in unseen.items() if v >= 0.05)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
