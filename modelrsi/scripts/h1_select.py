"""Apply the preregistered learning-rate rule. Prints 'extend <lr>' or 'chosen <lr>'."""
import collections
import json

d = collections.defaultdict(list)
for l in open("../results/modelrsi/h1/lr.jsonl"):
    r = json.loads(l)
    c = r["concepts"][0]
    d[r["lr"]].append((c["aulc_iid"] + c["aulc_ood"]) / 2)
assert len({len(v) for v in d.values()}) == 1, "incomplete grid"
m = {k: sum(v) / len(v) for k, v in d.items()}
best = max(m, key=m.get)
json.dump({"mean_aulc": {f"{k:g}": round(v, 4) for k, v in sorted(m.items())}, "runs_per_lr": len(d[best]), "best": best},
          open("../results/modelrsi/h1/lr_choice.json", "w"), indent=1)
step = {3e-4: 1e-4, 3e-3: 1e-2}
print("extend" if len(m) == 3 and best in step else "chosen", f"{step[best] if len(m) == 3 and best in step else best:g}")
