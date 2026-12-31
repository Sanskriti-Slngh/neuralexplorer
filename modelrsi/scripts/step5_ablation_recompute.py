"""Review fix 7: recompute the speculative-verification curves from the raw ablation records. The original curves charged b x the MEAN
candidate check cost. Here each ranker is charged the SUM of the actual check costs of the candidates it selects, plus its own scoring
cost. The original ablation.jsonl is not modified; output: ablation_curves_corrected.json.
  probe scoring cost: the sum of all probe costs, recovered from the stored curve (probe b=1 cost - the stored mean check cost)
  learned scoring cost: the embedding cost, recovered the same way (0 when the ranker used no hidden states)
  random: expectation over 2,000 random orders with actual costs"""
import json
import os
import random
import statistics as st
import sys

ROOT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5_pilot")


def recompute(rec, n_perm=2000):
    cs = rec["candidates"]
    n = len(cs)
    mean_cost = st.mean(c["check_cost"] for c in cs)
    old = rec["curves"]
    score_cost = {"learned": old["learned"][0]["cost"] - mean_cost, "generator": 0.0, "probe": old["probe"][0]["cost"] - mean_cost}
    orders = {"learned": list(range(n)),                                        # stored in learned (lower-bound) order
              "generator": sorted(range(n), key=lambda i: cs[i]["gen_rank"]), "probe": sorted(range(n), key=lambda i: -cs[i]["probe_score"])}
    out = {}
    for k, o in orders.items():
        out[k] = [{"b": b, "gain": max(0.0, max(cs[i]["gain"] for i in o[:b])), "cost": sum(cs[i]["check_cost"] for i in o[:b]) + score_cost[k]} for b in range(1, n + 1)]
    rng = random.Random(0)
    perms = [rng.sample(range(n), n) for _ in range(n_perm)]
    out["random"] = [{"b": b, "gain": st.mean(max(0.0, max(cs[i]["gain"] for i in p[:b])) for p in perms), "cost": st.mean(sum(cs[i]["check_cost"] for i in p[:b]) for p in perms)}
                     for b in range(1, n + 1)]
    out["exhaustive"] = [{"b": n, "gain": max(0.0, max(c["gain"] for c in cs)), "cost": sum(c["check_cost"] for c in cs)}]
    return out, score_cost


def main():
    recs = [json.loads(l) for l in open(f"{ROOT}/ablation.jsonl")]
    per, summary = {}, {}
    for r in recs:
        per[r["state"]], sc = recompute(r)
        per[r["state"]] = {"curves": per[r["state"]], "scoring_cost": sc, "oracle_gain": max(0.0, max(c["gain"] for c in r["candidates"])), "n": len(r["candidates"])}
    for k in ("learned", "generator", "probe", "random"):
        summary[k] = {}
        for b in (1, 2, 3):
            pts = [p["curves"][k][b - 1] for p in per.values() if len(p["curves"][k]) >= b]
            summary[k][b] = {"mean_gain": round(st.mean(x["gain"] for x in pts), 4), "mean_cost": round(st.mean(x["cost"] for x in pts), 1),
                             "share_of_oracle": round(st.mean(p["curves"][k][b - 1]["gain"] / p["oracle_gain"] for p in per.values() if p["oracle_gain"] > 0 and len(p["curves"][k]) >= b), 3)}
    summary["exhaustive"] = {"mean_gain": round(st.mean(p["oracle_gain"] for p in per.values()), 4), "mean_cost": round(st.mean(p["curves"]["exhaustive"][0]["cost"] for p in per.values()), 1)}
    json.dump({"per_state": per, "summary": summary, "note": __doc__}, open(f"{ROOT}/ablation_curves_corrected.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
