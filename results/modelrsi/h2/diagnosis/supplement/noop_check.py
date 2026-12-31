"""How much does it matter that parse() accepts the CURRENT value when Qwen writes it as a string ("0.25")? Run from modelrsi/ with PYTHONPATH=.:scripts. Changes nothing on disk."""
import json, random, statistics as st, collections
from h2_diagnosis import *
import h2_supplement as s
from mrsi.generator import get
Q = [json.loads(l) for l in open(f"{OUT}/replies.jsonl")]
bad = lambda q, n: bool(q["path"]) and q["value"] == get(LEARNERS[n], q["path"])
print("all replies that change nothing:", sum(bad(q, q["fault"]) for q in Q), "of", len(Q))
rep = json.load(open(f"{OUT}/report.json")); real = rep["faults that matter"]
for d in DETAIL:
    F = [q for q in Q if q["detail"] == d]
    for label, fix in (("as recorded", False), ("no-ops unusable", True)):
        C, S = {}, {}
        for n in FAULTS:
            x = [q for q in F if q["fault"] == n]
            C[n], S[n] = collections.Counter(), collections.Counter()
            for q in x:
                p = None if fix and bad(q, n) else q["path"]
                C[n][p.split(".")[0] if p else "unusable"] += 1 / len(x); S[n][p or "unusable"] += 1 / len(x)
        a = permutation(C, real, CAT, random.Random(0)); b = permutation(S, real, {n: FAULTS[n][0] for n in real}, random.Random(0))
        print(d, "|", label, "| usable, 8 faults", round(1 - st.mean(C[n]["unusable"] for n in FAULTS), 3), "| category", [round(v, 4) for v in a], "| setting", [round(v, 4) for v in b])
for f in ("no_report", "swapped_reply_0"):
    x = [json.loads(l) for l in open(f"{OUT}/supplement/{f}.jsonl")]
    print(f, "change nothing:", sum(bad(q, q["settings"]) for q in x), "of", len(x), "| right category, no-ops excluded", round(st.mean(bool(q["path"]) and not bad(q, q["settings"]) and q["path"].split(".")[0] == CAT[q["settings"]] for q in x), 3))
print("examples", [(q["fault"], q["path"], q["reply"][-60:]) for q in Q if bad(q, q["fault"])][:4])
