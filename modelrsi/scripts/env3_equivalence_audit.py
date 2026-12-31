"""Review finding 2: does exact line matching (grade1) reject mathematically equivalent working? CPU only, on the recorded env v3 traces.

A working line that differs from the reference counts as EQUIVALENT only if all of these hold:
  - the label before ':' is the same;
  - it has the same comma-separated clauses, and each clause 'expr = value' has the same value as the reference clause;
  - the same multiset of numbers appears in each expr;
  - every expr evaluates to its stated value (+ - * min max, 'a mod b', 'digits a + b').
List and queue lines (pipelines, graph) have no algebra: for them only an exact match is equivalent, so the audit can only fail to find
equivalences there, never invent them. Code is graded by running it, so it is not audited.
Writes ../results/modelrsi/env_v3/equivalence_audit.json. Changes no verdict."""
import collections
import json

from mrsi.equivalence import equivalent
from mrsi.grade1 import grade
from mrsi.record import read

OUT = "../results/modelrsi/env_v3"


def main():
    R = [json.loads(l) for l in open(f"{OUT}/difficulty/runs.jsonl")]
    c = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    for r in R:
        if r["kind"] == "kit":
            continue
        t = read(f"{OUT}/difficulty/traces/{r['key']}.jsonl.gz")
        ev, E = t[0]["eval"], {x["when"]: x for x in t if x["type"] == "eval"}
        for when in (24,):
            for e, o, ok in zip(ev, E[when]["outputs"], E[when]["ok"]):
                g, k = grade(e, o, ok), c[r["kind"]]
                k["outputs"] += 1; k["right"] += g["answer"]; k["valid"] += g["valid"]
                if g["answer"] and not g["valid"]:
                    k["lucky"] += 1
                    if equivalent(o, e["target"]):
                        k["lucky_but_equivalent"] += 1
                        if len(examples[r["kind"]]) < 3:
                            examples[r["kind"]].append({"target": e["target"], "output": o.split("###")[0]})
                if not g["answer"] and equivalent(o, e["target"]):
                    k["wrong_answer_but_equivalent"] += 1          # should be 0: equivalent working ends in the reference answer
    out = {"definition": __doc__.split("\n\n")[0], "by_kind": {k: dict(v) for k, v in c.items()}, "examples": examples}
    tot = collections.Counter()
    for v in c.values():
        tot.update(v)
    out["total"] = dict(tot)
    json.dump(out, open(f"{OUT}/equivalence_audit.json", "w"), indent=1)
    print(json.dumps({"by_kind": out["by_kind"], "total": out["total"]}, indent=1))


if __name__ == "__main__":
    main()
