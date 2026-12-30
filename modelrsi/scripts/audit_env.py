"""Shortcut audit of the task environment (CPU only, no model).
For each kind: modal-answer rate (what a constant guess scores), false-accept rate of the
code verifier against 400 extra inputs, and instance/rule-space sizes."""
import collections, json, random, sys
from mrsi import tasks as T

out = {}
for fam in T.FAMILIES:
    for cls in T.KINDS[fam]:
        modal, empty, fa, eq, n = {"iid": [], "ood": []}, 0, 0, 0, 0
        for s in range(40):
            c = T.make_concept(fam, "train", s, cls.kind)
            _, iid, ood = T.make_data(c, 0, 96, 24, 24)
            for st, es in (("iid", iid), ("ood", ood)):
                modal[st].append(collections.Counter(str(e.answer) for e in es).most_common(1)[0][1] / len(es))
            if fam == "code":
                rng = random.Random(1)
                probe = [T.rand_list(rng, 0, 9) for _ in range(400)]
                for a, b in zip(ood, ood[1:] + ood[:1]):
                    if a.answer == b.answer:
                        continue
                    n += 1
                    ok = c.verify(a, b.target)
                    true = all(c.run_seq(a.answer, t) == c.run_seq(b.answer, t) for t in probe)
                    eq += true
                    fa += ok and not true
        rules = len({T.make_concept(fam, "train", s, cls.kind).fingerprint() for s in range(400)})
        out[f"{fam}/{cls.kind}"] = {"modal_iid": round(sum(modal["iid"]) / 40, 3), "modal_ood": round(sum(modal["ood"]) / 40, 3),
                                   "distinct_rules_in_400": rules,
                                   **({"pairs": n, "equivalent": round(eq / n, 3), "false_accept": round(fa / n, 3)} if n else {})}
        print(f"{fam}/{cls.kind}", out[f"{fam}/{cls.kind}"])
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
