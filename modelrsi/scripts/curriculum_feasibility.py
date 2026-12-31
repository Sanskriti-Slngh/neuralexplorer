"""Can example complexity be handed to the generator without spoiling the transfer test? CPU only."""
import json
import random
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mrsi import curriculum as Q
from mrsi import tasks2 as T


def one(job):
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer
    from mrsi.model import BASE, BASE_REV
    f, k = job
    tok = load_tokenizer(Path(snapshot_download(BASE, revision=BASE_REV, allow_patterns=["*.json", "*.txt"], local_files_only=True)))
    n = lambda e: len(tok.encode(e.target, add_special_tokens=False)) + 1
    size = lambda e: len(e.answer) if k == "kit" else len(e.target.split("\n")) - 1
    r = {"familiar": [], "asked for": [], "far": [], "failed": 0, "leaks": 0, "modal": []}
    for s in range(1000, 1012):
        rng, c = random.Random(s), T.make_concept(f, "train", s, k)
        tr, iid, ood = T.make_data(c, s, 64, 24, 24)
        try:
            new = Q.with_harder(c, tr, iid + ood, .5, rng)
            fr = Q.far(c, new + iid + ood, 16, rng)
        except RuntimeError:
            r["failed"] += 1
            continue
        assert len(new) == 64 and sum(e.structure == "long" for e in new) == 32
        r["leaks"] += len({e.prompt for e in new} & {e.prompt for e in iid + ood + fr}) + (max(map(size, new)) >= min(map(size, fr)))
        if k in ("pipe", "kit"):
            words = lambda e: e.answer if k == "kit" else json.loads(e.check["key"])[0]
            r["leaks"] += sum(c.held(words(e)) for e in new)
        a_ = {"digits": lambda e: e.prompt.count(c.names[0] + "("), "ops": lambda e: sum(e.prompt.count(f" {w} ") for w in c.names), "pipe": lambda e: e.prompt.count(" then ") + 1}.get(k)
        r["leaks"] += sum(a_(e) != size(e) for e in tr + new + fr) if a_ else 0  # the question must state the right number of steps
        assert all(c.grade(e, e.target)["valid"] for e in new + fr)
        a = [str(e.answer) for e in fr]
        r["modal"].append(max(map(a.count, a)) / len(a))
        r["familiar"] += map(n, tr)
        r["asked for"] += [n(e) for e in new if e.structure == "long"]
        r["far"] += map(n, fr)
    q = lambda v: [round(st.mean(v)), max(v)] if v else None
    return k, {"tokens per solution [mean, max]": {x: q(r[x]) for x in ("familiar", "asked for", "far")}, "concepts without enough problems": r["failed"], "leaks": r["leaks"],
               "commonest far answer": round(max(r["modal"]), 2) if r["modal"] else None}


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        out = dict(ex.map(one, [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]))
    json.dump(out, open("../results/modelrsi/env_v2/defects/curriculum.json", "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps(v))
