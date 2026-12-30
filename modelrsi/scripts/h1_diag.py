"""H1 diagnostic: is learning limited by examples or by updates? One concept per kind.
Updates 1-24 are run once, then branch: `new` keeps receiving 16 new examples per chunk, `repeat` reuses the first 64."""
import argparse
import copy
import os
import time

from mrsi import tasks as T
from mrsi.behaviour import h1_behaviours, pick_new
from mrsi.learner import BASELINE, Learner
from mrsi.ledger import Ledger, append, rows

KINDS = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]
OUT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/h1_diag")


def concepts():
    used = h1_behaviours(T.make_concept, KINDS)
    return [(f, k, pick_new(f, k, 400, used, T.make_concept)) for f, k in KINDS]


class State:
    """Adapter + optimiser + learner randomness + history: enough to branch a run exactly."""

    def __init__(self, reasoner, learner, history):
        self.adapter, self.opt = reasoner.adapter(), dict(learner.opt)
        self.rng, self.hist = learner.rng.getstate(), copy.deepcopy(history)

    def restore(self, reasoner, learner):
        reasoner.set_adapter(self.adapter)
        learner.opt = dict(self.opt)
        learner.rng.setstate(self.rng)
        return copy.deepcopy(self.hist)


def chunk(R, L, pool, history, step, losses, n=6, batch=8, log=None):
    for _ in range(n):
        idx, _ = L.select_examples(pool, history, batch)
        exs = [pool[i] for i in idx]
        per, g = R.grads(exs, L.compute_loss_weights(exs, None))
        new, _ = L.update_weights(R.adapter(), g, L.adapt_learning_rate(step, losses))
        R.set_adapter(new)
        for i, l in zip(idx, per):
            history[i].append((step, l))
        losses.append(sum(per) / len(per))
        if log is not None:
            log.append({"step": step, "idx": idx, "losses": per})
        step += 1
    return step


def run(R, fam, kind, cs, seed=0, record=None):
    c = T.make_concept(fam, "train", cs, kind)
    train, iid, ood = T.make_data(c, seed, 128, 24, 24)
    R.reset(seed)
    L = Learner(BASELINE, seed)
    L.begin_concept()
    out = {"family": fam, "kind": kind, "concept_seed": cs, "curves": {}, "seconds": 0}

    def score(arm, step):
        _, ok, outs = R.accuracy(c, iid + ood)
        if record:
            record({"concept": f"{fam}/{kind}/{cs}", "arm": arm, "step": step, "ok": [int(o) for o in ok], "outputs": outs})
        return [step, sum(ok[:24]) / 24, sum(ok[24:]) / 24]
    t = time.perf_counter()
    hist, losses, step, log, curve = [[] for _ in train], [], 0, [], []
    for k in range(4):
        step = chunk(R, L, train[:16 * (k + 1)], hist, step, losses, log=log)
        curve.append(score("shared", step))
    out["curves"]["shared"], mid, l24 = curve, State(R, L, hist), list(losses)
    for arm in ("new", "repeat"):
        h, step, losses, log2, curve = mid.restore(R, L), 24, list(l24), [], []
        for k in range(4, 8):
            step = chunk(R, L, train[:16 * (k + 1)] if arm == "new" else train[:64], h, step, losses, log=log2)
            curve.append(score(arm, step))
        out["curves"][arm], out[f"updates_{arm}"] = curve, log2
    out["updates_shared"], out["seconds"] = log, time.perf_counter() - t
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    if ap.parse_args().list:
        print(concepts())
        raise SystemExit
    import gzip
    import json

    from mrsi.model import Reasoner
    os.makedirs(OUT, exist_ok=True)
    led = Ledger(f"{OUT}/gpu_ledger.jsonl", 2190)  # what H1 left unused
    led.check()
    R, path = Reasoner(), f"{OUT}/runs.jsonl"
    done = {r["kind"] for r in rows(path)}

    def rec(row):
        with gzip.open(f"{OUT}/outputs.jsonl.gz", "at") as f:
            f.write(json.dumps(row) + "\n")
    for f, k, s in concepts():
        if k in done:
            continue
        led.check(150)
        t = time.perf_counter()
        try:
            r = run(R, f, k, s, record=rec)
            append(path, r)
            print(k, {a: [(x[0], round(x[1], 2), round(x[2], 2)) for x in v] for a, v in r["curves"].items()}, f"{r['seconds']:.0f}s", flush=True)
        finally:
            led.charge(k, time.perf_counter() - t)
    print("spent", led.spent())
