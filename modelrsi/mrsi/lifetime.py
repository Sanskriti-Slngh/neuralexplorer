"""One learning lifetime: a sequence of concepts, learned online by one adapter."""
import time
from dataclasses import asdict, dataclass

from .record import NullRecorder

from . import tasks as V1


@dataclass(frozen=True)
class Budget:
    chunks: int = 4          # examples of a concept arrive in chunks
    chunk: int = 16          # examples per chunk
    updates: int = 6         # updates after each chunk
    batch: int = 8
    n_iid: int = 24
    n_ood: int = 24


def aulc(points):
    """Mean of the learning curve over updates (trapezoid), including the zero-shot point."""
    a = sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(points, points[1:]))
    return a / (points[-1][0] - points[0][0])


def run_lifetime(reasoner, learner, concepts, seed, budget=Budget(), retention=True, log=print, recorder=NullRecorder(), env=V1, scoring=True):
    """concepts: list of (family, split, concept_seed, kind). Every arm given the same
    (concepts, seed) sees identical examples and evaluation instances. env: tasks (v1, default) or tasks2 (v2). scoring=False only trains."""
    t0, start = time.perf_counter(), dict(reasoner.counters)
    reasoner.reset(seed)
    if hasattr(learner, "adapter_init"):  # optional hook (mrsi/ops components at adapter_init); absent: behaviour unchanged
        learner.adapter_init(reasoner)
    taken = set()  # v2 only: invented names already used in this lifetime
    rec, done = {"seed": seed, "spec": learner.spec, "budget": asdict(budget), "concepts": []}, []
    for ci, (fam, split, cs, kind) in enumerate(concepts):
        c = env.make_concept(fam, split, cs, kind, *([] if env is V1 else [tuple(sorted(taken))]))
        taken |= set(c.names)
        train, iid, ood = env.make_data(c, seed, budget.chunks * budget.chunk, budget.n_iid, budget.n_ood)
        both = iid + ood

        recorder.concept(ci, c, train, iid, ood)

        def score(when):
            if not scoring:
                return 0.0, 0.0, []
            _, ok, outs = reasoner.accuracy(c, both)
            recorder.evaluation(ci, when, ok, outs)
            return sum(ok[:len(iid)]) / len(iid), sum(ok[len(iid):]) / len(ood), ok

        a, b, _ = score(0)
        curve, losses, norms, step = [(0, a, b)], [], [], 0
        learner.begin_concept()
        history = [[] for _ in train]
        for k in range(budget.chunks):
            pool = train[:(k + 1) * budget.chunk]

            def one_update():
                """One training update. Also what an extra-update component calls (mrsi/ops), so its steps are real updates."""
                nonlocal step
                idx, mem = learner.select_examples(pool, history, budget.batch)
                exs = [pool[i] for i in idx] + mem
                assert len(exs) <= budget.batch and max(idx, default=0) < len(pool)
                w = learner.compute_loss_weights(exs, [history[i] for i in idx] + [[]] * len(mem))
                per, g = reasoner.grads(exs, w)
                if hasattr(learner, "observe"):  # optional signal hook: per-example losses (new examples first, then replayed); no effect on learners without it
                    learner.observe(exs, per, len(idx))
                lr = learner.adapt_learning_rate(step, losses)
                new, norm = learner.update_weights(reasoner.adapter(), g, lr)
                reasoner.set_adapter(new)
                recorder.update(ci, step, idx, [e.prompt for e in mem], w, per, lr, norm)
                for i, l in zip(idx, per):
                    history[i].append((step, l))
                losses.append(sum(per) / len(per))
                norms.append(norm)
                step += 1

            for _ in range(budget.updates):
                one_update()
            if hasattr(learner, "chunk_end"):  # optional hook (mrsi/ops components at chunk_end); absent: behaviour unchanged
                learner.chunk_end(reasoner, pool, history, ci, k, step, one_update)
            a, b, ok = score(step)
            curve.append((step, a, b))
        learner.update_memory(train, history)
        recorder.adapter(ci, reasoner)
        done.append((c, both, ok))
        r = {"family": fam, "kind": c.kind, "split": split, "concept_seed": cs, "rule": c.fingerprint(),
             "curve": curve, "losses": [round(x, 4) for x in losses], "norms": [round(x, 3) for x in norms],
             "aulc_iid": aulc([(s, i) for s, i, _ in curve]), "aulc_ood": aulc([(s, o) for s, _, o in curve])}
        rec["concepts"].append(r)
        log(f"[s{seed} c{ci} {fam}/{c.kind}] iid {[round(p[1], 2) for p in curve]} ood {[round(p[2], 2) for p in curve]} "
            f"loss {losses[0]:.2f}->{losses[-1]:.3f}")
    if retention and scoring and len(done) > 1:
        for ci, (r, (c, both, ok)) in enumerate(zip(rec["concepts"][:-1], done[:-1])):
            r["acc_when_learned"] = sum(ok) / len(ok)
            r["acc_at_end"], ok_end, outs = reasoner.accuracy(c, both)
            recorder.evaluation(ci, "end", ok_end, outs)
    rec["compute"] = {k: round(v - start[k], 2) for k, v in reasoner.counters.items()}
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    return rec
