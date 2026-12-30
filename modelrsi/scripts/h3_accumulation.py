"""Which ways of accumulating evidence keep their error guarantee? (CPU simulation, synthetic differences only)
False-claim rates are measured in situations where the claim is false. Level 0.05 throughout."""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from mrsi.verify.stats import AverageE, BettingE, e_bh

A, SD = 0.05, 0.15


def draw(r, mu, n):
    return np.clip(r.normal(mu, SD, n), -1, 1)


def fires(e, xs):
    for x in xs:
        e.update(x)
        if e.rejects(A):
            return True
    return False


def individual_pause(r):
    """One frozen pair with no gain; tested in 4 separate sessions, continuing the same e-process."""
    e = BettingE(0)
    return any(fires(e, draw(r, 0, 60)) for _ in range(4))


def individual_restart(r):
    """No guarantee: a fresh test at full level in each session, claiming if any succeeds (8 sessions)."""
    return any(fires(BettingE(0), draw(r, 0, 60)) for _ in range(8))


def pooled_final(r):
    """No guarantee: evidence kept when the candidate changes. A good version is followed by a bad one; claim is about the last."""
    e = BettingE(0)
    a = fires(e, draw(r, 0.10, 60))
    return a or fires(e, draw(r, -0.10, 60))


def fresh_final(r):
    """Same history, but the last version is judged only on its own evidence."""
    return fires(BettingE(0), draw(r, -0.10, 60))


def reuse_winner(r):
    """No guarantee: best of 20 useless edits on 28 concepts, then certified on those same concepts plus 60 more."""
    x = draw(r, 0, (20, 28))
    b = x[x.mean(1).argmax()]
    return fires(BettingE(0), np.concatenate([b, draw(r, 0, 60)]))


def reuse_winner_100(r):
    """No guarantee: the same at the planned scale: best of 100 useless edits on 56 concepts, reused in its certificate."""
    x = draw(r, 0, (100, 56))
    b = x[x.mean(1).argmax()]
    return fires(BettingE(0), np.concatenate([b, draw(r, 0, 60)]))


def fresh_winner(r):
    x = draw(r, 0, (20, 28))
    x.mean(1).argmax()
    return fires(BettingE(0), draw(r, 0, 88))


def shared_batch(r):
    """20 useless edits, all frozen BEFORE the concepts are drawn, tested on the same 100 concepts at level A/20."""
    common = r.normal(0, SD * 0.7, 100)
    for _ in range(20):
        e = BettingE(0)
        for x in np.clip(common + r.normal(0, SD * 0.7, 100), -1, 1):
            e.update(x)
        if e.rejects(A / 20):
            return True
    return False


def _swing(r):
    """Average effect of the sequence is exactly 0 at the end and never positive: bad edits first, then good ones."""
    return np.concatenate([draw(r, -0.10, 100), draw(r, 0.10, 100)])


def average_seq(r):
    return fires(AverageE(0), _swing(r))


def betting_as_average(r):
    """No guarantee: the ordinary test read as a statement about the average."""
    return fires(BettingE(0), _swing(r))


def ebh_list(r):
    """40 edits, 8 of them truly +0.10; share of false entries in the reported list at q = 0.05."""
    le = []
    for j in range(40):
        e = BettingE(0)
        for x in draw(r, 0.10 if j < 8 else 0.0, 120):
            e.update(x)
        le.append(e.log_e)
    k = e_bh(le, A)
    return sum(j >= 8 for j in k) / max(len(k), 1), sum(j < 8 for j in k) / 8


CASES = [individual_pause, individual_restart, fresh_final, pooled_final, fresh_winner, reuse_winner, reuse_winner_100, shared_batch,
         average_seq, betting_as_average]


def job(a):
    name, seed, reps = a
    r = np.random.default_rng([seed, sum(map(ord, name))])
    if name == "ebh_list":
        v = [ebh_list(r) for _ in range(reps)]
        return name, [float(sum(x[0] for x in v)), float(sum(x[1] for x in v))], reps
    return name, float(sum(globals()[name](r) for _ in range(reps))), reps


def pairs_needed(cls, mu, null=0.0, sd=SD, alpha=0.0125, reps=200, nmax=900):
    r, out = np.random.default_rng(1), []
    for _ in range(reps):
        e = cls(null)
        for n in range(1, nmax + 1):
            e.update(float(np.clip(r.normal(mu, sd), -1, 1)))
            if e.rejects(alpha):
                break
        out.append(n)
    return float(np.quantile(out, 0.8))


if __name__ == "__main__":
    out, tot = {}, {}
    with ProcessPoolExecutor(6) as ex:
        for name, v, n in ex.map(job, [(c.__name__, s, 250) for c in CASES for s in range(8)] + [("ebh_list", s, 25) for s in range(8)]):
            a, b = tot.get(name, (0, 0))
            tot[name] = (np.add(a, v), b + n)
    for k, (v, n) in tot.items():
        out[k] = {"rate": np.round(v / n, 4).tolist(), "sims": n}
    out["pairs_80pct"] = {"one edit +0.05": pairs_needed(BettingE, 0.05), "5 edits judged together +0.25": pairs_needed(BettingE, 0.25),
                          "average test, average +0.05": pairs_needed(AverageE, 0.05), "average test, average +0.10": pairs_needed(AverageE, 0.10),
                          "ordinary test +0.10": pairs_needed(BettingE, 0.10)}
    for k, v in out.items():
        print(k, v)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
