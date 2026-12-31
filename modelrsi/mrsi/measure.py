"""The verifier's five measurements for one stream, from graded answers (grade1.grade). Only validly worked answers count.

  learning     familiar problems after experience, minus before it, answered with a FIXED plain procedure   [-1, 1]
  performance  the same, answered with the system's own procedure                                           [-1, 1]
  process      share of the needed working that is right before the first error                             [0, 1]
  transfer     unseen structure after experience, minus before it, own procedure                            [-1, 1]
  retention    familiar problems of earlier concepts at the end of the stream, own procedure                [0, 1]

Nothing is clipped: a concept that got worse lowers the average and is listed. `before` is the same untrained model for every system, so
it cancels in any comparison and paired differences stay within [-1, 1]."""
from statistics import mean

SIGNED = ("learning", "performance", "transfer")


def per_concept(c, n_familiar):
    """c: {"before", "after", "plain_after": grades of familiar then unseen problems; "end": grades of familiar problems or None}"""
    v = lambda g: mean(float(x["valid"]) for x in g)
    fam, uns = lambda g: g[:n_familiar], lambda g: g[n_familiar:]
    r = {"learning": v(fam(c["plain_after"])) - v(fam(c["before"])), "performance": v(fam(c["after"])) - v(fam(c["before"])),
         "process": mean(x["steps"] for x in c["after"]), "transfer": v(uns(c["after"])) - v(uns(c["before"])),
         "retention": v(c["end"]) if c["end"] else None}
    r["change since learned"] = r["retention"] - v(fam(c["after"])) if c["end"] else None  # negative: forgotten
    return r


def attribution(concepts, n_familiar):
    """Where a learning gain comes from (stream averages; reported beside the five measurements, which are unchanged):
      weights_learning   familiar after - before, FIXED plain procedure and NO retrieval: what the trained weights alone do
      retrieval_gain     learning - weights_learning: what looking up stored worked examples adds
      execution_gain     performance - learning: what the system's own answering procedure (checking, voting, retries) adds"""
    v = lambda g: mean(float(x["valid"]) for x in g)
    rows = []
    for c in concepts:
        fam = lambda g: g[:n_familiar]
        learn = v(fam(c["plain_after"])) - v(fam(c["before"])); perf = v(fam(c["after"])) - v(fam(c["before"]))
        wl = v(fam(c.get("bare_after", c["plain_after"]))) - v(fam(c["before"]))
        rows.append({"weights_learning": wl, "retrieval_gain": learn - wl, "execution_gain": perf - learn})
    return {k: mean(r[k] for r in rows) for k in ("weights_learning", "retrieval_gain", "execution_gain")}


def measure(concepts, n_familiar):
    """-> stream averages, and the same per concept"""
    P = [per_concept(c, n_familiar) for c in concepts]
    avg = lambda k: mean([p[k] for p in P if p[k] is not None] or [0.0])
    return {k: avg(k) for k in ("learning", "performance", "process", "transfer", "retention")}, P
