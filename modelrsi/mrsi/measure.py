"""The verifier's five measurements for one stream, from graded answers (grade1.grade). All in [0, 1]. Only validly worked answers count.

  learning     familiar problems after experience, minus before it, answered with a FIXED plain procedure
  performance  the same, answered with the system's own procedure
  process      share of the needed working that is right before the first error
  transfer     unseen structure after experience, minus before it, own procedure
  retention    familiar problems of earlier concepts at the end of the stream, own procedure"""
from statistics import mean


def measure(concepts, n_familiar):
    """concepts: [{"before", "after", "plain_after": grades of familiar then unseen problems; "end": grades of familiar problems or None}].
    `before` is the untrained model."""
    v = lambda g: mean(float(x["valid"]) for x in g)
    fam, uns = lambda g: g[:n_familiar], lambda g: g[n_familiar:]
    gain = lambda part, k: mean(max(0.0, v(part(c[k])) - v(part(c["before"]))) for c in concepts)
    end = [v(c["end"]) for c in concepts if c["end"]]
    return {"learning": gain(fam, "plain_after"), "performance": gain(fam, "after"), "process": mean(x["steps"] for c in concepts for x in c["after"]),
            "transfer": gain(uns, "after"), "retention": mean(end) if end else 0.0}
