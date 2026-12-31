"""The verifier's four measurements, from graded answers (grade1.grade for v1, Concept.grade for v2). All in [0, 1].

  learning   familiar problems worked correctly after experience, minus before it
  process    share of the needed working that is right before the first error
  transfer   unseen structure worked correctly after experience, minus before it
  retention  familiar problems of earlier concepts still worked correctly at the end of the stream"""
from statistics import mean


def four(concepts, n_familiar=24):
    """concepts: [{"before": [grades], "after": [grades], "end": [grades] or None}] for one stream."""
    v = lambda g: mean(float(x["valid"]) for x in g)
    fam, uns = lambda g: g[:n_familiar], lambda g: g[n_familiar:]
    end = [v(fam(c["end"])) for c in concepts if c["end"]]
    return {"learning": mean(max(0.0, v(fam(c["after"])) - v(fam(c["before"]))) for c in concepts),
            "process": mean(x["steps"] for c in concepts for x in c["after"]),
            "transfer": mean(max(0.0, v(uns(c["after"])) - v(uns(c["before"]))) for c in concepts),
            "retention": mean(end) if end else 0.0}
