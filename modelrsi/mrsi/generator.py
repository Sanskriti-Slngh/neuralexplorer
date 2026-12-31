"""The generator: reads a report on a learning system, says what is wrong, and proposes ONE structured change from a fixed menu that covers
five categories, the last being the generator itself. It writes no code, and it never sees verifier results beyond a verdict.

Everything about HOW it proposes is data in system["generator"], so it can be changed by the same kind of edit:
  diagnose     how much the report says: scores | signals | signals_and_probes
  explore      free | balanced (least tried category) | by_outcome (categories that worked before are offered more often)
  candidates   drafts per proposal; the most frequent one is submitted
  history      how many earlier attempts and their results are shown
  temperature  randomness of the drafts
  notes        advice it wrote to itself"""
import json
import random
import re
import statistics as st
from collections import Counter

from .checker import first_slip

SOLVER = ("weights", "memory", "execution", "learning")
MENU = {
    "weights.lr": (1e-4, 3e-4, 1e-3, 2e-3, 5e-3), "weights.warmup": (1, 4, 12), "weights.decay": ("none", "linear", "cosine"), "weights.optimizer": ("adam", "sgd"),
    "weights.b1": (0.0, 0.5, 0.9), "weights.clip": (0.1, 1.0, 100.0), "weights.rank": (2, 4, 8), "weights.keep_optimizer": (False, True),
    "memory.replay": (0.0, 0.25, 0.5, 0.75), "memory.per_concept": (0, 16, 64), "memory.replay_rule": ("uniform", "by_concept", "hardest"),
    "memory.select": ("random", "hardest", "least_used"), "memory.retrieve": (0, 2, 4, 8), "memory.retrieve_rule": ("similar", "random"),
    "execution.check": ("none", "arithmetic"), "execution.max_tokens": (64, 128, 224, 320), "execution.samples": (1, 3, 5), "execution.retries": (0, 1, 3),
    "learning.loss": ("uniform", "high_loss"), "learning.replay_weight": (0.5, 1.0, 2.0), "learning.batch": (2, 4, 8), "learning.order": ("arrival", "short_first"),
}
SELF_MENU = {"generator.diagnose": ("scores", "signals", "signals_and_probes"), "generator.explore": ("free", "balanced", "by_outcome"), "generator.candidates": (1, 3, 5),
             "generator.history": (0, 4, 12), "generator.temperature": (0.3, 0.7, 1.0)}
PILOT_MENU = {**MENU, "learning.harder": (0.0, 0.25, 0.5), "learning.harder_when": ("spread", "late")}  # needs Evaluator(pilot=True)
MEANING = {
    "weights.lr": "learning rate", "weights.warmup": "updates until the full learning rate is reached", "weights.decay": "how the learning rate falls afterwards", "weights.optimizer": "optimizer",
    "weights.b1": "momentum", "weights.clip": "largest gradient norm", "weights.rank": "size of the trainable adapter", "weights.keep_optimizer": "keep optimizer state between concepts",
    "memory.replay": "share of each batch taken from examples of earlier concepts", "memory.per_concept": "examples of each finished concept that are kept",
    "memory.replay_rule": "which kept examples are replayed", "memory.select": "which current examples are trained on again",
    "memory.retrieve": "worked examples shown in the prompt when answering", "memory.retrieve_rule": "which examples are shown",
    "execution.check": "correct false arithmetic while answering", "execution.max_tokens": "longest allowed answer", "execution.samples": "answers drawn per problem, majority wins",
    "execution.retries": "new attempts when an answer looks broken", "learning.loss": "weight of hard examples in the loss", "learning.replay_weight": "weight of replayed examples in the loss",
    "learning.batch": "examples per update", "learning.order": "order in which new examples are trained on",
    "learning.harder": "share of new worked examples that are longer than usual", "learning.harder_when": "when the longer examples arrive",
    "generator.diagnose": "how much detail the report gives", "generator.explore": "how the category of the next change is chosen", "generator.candidates": "drafts per proposal, most frequent wins",
    "generator.history": "earlier attempts shown", "generator.temperature": "randomness of drafts",
}
assert set(MEANING) == set(PILOT_MENU) | set(SELF_MENU)


def get(system, path):
    f, k = path.split(".")
    return system[f][k]


def options(system, menu=MENU):
    """Every legal change from this system: (path, value)."""
    return [(p, v) for p, vs in menu.items() for v in vs if v != get(system, p)]


# ------------------------------------------------------------------ diagnosis
def summary(runs):
    return {k: st.mean(r["scores"][k] for r in runs) for k in runs[0]["scores"]}


def signals(runs):
    """Facts the system can observe about its own run. Nothing here is computed from a hidden rule."""
    C = [c for r in runs for c in r["concepts"]]
    outs = [o for c in C for o in c["outputs"]]
    code = [c["kind"] == "kit" for c in C for _ in c["outputs"]]
    ans, val = [[float(g[k]) for c in C for g in c["after"]] for k in ("answer", "valid")]
    end = [c for c in C if c["end"]]
    n = lambda c: len(c["end"])
    loss = [l for r in runs for l in r["losses"]]
    return {
        "loss at the start of a concept": st.mean(l[0] for l in loss), "loss at the end of a concept": st.mean(st.mean(l[-4:]) for l in loss),
        "answers cut off before the end": st.mean(float("Answer:" not in o and not k) for o, k in zip(outs, code)),
        "answers containing false arithmetic": st.mean(float(first_slip(o) is not None) for o in outs),
        "right answers with wrong working": sum(a and not v for a, v in zip(ans, val)) / max(1, sum(ans)),
        "concepts that did not improve or got worse": st.mean(float(c["performance"] <= 0) for r in runs for c in r["by_concept"]),
        "earlier concepts, right when just learned": st.mean(st.mean(float(g["valid"]) for g in c["after"][:n(c)]) for c in end) if end else 0.0,
        "earlier concepts, right at the end": st.mean(st.mean(float(g["valid"]) for g in c["end"]) for c in end) if end else 0.0,
    }


NAMES = {"learning": "new problems solved after training", "performance": "the same with the full answering procedure", "process": "correct steps before the first error",
         "transfer": "longer or unfamiliar problems solved", "retention": "problems of earlier concepts still solved at the end"}


def report(runs, detail, probes=None):
    s = summary(runs)
    lines = [f"- {NAMES[k]}: {100 * v:.0f}%" for k, v in s.items()]
    if detail != "scores":
        lines += [f"- {k}: {v:.3f}" if k.startswith("loss") else f"- {k}: {100 * v:.0f}%" for k, v in signals(runs).items()]
    if detail == "signals_and_probes" and probes:
        lines += [f"- test: with {k}, problems solved change by {100 * v:+.0f} points" for k, v in probes.items()]
    return "\n".join(lines)


# ------------------------------------------------------------------ proposing
def show(v):
    return json.dumps(v) if not isinstance(v, float) else f"{v:g}"


def pick_category(cfg, log, cats, rng):
    """-> the category to propose from, or None if the model may choose."""
    if cfg["explore"] == "free" or not cats:
        return None
    tried = Counter(x["path"].split(".")[0] for x in log if x.get("path"))
    if cfg["explore"] == "balanced":
        return min(cats, key=lambda c: (tried[c], rng.random()))
    good = Counter(x["path"].split(".")[0] for x in log if x.get("path") and x["change"] > 0)
    return max(cats, key=lambda c: rng.betavariate(1 + good[c], 1 + tried[c] - good[c]))


def prompt(system, text, log, cat, menu, rng=None):
    """rng: the settings are listed in random order, so that a preference for the first one cannot pass for a diagnosis."""
    cfg, tried = system["generator"], {(x["path"], json.dumps(x["value"])) for x in log if x.get("path") and x.get("base") == "same"}
    L = ["A small language model learns a series of new concepts from worked examples. Your job is to improve HOW it learns.", "", "Report on the current system:", text, "",
         "Settings you may change (current value; other options):"]
    listed = list(menu.items())
    if rng:
        rng.shuffle(listed)
    for p, vs in listed:
        if cat and not p.startswith(cat + "."):
            continue
        o = [v for v in vs if v != get(system, p) and (p, json.dumps(v)) not in tried]
        if o:
            L.append(f"- {p}: {MEANING[p]} (now {show(get(system, p))}; options: {', '.join(map(show, o))})")
    if cfg["history"] and log:
        L += ["", "Earlier changes and their effect on the overall score:"]
        L += [f"- {x['path']} = {show(x['value'])}: {100 * x['change']:+.1f} points" for x in log[-cfg["history"]:] if x.get("path")]
    if cfg["notes"]:
        L += ["", f"Advice from your earlier experience: {cfg['notes']}"]
    L += ["", "Find the most important weakness in the report, then choose the ONE change most likely to fix it.",
          'Reply with one line of JSON only, for example: {"weakness": "...", "setting": "category.name", "value": ...}']
    return "\n".join(L)


def parse(text, system, menu):
    """-> (path, value, weakness) or None. Only an exact menu option counts."""
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            d = json.loads(m[0])
        except ValueError:
            continue
        p, v = d.get("setting"), d.get("value")
        if p not in menu or v == get(system, p):
            continue
        for o in menu[p]:
            if v == o and isinstance(v, bool) == isinstance(o, bool) or (isinstance(v, str) and v.strip('"').lower() == str(o).lower()):
                return p, o, str(d.get("weakness", ""))[:200]
    return None


class ModelGenerator:
    """Proposals from a language model. llm(prompts, temperature, seed) -> texts."""

    def __init__(self, llm, menu=MENU):
        self.llm, self.menu = llm, menu

    def propose(self, system, runs, log, seed, probes=None):
        cfg, rng = system["generator"], random.Random(f"propose/{seed}")
        cat = pick_category(cfg, log, sorted({p.split(".")[0] for p in self.menu}), rng)
        q = prompt(system, report(runs, cfg["diagnose"], probes), log, cat, self.menu, rng)
        texts = self.llm([q] * cfg["candidates"], cfg["temperature"], seed)
        menu = {p: v for p, v in self.menu.items() if not cat or p.startswith(cat + ".")}
        got = [x for x in (parse(t, system, menu) for t in texts) if x]
        r = {"category_offered": cat, "prompt": q, "replies": texts, "valid_drafts": len(got)}
        if got:
            top = Counter((p, json.dumps(v)) for p, v, _ in got).most_common(1)[0][0]
            p, v, why = next(x for x in got if (x[0], json.dumps(x[1])) == top)
            r.update(path=p, value=v, weakness=why)
        return r


class RandomGenerator:
    """Control: any legal change, every setting equally likely."""

    def __init__(self, menu=MENU):
        self.menu = menu

    def propose(self, system, runs, log, seed, probes=None):
        rng = random.Random(f"random/{seed}")
        p = rng.choice(sorted({p for p, _ in options(system, self.menu)}))
        return {"path": p, "value": rng.choice([v for q, v in options(system, self.menu) if q == p]), "weakness": "", "valid_drafts": 1}
