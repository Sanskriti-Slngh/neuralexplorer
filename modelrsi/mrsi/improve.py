"""The autonomous loop: diagnose, propose, test, select. And the same loop one level up, applied to the generator itself.

  improve   changes a learner with a given generator
  imp_at_k  how good is a generator? Gain of the best of k proposals from fixed weak learners (as in HyperAgents)
  evolve    changes the generator; a change is kept only if imp_at_k rises on practice learners

None of this can certify anything. The verifier (mrsi/verify) judges the end results on its own concepts."""
import copy
import statistics as st

from .generator import MEANING, SELF_MENU, get, show

OUTCOMES = ("performance", "transfer", "retention")  # learning and process are diagnostics; these three are what a user would notice


def utility(scores):
    return st.mean(scores[k] for k in OUTCOMES)


def changed(system, path, value):
    s = copy.deepcopy(system)
    f, k = path.split(".")
    s[f][k] = value
    return s


def improve(system, gen, run, units, rounds, seed, threshold=0.02, on_round=None):
    """run(system, unit) -> full record of a diagnosis stream. A change is kept if it raises mean utility by more than `threshold`.
    -> final system and a log of every round."""
    log, runs = [], [run(system, u) for u in units]
    for r in range(rounds):
        x = gen.propose(system, runs, log, f"{seed}/{r}")
        e = {"round": r, "path": x.get("path"), "value": x.get("value"), "weakness": x.get("weakness"), "category_offered": x.get("category_offered"), "replies": x.get("replies"),
             "utility_before": st.mean(utility(a["scores"]) for a in runs), "base": "same", "kept": False}
        if e["path"]:
            new = changed(system, e["path"], e["value"])
            got = [run(new, u) for u in units]
            d = [utility(b["scores"]) - utility(a["scores"]) for a, b in zip(runs, got)]
            e.update(change=st.mean(d), changes=d, by_measure={k: st.mean(b["scores"][k] - a["scores"][k] for a, b in zip(runs, got)) for k in got[0]["scores"]})
            if e["change"] > threshold:
                system, runs, e["kept"] = new, got, True
                for y in log:
                    y["base"] = "old"
        log.append(e)
        if on_round:
            on_round(e)
    return system, log


def imp_at_k(gen, cfg, learners, run, units, k, seeds):
    """Mean over learners and seeds of the best gain among k proposals from the fixed starting learner. The best is chosen on all units but one and
    valued on the one left out, so luck in choosing is not counted as skill. -> [one value per learner and seed]"""
    out = []
    for name, weak in learners.items():
        base = {**copy.deepcopy(weak), "generator": cfg}
        runs = [run(weak, u) for u in units]
        for s in seeds:
            log, gains = [], []
            for i in range(k):
                x = gen.propose(base, runs, log, f"imp/{name}/{s}/{i}")
                if not x.get("path"):
                    log.append({"path": None})
                    continue
                got = [run(changed(weak, x["path"], x["value"]), u) for u in units]
                g = [utility(b["scores"]) - utility(a["scores"]) for a, b in zip(runs, got)]
                gains.append(g)
                log.append({"path": x["path"], "value": x["value"], "change": st.mean(g), "base": "same"})
            vals = []
            for u in range(len(units)):
                rest = lambda g: st.mean(g[:u] + g[u + 1:]) if len(g) > 1 else g[0]
                best = max(gains, key=rest, default=None)
                vals.append(best[u] if best and rest(best) > 0 else 0.0)  # nothing helped: keep the learner as it is
            out.append(st.mean(vals))
    return out


def self_report(log):
    """What the generator is told about its own work."""
    used = [x for x in log if x.get("path")]
    cats = sorted({x["path"].split(".")[0] for x in used})
    L = [f"- proposals that could be used: {100 * len(used) / max(1, len(log)):.0f}%", f"- proposals that helped: {100 * sum(x['change'] > 0 for x in used) / max(1, len(used)):.0f}%",
         f"- categories tried: {', '.join(cats) or 'none'}"]
    return "\n".join(L + [f"- {x['path']} = {x['value']}: {100 * x['change']:+.1f} points" for x in used[-8:]])


def evolve(cfg, propose_self, score, generations, seed, margin=0.0):
    """propose_self(cfg, log, seed) -> {"path", "value"} or {}. score(cfg) -> list of imp@k values, paired across configurations.
    -> [{"cfg", "imp"} per generation, starting with the original], log"""
    now, log = score(cfg), []
    line = [{"cfg": copy.deepcopy(cfg), "imp": st.mean(now)}]
    for g in range(generations):
        x = propose_self(cfg, log, f"{seed}/{g}")
        e = {"generation": g, "path": x.get("path"), "value": x.get("value"), "kept": False, "replies": x.get("replies"), "base": "same"}
        if e["path"]:
            new = {**cfg, e["path"].split(".")[1]: e["value"]}
            got = score(new)
            e.update(change=st.mean(b - a for a, b in zip(now, got)), imp=st.mean(got))
            if e["change"] > margin:
                cfg, now, e["kept"] = new, got, True
                for y in log:
                    y["base"] = "old"
        log.append(e)
        line.append({"cfg": copy.deepcopy(cfg), "imp": st.mean(now)})
    return line, log


def self_prompt(cfg, text, log):
    """The generator, asked to change itself. Same format as any other proposal."""
    s = {"generator": cfg}
    tried = {(x["path"], x["value"]) for x in log if x.get("path") and x["base"] == "same"}
    L = ["You propose changes that improve how a small language model learns. Now improve HOW YOU PROPOSE.", "", "Report on your recent proposals:", text, "", "Your own settings (current value; other options):"]
    for p, vs in SELF_MENU.items():
        o = [v for v in vs if v != get(s, p) and (p, v) not in tried]
        if o:
            L.append(f"- {p}: {MEANING[p]} (now {show(get(s, p))}; options: {', '.join(map(show, o))})")
    past = [x for x in log if x.get("path")]
    if past:
        L += ["", "Earlier changes to yourself and their effect on the gain of your best proposal:"] + [f"- {x['path']} = {show(x['value'])}: {100 * x['change']:+.2f} points" for x in past[-8:]]
    return "\n".join(L + ["", "Choose the ONE change most likely to make your proposals better.",
                          'Reply with one line of JSON only, for example: {"weakness": "...", "setting": "generator.name", "value": ...}'])

