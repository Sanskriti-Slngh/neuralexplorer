"""Phase 5 controls report: decision rules of research/rsi_phase5_controls_plan.md (fixed before the runs).
Usage: .venv/bin/python p5_controls_report.py [SEEDS]   e.g. "0" (default) or "0,1,2"  -> results/rsi/p5/controls_report.txt, controls.json

Primary metric: paired absolute early error (after 1-3 probe examples, / D), relu/sine/relu-wide/sine-two, n = 25, 50, 100,
mean of 4 kinds x 3 points, 95% interval from 1,000 bootstrap resamples of streams (identical streams for every arm).
"""
import json
import os
import sys

import torch

from p5_report import P4, POINTS, R5, early, load, settled

KS = ("relu", "sine", "relu-wide", "sine-two")
LATE = [POINTS.index(n) for n in (25, 50, 100)]
EARLYN = [POINTS.index(n) for n in (4, 8, 12)]
NB = 1000
L = []


def say(*a):
    L.append(" ".join(str(x) for x in a))


def arms(seed):
    """name -> (training dir, eval file)."""
    if seed == 0:
        return {"S": (f"{P4}/diag5k/main_p4-bankAI_0", f"{R5}/eval/p4-bankAI-0_5k.pt"),
                "L": (f"{R5}/pilot/L_0", f"{R5}/eval/pilot-L-0.pt"),
                "Lc": (f"{R5}/pilot/Lc_0", f"{R5}/eval/pilot-Lc-0.pt"),
                "Llate": (f"{R5}/pilot/Llate_0", f"{R5}/eval/pilot-Llate-0.pt"),
                "Ltrunc": (f"{R5}/pilot/Ltrunc_0", f"{R5}/eval/pilot-Ltrunc-0.pt"),
                "omS": (f"{P4}/diag5k/main_p4-omAI_0", f"{R5}/eval/p4-omAI-0_5k.pt"),
                "omL": (f"{R5}/pilot/omL_0", f"{R5}/eval/pilot-omL-0.pt"),
                "fixS": (f"{R5}/pilot/fixS_0", f"{R5}/eval/pilot-fixS-0.pt"),
                "fixL": (f"{R5}/pilot/fixL_0", f"{R5}/eval/pilot-fixL-0.pt")}
    return {a: (f"{R5}/rep/{a}_{seed}", f"{R5}/eval/rep-{a}-{seed}.pt") for a in ("S", "L", "omS", "omL", "fixS", "fixL")}


def per_stream(e, k, idx):
    return early(e[f"within:{k}"]["err"])[:, idx].mean(1)  # [N]


def diff(eA, eB, g, idx=LATE):
    """Paired difference A - B: (4-kind mean, lo, hi, per-kind list)."""
    dk = torch.stack([per_stream(eA, k, idx) - per_stream(eB, k, idx) for k in KS])  # [4, N]
    n = dk.shape[1]
    bs = torch.stack([dk[:, i].mean(1).mean() for i in torch.randint(n, (NB, n), generator=g)])
    return dk.mean().item(), bs.quantile(0.025).item(), bs.quantile(0.975).item(), dk.mean(1).tolist()


def fmt(d):
    return f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] per kind " + " ".join(f"{k} {v:+.3f}" for k, v in zip(KS, d[3]))


def rel_gain(e):
    G = torch.stack([(lambda m: 100 * (m[0] - m) / m[0])(early(e[f"within:{k}"]["err"]).mean(0)) for k in KS]).mean(0)
    return G


def main():
    seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "0").split(",")]
    out = {}
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        A = arms(seed)
        E = {a: load(e) for a, (_, e) in A.items()}
        say(f"\n######## seed {seed} (single seed: exploratory)")
        say("== compute and observation budget")
        for a, (d, _) in A.items():
            p = f"{d}/done.json"
            if not os.path.exists(p):
                say(f"   {a:7s} not trained")
                continue
            j = json.load(open(p))
            say(f"   {a:7s} cpu h {j['cpu_seconds'] / 3600:.2f} | steps {j['steps']} | examples {j.get('examples_seen', 96 * 60 * j['steps']):,} | "
                f"streams/step {j.get('streams_per_step', 96)} | objective {j.get('objective', 'full')} | final val (Phase 4 60-ex) {j['val'][-1][1]}"
                + ("" if E[a] is not None else " | NOT EVALUATED"))
        say("== absolute early error, mean of 4 kinds, by n " + str(POINTS) + "  | relative gain % (secondary)")
        for a, e in E.items():
            if e is None:
                continue
            ea = torch.stack([early(e[f"within:{k}"]["err"]).mean(0) for k in KS]).mean(0)
            say(f"   {a:7s} {[round(v, 3) for v in ea.tolist()]} | gain% {[round(v, 1) for v in rel_gain(e).tolist()]}")
        say("== primary: paired early-error differences A - B (negative = A better), n = 25, 50, 100")
        res = {}
        for a, b in (("L", "S"), ("L", "omL"), ("L", "fixL"), ("L", "Ltrunc"), ("omL", "omS"), ("fixL", "fixS"), ("S", "omS"), ("S", "fixS"),
                     ("fixL", "omL"), ("L", "Lc"), ("Lc", "S")):
            if E.get(a) is None or E.get(b) is None:
                continue
            d = diff(E[a], E[b], g)
            de = diff(E[a], E[b], g, EARLYN)
            res[f"{a}-{b}"] = dict(late=d[:3], late_kinds=d[3], early=de[:3])
            say(f"   {a:6s} - {b:6s} late {fmt(d)}")
            say(f"   {'':15s} n=4-12 {de[0]:+.4f} [{de[1]:+.4f}, {de[2]:+.4f}]")
        say("== decision rules (fixed before the runs)")
        for X in ("omL", "fixL"):
            r = res.get(f"L-{X}")
            if r is None:
                say(f"   rule 1 vs {X}: not available")
                continue
            ok = r["late"][0] <= -0.02 and r["late"][2] < 0 and sum(v < 0 for v in r["late_kinds"]) >= 3
            res[f"rule1_{X}"] = ok
            say(f"   rule 1, meaningful bank advantage over {X}: {'YES' if ok else 'no'} (diff {r['late'][0]:+.4f}, upper {r['late'][2]:+.4f}, "
                f"kinds lower {sum(v < 0 for v in r['late_kinds'])}/4)")
        r = res.get("L-Ltrunc")
        if r:
            d, lo, hi = r["late"]
            v = ("long-range credit assignment contributes" if d <= -0.02 and hi < 0 else
                 "data/state distribution explains the effect" if abs(d) < 0.01 else "inconclusive")
            res["rule3"] = v
            say(f"   rule 3, L vs Ltrunc: {v} (diff {d:+.4f} [{lo:+.4f}, {hi:+.4f}])")
        if seed == 0:
            drift_section(E, g, res)
        out[seed] = res
    if len(seeds) > 1:
        say("\n######## replication (rule 2: seeds 1 and 2 each same sign and point estimate <= -0.01)")
        say("   pre-registered (rule 1 held for omL at seed 0): L-omL; L-S is the reference gap the drift and lifetime claims rest on.")
        say("   ADDITIONAL comparisons (fixed-feature arms added by approval 2026-12-23; they do not change any original criterion):")
        say("   L-fixL, fixL-fixS, fixL-omL, S-fixS.  Rule 1 at seed 0 was NOT met for fixL; that outcome stands.")
        for key, tag in (("L-omL", "pre-registered"), ("L-S", "pre-registered"), ("L-fixL", "additional"), ("fixL-fixS", "additional"),
                         ("fixL-omL", "additional"), ("S-fixS", "additional"), ("omL-omS", "seed 0 only")):
            vals = [out[s].get(key, {}).get("late", [None])[0] for s in seeds]
            if any(v is None for v in vals[1:]):
                say(f"   {key:10s} [{tag}] per seed {[None if v is None else round(v, 4) for v in vals]} -> not run on every seed")
                continue
            rep = all(v <= -0.01 for v in vals[1:])
            say(f"   {key:10s} [{tag}] per seed {[round(v, 4) for v in vals]} -> {'replicated' if rep else 'not replicated'}")
        say("   rule 1 per seed (L vs omL / L vs fixL; fixL shown for information only):")
        for s in seeds:
            say(f"      seed {s}: omL {out[s].get('rule1_omL')}, fixL {out[s].get('rule1_fixL')}")
    open(f"{R5}/controls_report.txt", "w").write("\n".join(L) + "\n")
    json.dump({str(k): v for k, v in out.items()}, open(f"{R5}/controls.json", "w"), indent=1)
    print("\n".join(L))


def drift_section(E, g, res):
    say("== rule 4: is the smaller adapter drift responsible? (evaluation-time write scaling of trained S and L)")
    S, Lm = E["S"], E["L"]
    G = diff(S, Lm, g)[0]
    say(f"   reference gap G = e(S) - e(L) = {G:+.4f}")
    V = {}
    for name in ("S.w0.33", "S.w0.5", "S.w0", "S.w0.33at25", "L.w3", "L.w0.33", "L.w0", "L.w3at25"):
        e = load(f"{R5}/drift/{name}.pt")
        if e is None:
            say(f"   {name:12s} missing")
            continue
        base = S if name.startswith("S") else Lm
        d = diff(e, base, g)
        dr = torch.stack([e[f"write:{k}"]["drift"] for k in KS]).mean(0)
        db = torch.stack([base[f"write:{k}"]["drift"] for k in KS]).mean(0)
        V[name] = d[0]
        say(f"   {name:12s} minus its unmodified model: {fmt(d)} | share of G {100 * -d[0] / G if name[0] == 'S' else 100 * d[0] / G:+.0f}% "
            f"| drift at task 25/50/100: {dr[24]:.3f}/{dr[49]:.3f}/{dr[98]:.3f} (unmodified {db[24]:.3f}/{db[49]:.3f}/{db[98]:.3f})")
        de = diff(e, base, g, EARLYN)
        say(f"   {'':12s} n=4-12 change {de[0]:+.4f} [{de[1]:+.4f}, {de[2]:+.4f}]")
    if "S.w0.33" in V and "L.w3" in V:
        a = -V["S.w0.33"] >= 0.5 * G
        b = V["L.w3"] >= 0.5 * G
        v = ("drift causally explains a substantial part of the gap" if a and b else "partial" if a or b
             else "correlated, not causal at evaluation time")
        res["rule4"] = dict(a=a, b=b, verdict=v, S_w033=V["S.w0.33"], L_w3=V["L.w3"], G=G)
        say(f"   (a) S at c=1/3 recovers >= 50% of G: {a}; (b) L at c=3 loses >= 50% of G: {b} -> {v}")


if __name__ == "__main__":
    main()
