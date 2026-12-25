"""Phase 9 Branch A report: applies research/rsi_phase9_plan.md (committed before training) unchanged.
Arms: LG (learned gate), CG (conventional evidence-based gate), U (matched ungated Q7), O (U with the bank reset at every TRUE family
start: oracle boundary reset), OFF (U with no bank), P7 (the Phase 7 Q7, reference), AGOP / fresh GP / oracle-subspace GP references.
Streams: variable family lengths (var10), unannounced, held-out classes; training classes as targets for switch recovery and forgetting.
Each seed judged separately; a criterion holds only if it holds on all three seeds.
Usage: .venv/bin/python p9_report.py -> results/rsi/p9/report.txt, report.json
"""
import json
import os

import torch

import p6_report as P6
import p6_tasks as W

R9 = os.path.normpath(os.path.join(P6.R6, "../p9"))
CLS, TC = W.HELD, W.TRAIN
SEEDS = (0, 1, 2)
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
f3, boot, ratio = P6.f3, P6.boot, P6.boot_ratio
e13 = lambda e: e[:, 1:4].mean(1)
e110 = lambda e: e[:, 1:11].mean(1)
P = lambda b: "PASS" if b else "fail"


def X(r, c, h="same48", n=0, met=e13, cls=CLS):
    return torch.stack([met(r[f"p9:{k}/{c}/{h}/n{n}"]) for k in cls])


def refs(ref, key, met=e13, cls=CLS):
    return torch.stack([met(ref[f"{k}/{key}"]) for k in cls])


def load(name, s, sub="eval"):
    p = f"{R9}/{sub}/{name}_{s}.pt"
    return P6.load(p) if os.path.exists(p) else None


def assess(s, ref, out):
    g = torch.Generator().manual_seed(9900 + s)
    lg, cg, u, p7 = load("LG", s), load("CG", s), load("U", s), load("P7", s)
    say(f"\n################################ SEED {s}")
    if lg is None or u is None:
        say("   missing LG or U: not assessed"); return None
    o = {}
    # ---------------- G1 / G2
    for name, other, oc in (("G1", u, "auto"), ("G2", cg, "auto")):
        if other is None:
            o[name] = False; say(f"  {name}: comparator missing -> fail"); continue
        t110 = boot(X(lg, "auto", met=e110) - X(other, oc, met=e110), g)
        t13 = boot(X(lg, "auto") - X(other, oc), g)
        o[name] = bool(t110[0] <= -0.02 and t110[2] < 0 and t13[2] < 0)
        say(f"  {name} LG - {'U' if name == 'G1' else 'CG'} at first contact: examples 1-10 {f3(t110)} | examples 1-3 {f3(t13)}  -> {P(o[name])}")
    # ---------------- G3 within-family learning
    rows, okg3 = [], True
    for n in (4, 12):
        tu = boot(X(lg, "auto", n=n) - X(u, "auto", n=n), g)
        to = boot(X(lg, "auto", n=n) - X(u, "off", n=n), g)
        okc = bool(tu[2] < 0.02 and to[0] <= -0.05 and to[2] < 0)
        okg3 &= okc
        rows.append(f"n_t={n}: LG - U {f3(tu)} | LG - U(off) {f3(to)} [{P(okc)}]")
    o["G3"] = okg3
    say(f"  G3 within-family learning preserved: " + " ; ".join(rows) + f"  -> {P(okg3)}")
    # ---------------- G4 approach to the oracle boundary reset
    du = X(u, "auto", met=e110) - X(u, "oracle", met=e110)
    tint = boot(du, g)
    if tint[0] >= 0.02 and tint[1] > 0:
        ph = ratio(X(u, "auto", met=e110) - X(lg, "auto", met=e110), du, g)
        o["G4"] = bool(ph[0] >= 0.5 and ph[1] > 0)
        say(f"  G4 interference in U (U - oracle reset) {f3(tint)} | fraction removed by LG {f3(ph)}  -> {P(o['G4'])}")
    else:
        o["G4"] = False
        say(f"  G4 interference in U (U - oracle reset) {f3(tint)}: below +0.02 or not excluding 0 -> no interference to remove -> fail")
    # ---------------- G5 causal
    t5 = boot(X(lg, "clamp+0", met=e110) - X(lg, "auto", met=e110), g)
    t5b = boot(X(lg, "clamp+0") - X(lg, "auto"), g)
    o["G5"] = bool(t5[0] >= 0.02 and t5[1] > 0)
    say(f"  G5 gate clamped to 0 for the whole lifetime minus free gate: examples 1-10 {f3(t5)} | examples 1-3 {f3(t5b)}  -> {P(o['G5'])}")
    o["works"] = all(o[k] for k in ("G1", "G2", "G3", "G4", "G5"))
    # ---------------- reported (no rule)
    say("  [no rule] first contact with an unseen family (n_t = 0), absolute error examples 1-3 / 1-10, no history | same-world 48 | different-world 48:")
    arms = [("LG auto", lg, "auto"), ("CG auto", cg, "auto"), ("U auto", u, "auto"), ("U oracle reset", u, "oracle"), ("U off", u, "off"),
            ("LG oracle reset", lg, "oracle"), ("LG off", lg, "off"), ("P7 Q7 auto", p7, "auto")]
    for nm, r, c in arms:
        if r is not None:
            say(f"     {nm:16s} " + " | ".join(f"{X(r, c, h).mean():.3f} / {X(r, c, h, met=e110).mean():.3f}" for h in ("P0", "same48", "diff48")))
    for nm, key in (("AGOP", "agop/same/P48/n0"), ("AGOP diff", "agop/diff/P48/n0"), ("AGOP none", "agop/same/P0/n0"), ("fresh GP", "fresh"), ("oracle GP", "oracle")):
        say(f"     {nm:16s} {refs(ref, key).mean():.3f} / {refs(ref, key, e110).mean():.3f}")
    ag13, ag110 = refs(ref, "agop/same/P48/n0"), refs(ref, "agop/same/P48/n0", e110)
    for nm, r, c in arms[:3]:
        if r is not None:
            say(f"     {nm} minus AGOP (same history): examples 1-3 {f3(boot(X(r, c) - ag13, g))} | 1-10 {f3(boot(X(r, c, met=e110) - ag110, g))}"
                f" | Delta (same48 - none) 1-3 {f3(boot(X(r, c) - X(r, c, 'P0'), g))}")
    say("  [no rule] within the family, examples 1-3 at n_t = 4 / 12 (same-world history):")
    for nm, r, c in arms:
        if r is not None:
            say(f"     {nm:16s} {X(r, c, n=4).mean():.3f} / {X(r, c, n=12).mean():.3f}")
    say(f"     AGOP             {refs(ref, 'agop/same/P48/n4').mean():.3f} / {refs(ref, 'agop/same/P48/n12').mean():.3f}")
    for nm, r in (("LG", lg), ("CG", cg)):
        if r is not None and f"p9:quad/clamp+8/same48/n0" in r:
            say(f"  [no rule] {nm} interventions (whole lifetime), first contact examples 1-3 / 1-10: " + " | ".join(
                f"{c} {X(r, c).mean():.3f} / {X(r, c, met=e110).mean():.3f}" for c in ("auto", "clamp+0", "clamp+8", "clamp-8"))
                + " (clamp +8 = always fresh, -8 = always bank)")
    for nm, r in (("LG", lg), ("CG", cg)):
        if r is not None and "gate:quad/auto/same48/n0" in r:
            tr = lambda h: torch.cat([r[f"gate:{k}/auto/{h}/n0"] for k in CLS]).mean(0)
            say(f"  [no rule] {nm} fresh-path weight before the probe's prediction after k = 0..10 examples, same-world history: "
                + " ".join(f"{x:.2f}" for x in tr("same48").tolist()) + " | no history: " + " ".join(f"{x:.2f}" for x in tr("P0").tolist()))
    # ---------------- switches between KNOWN families (training classes as targets): recovery and unnecessary forgetting
    T = {nm: load(nm, s, "train_classes") for nm in ("LG", "CG", "U")}
    if all(v is not None for v in T.values()):
        say("  [no rule] training classes as targets (a switch to a family of a known kind), examples 1-3:")
        lk = torch.stack([T["U"][f"lastkind:{k}"] for k in TC])                           # [5, N]
        rel = lk == torch.arange(len(TC))[:, None]
        for nm, c in (("LG", "auto"), ("CG", "auto"), ("U", "auto"), ("U", "oracle"), ("U", "off")):
            r = T[nm]
            x0 = X(r, c, n=0, cls=TC)
            say(f"     {nm} {c:6s} first task after the switch: related (same kind as the last history family) {x0[rel].mean():.3f} (n = {int(rel.sum())})"
                f" | different kind {x0[~rel].mean():.3f} | within family n_t = 4 {X(r, c, n=4, cls=TC).mean():.3f}, n_t = 12 {X(r, c, n=12, cls=TC).mean():.3f}")
        tl = boot(X(T["LG"], "auto", n=0, cls=TC) - X(T["U"], "auto", n=0, cls=TC), g)
        say(f"     LG - U first task after the switch {f3(tl)} | n_t = 4 {f3(boot(X(T['LG'], 'auto', n=4, cls=TC) - X(T['U'], 'auto', n=4, cls=TC), g))}"
            f" | n_t = 12 {f3(boot(X(T['LG'], 'auto', n=12, cls=TC) - X(T['U'], 'auto', n=12, cls=TC), g))}")
    out[f"seed{s}"] = o
    return o


def main():
    ref = P6.load(f"{R9}/refs.pt")
    out = {}
    say("PHASE 9 BRANCH A (rules: research/rsi_phase9_plan.md, committed before training).")
    say("First task of an unseen family after a 48-task same-world history with variable family lengths, UNANNOUNCED (no arm ever saw a mark).")
    S = {s: assess(s, ref, out) for s in SEEDS}
    say("\n################################ CRITERIA (each must hold on all three seeds)")
    V = {}
    for k in ("G1", "G2", "G3", "G4", "G5"):
        V[k] = all(S[s] is not None and S[s][k] for s in SEEDS)
        say(f"  {k}: {P(V[k])}  (per seed: {' / '.join(P(S[s][k]) if S[s] else '-' for s in SEEDS)})")
    works = all(V.values())
    if works:
        v = "THE AUTONOMOUS GATE WORKS: it beats the matched ungated model and the conventional evidence-based gate, preserves within-family learning, removes at least half of the cross-family interference that an oracle boundary reset removes, and its decisions cause the gain."
    elif V["G1"] and V["G5"]:
        v = "PARTIAL: the learned gate beats the ungated model and causes its gain, but fails " + ", ".join(k for k in ("G2", "G3", "G4") if not V[k]) + "."
    else:
        v = "DOES NOT WORK as pre-registered: " + ", ".join(k for k in V if not V[k]) + " fail."
    out["verdict"], out["criteria"] = v, V
    say(f"\n== VERDICT: {v}")
    cost = {}
    for nm in ("U", "LG", "CG"):
        for s in SEEDS:
            p = f"{R9}/train/{nm}_{s}/done.json"
            if os.path.exists(p):
                d = json.load(open(p))
                cost.setdefault(nm, []).append((d["cpu_seconds"] / 3600, d["params"], d.get("max_rss_mb", 0), d["val"][-1][1]))
    say("\n== compute and memory (per training: CPU-hours, parameters, peak RSS MB, final validation loss)")
    for nm, v_ in cost.items():
        say(f"  {nm}: " + " | ".join(f"{c:.2f} h, {p} params, {m:.0f} MB, val {vl:.4f}" for c, p, m, vl in v_))
    open(f"{R9}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{R9}/report.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
