"""Phase 10 report: applies research/rsi_phase10_plan.md (pre-registered) mechanically.
Usage: .venv/bin/python p10_report.py  -> results/rsi/p10/report.txt, decisions.json
"""
import json
import os

import torch

import p10_geom as G
import p10_worlds as WS

R10 = G.R10
NB = 2000
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
m110 = lambda e: e[:, 1:11].mean(1)
m13 = lambda e: e[:, 1:4].mean(1)
SEEDS = (0, 1, 2)


def cboot(ds, scheds, g, naive=False):
    """ds, scheds: per class [N] tensors. Mean over classes of class means; cluster bootstrap over schedules within class."""
    point = torch.stack([d.mean() for d in ds]).mean().item()
    stats = []
    for d, sc in zip(ds, scheds):
        if naive:
            idx = torch.randint(len(d), (NB, len(d)), generator=g)
            stats.append(d[idx].mean(1))
            continue
        S = int(sc.max()) + 1
        cs = torch.zeros(S).index_add_(0, sc, d)
        cn = torch.zeros(S).index_add_(0, sc, torch.ones_like(d))
        idx = torch.randint(S, (NB, S), generator=g)
        stats.append(cs[idx].sum(1) / cn[idx].sum(1))
    bs = torch.stack(stats).mean(0)
    return point, bs.quantile(0.025).item(), bs.quantile(0.975).item()


def cat(p, lo, hi):
    if p <= -0.02 and hi < 0:
        return "superior"
    if p >= 0.02 and lo > 0:
        return "inferior"
    if -0.02 < lo and hi < 0.02:
        return "equivalent"
    return "inconclusive"


def f3(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


class Set:
    def __init__(self, name):
        self.name = name
        self.E = torch.load(f"{R10}/errs/{name.replace(':', '_')}.pt", weights_only=False)
        self.cls = self.E["meta"]["classes"]
        self.sched = [self.E[f"sched/{c}"].long() for c in self.cls]

    def has(self, arm, seed):
        return f"{arm}/{seed}/{self.cls[0]}" in self.E

    def e(self, arm, seed, met):
        key = seed if self.has(arm, seed) else "-"
        return [met(self.E[f"{arm}/{key}/{c}"]) for c in self.cls]

    def mean(self, arm, seed, met):
        return torch.stack([x.mean() for x in self.e(arm, seed, met)]).mean().item()

    def contrast(self, a, b, seed, met, g, naive=False):
        ea, eb = self.e(a, seed, met), self.e(b, seed, met)
        return cboot([x - y for x, y in zip(ea, eb)], self.sched, g, naive)

    def contrast_d(self, ds, g):
        return cboot(ds, self.sched, g)


def verdict_rows(S, a, b, g, label, metrics=(("e(1-10)", m110), ("e(1-3)", m13))):
    out = {}
    for mn, met in metrics:
        cs = [S.contrast(a, b, s, met, g) for s in SEEDS]
        cats = [cat(*c) for c in cs]
        out[mn] = (cs, cats)
        say(f"  {label:44s} {mn:7s} " + " ; ".join(f"{f3(c)} {k}" for c, k in zip(cs, cats)))
    return out


def status_h(rows, kind):
    c110, c13 = rows["e(1-10)"], rows["e(1-3)"]
    sup = all(k == "superior" for k in c110[1]) and all(c[2] < 0 for c in c13[0])
    if sup:
        return "holds"
    if kind == "H1":
        return "fails conclusively" if all(k in ("equivalent", "inferior") for k in c110[1]) else "inconclusive"
    if all(k == "equivalent" for k in c110[1]):
        return "conventional matches"
    if all(k == "inferior" for k in c110[1]):
        return "conventional better"
    return "inconclusive"


def main():
    tj = json.load(open(f"{R10}/tuned.json"))
    g = torch.Generator().manual_seed(1010)
    dec = {}
    say("PHASE 10 REPORT (rules: research/rsi_phase10_plan.md, pre-registered; Stage 1)")
    say(f"Development choices (p10-dev): history eps* per seed {tj['eps_h_star']} (learned {tj['learned_eps']}); fixed eps for A4b "
        f"{tj['eps_h_fixed_retrain']:g}; conventional configurations {tj['config']}; B* (best one-pass) = {tj['Bstar']} "
        f"({tj['config'][tj['Bstar']]}); B** (best multi-pass) = {tj['Bstarstar']} ({tj['config'][tj['Bstarstar']]})")
    Bs, Bss = tj["Bstar"], tj["Bstarstar"]
    # ---------------------------------------------------------------- primary
    T = Set("test")
    say("\n######## PRIMARY (p10-test: announced, fixed-length; first task of an unseen family after 48 same-world tasks)")
    arms = ["A1", "A2", "A3a", "A4a", "A4a*", "A5:ITT", "A5:IIT", "A5:ITI", "A5:TII", "A6", "A7"]
    conv = ["B1", "B2", "B3", "B3m", "B4", "B5s", "B5o", "B5b"]
    say("  absolute error e(1-3) / e(1-10): network arms per seed 0 / 1 / 2 | conventional | references")
    for a in arms:
        say(f"     {a:7s} " + " | ".join(f"{T.mean(a, s, m13):.3f} / {T.mean(a, s, m110):.3f}" for s in SEEDS))
    for a in conv + ["identity", "oracle"]:
        cfg = tj["config"].get(a, "")
        say(f"     {a:7s} {T.mean(a, 0, m13):.3f} / {T.mean(a, 0, m110):.3f}   {cfg}")
    orc13, orc110 = T.mean("oracle", 0, m13), T.mean("oracle", 0, m110)
    say("  headroom e(arm) - e(oracle), e(1-3) / e(1-10):")
    hr = {}
    for a in ["A1", "A2"] + conv:
        v = [(T.mean(a, s, m13) - orc13, T.mean(a, s, m110) - orc110) for s in SEEDS]
        hr[a] = v
        say(f"     {a:6s} " + " | ".join(f"{x:+.3f} / {y:+.3f}" for x, y in v))
    ceil = [mn for mn, i in (("e(1-3)", 0), ("e(1-10)", 1)) if hr[Bs][0][i] < 0.02]
    say(f"  CEILING flag for B* = {Bs}: {ceil if ceil else 'none'} (B* within 0.02 of the oracle -> superiority by 0.02 nearly impossible)")
    dec["ceiling"] = ceil
    say("\n  H1 (learning) A1 - A2")
    r1 = verdict_rows(T, "A1", "A2", g, "A1 - A2")
    dec["H1"] = status_h(r1, "H1")
    say(f"   -> H1 {dec['H1']}")
    say(f"\n  H2 (survives conventional) A1 - B* ({Bs})")
    r2 = verdict_rows(T, "A1", Bs, g, f"A1 - {Bs}")
    dec["H2"] = status_h(r2, "H2")
    say(f"   -> H2 {dec['H2']}")
    say("   naive (stream-level) intervals for comparison: " + " ; ".join(
        f3(T.contrast("A1", Bs, s, m110, g, naive=True)) for s in SEEDS))
    say(f"\n  H2b A1 - B** ({Bss}, multi-pass reference)")
    r2b = verdict_rows(T, "A1", Bss, g, f"A1 - {Bss}")
    dec["H2b"] = [k for k in r2b["e(1-10)"][1]]
    for b in conv:
        if b not in (Bs, Bss):
            verdict_rows(T, "A1", b, g, f"A1 - {b}", metrics=(("e(1-10)", m110),))
    say("\n  H3 decomposition (A5 main effects: trained minus initial for each factor, averaged over the other two; e(1-10), e(1-3))")
    cell = {"TTT": "A1", "III": "A2", "TIT": "A3a", "TTI": "A4a", "ITT": "A5:ITT", "IIT": "A5:IIT", "ITI": "A5:ITI", "TII": "A5:TII"}
    dec["H3"] = {}
    for fi, fname in enumerate(("prediction mechanism", "rate network", "history eps")):
        res = {}
        for mn, met in (("e(1-10)", m110), ("e(1-3)", m13)):
            cs = []
            for s in SEEDS:
                ds = None
                for k in cell:
                    if k[fi] != "T":
                        continue
                    k0 = k[:fi] + "I" + k[fi + 1:]
                    d = [x - y for x, y in zip(T.e(cell[k], s, met), T.e(cell[k0], s, met))]
                    ds = d if ds is None else [x + y for x, y in zip(ds, d)]
                cs.append(T.contrast_d([x / 4 for x in ds], g))
            res[mn] = cs
            say(f"     {fname:22s} {mn:7s} " + " ; ".join(f"{f3(c)} {cat(*c)}" for c in cs))
        dec["H3"][fname] = [cat(*c) for c in res["e(1-10)"]]
    say("   single knock-outs relative to A1 (A1 - knock-out; superior = the trained component helps):")
    for b in ("A3a", "A4a", "A4a*", "A7"):
        verdict_rows(T, "A1", b, g, f"A1 - {b}")
    say("\n  H4 backbone (A2 - A6: pretrained minus random backbone, both untrained)")
    r4 = verdict_rows(T, "A2", "A6", g, "A2 - A6")
    dec["H4"] = r4["e(1-10)"][1]
    say("\n  ladder B1 -> B2 -> B3 -> A2 -> A1 (each step: later minus earlier; negative = the step lowers error)")
    for a, b in (("B2", "B1"), ("B3", "B2"), ("A2", "B3"), ("A1", "A2")):
        verdict_rows(T, a, b, g, f"{a} - {b}", metrics=(("e(1-10)", m110),))
    say("\n  secondary cells: different-world history (e(1-3) / e(1-10), seeds 0/1/2 for network arms):")
    for a in ("A1@diff", "A2@diff"):
        say(f"     {a:9s} " + " | ".join(f"{T.mean(a, s, m13):.3f} / {T.mean(a, s, m110):.3f}" for s in SEEDS))
    for a in [f"{Bs}@diff", f"{Bss}@diff"]:
        if T.has(a, "-"):
            say(f"     {a:9s} {T.mean(a, 0, m13):.3f} / {T.mean(a, 0, m110):.3f}")
    say(f"     identity (= no history) {T.mean('identity', 0, m13):.3f} / {T.mean('identity', 0, m110):.3f}")
    say("  native conventions (untuned): " + " | ".join(
        f"{a} {T.mean(a, 0 if a.startswith('B') else s, m13):.3f} / {T.mean(a, 0 if a.startswith('B') else s, m110):.3f}"
        for a, s in (("A1native", 0), ("A1native", 1), ("A1native", 2), ("B1native", 0), ("B5snative", 0), ("B5onative", 0), ("B5bnative", 0))
        if T.has(a, s if not a.startswith("B") else "-")))
    # ---------------------------------------------------------------- secondary
    if os.path.exists(f"{R10}/errs/var.pt"):
        Vs = Set("var")
        say("\n######## SECONDARY (p10-var-test: unannounced, variable-length; reported, enters no trigger)")
        say("  absolute e(1-3)/e(1-10): " + " | ".join(f"{a} {Vs.mean(a, 0, m13):.3f}/{Vs.mean(a, 0, m110):.3f}" for a in ("A1", "A2", Bs, Bss, "identity", "oracle")))
        dec["var_H1"] = status_h(verdict_rows(Vs, "A1", "A2", g, "A1 - A2"), "H1")
        dec["var_H2"] = status_h(verdict_rows(Vs, "A1", Bs, g, f"A1 - {Bs}"), "H2")
        say(f"   -> H1 {dec['var_H1']}; H2 {dec['var_H2']}")
    # ---------------------------------------------------------------- zero-shot axes
    say("\n######## ZERO-SHOT AXES (primary-tuned choices, unchanged; H1 = A1 - A2, H2 = A1 - B*)")
    dec["H5"] = {}
    for lev in WS.AXES:
        fn = f"gen:{lev}"
        if not os.path.exists(f"{R10}/errs/{fn.replace(':', '_')}.pt"):
            say(f"  {lev}: missing")
            continue
        S = Set(fn)
        a13 = " | ".join(f"{a} {S.mean(a, 0, m13):.3f}/{S.mean(a, 0, m110):.3f}" for a in ("A1", "A2", Bs, "identity", "oracle"))
        h1 = [cat(*S.contrast("A1", "A2", s, m110, g)) for s in SEEDS]
        h2c = [S.contrast("A1", Bs, s, m110, g) for s in SEEDS]
        h2 = [cat(*c) for c in h2c]
        h2_13 = [S.contrast("A1", Bs, s, m13, g)[2] < 0 for s in SEEDS]
        holds = all(k == "superior" for k in h2) and all(h2_13)
        dec["H5"][lev] = dict(H1=h1, H2=h2, H2_holds=holds, off_training=lev in WS.OFF_TRAINING)
        say(f"  {lev:11s}{'†' if lev in WS.OFF_TRAINING else ' '} {a13}")
        say(f"              H1 e(1-10): {' / '.join(h1)} | H2 e(1-10): " + " ; ".join(f"{f3(c)} {k}" for c, k in zip(h2c, h2)) + f" -> H2 {'holds' if holds else 'does not hold'}")
    off = [lev for lev in WS.OFF_TRAINING if lev in dec["H5"]]
    nh = sum(dec["H5"][lev]["H2_holds"] for lev in off)
    dec["H5_survives"] = (nh >= 9 and len(off) == 12)
    say(f"  H5: H2 holds at {nh} of {len(off)} off-training levels (needs >= 9 of 12) -> advantage survives meaningful shift: {dec['H5_survives']}")
    # ---------------------------------------------------------------- bridge
    if os.path.exists(f"{R10}/errs/bridge.pt"):
        B = Set("bridge")
        say("\n######## BRIDGE to section X (cross-rep10, its single-schedule worlds). Section X's own convention reproduces exactly (test_p10 2).")
        for s in SEEDS:
            st = torch.load(f"../../results/rsi/p9/cross/test_{s}.pt", weights_only=False)
            sx = lambda geo, met: torch.stack([met(st[f"x:{c}/GP/{geo}"]).mean() for c in B.cls]).mean().item()
            say(f"  seed {s}: A1 new convention {B.mean('A1', s, m13):.3f} / {B.mean('A1', s, m110):.3f} vs section X GP/Q7 {sx('Q7', m13):.3f} / {sx('Q7', m110):.3f}"
                f" | B1 new {B.mean('B1', 0, m13):.3f} / {B.mean('B1', 0, m110):.3f} vs section X GP/AGOP {sx('AGOP', m13):.3f} / {sx('AGOP', m110):.3f}"
                f" | contrast A1 - B1: new {B.mean('A1', s, m110) - B.mean('B1', 0, m110):+.3f}, section X {sx('Q7', m110) - sx('AGOP', m110):+.3f} (e(1-10))")
    # ---------------------------------------------------------------- cost
    say("\n######## COST AND INFORMATION ACCESS (primary test set; CPU-seconds per stream to build the geometry; peak RSS of the job)")
    acc = {"A": "one-pass online (network lifetime write; no gradient step)", "B1": "one-pass online", "B2": "one-pass online", "B3": "one-pass online",
           "B3m": "one-pass online (configuration fitted on training worlds)", "B4": "one-pass online", "B5s": "one-pass online, gradient steps per task",
           "B5o": "online refit: revisits all stored past data each task", "B5b": "batch multi-pass reference (all 48 tasks, 900 steps)"}
    mem = {"A": "lifetime state (bank + Macc + Q), see note", "B1": "D^2", "B2": "D^2", "B3": "2 D^2", "B3m": "2 D^2", "B4": "D^2 + D^2",
           "B5s": "3 D^2 (metric + Adam moments)", "B5o": "3 D^2 + all past data (48 x 5 x (D + 1))", "B5b": "all data"}
    for s in SEEDS:
        gn = torch.load(f"{R10}/geom/test/net_{s}.pt", weights_only=False)
        tt = sum(v for k, v in gn.items() if k.startswith("time/A1/")) / (len(T.cls) * 300)
        say(f"  A1 seed {s}: {tt * 1000:.1f} ms/stream; job peak RSS {gn['meta']['max_rss_mb']:.0f} MB; {acc['A']}")
    gc = torch.load(f"{R10}/geom/test/conv.pt", weights_only=False)
    for f in conv:
        cfg = tj["config"][f]
        tt = sum(v for k, v in gc.items() if k.startswith(f"time/{cfg}/")) / (len(T.cls) * 300)
        say(f"  {f:4s} ({cfg}): {tt * 1000:.2f} ms/stream; memory {mem[f]}; {acc[f]}")
    say(f"  conventional job peak RSS {gc['meta']['max_rss_mb']:.0f} MB")
    # ---------------------------------------------------------------- decision
    stop = dec["H1"] == "fails conclusively" or (dec["H2"] == "conventional matches" and all(k == "equivalent" for k in r1["e(1-10)"][1]))
    dec["STOP_TRAINING"] = stop
    dec["stage2a"] = (not stop) and dec["H1"] == "holds"
    dec["stage2b"] = dec["stage2a"] and dec["H2"] == "holds"
    dec["stage3"] = dec["stage2b"] and dec["H5_survives"]
    say(f"\n== DECISION TREE: H1 {dec['H1']}; H2 {dec['H2']}; STOP-TRAINING {stop}; Stage 2a {dec['stage2a']}; Stage 2b {dec['stage2b']}; Stage 3 {dec['stage3']}")
    open(f"{R10}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(dec, open(f"{R10}/decisions.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
