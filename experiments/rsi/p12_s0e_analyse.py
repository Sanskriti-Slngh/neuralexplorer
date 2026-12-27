"""Phase 12 Stage 0-E analysis (pre-registration research/rsi_phase12_stage0e_plan.md). Written before any split-b, c0 or e0 result
was read.

  .venv/bin/python p12_s0e_analyse.py select    split-a selections -> results/rsi/p12/s0e/selected.json, p12_s0e_jobs2.txt
  .venv/bin/python p12_s0e_analyse.py verify    coverage of every expected output
  .venv/bin/python p12_s0e_analyse.py report    -> results/rsi/p12/s0e/report.txt, decisions.json
  .venv/bin/python p12_s0e_analyse.py dryrun    the report's code paths on split a only (debugging; no b / c0 / e0 read)
"""
import json
import os
import sys

import torch

import p12_s0 as S
import p12_s0_report as SR
import p12_s0e as E

RE, R0 = E.RE, S.R0
SEEDS, CLS, ENVS, CHG = E.SEEDS, E.CLS, E.ENVS, S.CHG
ELIG = ("abrupt", "recurring", "svs", "svs-rec", "rec3")
SCHED = torch.arange(10).repeat_interleave(4)
REL = "../p12/s0e"
L, DEC = [], {}
_C = {}


def say(*a):
    s = " ".join(str(x) for x in a)
    L.append(s)
    print(s, flush=True)


def ld(p):
    if p not in _C:
        _C[p] = torch.load(p, weights_only=False)
    return _C[p]


def sched(envs):
    return {(e, c): SCHED for e in envs for c in CLS}


def score7(get):
    return torch.stack([get(e, c).mean() for e in ENVS for c in CLS]).mean().item()


def argmin(names, sc):
    return min(names, key=lambda n: (sc[n], names.index(n)))


def clean(diffs):
    """Drop strata in which any of the per-stream dicts has no scored stream."""
    keys = [k for k in diffs[0] if all(bool((~torch.isnan(d[k])).any()) for d in diffs)]
    return [{k: d[k] for k in keys} for d in diffs]


def bootd(diffs, alpha=0.05):
    """-> list of (point, lo, hi)."""
    diffs = clean(diffs)
    if not diffs[0]:
        return [(float("nan"),) * 3 for _ in diffs]
    pts, bs = SR.boot(diffs, sched(sorted({k[0] for k in diffs[0]})))
    return [(p, *SR.ci(b, alpha)) for p, b in zip(pts, bs)]


def f3(t):
    return SR.f3(*t)


# ------------------------------------------------------------------------------------------------ files
def net_file(sp, s, n):
    return E.fname_net(sp, s, n)


def diag_file(sp, key):
    return f"{RE}/{sp}/diag_{key}.pt"


def expected():
    out = []
    for sp in ("a", "b", "c0", "e0"):
        for s in SEEDS:
            out += [(f"{sp} s{s} net", net_file(sp, s, n)) for n in (5, 10)]
    for sp in ("a", "b", "c0"):
        out += [(f"{sp} diag", diag_file(sp, k)) for k in ("x",) + SEEDS]
    for sp in ("a", "b", "e0"):
        for s in SEEDS:
            out += [(f"{sp} s{s} wr", E.fname_wr(sp, s, r)) for r in E.RULES]
    return out


def verify(show=True):
    ex = expected()
    miss = [(lab, p) for lab, p in ex if not os.path.exists(p)]
    groups = {}
    for lab, p in ex:
        g = groups.setdefault(lab, [0, 0])
        g[1] += 1
        g[0] += os.path.exists(p)
    if show:
        say(f"COVERAGE: {len(ex) - len(miss)} of {len(ex)} expected outputs present" + (" (ALL EXPECTED OUTPUTS PRESENT)" if not miss else ""))
        for lab, (a, b) in groups.items():
            say(f"  {lab:14s} {a}/{b}")
        for lab, p in miss[:30]:
            say(f"  MISSING {lab} {os.path.relpath(p, RE)}")
        cpu = sum(ld(p)["meta"].get("cpu_s", 0) for _, p in ex if os.path.exists(p))
        say(f"  recorded CPU of present outputs: {cpu / 3600:.2f} h")
    return miss


# ------------------------------------------------------------------------------------------------ selection (split a only)
def select():
    out = {"rule": "split a, per seed: lowest mean e(1-10) over the seven environments, all probes; ties -> list order", "diag": {}}
    for key in ("x",) + SEEDS:
        d = ld(diag_file("a", key))
        names = sorted({k.split("|")[0] for k in d if "|" in k})
        o = {"tuned": {}, "spec": {}}
        for g in names:
            get = lambda ro: (lambda e, c: d[f"{g}|{ro}/{e}/{c}"])
            sc = {ro: score7(get(ro)) for ro in E.DOWN}
            o["tuned"][g] = argmin(E.DOWN, sc)
            if f"{g}|er|e{E.EPS5[0]:g}/{ENVS[0]}/{CLS[0]}" in d:
                fam = {"er": [r for r in E.SPEC_CAUSAL if r.startswith("er")], "th": [r for r in E.SPEC_CAUSAL if r.startswith("th")],
                       "eq": [r for r in E.SPEC_CAUSAL if r.startswith("eq")], "kr": E.SPEC_KR, "best": E.SPEC_CAUSAL}
                scs = {ro: score7(get(ro)) for ro in E.SPEC_CAUSAL + E.SPEC_KR}
                o["spec"][g] = {f: argmin(v, scs) for f, v in fam.items()}
        out["diag"][str(key)] = o
    for s in SEEDS:
        o = {"wr_tuned": {}, "wr_scores": {}}
        RC = ["native"] + E.DOWN + E.SPEC_CAUSAL
        for r in E.RULES:
            d = ld(E.fname_wr("a", s, r))
            sc = {ro: score7(lambda e, c: d[f"{ro}/{e}/{c}"]) for ro in RC}
            o["wr_tuned"][r] = argmin(RC, sc)
            o["wr_scores"][r] = {"tuned": sc[o["wr_tuned"][r]], "native": sc["native"]}
            if r == "net":
                o["Rstar"] = o["wr_tuned"]["net"]
                o["down_net"] = argmin(E.DOWN, sc)
                sck = {ro: score7(lambda e, c: d[f"{ro}/{e}/{c}"]) for ro in E.SPEC_KR}
                o["kr_net"] = argmin(E.SPEC_KR, sck)
        cand = [r for r in E.CAUSAL_RULES if r != "net"]
        o["best_rule"] = min(cand, key=lambda r: (o["wr_scores"][r]["tuned"], cand.index(r)))
        o["best_ro"] = o["wr_tuned"][o["best_rule"]]
        o["best_native_rule"] = min(cand, key=lambda r: (o["wr_scores"][r]["native"], cand.index(r)))
        out[str(s)] = o
        print(s, {k: v for k, v in o.items() if k not in ("wr_tuned", "wr_scores")})
        print("   split-a scores (tuned | native):", {r: f"{v['tuned']:.4f} | {v['native']:.4f}" for r, v in o["wr_scores"].items()})
    json.dump(out, open(f"{RE}/selected.json", "w"), indent=1)
    plan2()


def plan2():
    J = ["# Phase 12 Stage 0-E, wave 2: estimation (b), diagnostic replication (c0), confirmation (e0); selections frozen from split a"]
    chunks = [E.RULES[i::3] for i in range(3)]
    for sp in ("e0", "b"):
        for s in SEEDS:
            for ch in chunks:
                J.append(f"{REL}/{sp}/s{s}/wr_{ch[-1].replace(':', '_')}.pt | p12_s0e.py wr {s} {sp} {','.join(ch)}")
    for sp in ("b", "c0"):
        J.append(f"{REL}/{sp}/diag_x.pt | p12_s0e.py diag {sp} x")
        for s in SEEDS:
            J.append(f"{REL}/{sp}/diag_{s}.pt | p12_s0e.py diag {sp} {s} | after={REL}/{sp}/s{s}/net_x10.pt")
    open("p12_s0e_jobs2.txt", "w").write("\n".join(J) + "\n")
    print(len(J) - 1, "jobs -> p12_s0e_jobs2.txt")


# ------------------------------------------------------------------------------------------------ getters
SEL = {}


def sel():
    if not SEL:
        SEL.update(json.load(open(f"{RE}/selected.json")))
    return SEL


def dget(sp, seed, g, ro="tuned"):
    """Getter (env, cls) -> [N, P] e(1-10) of a diagnostic geometry; ro = tuned | native | er | th | eq | kr | best | explicit name."""
    dx = sel()["diag"]["x"]
    key = "x" if g in dx["tuned"] else seed
    o = sel()["diag"][str(key)]
    if ro == "tuned":
        name = o["tuned"][g]
    elif ro in ("er", "th", "eq", "kr", "best"):
        name = o["spec"][g][ro]
    else:
        name = ro
    d = ld(diag_file(sp, key))
    return lambda e, c: d[f"{g}|{name}/{e}/{c}"]


def keff(sp):
    d = ld(diag_file(sp, "x"))
    return lambda e, c: d[f"keff/{e}/{c}"]


def mask_k1(sp):
    k = keff(sp)
    return lambda e, c: k(e, c) >= 1


def mask_k0(sp):
    k = keff(sp)
    return lambda e, c: k(e, c) == 0


POOLS = {"six changing": CHG, "stationary": ("stationary",), "abrupt": ("abrupt",), "gradual": ("gradual",)}


def pv(get, envs, mask=None):
    return SR.pv(get, envs, mask)


def mean(d):
    return SR.mean_of(d)


# ------------------------------------------------------------------------------------------------ item 1
def item1(sp):
    say(f"\n######## ITEM 1: CHANGE-INSTANT PROBES (k_eff = 0; no write of the current world yet) on {sp}")
    say("  The registered Stage 0 row printed NaN (NaN-unaware pooling over environments and streams without eligible probes); it is preserved in"
        " results/rsi/p12/s0/report.txt. Corrected analysis, per eligible environment:")
    s0sel = json.load(open(f"{R0}/selected.json"))
    refs = ld(f"{R0}/{sp}/refs.pt")
    m0 = mask_k0(sp)
    kf = keff(sp)
    counts = {e: sum(int((kf(e, c) == 0).sum()) for c in CLS) for e in ENVS}
    say(f"  eligible probes: total {sum(counts.values())}; " + ", ".join(f"{e} {n}" for e, n in counts.items()))
    dec = {"counts": counts}
    for s in SEEDS:
        rd = ld(f"{R0}/{sp}/s{s}/B_readouts.pt")
        ro = s0sel[str(s)]["readout"]
        g0 = lambda nm, r: (lambda e, c: rd[f"{nm}|{r}/{e}/{c}"])
        rows = {"learned (native)": g0("learned:x5", "native"), "L2 geometry: oracle accumulation x5 (tuned)": g0("omean:rec:x5", ro["omean:rec:x5"]),
                "T64 EQ (tuned)": g0("T64", ro["T64"]), "previous world's true projector (tuned)": dget(sp, s, "Pprev"),
                "new world's true projector (tuned)": g0("P", ro["P"]), "identity": lambda e, c: refs[f"identity/{e}/{c}"][..., 0]}
        say(f"  seed {s}:")
        for envs, lab in [((e,), e) for e in ELIG] + [(ELIG, "pooled (eligible environments only)")]:
            vals = {k: pv(g, envs, m0) for k, g in rows.items()}
            lv = vals["learned (native)"]
            dd = bootd([SR.sub(lv, vals["new world's true projector (tuned)"]), SR.sub(lv, vals["previous world's true projector (tuned)"]),
                        SR.sub(lv, vals["identity"])])
            say(f"    {lab:36s} " + " | ".join(f"{k.split(' (')[0][:22]} {mean(v):.3f}" for k, v in vals.items()))
            say(f"    {'':36s} learned - new projector {f3(dd[0])}; learned - previous projector {f3(dd[1])}; learned - identity {f3(dd[2])}")
            dec[f"s{s}/{lab}"] = {k: mean(v) for k, v in vals.items()} | {"d_new": dd[0], "d_prev": dd[1], "d_ident": dd[2]}
    DEC[f"item1/{sp}"] = dec


# ------------------------------------------------------------------------------------------------ item 2
def item2(sp):
    say(f"\n######## ITEM 2: OBSERVATION COUNT x GRADIENT ESTIMATION on {sp} (k_eff >= 1; tuned readouts; seeds 0 / 1 / 2)")
    m1 = mask_k1(sp)
    dec = {}
    for lin in ("EQ", "NS"):
        for pool, envs in POOLS.items():
            res = []
            for s in SEEDS:
                v = {w: pv(dget(sp, s, f"{w}-{lin}"), envs, m1) for w in ("N5", "N10", "T5", "T10", "Nn5", "Nn10", "GP5", "GP10", "GP40", "T40")}
                d = bootd([SR.sub(v["N5"], v["N10"]), SR.sub(v["T5"], v["T10"]), SR.sub(v["N5"], v["T5"]), SR.sub(v["N10"], v["T10"]),
                           {k: (v["N5"][k] - v["N10"][k]) - (v["T5"][k] - v["T10"][k]) for k in v["N5"]},
                           SR.sub(v["Nn5"], v["T5"]), SR.sub(v["Nn10"], v["T10"]), SR.sub(v["GP5"], v["T5"]), SR.sub(v["GP10"], v["T10"]),
                           SR.sub(v["GP40"], v["T40"]), SR.sub(v["GP5"], v["GP10"]), SR.sub(v["GP10"], v["GP40"])])
                res.append(({w: mean(x) for w, x in v.items()}, d))
            say(f"  [{lin} lineage, {pool}]")
            say("    cells N5 / N10 / T5 / T10: " + " ; ".join(f"{r[0]['N5']:.4f} / {r[0]['N10']:.4f} / {r[0]['T5']:.4f} / {r[0]['T10']:.4f}" for r in res))
            lab = ["obs | N (N5 - N10)", "obs | T (T5 - T10)", "est @5 (N5 - T5)", "est @10 (N10 - T10)", "interaction (obs|N - obs|T)",
                   "non-recursive est @5 (Nn5 - T5)", "non-recursive est @10 (Nn10 - T10)", "GP est @5", "GP est @10", "GP est @40",
                   "GP obs 5->10", "GP obs 10->40"]
            for i, lb in enumerate(lab):
                say(f"    {lb:36s} " + " ; ".join(f3(r[1][i]) for r in res))
            say("    order A (observations first): obs " + " ; ".join(f"{r[1][0][0]:+.4f}" for r in res) + "  then est " + " ; ".join(f"{r[1][3][0]:+.4f}" for r in res))
            say("    order B (estimation first):   est " + " ; ".join(f"{r[1][2][0]:+.4f}" for r in res) + "  then obs " + " ; ".join(f"{r[1][1][0]:+.4f}" for r in res))
            dec[f"{lin}/{pool}"] = [{"cells": r[0], **{lb: r[1][i] for i, lb in enumerate(lab)}} for r in res]
    p = dec["EQ/six changing"]
    pred = all(abs(r["obs | T (T5 - T10)"][0]) < 0.003 and r["interaction (obs|N - obs|T)"][0] > 0.02 for r in p)
    say(f"  recorded prediction (|obs|T| < 0.003 and interaction > 0.02, EQ, six changing, every seed): {'met' if pred else 'not met'}")
    dec["prediction"] = pred
    DEC[f"item2/{sp}"] = dec


# ------------------------------------------------------------------------------------------------ item 3
SH_W = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}


def cell_name(g, c, tau):
    if c == "":
        return g
    if c == "OMW":
        return "P"
    return f"dec{tau:g}:{c}:{g}"


def item3(sp):
    say(f"\n######## ITEM 3: DECOMPOSITION OF THE APPARENT AGOP BIAS on {sp} (k_eff >= 1; tuned readouts)")
    say("  O = outdated history removed, M = missing directions filled, W = directional weighting equalised; all three = the true projector.")
    say("  Shapley shares of the error reduction X -> P (averaged over the 6 orders); extreme orders O->M->W and W->M->O.")
    m1 = mask_k1(sp)
    dec = {}
    jobs = [("T64-EQ", t) for t in E.DEC_TAUS] + [("T5-EQ", 0.05), ("T64-NS", 0.05), ("T5-NS", 0.05), ("N5-EQ", 0.05), ("N5-NS", 0.05)]
    for g, tau in jobs:
        for pool, envs in POOLS.items():
            res = []
            for s in SEEDS:
                v = {c: pv(dget(sp, s, cell_name(g, c, tau)), envs, m1) for c in E.DEC_CELLS}
                phis = []
                for i in "OMW":
                    acc = {k: torch.zeros_like(v[""][k]) for k in v[""]}
                    for c in E.DEC_CELLS:
                        if i in c:
                            continue
                        ci = "".join(x for x in "OMW" if x in c + i)
                        for k in acc:
                            acc[k] = acc[k] + SH_W[len(c)] * (v[c][k] - v[ci][k])
                    phis.append(acc)
                tot = SR.sub(v[""], v["OMW"])
                d = bootd(phis + [tot])
                cells = {c: mean(x) for c, x in v.items()}
                ordA = [cells[""] - cells["O"], cells["O"] - cells["OM"], cells["OM"] - cells["OMW"]]
                ordB = [cells[""] - cells["W"], cells["W"] - cells["MW"], cells["MW"] - cells["OMW"]]
                res.append((cells, d, ordA, ordB))
            xs = " / ".join(f"{r[0]['']:.4f}" for r in res)
            ps = " / ".join(f"{r[0]['OMW']:.4f}" for r in res)
            say(f"  [{g}, tau {tau:g}, {pool}]  X {xs}  -> P {ps}")
            say("    cells " + " | ".join(f"{c or 'none'}:" + "/".join(f"{r[0][c]:.4f}" for r in res) for c in E.DEC_CELLS[1:-1]))
            for i, nm in enumerate(("outdated (O)", "missing (M)", "weighting (W)")):
                say(f"    Shapley {nm:14s} " + " ; ".join(f"{f3(r[1][i])} ({r[1][i][0] / r[1][3][0]:+.0%})" if abs(r[1][3][0]) > 1e-9 else f3(r[1][i]) for r in res))
            say("    order O->M->W: " + " ; ".join("/".join(f"{x:+.4f}" for x in r[2]) for r in res) +
                "   order W->M->O: " + " ; ".join("/".join(f"{x:+.4f}" for x in r[3]) for r in res))
            dec[f"{g}/tau{tau:g}/{pool}"] = [{"cells": r[0], "shapley": r[1][:3], "total": r[1][3], "order_OMW": r[2], "order_WMO": r[3]} for r in res]
    dx = ld(diag_file(sp, "x"))
    k1 = mask_k1(sp)
    for w in ("T64", "T5"):
        for pool, envs in POOLS.items():
            miss = torch.stack([(dx[f"missing:{w}/{e}/{c}"] > 0)[k1(e, c)].float().mean() for e in envs for c in CLS]).mean().item()
            cap = torch.stack([dx[f"cap:{w}/{e}/{c}"][k1(e, c)].mean() for e in envs for c in CLS]).mean().item()
            say(f"  {w}-EQ {pool:12s}: probes with a missing direction (tau 0.05) {miss:.1%}; capture {cap:.3f}")
            dec[f"missing/{w}/{pool}"], dec[f"capture/{w}/{pool}"] = miss, cap
    pr = {}
    for pool, key in (("stationary", "W"), ("gradual", "O")):
        sh = dec[f"T64-EQ/tau0.05/{pool}"]
        pr[pool] = all(max(range(3), key=lambda i: r["shapley"][i][0]) == "OMW".index(key) for r in sh)
    say(f"  recorded prediction (T64-EQ, tau 0.05: W largest in stationary, O largest in gradual): stationary {'met' if pr['stationary'] else 'not met'}, gradual {'met' if pr['gradual'] else 'not met'}")
    dec["prediction"] = pr
    DEC[f"item3/{sp}"] = dec


# ------------------------------------------------------------------------------------------------ item 4
def item4(sp):
    say(f"\n######## ITEM 4: SPECTRAL PROJECTORS AS READOUT-ONLY CORRECTIONS on {sp} (all probes; selections on split a)")
    say("  rows: current grid (20 downstream readouts, tuned) | native | estimated rank | thresholding | equalisation | best causal spectral | known rank (privileged) | true projector")
    dec = {}
    for g in E.SPEC_GEOMS_S + E.SPEC_GEOMS_X:
        for pool, envs in {"all seven": ENVS, "stationary": ("stationary",), "abrupt": ("abrupt",), "gradual": ("gradual",)}.items():
            res = []
            for s in SEEDS:
                rows = {"grid": dget(sp, s, g), "er": dget(sp, s, g, "er"), "th": dget(sp, s, g, "th"), "eq": dget(sp, s, g, "eq"),
                        "best": dget(sp, s, g, "best"), "kr": dget(sp, s, g, "kr"), "P": dget(sp, s, "P")}
                if g in E.NATIVE_GEOMS:
                    rows["native"] = dget(sp, s, g, "native")
                v = {k: pv(f, envs) for k, f in rows.items()}
                keys = [k for k in rows if k != "grid"]
                d = bootd([SR.sub(v[k], v["grid"]) for k in keys])
                res.append(({k: mean(x) for k, x in v.items()}, dict(zip(keys, d))))
            say(f"  [{g}, {pool}] grid " + " / ".join(f"{r[0]['grid']:.4f}" for r in res))
            for k in res[0][1]:
                say(f"    {k:7s} - grid  " + " ; ".join(f3(r[1][k]) for r in res))
            dec[f"{g}/{pool}"] = [{"abs": r[0], "vs_grid": r[1]} for r in res]
    o = {str(s): {g: sel()["diag"]["x" if g in E.SPEC_GEOMS_X else str(s)]["spec"][g] for g in E.SPEC_GEOMS_S + E.SPEC_GEOMS_X} for s in SEEDS}
    say("  split-a spectral selections: " + json.dumps(o["0"]))
    m1 = mask_k1(sp)
    pr = []
    for pool in ("stationary", "abrupt"):
        for s in SEEDS:
            grid = mean(pv(dget(sp, s, "T64-EQ"), (pool,), m1))
            best = mean(pv(dget(sp, s, "T64-EQ", "best"), (pool,), m1))
            P = mean(pv(dget(sp, s, "P"), (pool,), m1))
            pr.append((grid - best) / max(grid - P, 1e-9))
    net = [dec["N5-NS/all seven"][i]["vs_grid"]["best"][0] for i in range(3)]
    say(f"  recorded prediction: T64-EQ best causal spectral recovers > 50% of the T64 -> P step in stationary/abrupt (k_eff >= 1): "
        + " ".join(f"{x:.0%}" for x in pr) + f" -> {'met' if all(x > 0.5 for x in pr) else 'not met'};"
        f" network geometry: best causal spectral - grid {' / '.join(f'{x:+.4f}' for x in net)} (> -0.01 predicted) -> {'met' if all(x > -0.01 for x in net) else 'not met'}")
    dec["prediction"] = {"T64_step_recovered": pr, "net_best_minus_grid": net}
    DEC[f"item4/{sp}"] = dec


# ------------------------------------------------------------------------------------------------ item 5
def item5(sp):
    say(f"\n######## ITEM 5: STATIONARY, ABRUPT AND GRADUAL SEPARATELY on {sp} (k_eff >= 1; seeds 0 / 1 / 2)")
    m1 = mask_k1(sp)
    s0sel = json.load(open(f"{R0}/selected.json"))
    dec = {}
    for env in ("stationary", "abrupt", "gradual"):
        say(f"  [{env}]")
        reg = []
        for s in SEEDS:
            rd = ld(f"{R0}/{sp}/s{s}/B_readouts.pt")
            ro = s0sel[str(s)]["readout"]
            reg.append({st: mean(pv((lambda nm_, r_: (lambda e, c: rd[f"{nm_}|{(ro[nm_] if r_ == 'tuned' else r_)}/{e}/{c}"]))(nm, r), (env,), m1))
                        for st, nm, r, _ in SR.LADDER})
        say("    registered ladder (EQ): " + " | ".join(f"{st} " + "/".join(f"{r[st]:.4f}" for r in reg) for st, _, _, _ in SR.LADDER))
        ns = []
        for s in SEEDS:
            Rs = sel()[str(s)]["Rstar"]
            steps = [("network native", dget(sp, s, "N5-NS", "native")), ("+ tuned grid readout", dget(sp, s, "N5-NS")),
                     ("+ strongest readout-only correction R*", dget(sp, s, "N5-NS", Rs)), ("+ 10 examples", dget(sp, s, "N10-NS")),
                     ("non-recursive writes", dget(sp, s, "Nn10-NS")), ("true gradients, same 10 inputs", dget(sp, s, "T10-NS")),
                     ("true gradients, 64 fresh inputs", dget(sp, s, "T64-NS")), ("true per-task projectors (history control)", dget(sp, s, "Pt-NS")),
                     ("true current projector", dget(sp, s, "P"))]
            ns.append([(lab, mean(pv(f, (env,), m1))) for lab, f in steps])
        say("    NS-lineage ladder (the network's own schedule for every writer):")
        for i in range(len(ns[0])):
            say(f"      {ns[0][i][0]:46s} " + " / ".join(f"{r[i][1]:.4f}" for r in ns))
        pe = [mean(pv(dget(sp, s, "Pt-EQ"), (env,), m1)) for s in SEEDS]
        pn = [mean(pv(dget(sp, s, "Pt-NS"), (env,), m1)) for s in SEEDS]
        P = [mean(pv(dget(sp, s, "P"), (env,), m1)) for s in SEEDS]
        say(f"    projector-history control: Pt-EQ {pe[0]:.4f} | Pt-NS {' / '.join(f'{x:.4f}' for x in pn)} | current projector {P[0]:.4f}")
        dec[env] = {"registered": reg, "ns_ladder": ns, "Pt_EQ": pe, "Pt_NS": pn, "P": P}
    g = dec["gradual"]
    pr = all(a < b for a, b in zip(g["Pt_NS"], g["Pt_EQ"]))
    say(f"  recorded prediction (gradual: Pt-NS better than Pt-EQ on every seed): {'met' if pr else 'not met'}")
    dec["prediction"] = pr
    DEC[f"item5/{sp}"] = dec


# ------------------------------------------------------------------------------------------------ item 6
def wget(sp, s, rule, ro):
    d = ld(E.fname_wr(sp, s, rule))
    return lambda e, c: d[f"{ro}/{e}/{c}"]


def item6(sp, confirm):
    say(f"\n######## ITEM 6: CAUSAL WRITE RULES FROM THE 5 AVAILABLE EXAMPLES on {sp} ({'CONFIRMATORY' if confirm else 'estimation'}; all probes; seven environments)")
    dec = {}
    for s in SEEDS:
        o = sel()[str(s)]
        say(f"  seed {s}: rule* = {o['best_rule']} with readout {o['best_ro']}; R* (network) = {o['Rstar']}; current grid {o['down_net']}; "
            f"best write-only rule = {o['best_native_rule']}")
    say("  per rule (tuned readout): all seven | stationary | abrupt | gradual  -- seeds 0 / 1 / 2;  delta vs net with R* (all seven)")
    base = {s: pv(wget(sp, s, "net", sel()[str(s)]["Rstar"]), ENVS) for s in SEEDS}
    for r in E.RULES:
        rows = []
        for s in SEEDS:
            f = wget(sp, s, r, sel()[str(s)]["wr_tuned"][r])
            v = pv(f, ENVS)
            d = bootd([SR.sub(v, base[s])])[0]
            rows.append((mean(v), *[mean(pv(f, (e,))) for e in ("stationary", "abrupt", "gradual")], d))
        say(f"    {r:9s} " + " ; ".join(f"{x[0]:.4f}|{x[1]:.4f}|{x[2]:.4f}|{x[3]:.4f}" for x in rows) + "   d " + " ; ".join(f3(x[4]) for x in rows))
        dec[f"rule/{r}"] = rows
    nat = {s: pv(wget(sp, s, "net", "native"), ENVS) for s in SEEDS}
    say("    network: native " + " / ".join(f"{mean(nat[s]):.4f}" for s in SEEDS) + "; current grid " +
        " / ".join(f"{mean(pv(wget(sp, s, 'net', sel()[str(s)]['down_net']), ENVS)):.4f}" for s in SEEDS) + "; R* " +
        " / ".join(f"{mean(base[s]):.4f}" for s in SEEDS) + "; known-rank (privileged) " +
        " / ".join(f"{mean(pv(wget(sp, s, 'net', sel()[str(s)]['kr_net']), ENVS)):.4f}" for s in SEEDS))
    prim, sec = [], {k: [] for k in ("S1", "S2", "S3", "S4")}
    for s in SEEDS:
        o = sel()[str(s)]
        v_rule = pv(wget(sp, s, o["best_rule"], o["best_ro"]), ENVS)
        v_wn = pv(wget(sp, s, o["best_native_rule"], "native"), ENVS)
        v_t = pv(wget(sp, s, "wtrue", o["wr_tuned"]["wtrue"]), ENVS)
        v_tp = pv(wget(sp, s, "wtrueP", o["wr_tuned"]["wtrueP"]), ENVS)
        prim.append(bootd([SR.sub(v_rule, base[s])])[0])
        ss = bootd([SR.sub(v_rule, nat[s]), SR.sub(v_wn, nat[s]), SR.sub(v_t, base[s]), SR.sub(v_tp, base[s])], alpha=0.05 / 4)
        for k, x in zip(sec, ss):
            sec[k].append(x)
        e_rule, e_R, e_t = mean(v_rule), mean(base[s]), mean(v_t)
        dec[f"s{s}/remaining_share"] = (e_rule - e_t) / (e_R - e_t) if abs(e_R - e_t) > 1e-9 else float("nan")
    say("  PRIMARY  rule* - net with R* (95% CI): " + " ; ".join(f3(x) for x in prim))
    met = all(x[0] <= -0.010 and x[2] < 0 for x in prim)
    say(f"    -> primary {'MET' if met else 'NOT MET'} (needs <= -0.010 with the CI below 0 on all three seeds)" + ("" if confirm else "  [estimation split: not a decision]"))
    labs = {"S1": "rule* - original network (native)", "S2": "best write-only rule (native) - original network (native)",
            "S3": "wtrue (privileged) - net with R*: privileged headroom at the same 5 inputs", "S4": "wtrueP (perfect write) - net with R*"}
    for k, lb in labs.items():
        say(f"  {k} {lb} (adjusted CI): " + " ; ".join(f3(x) for x in sec[k]))
    hp = [-x[0] for x in sec["S3"]]
    if met:
        interp = "a conventional causal write rule already gains >= 0.01 beyond the strongest readout correction; a learned writer must beat rule*"
    elif all(x[0] <= -0.02 and x[2] < 0 for x in sec["S3"]):
        interp = ("a privileged opportunity of at least 0.02 remains that conventional causal rules do not reach: an opportunity for a learned writer "
                  "exists in principle; whether it is learnable from 5 examples is not established")
    elif all(h < 0.01 for h in hp):
        interp = "no meaningful opportunity for any writer at this observation budget after readout correction"
    else:
        interp = "inconclusive"
    say(f"  privileged headroom H_priv: {' / '.join(f'{h:.4f}' for h in hp)}; share of it left after rule*: "
        + " / ".join(f"{dec[f's{s}/remaining_share']:.0%}" for s in SEEDS))
    say(f"  pre-registered interpretation: {interp}" + ("" if confirm else "  [estimation split]"))
    dec.update(primary=prim, primary_met=met, secondary=sec, H_priv=hp, interpretation=interp)
    DEC[f"item6/{sp}"] = dec


# ------------------------------------------------------------------------------------------------ main
def report():
    say("PHASE 12 STAGE 0-E REPORT (pre-registration research/rsi_phase12_stage0e_plan.md). Evaluation only; Stage 0 results and verdicts unchanged.")
    miss = verify()
    if miss:
        say(f"!! {len(miss)} expected outputs missing: report incomplete")
    assert torch.equal(ld(f"{R0}/b/info.pt")[f"sched/abrupt/quad"], SCHED)
    for sp in ("b", "c0"):
        item1(sp)
    for sp in ("b", "c0"):
        item2(sp)
    for sp in ("b", "c0"):
        item3(sp)
    for sp in ("b", "c0"):
        item4(sp)
    for sp in ("b", "c0"):
        item5(sp)
    item6("b", False)
    item6("e0", True)
    open(f"{RE}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(DEC, open(f"{RE}/decisions.json", "w"), indent=1, default=str)


def dryrun():
    """Exercise every report section on split a (the selection split) to catch code errors; nothing from b / c0 / e0 is read."""
    for f in (item1, item2, item3, item4, item5):
        f("a")
    item6("a", False)
    print("DRY RUN OK")


if __name__ == "__main__":
    {"select": select, "verify": lambda: verify(), "report": report, "dryrun": dryrun, "plan2": plan2}[sys.argv[1]]()
