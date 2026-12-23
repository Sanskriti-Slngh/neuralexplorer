"""Phase 4 report: Step A readings, the Step B trigger (as fixed in research/rsi_phase4_log.md), and component tables.

Usage: RSI_OUT=<p4 dir> .venv/bin/python p4_report.py [A|B|final] > report.txt   (writes verdicts_<which>.json)
Early error = mean error after 1 to 3 probe examples; settled = after 10. Gains are in points of a model's own fresh early error.
"""
import json
import os
import sys

import torch

import p4_tasks as T
from p4_model import P4

SEEDS = (0, 1, 2)
FAMS = {"P3": "p3-full", "MoS": "p4-mos", "OM": "p4-om", "TF": "tf", "Bank": "p4-bank", "Bank M=1": "p4-bank1", "Bank fixed features": "p4-bankfix"}
early = lambda e: e[..., 1:4].mean(-1)


def load(p):
    return torch.load(p, weights_only=False) if os.path.exists(p) else None


def boot(x, R=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = x[torch.randint(len(x), (R, len(x)), generator=g)].mean(1)
    return x.mean().item(), m.quantile(0.025).item(), m.quantile(0.975).item()


def gain12(r, kind):
    e = early(r[f"within:{kind}"]["err"])
    return boot((e[:, 0] - e[:, 5]) / e[:, 0].mean())


def stats(r, ref, kind):
    e = early(r[f"within:{kind}"]["err"]).mean(0)
    told = early(ref[f"within:{kind}"]["told"]).mean()
    return {"early0": e[0].item(), "early12": e[5].item(), "gain4": (1 - e[3] / e[0]).item(), "gain12": (1 - e[5] / e[0]).item(),
            "late": ((e[3] - e[5]) / e[0]).item(), "share": ((e[0] - e[5]) / (e[0] - told)).item(), "remaining": ((e[5] - told) / e[0]).item()}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    final = which == "final"
    ref = load(f"{P4}/refs_{'final' if final else 'dev'}.pt")
    KINDS, DEV = (T.FINAL, T.FINAL) if final else (T.TRAIN + T.DEV, T.DEV)
    # Step B and later read eval2.pt where it exists: the Step A models re-evaluated with the fixed probe and swap (log, Step A result)
    names = ("final.pt",) if final else ("eval.pt",) if which == "A" else ("eval2.pt", "eval.pt")
    pick = lambda d: next((load(f"{d}/{n}") for n in names if os.path.exists(f"{d}/{n}")), None)
    M = {}
    for name, fam in FAMS.items():
        rs = [pick(f"{P4}/main_{fam}_{s}") for s in SEEDS]
        if all(r is not None for r in rs):
            M[name] = rs
    b6 = pick(f"{P4}/eval_b6")
    if b6 is not None:
        M["B6 hand-coded"] = [b6]
    print("models:", {k: len(v) for k, v in M.items()})
    V, HARM = {}, {}

    print("\n=== References: early error (told = privileged oracle; GP = fresh; achievable = knows only the kind, after 4 / 12 tasks)")
    testable = []
    for kind in KINDS:
        r = ref[f"within:{kind}"]
        gp, told = early(r["fresh_gp"]).mean().item(), early(r["told"]).mean().item()
        gap = (gp - told) / gp
        ach = {n: early(r[f"achievable_{n}"]).mean().item() for n in (4, 12) if f"achievable_{n}" in r}
        ach_txt = " ".join(f"{n}: {v:.3f}" + ("" if v < gp else " (worse than GP: unknown)") for n, v in ach.items()) or "n/a"
        ok = gap >= 0.05
        if kind in DEV and ok:
            testable.append(kind)
        print(f"{kind:10s} GP {gp:.3f} told {told:.3f} told gap {100 * gap:.0f}% {'testable' if ok else 'NOT testable'} | achievable {ach_txt}"
              f" | GP settled {r['fresh_gp'][:, 10].mean():.3f} told settled {r['told'][:, 10].mean():.3f}")
    V["testable_dev"] = testable

    if final:
        V["entry"] = {}
    else:
      print("\n=== Entry check: fresh settled error <= max(0.15, 1.25 x GP settled) on every training kind")
      lim = {k: max(0.15, 1.25 * ref[f"within:{k}"]["fresh_gp"][:, 10].mean().item()) for k in T.TRAIN}
      V["entry"] = {}
      for name, rs in M.items():
          errs = [{k: r[f"within:{k}"]["err"][:, 0, 10].mean().item() for k in T.TRAIN} for r in rs]
          ok = all(e[k] <= lim[k] for e in errs for k in T.TRAIN)
          V["entry"][name] = ok
          print(f"{name:20s} {'enters' if ok else 'FAILS '} " + " ".join(f"{k} {'/'.join(f'{e[k]:.3f}' for e in errs)} (<= {lim[k]:.3f})" for k in T.TRAIN))

    print("\n=== Experience: gain after 4 and 12 tasks; share of the told gap closed; remaining gap (seeds)")
    S = {}
    for name, rs in M.items():
        for kind in KINDS:
            S[(name, kind)] = [stats(r, ref, kind) for r in rs]
            st = S[(name, kind)]
            f = lambda key, p=100: "/".join(f"{p * x[key]:.0f}" for x in st)
            e0 = "/".join(f"{x['early0']:.3f}" for x in st)
            print(f"{kind:10s} {name:20s} early0 {e0} gain4 {f('gain4')} gain12 {f('gain12')} late {f('late')}"
                  f" | share of told gap {f('share')}% remaining {f('remaining')}")

    if which == "A" and all(k in M for k in ("P3", "MoS", "B6 hand-coded")):
        print("\n=== Step A readings (fixed before training)")
        r1 = all(abs(sum(x["gain12"] for x in S[("P3", k)]) / 3 - S[("B6 hand-coded", k)][0]["gain12"]) <= 0.02 for k in testable) and bool(testable)
        mos_beats = [k for k in testable if all(gain12(M["MoS"][i], k)[1] > gain12(M["P3"][i], k)[2] for i in range(3))]
        transfer = [k for k in testable if all(max(S[("P3", k)][i]["share"], S[("MoS", k)][i]["share"]) >= 0.5 for i in range(3))]
        trig = [k for k in testable if all(
            max(S[("P3", k)][i]["share"], S[("MoS", k)][i]["share"]) < 0.5 and
            min(S[("P3", k)][i]["remaining"], S[("MoS", k)][i]["remaining"]) >= 0.10 for i in range(3))]
        V.update(p3_like_b6=r1, mos_beats_p3=mos_beats, transfer=transfer, trigger_kinds=trig, trigger=len(trig) >= 2, stop=not testable)
        print(f"  testable development kinds: {testable}")
        print(f"  P3 within 2 points of B6 on every testable kind: {r1}")
        print(f"  MoS beats P3 (intervals, all seeds) on: {mos_beats}  -> {'MET' if len(mos_beats) >= 2 else 'not met'}")
        print(f"  P3 or MoS closes >= 50% of the told gap (all seeds) on: {transfer}  -> {'MET' if len(transfer) >= 2 else 'not met'}")
        print(f"  Step B trigger kinds (best of P3/MoS < 50% and remaining >= 0.10, all seeds): {trig}  -> {'TRIGGERED' if len(trig) >= 2 else 'not triggered'}")

    if not final:
      print("\n=== Harm after 8 tasks of relu/tree/sine, then a development kind: announced early (% of fresh), unannounced settled")
      for name, rs in M.items():
          cells = []
          for k in T.DEV:
              ann = [sum((early(r[f"switch:{o}/{k}/announced"]["err"][:, 1]).mean() / early(r[f"switch:{o}/{k}/announced"]["err"][:, 0]).mean() - 1).item()
                         for o in ("relu", "tree", "sine")) / 3 for r in rs]
              un = [sum((r[f"switch:{o}/{k}/unannounced"]["err"][:, 1, 10] - r[f"switch:{o}/{k}/unannounced"]["err"][:, 0, 10]).mean().item()
                        for o in ("relu", "tree", "sine")) / 3 for r in rs]
              HARM.setdefault(name, {})[k] = (ann, un)
              cells.append(f"{k} {'/'.join(f'{100 * a:.1f}' for a in ann)}% {'/'.join(f'{u:+.3f}' for u in un)}")
          print(f"{name:20s} " + " | ".join(cells))

    print("\n=== Editor swap on identical fresh targets (% of fresh early error): strategy effect with K fresh / K experienced; knowledge effect;"
          " matched probe (mechanism) for every model")
    SW = {}
    for name, rs in M.items():
        for kind in KINDS:
            line = []
            e0 = [early(r[f"within:{kind}"]["err"][:, 0]).mean() for r in rs]
            if "Kfresh/Sfresh" in rs[0][f"within:{kind}"]:
                se = lambda K, r, e: ((early(r[f"within:{kind}"][f"{K}/Sfresh"]) - early(r[f"within:{kind}"][f"{K}/Sexp"])).mean() / e).item()
                ke = lambda r, e: ((early(r[f"within:{kind}"]["Kfresh/Sexp"]) - early(r[f"within:{kind}"]["Kexp/Sexp"])).mean() / e).item()
                line.append("strategy " + "/".join(f"{100 * se('Kfresh', r, e):.0f},{100 * se('Kexp', r, e):.0f}" for r, e in zip(rs, e0)))
                line.append("knowledge " + "/".join(f"{100 * ke(r, e):.0f}" for r, e in zip(rs, e0)))
                if "slot0" in rs[0][f"within:{kind}"]:  # one-slot swap: fresh bank + experienced slot j, experienced knowledge
                    W = rs[0][f"within:{kind}"]
                    js = sorted(int(k[4:]) for k in W if k.startswith("slot"))
                    shares = []
                    for r in rs:
                        w = r[f"within:{kind}"]
                        base = early(w["Kexp/Sfresh"]).mean()
                        tot = (base - early(w["Kexp/Sexp"]).mean()).item()
                        best = max((base - early(w[f"slot{j}"]).mean()).item() for j in js)
                        shares.append((tot, best))
                    SW[(name, kind)] = shares
                    line.append("best one slot / strategy (exp K) " + "/".join(f"{b / t:.2f}" if abs(t) > 1e-9 else "n/a" for t, b in shares))
            mech = [((e - early(r[f"within:{kind}"]["probe"]).mean()) / e).item() for r, e in zip(rs, e0)]
            line.append("probe mechanism " + "/".join(f"{100 * x:.0f}" for x in mech))
            print(f"{kind:10s} {name:20s} " + "  ".join(line))

    if which == "B" and "Bank" in M and "MoS" in M and "B6 hand-coded" in M:
        print("\n=== Step B criteria for the bank (fixed before Step B training; all seeds)")
        c1 = V["entry"].get("Bank", False)
        c2 = all(HARM["Bank"][k][0][i] < 0.05 and HARM["Bank"][k][1][i] < 0.05 for k in testable for i in range(3))
        closes = [k for k in testable if all(S[("Bank", k)][i]["share"] >= 0.5 for i in range(3))]
        c3 = len(closes) >= 2
        above = [k for k in closes if all(gain12(M["Bank"][i], k)[1] > max(gain12(M["MoS"][i], k)[2], gain12(M["B6 hand-coded"][0], k)[2])
                                         for i in range(3))]
        c4 = c3 and set(above) == set(closes)
        one = [k for k in closes if all(t > 0 and b >= 0.5 * t for t, b in SW.get(("Bank", k), [(0, 0)] * 3))]
        c5 = c3 and set(one) == set(closes)
        print(f"  1 entry check passes: {c1}")
        print(f"  2 no harm after a switch on every testable development kind: {c2}")
        print(f"  3 closes >= 50% of the told gap on >= 2 testable development kinds: {c3} (kinds: {closes})")
        print(f"  4 gain interval above MoS and B6 on those kinds: {c4 if c3 else 'not reached'} (kinds above: {above})")
        print(f"  5 one slot holds >= half the strategy effect on those kinds: {c5 if c3 else 'not reached'} (kinds: {one})")
        ok = all((c1, c2, c3, c4, c5))
        print(f"  -> the bank {'SUCCEEDS' if ok else 'does NOT succeed'}")
        V["stepB"] = dict(entry=c1, no_harm=c2, closes=closes, above=above, one_slot=one, success=ok)
        print("\n=== Step B readings: gain after 12 tasks, seed means, points of own fresh early error (within 2 points -> 'same')")
        V["readings"] = {}
        for other in ("OM", "Bank M=1", "Bank fixed features"):
            if other not in M:
                continue
            d = {k: 100 * (sum(x["gain12"] for x in S[("Bank", k)]) - sum(x["gain12"] for x in S[(other, k)])) / 3 for k in KINDS}
            same = all(abs(v) <= 2 for v in d.values())
            V["readings"][other] = dict(diff=d, same=same)
            print(f"  bank minus {other:20s}: " + " ".join(f"{k} {v:+.1f}" for k, v in d.items()) + f"  -> {'same on every kind' if same else 'differs'}")

    print("\n=== Compute and memory (training CPU hours per run; trained weights)")
    for name, fam in FAMS.items():
        ds = [f"{P4}/main_{fam}_{s}/done.json" for s in SEEDS]
        if all(os.path.exists(d) for d in ds):
            L = [json.load(open(d)) for d in ds]
            print(f"{name:20s} CPU h {[round(l['cpu_seconds'] / 3600, 2) for l in L]} weights {L[0]['params']} lr {L[0]['lr']}")
    json.dump(V, open(f"{P4}/verdicts_{which}.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
