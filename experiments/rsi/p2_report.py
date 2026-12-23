"""Phase 2 tables and verdicts.  Usage: .venv/bin/python p2_report.py [main|double] > report.txt
Reads eval.pt (one per run), curve_*.pt (one per checkpoint), ideal_*.pt. Writes verdicts_<which>.json."""
import glob
import json
import os
import sys

import torch

import p2_rules as Q
from p2_eval import AFTER_R, LINK_F, SWITCH_N, WITHIN_N
from p2_lists import ARCHS, OUT, SEEDS
from p2_tasks import HELD_OUT

NAME = {"srwm": "SRWM", "delta": "DeltaNet", "tf": "Transformer"}
LATE_TESTS = (("within", "plane"), ("within", "two-lines"), ("within", "ellipsoid"), ("within", "offset-line"),
              ("linked", "ellipse"), ("linked", "mix"))
ci = lambda b, p=1: f"{p * b[0]:.{0 if p == 100 else 3}f} [{p * b[1]:.{0 if p == 100 else 3}f}, {p * b[2]:.{0 if p == 100 else 3}f}]"


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "main"
    load = lambda n: torch.load(f"{OUT}/{n}/eval.pt", weights_only=False)
    R = {(a, c): [load(f"{which if c == 'switch' else 'main'}_{a}_{c}_{s}") for s in SEEDS] for a in ARCHS for c in ("switch", "stay")
         if all(os.path.exists(f"{OUT}/{which if c == 'switch' else 'main'}_{a}_{c}_{s}/eval.pt") for s in SEEDS)}
    ideal = {"tests": {}}
    for f in glob.glob(f"{OUT}/ideal_within_*.pt") + glob.glob(f"{OUT}/ideal_linked_*.pt"):
        ideal["tests"].update(torch.load(f, weights_only=False)["tests"])
    V = {}

    print("=== Achievable improvement: ideal learners, share of fresh early error removed, %")
    for t, x in sorted(ideal["tests"].items()):
        for who in ("ceiling", "train"):
            e = x[who][..., 1:4].mean(-1)
            row = [Q.boot(lambda m: 1 - m[1] / m[0], e[:, [0, i]]) for i in range(1, len(x["points"]))]
            print(f"{t:20s} {who:8s} fresh {e[:, 0].mean():.3f} | " + "  ".join(f"n={p}: {ci(b, 100)}" for p, b in zip(x["points"][1:], row))
                  + f" | late {ci(Q.ideal_late(ideal, t, who), 100)}")

    print("\n=== Entry check: fresh settled error (must be below 0.15)")
    for (a, c), rs in R.items():
        for s, r in enumerate(rs):
            k = Q.competent(r)
            print(f"{NAME[a]:12s} {c:6s} seed {s} {'enters' if k['enters'] else 'FAILS '} " + " ".join(f"{n} {v:.3f}" for n, v in k["error"].items()))

    print("\n=== Within-family and linked gains, share of fresh early error removed, %, seeds 0 1 2")
    for g, k in LATE_TESTS + (("within", "line"), ("within", "mean"), ("within", "none")):
        pts = WITHIN_N if g == "within" else tuple(3 * f for f in LINK_F)
        for (a, c), rs in R.items():
            print(f"{g}:{k:12s} {NAME[a]:12s} {c:6s} " + "  ".join(
                f"n={n}: " + "/".join(f"{100 * Q.gain(r, g, k, n)[0]:.0f}" for r in rs) for n in pts[1:]))

    print("\n=== 1. Negative transfer after 8 old tasks, averaged over old kinds")
    for a in ARCHS:
        for c in ("stay", "switch"):
            if (a, c) not in R or (a, "stay") not in R:
                continue
            v = V[f"transfer/{a}/{c}"] = Q.transfer(R[a, c], R[a, "stay"])
            print(f"\n{NAME[a]} {c}: {v['verdict'].upper()}  harm in {v['harm_in']}  none in {v['no_harm_in']}  grows in {v['grows']}  "
                  f"kept gain {[round(x, 2) for x in v['kept_gain']]}")
            for k in HELD_OUT:
                for s, p in enumerate(v["seeds"]):
                    e = p[k]
                    print(f"   {k:12s} seed {s} announced early {ci(e['announced_early'], 100)}%  unannounced settled +{ci(e['unannounced_settled'])}  {e['label']}")
            for n in SWITCH_N[1:]:
                print(f"   after {n} old tasks, mean of kinds and seeds: announced early "
                      f"{100 * sum(Q.harm(r, k, 'announced', 'early', n)[0] for r in R[a, c] for k in HELD_OUT) / 9:.1f}%, unannounced settled "
                      f"{sum(Q.harm(r, k, 'unannounced', 'settled', n)[0] for r in R[a, c] for k in HELD_OUT) / 9:.3f}")
            for old in Q.OLD:
                z = [torch.stack([r["switch"][f"{old}/{k}/{m}"]["tri"][:, -1] - r["switch"][f"{old}/{k}/{m}"]["tri"][:, 0] for k in HELD_OUT
                                  for r in R[a, c]]).mean((0, 1)).tolist() for m in ("announced", "unannounced")]
                print(f"   old kind {old:6s} added error (start, early, settled): announced {[round(x, 3) for x in z[0]]} unannounced {[round(x, 3) for x in z[1]]}")

    print("\n=== 2. Saturation: late gain, % of fresh error; then share of each ideal's late gain")
    for g, k in LATE_TESTS:
        for (a, c), rs in R.items():
            v = V[f"saturation/{a}/{c}/{g}:{k}"] = Q.saturation(rs, ideal, g, k)
            print(f"{g}:{k:12s} {NAME[a]:12s} {c:6s} {v['verdict'].upper():26s} " + " | ".join(
                f"late {ci(p['late'], 100)}" + "".join(f" {w} {ci(p[w], 100)}" for w in ("ceiling", "train") if w in p) for p in v["seeds"]))

    print("\n=== 3. DeltaNet recovery against the Transformer, settled error after an unannounced switch")
    if all((a, c) in R for a in ("delta", "tf") for c in ("stay", "switch")):
        v = V["recovery/delta"] = Q.recovery(R["delta", "switch"], R["tf", "switch"], R["delta", "stay"], R["tf", "stay"])
        print(v["verdict"].upper(), "switch:", [ci(x) for x in v["switch"]], "stay:", [ci(x) for x in v["stay"]])
    for (a, c), rs in R.items():
        for m in ("announced", "unannounced"):
            cells = [r["switch"][f"{o}/{k}/{m}"] for r in rs for o in Q.OLD for k in HELD_OUT]
            avg = lambda f: sum(f(x) for x in cells) / len(cells)
            e = torch.stack([x["all"][:, [0, -1]].mean(0) for x in cells]).mean(0)
            af = torch.stack([x["after"].mean(0) for x in cells]).mean(0)
            line = f"{NAME[a]:12s} {c:6s} {m:11s} error after 0..6 examples: experienced " + " ".join(f"{q:.2f}" for q in e[1]) + " | fresh " + \
                " ".join(f"{q:.2f}" for q in e[0]) + " | settled excess after more tasks " + \
                " ".join(f"{r}: {af[0, i, 2] - af[1, i, 2]:+.3f}" for i, r in enumerate(AFTER_R))
            if "window" in cells[0]:
                line += f" | 16-example window: settled excess {avg(lambda x: (x['window'][:, 2] - x['tri'][:, 0, 2]).mean().item()):+.3f}, early " \
                        f"{avg(lambda x: (x['window'][:, 1] - x['tri'][:, 0, 1]).mean().item()):+.3f}"
            print(line)

    print("\n=== Knowledge or mechanism? Share of fresh early error removed (+) or added (-), %, per seed")
    cells = [("within", k) for k in ("mean", "line", "plane") + HELD_OUT] + [("linked", "ellipse")] + \
            [("switch", f"{o}/{k}/announced") for o in Q.OLD for k in HELD_OUT]
    for g, k in cells:
        for (a, c), rs in R.items():
            ms = [Q.mechanism(r, g, k) for r in rs]
            V[f"mechanism/{a}/{c}/{g}:{k}"] = ms
            f = lambda n: "/".join(f"{100 * m[n][0]:.0f}" for m in ms)
            print(f"{g}:{k:32s} {NAME[a]:12s} {c:6s} total {f('total')}  mechanism {f('mechanism')}  knowledge {f('knowledge')}  same sign on every target "
                  f"{[m['consistent_sign'] for m in ms]}  oversize {max(m['oversize'] for m in ms):.2f}")

    print("\n=== Simple fix: restart the memory every 4 tasks (average over 0 to 3 tasks of memory), and the 16-example window")
    for (a, c), rs in R.items():
        mean = lambda xs: sum(xs) / len(xs)
        hist = [0, 1, 2, 3]
        e = mean([0 if not n else Q.harm(r, k, "announced", "early", n)[0] for r in rs for k in HELD_OUT for n in hist])
        u = mean([0 if not n else Q.harm(r, k, "unannounced", "settled", n)[0] for r in rs for k in HELD_OUT for n in hist])
        g = {k: mean([0 if not n else Q.gain(r, "within", k, n)[0] for r in rs for n in hist]) for k in ("line", "plane", "two-lines")}
        full = {k: mean([Q.gain(r, "within", k, 12)[0] for r in rs]) for k in g}
        print(f"{NAME[a]:12s} {c:6s} harm early {100 * e:.1f}% settled {u:.3f}; gain kept " +
              ", ".join(f"{k} {100 * g[k]:.0f}% of {100 * full[k]:.0f}%" for k in g))

    print("\n=== Learning curves: step, validation loss, then fresh settled | gain n=12 | harm, averages over seeds")
    for (a, c) in R:
        d = [f"{OUT}/{which if c == 'switch' else 'main'}_{a}_{c}_{s}" for s in SEEDS]
        logs = [json.load(open(x + "/done.json")) for x in d]
        print(f"{NAME[a]} {c}: CPU hours {[round(l['cpu_seconds'] / 3600, 2) for l in logs]}, weights {logs[0]['params']}")
        for i, (step, _) in enumerate(logs[0]["val"]):
            row = f"   {step:6d} val " + "/".join(f"{l['val'][i][1]:.3f}" for l in logs)
            fs = [f"{x}/curve_{step:06d}.pt" for x in d]
            if all(os.path.exists(f) for f in fs):
                cs = [torch.load(f, weights_only=False) for f in fs]
                early = lambda t: t[..., 1:4].mean(-1)
                G = lambda g, k: "/".join(f"{100 * (1 - early(x[g][k])[-1] / early(x[g][k])[0]):.0f}" for x in cs)
                H = lambda m, j: "/".join(f"{sum(j(x['switch'][f'line/{k}/{m}']) for k in HELD_OUT) / 3:.2f}" for x in cs)
                row += " | settled " + "/".join(f"{x['within']['line'][0, 6]:.3f}" for x in cs) + f" | gain line {G('within', 'line')} plane {G('within', 'plane')} " \
                    f"two-lines {G('within', 'two-lines')} ellipse {G('linked', 'ellipse')} | harm after line: announced early " + \
                    H("announced", lambda t: (early(t)[1] / early(t)[0] - 1).item()) + " unannounced settled " + H("unannounced", lambda t: (t[1, 6] - t[0, 6]).item())
            print(row)
    json.dump(V, open(f"{OUT}/verdicts_{which}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
