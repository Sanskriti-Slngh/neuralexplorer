"""Phase 3 Stage 1 report: the four success criteria fixed in research/rsi_phase3_log.md, and comparison tables.

Usage: RSI_OUT=<p3 dir> .venv/bin/python p3_report.py [STEM]   (STEM main: the 20,000-step runs)
Writes results/rsi/p3/report_STEM.txt (to stdout) and verdicts_STEM.json.
"""
import glob
import json
import os
import sys

import torch

import p2_rules as Q
from p2_eval import SWITCH_N
from p2_tasks import HELD_OUT
from p3_model import P3

P2 = os.path.normpath(os.path.join(P3, "../p2"))
SEEDS = (0, 1, 2)
SAT_TESTS = (("within", "plane"), ("linked", "ellipse"), ("linked", "mix"))
ALL_SAT = SAT_TESTS + (("within", "two-lines"), ("within", "offset-line"), ("within", "ellipsoid"))
GAIN_KINDS = ("mean", "line", "plane")
ci = lambda b, p=1, d=3: f"{p * b[0]:.{d}f} [{p * b[1]:.{d}f}, {p * b[2]:.{d}f}]"


def load(path):
    return torch.load(path, weights_only=False) if os.path.exists(path) else None


def ideal():
    out = {"tests": {}}
    for f in glob.glob(f"{P2}/ideal_within_*.pt") + glob.glob(f"{P2}/ideal_linked_*.pt"):
        out["tests"].update(torch.load(f, weights_only=False)["tests"])
    return out


def harm_avg(r, mode, part, n=8):
    """Harm after n old tasks, averaged over old kinds and held-out kinds, with an interval (as p2_rules.harm, all kinds pooled)."""
    i, j = SWITCH_N.index(n), {"early": 1, "settled": 2}[part]
    cols = [torch.stack([c["tri"][:, 0, j], c["tri"][:, i, j]], 1) for c in
            (r["switch"][f"{o}/{k}/{mode}"] for o in Q.OLD for k in HELD_OUT)]

    def f(*m):
        d = sum(a[1] - a[0] for a in m)
        return d / sum(a[0] for a in m) if part == "early" else d / len(m)
    return Q.boot(f, *cols)


def gain_avg(r, kinds=GAIN_KINDS, n=12):
    return sum(Q.gain(r, "within", k, n)[0] for k in kinds) / len(kinds)


def models():
    M = {}
    M["full"] = [load(f"{P3}/main_full_switch_{s}/eval.pt") for s in SEEDS]
    M["B2 fixed editor"] = [load(f"{P3}/main_fixed_switch_{s}/eval.pt") for s in SEEDS]
    M["B4 Gated DeltaNet"] = [load(f"{P3}/main_gdelta_switch_{s}/eval.pt") for s in SEEDS]
    M["B6 hand-coded"] = [load(f"{P3}/eval_sp-hand/eval.pt")]
    for v, name in (("const", "L2 constant rate"), ("rate", "L3 self-set rate"), ("gate", "L4 + gate"), ("shared", "shared memory")):
        M[name] = [load(f"{P3}/main_{v}_switch_{s}/eval.pt") for s in SEEDS]
    for d, name in (("init", "diag: untrained"), ("hrate", "diag: hand rates"), ("tau1", "diag: tau 1"), ("noedit", "diag: editor off"),
                    ("hrate_tau1_noedit", "diag: all three")):
        M[name] = [load(f"{P3}/diag_{d}/eval.pt")]
    for mode in ("reset", "carry", "mark"):
        M[f"B1 LoRA {mode}"] = [load(p) for s in SEEDS for p in glob.glob(f"{P3}/eval_lora-{mode}-{s}-*/eval.pt")]
    for a, name in (("delta", "DeltaNet"), ("srwm", "SRWM"), ("tf", "Transformer")):
        M[f"P2 {name} 20k"] = [load(f"{P2}/main_{a}_switch_{s}/eval.pt") for s in SEEDS]
        M[f"P2 {name} 40k"] = [load(f"{P2}/double_{a}_switch_{s}/eval.pt") for s in SEEDS]
    return {k: v for k, v in M.items() if v and all(x is not None for x in v)}


def criteria(M, I):
    full, b2, b4 = M.get("full"), M.get("B2 fixed editor"), M.get("B4 Gated DeltaNet")
    tf_ref = sum(gain_avg(r) for r in M["P2 Transformer 20k"]) / 3
    V = {"tf_reference_gain": tf_ref}
    c1 = all(Q.competent(r)["enters"] for r in full)
    per = [Q.transfer_seed(r) for r in full]
    none_all = all(p[k]["label"] == "none" for p in per for k in HELD_OUT)
    kept = [gain_avg(r) for r in full]
    c2 = c1 and none_all and all(g >= tf_ref for g in kept)
    sat = {f"{g}:{k}": Q.saturation(full, I, g, k) for g, k in SAT_TESTS}
    c3_tests = [t for t, v in sat.items() if v["verdict"] == "keeps improving"]
    c3 = c1 and bool(c3_tests)
    beat = {}
    if c2:
        H = {m: [[harm_avg(r, "announced", "early"), harm_avg(r, "unannounced", "settled")] for r in M[m]] for m in ("full", "B2 fixed editor", "B4 Gated DeltaNet")}
        beat["harm"] = all(H["full"][i][j][2] < min(H[o][i][j][1] for o in ("B2 fixed editor", "B4 Gated DeltaNet"))
                           for i in range(3) for j in range(2))
    for t in c3_tests:
        g, k = t.split(":")
        sh = {m: Q.saturation(M[m], I, g, k)["seeds"] for m in ("B2 fixed editor", "B4 Gated DeltaNet")}
        beat[t] = all(sat[t]["seeds"][i]["train"][1] > max(sh[o][i]["train"][2] if "train" in sh[o][i] else -1e9 for o in sh)
                      for i in range(3))
    c4 = any(beat.values())
    V.update(c1=c1, c2=c2, c3=c3, c4=c4, success=c1 and c2 and c3 and c4, harm_labels=[{k: p[k]["label"] for k in HELD_OUT} for p in per],
             kept_gain=kept, saturation={t: {"verdict": v["verdict"], "share": [s.get("train") for s in v["seeds"]]} for t, v in sat.items()},
             beats=beat)
    return V


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "main"
    M, I = models(), ideal()
    print("models:", {k: len(v) for k, v in M.items()})
    V = criteria(M, I) if "full" in M and "B2 fixed editor" in M and "B4 Gated DeltaNet" in M else {}
    if V:
        print("\n=== Stage 1 criteria (fixed before training)")
        for c, txt in (("c1", "entry check, all seeds"), ("c2", "harm solved and gain kept"), ("c3", "keeps improving on plane / linked"),
                       ("c4", "beats B2 and B4 on a test where c2 or c3 holds")):
            print(f"  {txt:50s} {'MET' if V[c] else 'not met'}")
        print(f"  {'STAGE 1 SUCCESS' if V['success'] else 'STAGE 1 FAILS'}")
        print("  harm labels per seed:", V["harm_labels"])
        print(f"  gain kept (mean/line/plane, n=12): {[round(x, 3) for x in V['kept_gain']]} against Transformer 20k {V['tf_reference_gain']:.3f}")
        for t, v in V["saturation"].items():
            print(f"  {t:16s} {v['verdict']:26s} share of training-kinds ideal's late gain: {[ci(s, 100, 0) if s else None for s in v['share']]}")
        print("  beats B2 and B4:", V["beats"])

    print("\n=== All models: entry, harm after 8 old tasks (announced early %, unannounced settled), gains after 12 tasks (%)")
    for name, rs in M.items():
        ent = ["%.3f" % max(v for k, v in Q.competent(r)["error"].items() if k not in HELD_OUT) for r in rs]
        ha = [harm_avg(r, "announced", "early") for r in rs]
        hu = [harm_avg(r, "unannounced", "settled") for r in rs]
        gains = {k: "/".join(f"{100 * Q.gain(r, 'within', k, 12)[0]:.0f}" for r in rs) for k in ("mean", "line", "plane", "two-lines", "offset-line", "ellipsoid")}
        lk = "/".join(f"{100 * Q.gain(r, 'linked', 'ellipse', 12)[0]:.0f}" for r in rs)
        print(f"{name:22s} entry {'/'.join(ent)} | harm early {'/'.join(f'{100 * h[0]:.1f}' for h in ha)}%  settled {'/'.join(f'{h[0]:+.3f}' for h in hu)}"
              f" | " + " ".join(f"{k} {v}" for k, v in gains.items()) + f" linked-ellipse {lk}")

    print("\n=== Saturation: late gain as % of the training-kinds ideal's late gain (verdict over seeds)")
    for g, k in ALL_SAT:
        for name, rs in M.items():
            v = Q.saturation(rs, I, g, k)
            print(f"{g}:{k:12s} {name:22s} {v['verdict']:26s} " + " | ".join(
                (f"late {ci(p['late'], 100, 0)}" + (f" ideal-share {ci(p['train'], 100, 0)}" if 'train' in p else "")) for p in v["seeds"]))

    print("\n=== Knowledge or mechanism (matched probe), % of fresh early error, per seed: total / mechanism / knowledge")
    for g, k in (("within", "line"), ("within", "plane"), ("within", "two-lines"), ("linked", "ellipse"), ("switch", "line/two-lines/announced")):
        for name, rs in M.items():
            if g == "switch" and name.startswith("B6"):
                pass
            try:
                ms = [Q.mechanism(r, g, k) for r in rs]
            except Exception as e:  # models evaluated without probes
                continue
            f = lambda n: "/".join(f"{100 * m[n][0]:.0f}" for m in ms)
            print(f"{g}:{k:26s} {name:22s} total {f('total')} mechanism {f('mechanism')} knowledge {f('knowledge')} same sign {[m['consistent_sign'] for m in ms]}")
    json.dump(V, open(f"{P3}/verdicts_{stem}.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
