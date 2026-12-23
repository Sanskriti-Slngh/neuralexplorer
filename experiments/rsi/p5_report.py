"""Phase 5 Part 1 and pilot report. Usage: .venv/bin/python p5_report.py  -> results/rsi/p5/report.txt, verdicts.json

Error measures as Phase 4: early = mean error after 1-3 probe examples, settled = after 10; error / D.
U(n) = (e(0) - e(n)) / (e(0) - B_train(n)): the model's own gain as a share of the gain available to the Bayes learner with the
training prior; computed per seed on the 200 streams that have Bayes references, then averaged over seeds; 95% intervals by
bootstrap over streams (the same resampled streams for the model and the reference).
Readings (fixed in research/rsi_phase5_plan.md before any Phase 5 data):
  insufficient experience   available gain (e(0) - B(n)) / e(0) < 5%
  failure to use experience available gain >= 10% and U(n) < 50%
  plateau                   U(12) - U(100) >= 10 points while B(100) < B(12)
  mechanism, not knowledge  warm-started fit's U at least 10 points above the bank's U (bank only)
  a reading counts only if all 3 seeds satisfy it.
"""
import json
import os

import torch

R5 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p5"))
P4 = os.path.normpath(os.path.join(R5, "../p4"))
POINTS = (0, 1, 4, 8, 12, 25, 50, 100)
KINDS = ("relu", "sine", "relu-wide", "sine-two", "tree", "mixture")
BKINDS = ("relu", "sine", "relu-wide", "sine-two", "tree")
FAM = ("p4-bank", "p4-bankfix", "p4-om", "tf")
NAME = {"p4-bank": "bank", "p4-bankfix": "fixed-feature bank", "p4-om": "online mixture", "tf": "Transformer"}
NB, NSUB = 400, 200
early = lambda e: e[..., 1:4].mean(-1)
settled = lambda e: e[..., 10]
L = []


def say(*a):
    L.append(" ".join(str(x) for x in a))


def load(p):
    return torch.load(p, weights_only=False) if os.path.exists(p) else None


def bayes(kind):
    parts = [load(f"{R5}/bayes/{kind}_{f}.pt") for f in (0, 100)]
    if any(p is None for p in parts):
        return None
    return {k: torch.cat([p[k] for p in parts]) for k in ("B_train", "B_kind", "told", "post_kind")}


def boot_idx(n, g):
    return torch.randint(n, (NB, n), generator=g)


def U(e_model, b, idx=None):
    """e_model [N, P, 11], b [N, P, 11] on the same streams -> U [P] (or [NB, P] with bootstrap indices idx [NB, N])."""
    em, bb = early(e_model), early(b)
    if idx is not None:
        em, bb = em[idx].mean(1), bb[idx].mean(1)
        return (em[..., :1] - em) / (em[..., :1] - bb)
    em, bb = em.mean(0), bb.mean(0)
    return (em[:1] - em) / (em[:1] - bb)


def pct(x):
    return f"{100 * x:5.1f}"


def main():
    g = torch.Generator().manual_seed(0)
    ev = {(f, s): load(f"{R5}/eval/{f}-{s}.pt") for f in FAM for s in (0, 1, 2)}
    have = {k: v for k, v in ev.items() if v is not None}
    B = {k: bayes(k) for k in BKINDS}
    verdicts = {}
    say("PHASE 5 PART 1: long-horizon diagnostic on the Phase 4 checkpoints (20,000 steps, seeds 0-2; original modes)")
    say(f"evaluations present: {len(have)}/12; Bayes references: {[k for k, v in B.items() if v is not None]}")
    # ---------------------------------------------------------------- validity of the references
    say("\n== 1. Validity of the Bayes reference")
    tr = load(f"{R5}/bayes/tree_0.pt")
    if tr is not None and len(tr["exact_tree"]):
        d = (early(tr["B_kind"]) - early(tr["exact_tree"])).mean(0)
        say("tree: particle method minus exact enumeration (64 skeletons), mean early error per n:", [round(v, 4) for v in d.tolist()])
    for k in BKINDS:
        c, b = load(f"{R5}/bayes/conv_{k}.pt"), B[k]
        if c is not None and b is not None:
            for name in ("B_train", "B_kind"):
                d = (early(c[name]) - early(b[name][:20])).mean(0)
                say(f"{k:9s} {name}: K=4096 x 8 sweeps minus K=1024 x 4 sweeps (20 streams), mean early per n:", [round(v, 3) for v in d.tolist()])
    for k in BKINDS:
        b = B[k]
        if b is None:
            continue
        told = early(b["told"]).mean().item()
        say(f"{k:9s} told {told:.3f} | B_kind", [round(v, 3) for v in early(b["B_kind"]).mean(0).tolist()],
            "| B_train", [round(v, 3) for v in early(b["B_train"]).mean(0).tolist()],
            "| P(true kind) under the training prior" if k in ("relu", "sine", "tree") else "| P(most likely training kind)",
            [round(v, 2) for v in (b["post_kind"][:, :, ("relu", "tree", "sine", "line", "plane").index(k)] if k in ("relu", "sine", "tree") else b["post_kind"].max(-1).values).mean(0).tolist()])
    # ---------------------------------------------------------------- adaptation curves
    say("\n== 2. Adaptation: early error after n tasks of 5 examples (500 streams, mean of seeds); gain = % of own fresh error")
    say("   points:", POINTS, "(Transformer beyond 12 tasks: last 12 tasks only)")
    for k in KINDS:
        say(f"-- {k}")
        for f in FAM:
            es = [early(have[(f, s)][f"within:{k}"]["err"]).mean(0) for s in (0, 1, 2) if (f, s) in have]
            if not es:
                continue
            e = torch.stack(es).mean(0)
            gain = (e[0] - e) / e[0]
            st = torch.stack([settled(have[(f, s)][f"within:{k}"]["err"]).mean(0) for s in (0, 1, 2) if (f, s) in have]).mean(0)
            say(f"   {NAME[f]:20s} early", [round(v, 3) for v in e.tolist()], "gain%", [round(100 * v, 1) for v in gain.tolist()],
                "settled", [round(v, 3) for v in st.tolist()])
    # ---------------------------------------------------------------- U(n) and readings
    say("\n== 3. Use of available experience: U(n) = own gain / gain available to Bayes with the training prior (200 streams)")
    say("   columns n =", POINTS[1:], "; [95% interval] at n = 100; avail = (e(0) - B_train(n)) / e(0)")
    for k in BKINDS:
        b = B[k]
        if b is None:
            continue
        say(f"-- {k}" + ("" if k in ("relu", "sine", "tree") else "   (development kind: B_train is the optimal learner of a misspecified prior)"))
        for f in FAM:
            per = []
            for s in (0, 1, 2):
                if (f, s) not in have:
                    continue
                em = have[(f, s)][f"within:{k}"]["err"][:NSUB]
                u = U(em, b["B_train"])
                uk = U(em, b["B_kind"])
                ub = U(em, b["B_train"], boot_idx(NSUB, g))
                e0 = early(em).mean(0)[0]
                avail = (e0 - early(b["B_train"]).mean(0)) / e0
                per.append(dict(u=u, uk=uk, ub=ub, avail=avail))
            if not per:
                continue
            u = torch.stack([p["u"] for p in per]).mean(0)
            uk = torch.stack([p["uk"] for p in per]).mean(0)
            ub = torch.stack([p["ub"] for p in per]).mean(0)
            av = torch.stack([p["avail"] for p in per]).mean(0)
            lo, hi = ub[:, -1].quantile(0.025).item(), ub[:, -1].quantile(0.975).item()
            say(f"   {NAME[f]:20s} U%", [round(100 * v, 1) for v in u[1:].tolist()], f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                "| vs B_kind", [round(100 * v, 1) for v in uk[1:].tolist()], "| avail%", [round(100 * v, 1) for v in av[1:].tolist()])
            for i, n in enumerate(POINTS):
                if n == 0:
                    continue
                ins = all(p["avail"][i] < 0.05 for p in per)
                fail = all(p["avail"][i] >= 0.10 and p["u"][i] < 0.5 for p in per)
                verdicts[f"{f}/{k}/n{n}"] = "insufficient experience" if ins else "failure to use experience" if fail else "neither (or seeds disagree)"
            i12, i100 = POINTS.index(12), POINTS.index(100)
            bmean = early(b["B_train"]).mean(0)
            plateau = all(p["u"][i12] - p["u"][i100] >= 0.10 for p in per) and bmean[i100] < bmean[i12]
            verdicts[f"{f}/{k}/plateau"] = bool(plateau)
        # warm-started fit (bank's knowledge, generic optimiser)
        ws = [load(f"{R5}/warm/{k}_{s}.pt") for s in (0, 1, 2)]
        if all(w is not None for w in ws) and all(("p4-bank", s) in have for s in (0, 1, 2)):
            wp = ws[0]["points"]
            idx = [POINTS.index(n) for n in wp]
            rows, flags = [], []
            for s, w in enumerate(ws):
                em = have[("p4-bank", s)][f"within:{k}"]["err"][:NSUB]
                e0 = early(em).mean(0)[0]
                bt = early(b["B_train"]).mean(0)[idx]
                uw = (e0 - early(w["err"]).mean(0)) / (e0 - bt)
                ubank = U(em, b["B_train"])[idx]
                rows.append(uw), flags.append(uw - ubank >= 0.10)
            uw = torch.stack(rows).mean(0)
            say(f"   {'warm-started fit':20s} U% at n =", wp, [round(100 * v, 1) for v in uw.tolist()],
                "| init chosen (0 = fresh-path prior, 1-4 = slots):", torch.bincount(torch.cat([w["init_chosen"].flatten() for w in ws]), minlength=5).tolist())
            for j, n in enumerate(wp):
                verdicts[f"p4-bank/{k}/n{n}/mechanism-not-knowledge"] = bool(all(fl[j] for fl in flags))
    say("\n   readings (all 3 seeds):")
    for k2, v in verdicts.items():
        if v not in ("neither (or seeds disagree)", False):
            say("   ", k2, "->", v)
    # ---------------------------------------------------------------- writes and state
    say("\n== 4. Self-modification as experience accumulates (Multi models, mean over seeds; per task end; |.| relative to |W|)")
    bins = [(0, 4), (4, 12), (12, 25), (25, 50), (50, 99)]
    say("   task bins:", [f"{a + 1}-{b2 + 1}" for a, b2 in bins])
    for k in ("relu", "sine", "relu-wide", "sine-two"):
        say(f"-- {k}")
        for f in ("p4-bank", "p4-bankfix", "p4-om"):
            ws = [have[(f, s)][f"write:{k}"] for s in (0, 1, 2) if (f, s) in have]
            if not ws:
                continue
            avg = lambda key: torch.stack([w[key] for w in ws]).mean(0)
            b_ = lambda v: [round(v[a:b2].mean().item(), 4) for a, b2 in bins]
            say(f"   {NAME[f]:20s} write/task", b_(avg("dW_inplace")), "drift", b_(avg("drift")), "feat/task", b_(avg("dfeat_inplace")),
                "feat drift", b_(avg("fdrift")), "reset", b_(avg("reset")), "fresh use", b_(avg("use_fresh")))
            say(f"   {'':20s} state: N at task 100 {avg('N')[-1]:.0f} (training max 12), slot count max {max(w['n_max'].max().item() for w in ws):.0f},"
                f" min eig Sig {min(w['sig_min_eig'].min().item() for w in ws):.2e}, NaN share {max(w['nan'].max().item() for w in ws):.0f}")
    say("   zero-shot function drift (RMS change of the 0-example prediction for a new task of the family vs n = 0), n =", POINTS[1:])
    for k in ("relu", "sine", "relu-wide", "sine-two"):
        for f in FAM:
            zs = [have[(f, s)][f"zs:{k}"].mean(0) for s in (0, 1, 2) if (f, s) in have]
            if zs:
                say(f"   {k:9s} {NAME[f]:20s}", [round(v, 3) for v in torch.stack(zs).mean(0)[1:].tolist()])
    # ---------------------------------------------------------------- negative transfer
    say("\n== 5. Negative transfer: probe of a new family after n_old tasks of an old one (relu, tree, sine), minus after 0; mean of seeds")
    say("   n_old = 4, 12, 50, 100; early harm (% of fresh) / settled harm (absolute)")
    for f in FAM:
        for ann in ("announced", "unannounced"):
            cells = []
            for new in ("relu-wide", "sine-two", "tree-deep", "mixture"):
                e = torch.stack([torch.stack([have[(f, s)][f"switch:{o}/{new}/{ann}"]["err"] for o in ("relu", "tree", "sine")]).mean(0)
                                 for s in (0, 1, 2) if (f, s) in have])
                if not len(e):
                    continue
                ea, sa = early(e).mean((0, 1)), settled(e).mean((0, 1))
                cells.append(f"{new}: " + " ".join(f"{100 * (ea[i] - ea[0]) / ea[0]:.1f}%/{sa[i] - sa[0]:+.3f}" for i in range(1, 5)))
            say(f"   {NAME[f]:20s} {ann:11s}", " | ".join(cells))
    # ---------------------------------------------------------------- lifetime vs exposure
    say("\n== 6. Lifetime vs exposure: early error after P tasks of switching training families then n target tasks (P48 - P0)")
    for f in FAM:
        row = []
        for k in ("relu", "sine", "relu-wide", "sine-two"):
            for n in (4, 12):
                d = [early(have[(f, s)][f"life:{k}/P48/n{n}"]["err"]).mean() - early(have[(f, s)][f"life:{k}/P0/n{n}"]["err"]).mean()
                     for s in (0, 1, 2) if (f, s) in have]
                if d:
                    row.append(f"{k} n{n} {sum(d) / len(d):+.3f}")
        say(f"   {NAME[f]:20s}", " | ".join(row) + (" (window of 12 tasks: P48 n12 sees no prefix)" if f == "tf" else ""))
    # ---------------------------------------------------------------- Transformer full context
    say("\n== 7. Transformer validity: full context at 16, 20 tasks (length extrapolation) and 25, 50 (reused ids: invalid) vs window")
    for k in ("relu", "sine", "relu-wide", "sine-two"):
        r = []
        for s in (0, 1, 2):
            if ("tf", s) in have:
                ef = early(have[("tf", s)][f"within_full:{k}"]["err"]).mean(0)
                ew = early(have[("tf", s)][f"within:{k}"]["err"][:250]).mean(0)
                r.append(torch.cat([ef, ew[[4, 5, 6]]]))
        if r:
            v = torch.stack(r).mean(0)
            say(f"   {k:9s} full@16 {v[0]:.3f} full@20 {v[1]:.3f} full@25 {v[2]:.3f} full@50 {v[3]:.3f} | full@12 {v[4]:.3f} window@25 {v[5]:.3f} window@50 {v[6]:.3f}")
    pilot(g)
    os.makedirs(R5, exist_ok=True)
    open(f"{R5}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(verdicts, open(f"{R5}/verdicts.json", "w"), indent=1)
    print("\n".join(L))


def pilot(g):
    say("\n\nPILOT: horizon of meta-training, bankAI seed 0, 5,000 steps (single seed: descriptive, not a test)")
    arms = {"S (60-example streams)": (f"{P4}/diag5k/main_p4-bankAI_0", f"{R5}/eval/p4-bankAI-0_5k.pt"),
            "L (480, same hazard)": (f"{R5}/pilot/L_0", f"{R5}/eval/pilot-L-0.pt"),
            "Lc (480, runs matched)": (f"{R5}/pilot/Lc_0", f"{R5}/eval/pilot-Lc-0.pt")}
    E = {}
    for a, (d, e) in arms.items():
        j = json.load(open(f"{d}/done.json")) if os.path.exists(f"{d}/done.json") else None
        E[a] = load(e)
        if j is None:
            say(f"   {a}: not finished")
            continue
        ex = j.get("examples_seen", 96 * 60 * j["steps"])
        say(f"   {a:24s} cpu h {j['cpu_seconds'] / 3600:.2f} | examples {ex:,} | streams/step {j.get('streams_per_step', 96)} | "
            f"peak RSS {j.get('max_rss_mb', float('nan')):.0f} MB | final val (60-ex streams) {j['val'][-1][1]} | "
            f"family run mean {j.get('run_len_mean', float('nan')):.2f} p90 {j.get('run_len_p90', float('nan')):.0f} max {j.get('run_len_max', float('nan')):.0f}")
    base = E["S (60-example streams)"]
    for k in BKINDS:
        b = bayes(k)
        rows = []
        for a, e in E.items():
            if e is None:
                continue
            em = e[f"within:{k}"]["err"]
            ea = early(em).mean(0)
            line = f"   {k:9s} {a:24s} early {[round(v, 3) for v in ea.tolist()]} gain% {[round(100 * v, 1) for v in ((ea[0] - ea) / ea[0]).tolist()]}"
            if b is not None:
                u = U(em[:NSUB], b["B_train"])
                line += f" U% {[round(100 * v, 1) for v in u[1:].tolist()]}"
                if base is not None and e is not base:
                    idx = boot_idx(NSUB, g)
                    d = U(em[:NSUB], b["B_train"], idx) - U(base[f"within:{k}"]["err"][:NSUB], b["B_train"], idx)
                    m = d[:, [5, 6, 7]].mean(1)
                    line += f" | minus S, mean over n=25,50,100: {100 * (u - U(base[f'within:{k}']['err'][:NSUB], b['B_train']))[[5, 6, 7]].mean():.1f} [{100 * m.quantile(0.025):.1f}, {100 * m.quantile(0.975):.1f}]"
            rows.append(line)
        say(*["\n".join(rows)]) if rows else None
    say("   writes (per task end, relative to |W|), task bins 1-4, 5-12, 13-25, 26-50, 51-100:")
    bins = [(0, 4), (4, 12), (12, 25), (25, 50), (50, 99)]
    for k in ("relu", "sine", "relu-wide", "sine-two"):
        for a, e in E.items():
            if e is None:
                continue
            w = e[f"write:{k}"]
            b_ = lambda v: [round(v[a2:b2].mean().item(), 4) for a2, b2 in bins]
            say(f"   {k:9s} {a:24s} write/task {b_(w['dW_inplace'])} drift {b_(w['drift'])} feat/task {b_(w['dfeat_inplace'])} reset {b_(w['reset'])}")
    say("   negative transfer (mean over old kinds and new kinds), n_old = 4, 12, 50, 100: early harm % / settled harm")
    for a, e in E.items():
        if e is None:
            continue
        for ann in ("announced", "unannounced"):
            x = torch.stack([e[f"switch:{o}/{n}/{ann}"]["err"] for o in ("relu", "tree", "sine") for n in ("relu-wide", "sine-two", "tree-deep", "mixture")])
            ea, sa = early(x).mean((0, 1)), settled(x).mean((0, 1))
            say(f"   {a:24s} {ann:11s}", " ".join(f"{100 * (ea[i] - ea[0]) / ea[0]:.1f}%/{sa[i] - sa[0]:+.3f}" for i in range(1, 5)))
    say("   lifetime vs exposure (P48 - P0, early):")
    for a, e in E.items():
        if e is None:
            continue
        say(f"   {a:24s}", " | ".join(f"{k} n{n} {(early(e[f'life:{k}/P48/n{n}']['err']).mean() - early(e[f'life:{k}/P0/n{n}']['err']).mean()):+.3f}"
                                   for k in ("relu", "sine", "relu-wide", "sine-two") for n in (4, 12)))


if __name__ == "__main__":
    main()
