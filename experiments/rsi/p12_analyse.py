"""Phase 12 headroom study analysis (EXPLORATORY; research/rsi_phase12_headroom_plan.md).

  .venv/bin/python p12_analyse.py select    split a: per-seed selection of each controller family -> results/rsi/p12/head/selected.json,
                                            signal evidence (AUC, latency) and a split-a summary -> head_report_a.txt
  .venv/bin/python p12_analyse.py estimate  split b: selected controllers vs 'learned' with cluster-bootstrap intervals, decomposition,
                                            volatility environments, recovery bins -> head_report_b.txt
"""
import glob
import json
import os
import sys

import torch

import p12_head as H

HD = f"{H.R12}/head"
CLS = ("quad", "bump", "abs", "sine-two")
CHG = ("gradual", "abrupt", "recurring", "svs", "svs-rec", "rec3")
CHANGEPOINT_ENVS = ("abrupt", "recurring", "svs", "svs-rec", "rec3")
POOLS = {"all-changing": CHG, "P11-envs": H.P11ENVS, "volatility-envs": H.NEWENVS, "stationary": ("stationary",)}
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


def load(split, seed, ctl):
    f = H.fname(split, seed, ctl)
    return torch.load(f, weights_only=False) if os.path.exists(f) else None


def available(split, seed):
    return sorted(os.path.basename(f)[:-3] for f in glob.glob(f"{HD}/{split}/s{seed}/*.pt"))


def ctl_of(name):
    """file name -> controller spec (':' was replaced by '_'; numbers and signal names never contain '_' except 'sine-two')."""
    return name.replace("_", ":")


def stream_scores(res, envs, which=0):
    """-> dict (env, cls) -> per-stream mean over probes of e(1-10) (which=0) or e(1-3) (which=1)."""
    return {(e, c): res[f"e/{e}/{c}"][..., which].mean(1) for e in envs for c in CLS}


def pooled(res, envs, which=0):
    s = stream_scores(res, envs, which)
    return torch.stack([v.mean() for v in s.values()]).mean().item()


def family(ctl):
    k, *a = ctl.split(":")
    if k in ("soft", "boost", "reset"):
        return f"{k}:{a[0]}"
    return k


def cboot(diff, sched, B=2000, seed=0):
    """diff: dict stratum -> per-stream differences; sched: dict stratum -> schedule ids. Resample schedules within strata."""
    g = torch.Generator().manual_seed(seed)
    est = torch.stack([d.mean() for d in diff.values()]).mean().item()
    boots = torch.zeros(B)
    for key, d in diff.items():
        sc = sched[key]
        ids = sc.unique()
        means = torch.stack([d[sc == i].mean() for i in ids])            # schedule means
        pick = torch.randint(len(ids), (B, len(ids)), generator=g)
        boots += means[pick].mean(1)
    boots /= len(diff)
    lo, hi = torch.quantile(boots, torch.tensor([0.025, 0.975])).tolist()
    return est, lo, hi


def scale(d):
    a = abs(d)
    return "meaningful" if a >= 0.02 else ("marginal" if a >= 0.01 else "negligible")


# ------------------------------------------------------------------------------------------------ split a
def select():
    say("PHASE 12 HEADROOM STUDY: split a (selection; exploratory). Metric: native e(1-10); lower is better.")
    sel = {}
    for seed in (0, 1, 2):
        names = available("a", seed)
        if "learned" not in names:
            continue
        scores = {}
        for n in names:
            r = load("a", seed, ctl_of(n))
            scores[ctl_of(n)] = {p: pooled(r, envs) for p, envs in POOLS.items()} | {e: pooled(r, (e,)) for e in H.ENVS12}
        L = scores["learned"]
        say(f"\n== seed {seed}: learned all-changing {L['all-changing']:.4f} | P11-envs {L['P11-envs']:.4f} | "
            f"volatility {L['volatility-envs']:.4f} | stationary {L['stationary']:.4f}   ({len(scores)} controllers)")
        fams = {}
        for c, v in scores.items():
            fams.setdefault(family(c), []).append((v["all-changing"], c))
        best = {f: min(v)[1] for f, v in fams.items()}
        for f in sorted(best, key=lambda f: scores[best[f]]["all-changing"]):
            c = best[f]
            v = scores[c]
            say(f"  {f:14s} best {c:34s} all-chg {v['all-changing'] - L['all-changing']:+.4f}  P11 {v['P11-envs'] - L['P11-envs']:+.4f}  "
                f"vol {v['volatility-envs'] - L['volatility-envs']:+.4f}  stat {v['stationary'] - L['stationary']:+.4f}")
        envbest = {}
        for e in H.ENVS12:
            cands = [(v[e], c) for c, v in scores.items() if family(c) in ("const", "floor")]
            envbest[e] = min(cands)[1]
        say("  environment-level oracle (best constant/floor per environment): " + ", ".join(f"{e} {envbest[e]}" for e in H.ENVS12))
        sel[str(seed)] = dict(best=best, envbest=envbest)
        if seed == 0:                                    # addendum 2 point 3: candidates for independent per-seed tuning
            cf = sorted([f for f in fams if f.split(":")[0] in ("soft", "boost", "reset", "nassar")], key=lambda f: min(fams[f])[0])[:5]
            cands = {f: [c for _, c in sorted(fams[f])[:3]] for f in cf}
            json.dump(cands, open(f"{HD}/causal_candidates.json", "w"), indent=1)
            say("  causal candidate set for per-seed tuning (top 3 of the 5 best families on seed 0): " + json.dumps(cands))
    os.makedirs(HD, exist_ok=True)
    json.dump(sel, open(f"{HD}/selected.json", "w"), indent=1)
    signals()
    open(f"{H.R12}/head_report_a.txt", "w").write("\n".join(lines) + "\n")


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(pos = neg) (Mann-Whitney), with AVERAGE ranks for ties (review point 4)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = torch.cat([pos, neg]).double()
    _, inv, counts = torch.unique(x, return_inverse=True, return_counts=True)
    cum = counts.cumsum(0).double()
    rk = (cum - (counts.double() - 1) / 2)[inv]                  # average rank of each tie group (1-based)
    return ((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


def auc_ordinal(pos, neg):
    """The first version (ordinal ranks: ties broken by sort order); kept only to show which numbers the correction changes."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = torch.cat([pos, neg])
    rk = torch.empty_like(x)
    order = x.argsort()
    rk[order] = torch.arange(1, len(x) + 1, dtype=torch.float)
    return ((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


def next_change(ch):
    """[n, T] bool -> index of the next change strictly after t (T if none)."""
    n, T = ch.shape
    out = torch.full((n, T), T, dtype=torch.long)
    nxt = torch.full((n,), T, dtype=torch.long)
    for t in range(T - 1, -1, -1):
        out[:, t] = nxt
        nxt = torch.where(ch[:, t], torch.full_like(nxt, t), nxt)
    return out


def detected(det, ch, w):
    """Share of changes (ch [n, T]) with a detection (det [n, T]) at t = j .. j + w, counting only detections BEFORE the next change,
    so a detection of a later change is never credited to an earlier one (review point 5). Changes at t = 0 are ignored."""
    n, T = ch.shape
    nx = next_change(ch)
    hit = torch.zeros(n, T, dtype=torch.bool)
    for d in range(w + 1):
        ok = torch.zeros(n, T, dtype=torch.bool)
        ok[:, :T - d] = det[:, d:] & (torch.arange(T - d)[None] + d < nx[:, :T - d])
        hit |= ok
    m = ch.clone()
    m[:, 0] = False
    return hit[m].float().mean().item()


def signals():
    """Item 3: does each signal (at the close of task j) reveal that task j started a new world? Split a, network's own eta."""
    info = torch.load(f"{HD}/a/info.pt", weights_only=False)
    say("\n== evidence of change (item 3): AUC for 'task j starts a new world' (signal at the close of task j), split a, own eta")
    say("   strata: task index j in [1,8], [9,24], [25,48], [49,71]; 'strat' = mean AUC within strata (removes what the count explains);"
        " 'lag1' = signal at task j+1 for a change at j; latency: share of changes detected within 0 / 1 / 3 tasks at a 5% per-task"
        " false-alarm rate calibrated per task index on stationary streams")
    names = H.ALLSIGS + ("count",)
    cols = [H.SIGCOL[s] for s in H.ALLSIGS]
    for seed in (0, 1, 2):
        r = load("a", seed, "learned")
        if r is None:
            continue
        stat = torch.cat([r[f"rec/stationary/{c}"] for c in CLS])               # [n, 72, 8]
        thr = torch.quantile(stat[..., cols], 0.95, dim=0)                       # [72, 7] per task index
        say(f"  seed {seed}")
        for env in CHANGEPOINT_ENVS + ("all",):
            envs = CHANGEPOINT_ENVS if env == "all" else (env,)
            rec = torch.cat([r[f"rec/{e}/{c}"] for e in envs for c in CLS])       # [n, 72, 8]
            ch = torch.cat([info[f"change/{e}/{c}"] for e in envs for c in CLS])[:, :H.P11]   # [n, 72]
            row = []
            for i, s in enumerate(names):
                v = torch.arange(H.P11, dtype=torch.float).expand_as(ch) if s == "count" else rec[..., H.SIGCOL[s]]
                m = torch.ones_like(ch)
                m[:, 0] = False
                a_all = auc(v[ch & m], v[~ch & m])
                a_ord = auc_ordinal(v[ch & m], v[~ch & m])
                tie = f" (first-version ordinal-rank AUC {a_ord:.2f})" if abs(a_ord - a_all) > 0.005 else ""
                strata = [(1, 9), (9, 25), (25, 49), (49, 72)]
                a_st = [auc(v[:, a:b][ch[:, a:b]], v[:, a:b][~ch[:, a:b]]) for a, b in strata]
                a_st = torch.tensor([x for x in a_st if x == x]).mean().item()
                lagpos = ch[:, :-1] & ~ch[:, 1:] & m[:, :-1]           # change at j and none at j + 1 (review point 5)
                lag = auc(v[:, 1:][lagpos], v[:, 1:][~ch[:, :-1] & ~ch[:, 1:] & m[:, :-1]])
                if s == "count":
                    row.append(f"{s} {a_all:.2f}/{a_st:.2f}{tie}")
                    continue
                det = v > thr[None, :, cols.index(H.SIGCOL[s])]
                lat = [detected(det, ch, w) for w in (0, 1, 3)]
                row.append(f"{s} {a_all:.2f}/{a_st:.2f}{tie} lag {lag:.2f} det {lat[0]:.2f}/{lat[1]:.2f}/{lat[2]:.2f}")
            say(f"    {env:10s} " + " | ".join(row))


# ------------------------------------------------------------------------------------------------ split b
def recovery(res, info, envs, which=0):
    """mean e(1-10) per (k bin, new/return) over probes of streams in envs."""
    bins = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 999)]
    out = {}
    for ret in (False, True):
        for lo, hi in bins:
            vals = []
            for e in envs:
                for c in CLS:
                    k, seen = info[f"k/{e}/{c}"], info[f"seen/{e}/{c}"]
                    m = (k >= lo) & (k <= hi) & (seen == ret)
                    if e in ("abrupt", "recurring", "svs", "svs-rec", "rec3"):
                        x = res[f"e/{e}/{c}"][..., which]
                        vals.append(x[m])
            v = torch.cat(vals) if vals else torch.zeros(0)
            out[(ret, lo)] = (v.mean().item() if len(v) else float("nan"), len(v))
    return out


def estimate():
    say("PHASE 12 HEADROOM STUDY: split b (estimation; exploratory). Metric: native e(1-10); differences vs the network's own"
        " (learned count-based) eta; 95% cluster-bootstrap intervals over schedules within (environment, class).")
    say("Scale: |d| >= 0.02 meaningful, 0.01-0.02 marginal, < 0.01 negligible (Phase 11's practical margin).")
    say("Output coverage (every expected configuration and seed):")
    verify()
    sel = json.load(open(f"{HD}/selected.json"))
    info = torch.load(f"{HD}/b/info.pt", weights_only=False)
    sched = {(e, c): info[f"sched/{e}/{c}"] for e in H.ENVS12 for c in CLS}
    conv = {r: load("b", "-", r) for r in ("R-evid", "R-forget", "R-sched", "R-adapt")}
    summary = {}
    for seed in (0, 1, 2):
        s = str(seed)
        if s not in sel or load("b", seed, "learned") is None:
            continue
        L = load("b", seed, "learned")
        say(f"\n== seed {seed}")
        rows = [("const (best on a)", sel[s]["best"].get("const")), ("floor (best on a)", sel[s]["best"].get("floor"))]
        rows += [(f"oracle {f}", sel[s]["best"].get(f)) for f in ("oreset", "orecall", "lrecall")]
        sel0 = sel["0"]["best"]                                          # causal families were tuned on seed 0 (documented deviation)
        lab = "tuned on this seed" if seed == 0 else "cross-seed transfer from seed 0"
        rows += [(f"causal {f} [{lab}]", sel0.get(f)) for f in sorted(sel0) if f.split(":")[0] in ("soft", "boost", "reset", "nassar")]
        if seed != 0 and os.path.exists(f"{HD}/selected2.json"):
            own = json.load(open(f"{HD}/selected2.json"))["causal"].get(s, {})
            rows += [(f"causal {f} [independently tuned]", c) for f, c in sorted(own.items())]
        entries = [(n, c, load("b", seed, c) if c else None) for n, c in rows]
        entries = [e for e in entries if e[2] is not None or "causal" not in e[0]]    # causal families not run on b for this seed are omitted
        eb = sel[s]["envbest"]
        envres = {e: load("b", seed, eb[e]) for e in H.ENVS12}
        if all(v is not None for v in envres.values()):
            comb = {k: envres[k.split("/")[1]][k] for k in L if k.startswith("e/")}
            entries.append(("oracle environment-level", "per-env const/floor", comb))
        entries += [(f"conventional {r}", "dev-tuned (Phase 11)", conv[r]) for r in conv if conv[r] is not None]
        for name, c, r in entries:
            if r is None:
                say(f"  {name:28s} {c}: missing")
                continue
            parts = []
            for p, envs in POOLS.items():
                sl, sr = stream_scores(L, envs), stream_scores(r, envs)
                d = {k: sr[k] - sl[k] for k in sl}
                est, lo, hi = cboot(d, {k: sched[k] for k in d})
                parts.append(f"{p} {est:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                summary.setdefault(name, {}).setdefault(p, []).append(est)
            say(f"  {name:28s} {str(c):34s} " + " | ".join(parts))
        say("  per environment (difference vs learned; learned's absolute value in brackets):")
        for name, c, r in entries:
            if r is None:
                continue
            say(f"    {name:28s} " + " ".join(f"{e} {pooled(r, (e,)) - pooled(L, (e,)):+.3f}" for e in H.ENVS12))
        say("    learned (absolute)           " + " ".join(f"{e} {pooled(L, (e,)):.3f}" for e in H.ENVS12))
        say("  recovery speed after a change to a NEW world, and error on RETURN to a world seen before (item 6; mean e(1-10) by"
            " k = tasks of the current world already written in this visit; change-point environments). Detection is reported on split a.")
        for name, c, r in [("learned", "", L)] + entries:
            if r is None:
                continue
            rc = recovery(r, info, CHANGEPOINT_ENVS)
            say(f"    {name:28s} new: " + " ".join(f"k{lo}+ {rc[(False, lo)][0]:.3f}" for lo in (0, 1, 2, 4, 8))
                + "  | return: " + " ".join(f"k{lo}+ {rc[(True, lo)][0]:.3f}" for lo in (0, 1, 2, 4, 8)))
    say("\n== summary over seeds (mean difference vs learned; scale on the all-changing pool)")
    for name, v in summary.items():
        ac = sum(v["all-changing"]) / len(v["all-changing"])
        say(f"  {name:28s} [n = {len(v['all-changing'])} seed(s)] " + " | ".join(f"{p} {sum(x) / len(x):+.4f}" for p, x in v.items()) + f"   -> {scale(ac)}")
    open(f"{H.R12}/head_report_b.txt", "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------ addendum 2 (code review)
import p12_head2 as H2


def load2(split, seed, ctl, envs):
    f = H2.fname(split, seed, ctl, envs)
    return torch.load(f, weights_only=False) if os.path.exists(f) else None


def select2():
    """Per-seed causal selection among the candidates (seeds 1-2), recall selection per seed and mode, piecewise-oracle schedules."""
    cands = json.load(open(f"{HD}/causal_candidates.json"))
    out = {"causal": {}, "recall": {}, "opiece": {}}
    for seed in (1, 2):
        L = load("a", seed, "learned")
        own = {}
        for f, cs in cands.items():
            sc = [(pooled(load("a", seed, c), CHG), c) for c in cs if load("a", seed, c) is not None]
            if sc:
                own[f] = min(sc)[1]
        out["causal"][str(seed)] = own
    for seed in (0, 1, 2):
        best = {}
        for mode in ("a", "i"):
            sc = []
            for f in glob.glob(f"{H2.R2}/a/s{seed}/precall_*@returning.pt"):
                r = torch.load(f, weights_only=False)
                if r["meta"]["ctl"].endswith(":" + mode):
                    sc.append((pooled(r, H2.RETURNING), r["meta"]["ctl"]))
            if sc:
                best[mode] = min(sc)[1]
        out["recall"][str(seed)] = best
    for f in glob.glob(f"{H2.R2}/cd/s0_*.json"):
        j = json.load(open(f))
        out["opiece"][j["env"]] = dict(ctl="opiece:" + ":".join(f"{x:g}" for x in j["c"]), best_a=j["best"], trace=j["trace"],
                                       n_eval=len(j["evaluated"]))
    json.dump(out, open(f"{HD}/selected2.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:3000])


def plan_b():
    """Write p12_head_b.sh: every split-b run (original plan + addendum 2), sized to the compute cap."""
    sel = json.load(open(f"{HD}/selected.json"))
    s2 = json.load(open(f"{HD}/selected2.json"))
    cands = json.load(open(f"{HD}/causal_candidates.json"))
    lines_ = ["#!/bin/sh", "# Phase 12 headroom study, split b (estimation). Generated by p12_analyse.py plan_b.", 'cd "$(dirname "$0")"',
              'PY="nice -n 10 caffeinate -dims .venv/bin/python"']
    jobs = []
    for seed in (0, 1, 2):
        b = sel[str(seed)]["best"]
        ctl = ["learned"] + [b[f] for f in ("const", "floor", "oreset", "orecall", "lrecall") if f in b]
        ctl += sorted(set(sel[str(seed)]["envbest"].values()))
        causal = [f for f in sel["0"]["best"] if f.split(":")[0] in ("soft", "boost", "reset", "nassar")]
        if seed == 0:
            ctl += [sel["0"]["best"][f] for f in causal]
        else:
            ctl += [sel["0"]["best"][f] for f in cands]                          # cross-seed transfer, top-5 families
            ctl += list(s2["causal"][str(seed)].values())                         # independently tuned
        ctl = list(dict.fromkeys(ctl))
        jobs.append(f"$PY p12_head.py run {seed} b x {','.join(ctl)}")
        rc = s2["recall"][str(seed)]
        # review: each retrieval mode's own selected configuration, plus matched comparisons (both modes at every selected F, full CR curve)
        Fs = sorted({rc[m].split(":")[1] for m in ("a", "i") if m in rc}) or ["0.2"]
        rec = [f"precall:{F}:0.6:{cr:g}:{m}" for F in Fs for cr in (0, 0.05, 0.1, 0.2, 0.3, 1) for m in ("a", "i")]
        rec += [rc[m] for m in ("a", "i") if m in rc and rc[m] not in rec]
        rec += [f"lrecall2:{m}:{cr}" for m in ("i", "a") for cr in ("0", "0.1", "net")]
        jobs.append(f"$PY p12_head2.py run {seed} b returning {','.join(rec)}")
        for env, o in s2["opiece"].items():
            jobs.append(f"$PY p12_head2.py run {seed} b {env} {o['ctl']}")
    # three parallel streams, round-robin
    for i in range(3):
        lines_.append("( " + "; ".join(jobs[i::3]) + " ) &")
    lines_ += ["wait", 'echo "split b finished $(date +%H:%M)"']
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p12_head_b.sh"), "w").write("\n".join(lines_) + "\n")
    print("\n".join(lines_)[:4000])


def estimate2():
    """Addendum-2 analyses on split b: piecewise oracle, memory-preserving recall (immediate vs after the first returning task),
    with change detection (split a, see head_report_a.txt), new-world recovery and retrieval reported separately."""
    global lines
    lines = []
    say("PHASE 12 HEADROOM STUDY, ADDENDUM 2 (code review; exploratory): split b. Differences vs the network's own eta; 95% cluster"
        " bootstrap over schedules. Original results: head_report_b.txt (unchanged).")
    say("Output coverage (every expected configuration and seed):")
    verify()
    s2 = json.load(open(f"{HD}/selected2.json"))
    sel = json.load(open(f"{HD}/selected.json"))
    info = torch.load(f"{HD}/b/info.pt", weights_only=False)
    sched = {(e, c): info[f"sched/{e}/{c}"] for e in H.ENVS12 for c in CLS}

    def diff(r, L, envs):
        sl, sr = stream_scores(L, envs), stream_scores(r, envs)
        d = {k: sr[k] - sl[k] for k in sl}
        return cboot(d, {k: sched[k] for k in d})

    say("\n== 1. richer privileged schedules: piecewise oracle over k, tuned per environment on split a (seed 0, coordinate descent)")
    for env, o in sorted(s2["opiece"].items()):
        tr = " -> ".join(f"{t['best']:.4f}" for t in o["trace"])
        say(f"  {env:10s} {o['ctl']:40s} split-a score by sweep {tr} ({o['n_eval']} points evaluated)")
    for seed in (0, 1, 2):
        L = load("b", seed, "learned")
        parts = {e: load2("b", seed, s2["opiece"][e]["ctl"], (e,)) for e in s2["opiece"]}
        if L is None or any(v is None for v in parts.values()):
            continue
        comb = {k: parts[k.split("/")[1]][k] for e in parts for k in parts[e] if k.startswith("e/")}
        lab = "tuned on this seed" if seed == 0 else "cross-seed transfer"
        row = []
        for p, envs in (("all-changing", CHG), ("P11-envs", H.P11ENVS), ("volatility-envs", H.NEWENVS)):
            est, lo, hi = diff(comb, L, envs)
            row.append(f"{p} {est:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        ores = load("b", seed, sel[str(seed)]["best"]["oreset"])
        say(f"  seed {seed} piecewise oracle vs learned [{lab}]: " + " | ".join(row)
            + (f"   (oreset on the same pool: {diff(ores, L, CHG)[0]:+.4f})" if ores is not None else ""))
        say("     per environment: " + " ".join(f"{e} {pooled(comb, (e,)) - pooled(L, (e,)):+.3f}" for e in CHG if (e, 'quad') in
                                                    {(k.split('/')[1], k.split('/')[2]) for k in comb}))

    say("\n== 2-3. retrieval of previously encountered worlds (environments with returns: recurring, svs-rec, rec3)")
    say("   precall:F:CN:CR:MODE keeps retrieved memory (CR = eta at the returning task; MODE i = immediate oracle retrieval,"
        " a = after observing the first returning task); lrecall2 = retrieval on top of the network's own eta.")
    for seed in (0, 1, 2):
        L = load("b", seed, "learned")
        if L is None:
            continue
        say(f"  seed {seed}")
        ref = [("oreset (no memory)", load("b", seed, sel[str(seed)]["best"]["oreset"])),
               ("orecall original (C=" + sel[str(seed)]["best"]["orecall"].split(":")[2] + ")", load("b", seed, sel[str(seed)]["best"]["orecall"])),
               ("lrecall original", load("b", seed, "lrecall"))]
        for f in sorted(glob.glob(f"{H2.R2}/b/s{seed}/*@returning.pt")):
            r = torch.load(f, weights_only=False)
            c = r["meta"]["ctl"]
            if c.startswith(("precall", "lrecall2")):
                ref.append((c, r))
        for name, r in ref:
            if r is None:
                continue
            est, lo, hi = diff(r, L, H2.RETURNING)
            rc = recovery(r, info, H2.RETURNING)
            say(f"    {name:30s} returning-env pool {est:+.4f} [{lo:+.4f}, {hi:+.4f}] | new world k0/k1/k2-3/k4+: "
                + "/".join(f"{rc[(False, lo_)][0]:.3f}" for lo_ in (0, 1, 2, 4)) + " | RETURN k0/k1/k2-3/k4+: "
                + "/".join(f"{rc[(True, lo_)][0]:.3f}" for lo_ in (0, 1, 2, 4)))
        rc = recovery(L, info, H2.RETURNING)
        say(f"    {'learned (absolute)':30s} new world " + "/".join(f"{rc[(False, lo_)][0]:.3f}" for lo_ in (0, 1, 2, 4))
            + " | RETURN " + "/".join(f"{rc[(True, lo_)][0]:.3f}" for lo_ in (0, 1, 2, 4))
            + f"  (probes: new k0 {rc[(False, 0)][1]}, return k0 {rc[(True, 0)][1]})")
    say("\n== 4. where the headroom is: absolute pooled error (native e(1-10)), split b, per seed")
    refs = torch.load(f"{HD}/b/refs.pt", weights_only=False) if os.path.exists(f"{HD}/b/refs.pt") else None
    for seed in (0, 1, 2):
        L = load("b", seed, "learned")
        if L is None or refs is None:
            continue
        rows = [("identity metric (nothing written)", {k.replace("identity", "e", 1): v for k, v in refs.items() if k.startswith("identity/")}),
                ("learned count schedule", L),
                ("best causal (nassar, seed-0 tuned)", load("b", seed, sel["0"]["best"].get("nassar", ""))),
                ("oracle reset (change points)", load("b", seed, sel[str(seed)]["best"]["oreset"]))]
        parts = {e: load2("b", seed, s2["opiece"][e]["ctl"], (e,)) for e in s2["opiece"]}
        if all(v is not None for v in parts.values()):
            rows.append(("oracle piecewise schedule", {k: parts[k.split("/")[1]][k] for e in parts for k in parts[e] if k.startswith("e/")}))
        rows.append(("oracle geometry (true subspace)", {k.replace("oracle", "e", 1): v for k, v in refs.items() if k.startswith("oracle/")}))
        for pool, envs in (("all-changing", CHG), ("returning", H2.RETURNING)):
            say(f"  seed {seed} {pool:12s} " + " | ".join(f"{n} {pooled(r, envs):.3f}" for n, r in rows if r is not None))
        rc = s2["recall"][str(seed)]
        for m in ("i", "a"):
            r = load2("b", seed, rc[m], H2.RETURNING) if m in rc else None
            if r is not None:
                say(f"  seed {seed} returning    oracle recall {rc[m]} {pooled(r, H2.RETURNING):.3f}")
    open(f"{H.R12}/head_report_b2.txt", "w").write("\n".join(lines) + "\n")



RC_A = [f"precall:{F}:0.6:{CR}:{M}" for F in (0.2, 0.3) for CR in (0, 0.05, 0.1, 0.2, 0.3, 1) for M in ("a", "i")] + \
       [f"lrecall2:{M}:{CR}" for M in ("i", "a") for CR in ("0", "0.1", "net")]


def expected():
    """Every output the study should produce: stage -> seed -> list of (label, path)."""
    E = {}
    add = lambda st, sd, lab, path: E.setdefault(st, {}).setdefault(str(sd), []).append((lab, path))
    for split in ("a", "b"):
        add("info+conv", "-", f"info {split}", f"{HD}/{split}/info.pt")
        for r in ("R-evid", "R-forget", "R-sched", "R-adapt"):
            add("info+conv", "-", f"{r} {split}", H.fname(split, "-", r))
    for sd in (0, 1, 2):
        for g in ("learned", "base", "oracle"):
            for c in H.GROUPS[g]:
                add("a: learned/base/oracle", sd, c, H.fname("a", sd, c))
    for c in H.GROUPS["causal"]:
        add("a: causal (seed 0, full grid)", 0, c, H.fname("a", 0, c))
    if os.path.exists(f"{HD}/causal_candidates.json"):
        for sd in (1, 2):
            for cs in json.load(open(f"{HD}/causal_candidates.json")).values():
                for c in cs:
                    add("a: causal candidates (seeds 1-2)", sd, c, H.fname("a", sd, c))
    for sd in (0, 1, 2):
        for c in RC_A:
            add("a: recall grid (addendum 2)", sd, c, H2.fname("a", sd, c, H2.RETURNING))
    for e in CHG:
        add("a: piecewise-oracle descent (seed 0)", 0, e, f"{H2.R2}/cd/s0_{e}.json")
    fb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p12_head_b.sh")
    if os.path.exists(fb):
        for line in open(fb):
            for job in line.strip().strip("()&").split(";"):
                w = job.split()
                if "run" not in w:
                    continue
                i = w.index("run")                       # ... <script> run SEED SPLIT ENVS|x CTL,CTL
                script, sd, envs, ctls = w[i - 1], int(w[i + 1]), w[i + 3], w[i + 4].split(",")
                for c in ctls:
                    if script.endswith("p12_head.py"):
                        add("b: original plan", sd, c, H.fname("b", sd, c))
                    else:
                        add("b: addendum 2", sd, f"{c} [{envs}]", H2.fname("b", sd, c, H2.env_list(envs)))
    return E


def verify(stages=None, show=True):
    """Report expected vs present outputs per stage and seed, naming every missing configuration. Returns the number missing."""
    E = expected()
    miss_total = 0
    for st, by in E.items():
        if stages and not any(st.startswith(x) for x in stages):
            continue
        cnt = []
        for sd, items in sorted(by.items()):
            miss = [lab for lab, pth in items if not os.path.exists(pth)]
            miss_total += len(miss)
            cnt.append(f"seed {sd}: {len(items) - len(miss)}/{len(items)}")
            if miss and show:
                say(f"    MISSING [{st}] seed {sd}: " + ", ".join(miss[:40]) + (f" ... (+{len(miss) - 40})" if len(miss) > 40 else ""))
        if show:
            say(f"  coverage [{st}] " + "; ".join(cnt))
    if show:
        say(f"  => {'ALL EXPECTED OUTPUTS PRESENT' if miss_total == 0 else f'{miss_total} EXPECTED OUTPUTS MISSING'}")
    return miss_total

if __name__ == "__main__":
    {"select": select, "estimate": estimate, "select2": select2, "plan_b": plan_b, "estimate2": estimate2,
     "verify": lambda: verify()}[sys.argv[1]]()
