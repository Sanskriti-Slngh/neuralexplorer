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
        sel0 = sel["0"]["best"]                                          # causal families were tuned on seed 0
        rows += [(f"causal {f}", sel0.get(f)) for f in sorted(sel0) if f.split(":")[0] in ("soft", "boost", "reset", "nassar")]
        entries = [(n, c, load("b", seed, c) if c else None) for n, c in rows]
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
        say("  recovery (item 6; mean e(1-10) by k = tasks of the current world already written; change-point environments):")
        for name, c, r in [("learned", "", L)] + entries:
            if r is None:
                continue
            rc = recovery(r, info, CHANGEPOINT_ENVS)
            say(f"    {name:28s} new: " + " ".join(f"k{lo}+ {rc[(False, lo)][0]:.3f}" for lo in (0, 1, 2, 4, 8))
                + "  | return: " + " ".join(f"k{lo}+ {rc[(True, lo)][0]:.3f}" for lo in (0, 1, 2, 4, 8)))
    say("\n== summary over seeds (mean difference vs learned; scale on the all-changing pool)")
    for name, v in summary.items():
        ac = sum(v["all-changing"]) / len(v["all-changing"])
        say(f"  {name:28s} " + " | ".join(f"{p} {sum(x) / len(x):+.4f}" for p, x in v.items()) + f"   -> {scale(ac)}")
    open(f"{H.R12}/head_report_b.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"select": select, "estimate": estimate}[sys.argv[1]]()
