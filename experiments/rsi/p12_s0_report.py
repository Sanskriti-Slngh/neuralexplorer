"""Phase 12 Stage 0 report (pre-registration research/rsi_phase12_stage0_plan.md). Written before any split-b or c0 output was read.
Run through: .venv/bin/python p12_s0_analyse.py report   -> results/rsi/p12/s0/report.txt, decisions.json"""
import json
import math
import os

import torch

import p12_analyse as A
import p12_s0 as S
import p12_s0_analyse as AN

R0 = S.R0
CLS = A.CLS
SEEDS = (0, 1, 2)
M_CONF = 8
ALPHA_ADJ = 0.05 / M_CONF
POOLS = {"returning": S.RETURNING, "non-returning": S.NONRET, "all seven": S.ENVS}
PROBES = S.PROBES
L = []
DEC = {}


def say(*a):
    s = " ".join(str(x) for x in a)
    L.append(s)
    print(s, flush=True)


def ld(p):
    return torch.load(p, weights_only=False)


_INFO = {}


def info(split):
    if split not in _INFO:
        _INFO[split] = ld(f"{R0}/{split}/info.pt")
    return _INFO[split]


def sched(split, envs, cinfo=False):
    I = ld(f"{R0}/{split}/C_info.pt") if cinfo else info(split)
    return {(e, c): I[f"sched/{e}/{c}"] for e in envs for c in CLS}


# ------------------------------------------------------------------------------------------------ statistics
def boot(diffs, sch, B=2000, seed=0):
    """diffs: list of {stratum: per-stream values (NaN = no scored probe)}; schedules resampled jointly within strata.
    -> points [len], boots [len, B]"""
    g = torch.Generator().manual_seed(seed)
    keys = list(diffs[0])
    pts, bs = [], torch.zeros(len(diffs), B)
    for i, d in enumerate(diffs):
        pts.append(torch.stack([torch.nanmean(d[k]) for k in keys]).mean().item())
    for k in keys:
        sc = sch[k]
        ok = torch.stack([~torch.isnan(d[k]) for d in diffs]).all(0)
        ids = sc[ok].unique()
        pick = torch.randint(len(ids), (B, len(ids)), generator=g)
        for i, d in enumerate(diffs):
            means = torch.stack([d[k][ok & (sc == u)].mean() for u in ids])
            bs[i] += means[pick].mean(1)
    return pts, bs / len(keys)


def ci(b, alpha=0.05):
    return torch.quantile(b, alpha / 2).item(), torch.quantile(b, 1 - alpha / 2).item()


def cat(p, lo, hi, mu):
    if p <= -mu and hi < 0:
        return "superior"
    if p >= mu and lo > 0:
        return "inferior"
    if -mu < lo and hi < mu:
        return "equivalent"
    return "inconclusive"


def f3(p, lo, hi):
    return f"{p:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def pv(get, envs, mask=None):
    """per-stream values {stratum: [N]} from get(env, cls) -> [N, P] e(1-10); mask(env, cls) -> [N, P] bool."""
    out = {}
    for e in envs:
        for c in CLS:
            x = get(e, c)
            if mask is None:
                out[(e, c)] = x.mean(1)
            else:
                m = mask(e, c).float()
                out[(e, c)] = torch.where(m.sum(1) > 0, (x * m).sum(1) / m.sum(1).clamp(min=1), torch.full((len(x),), float("nan")))
    return out


def sub(a, b):
    return {k: a[k] - b[k] for k in a}


def mean_of(d):
    return torch.stack([torch.nanmean(v) for v in d.values()]).mean().item()


def from_res(r):
    return lambda e, c: r[f"e/{e}/{c}"][..., 0]


# ------------------------------------------------------------------------------------------------ 0-B
LADDER = [("L0", "learned:x5", "native", "learned network (native readout)"),
          ("L1", "omean:rec:x5", "native", "oracle accumulation of the network's writes (removes weighting / timing)"),
          ("L2", "omean:rec:x5", "tuned", "+ tuned downstream readout"),
          ("L3", "omean:rec:x10", "tuned", "+ 10 examples per task (observations)"),
          ("L4", "omean:nonrec:x10", "tuned", "+ writes without recursive feedback of the metric"),
          ("L5", "T10", "tuned", "true-function gradients at the same 10 inputs (estimation error of the learned writer)"),
          ("L6", "T64", "tuned", "true gradients at 64 fresh inputs (finite evaluation points)"),
          ("L7", "P", "tuned", "true subspace (AGOP bias)"),
          ("ref", "P", "oracle1/32", "true subspace, headroom-study reference readout")]
SOURCES = {"insufficient observations": [("L2", "L3"), ("L5", "L6")],
           "biased geometry estimation": [("L4", "L5"), ("L6", "L7")],
           "recursive accumulation": [("L0", "L1"), ("L3", "L4")],
           "downstream prediction (readout)": [("L1", "L2")]}
SINGLE = ["omean:rec:x10", "omean:nonrec:x5", "learned:x10", "T5", "T10", "GP5:nr", "GP10:nr", "GP40:nr", "GP5:rc", "GP10:rc", "GP40:rc"]


def report_b(split):
    sel = json.load(open(f"{R0}/selected.json"))
    ideal = ld(f"{R0}/{split}/B_ideal.pt")
    keff = lambda e, c: ideal[f"keff/{e}/{c}"] >= 1
    inst = lambda e, c: ideal[f"keff/{e}/{c}"] == 0
    say(f"\n######## 0-B WRITE QUALITY ({split}); probes with at least one write in the current world (k_eff >= 1); readouts tuned on split a")
    dec = {}
    for pool, envs in (("six changing", S.CHG), ("stationary", ("stationary",))):
        say(f"\n  [{pool}]")
        per_seed = []
        for s in SEEDS:
            rd = ld(f"{R0}/{split}/s{s}/B_readouts.pt")
            ro = sel[str(s)]["readout"]
            getter = (lambda rd_, ro_: (lambda nm, r: (lambda e, c: rd_[f"{nm}|{(ro_[nm] if r == 'tuned' else r)}/{e}/{c}"])))(rd, ro)
            vals = {st: pv(getter(nm, r), envs, keff) for st, nm, r, _ in LADDER}
            pts, bs = boot([sub(vals[a], vals[b]) for (a, b) in zip([x[0] for x in LADDER][:-1], [x[0] for x in LADDER][1:])], sched(split, envs))
            absv = {st: mean_of(v) for st, v in vals.items()}
            gap = absv["L0"] - absv["ref"]
            per_seed.append((absv, pts, bs, gap, vals, getter))
        say("  " + " | ".join(f"seed {s}" for s in SEEDS))
        for i, (st, nm, r, lab) in enumerate(LADDER):
            row = f"    {st:4s} {lab[:70]:70s} " + " / ".join(f"{p[0][st]:.4f}" for p in per_seed)
            if i:
                row += "   error removed by the step " + " ; ".join(f"{f3(p[1][i - 1], *ci(p[2][i - 1]))}" for p in per_seed)
            say(row)
        say("    gap L0 - ref: " + " / ".join(f"{p[3]:.4f}" for p in per_seed))
        shares = {}
        for i in range(1, len(LADDER)):
            a, b = LADDER[i - 1][0], LADDER[i][0]
            sh = [(p[0][a] - p[0][b]) / p[3] for p in per_seed]
            shares[f"{a}->{b}"] = sh
            say(f"    share of the gap closed by {a}->{b}: " + " / ".join(f"{x:+.0%}" for x in sh))
        say("  the user's four sources (share of the gap, seeds 0 / 1 / 2):")
        src = {}
        for nm, steps in SOURCES.items():
            v = [sum((p[0][a] - p[0][b]) / p[3] for a, b in steps) for p in per_seed]
            src[nm] = v
            say(f"    {nm:34s} " + " / ".join(f"{x:+.0%}" for x in v) + "   (" + " + ".join(f"{a}->{b}" for a, b in steps) + ")")
        floor = [p[0]["ref"] for p in per_seed]
        say(f"    downstream floor: the GP's own error with the true subspace (ref) {floor[0]:.4f}; identity metric "
            f"{mean_of(pv(lambda e, c: ld(f'{R0}/{split}/refs.pt')[f'identity/{e}/{c}'][..., 0], envs, keff)):.4f}")
        say("  single substitutions from L2 (tuned readouts; change against L2):")
        for nm in SINGLE:
            v = []
            for absv, pts, bs, gap, vals, getter in per_seed:
                x = mean_of(pv(getter(nm, "tuned"), envs, keff))
                v.append((x, x - absv["L2"], (absv["L2"] - x) / gap))
            say(f"    {nm:18s} " + " / ".join(f"{a:.4f} ({d:+.4f}, {sh:+.0%} of gap)" for a, d, sh in v))
        if pool == "six changing":
            dec["shares"], dec["sources"] = shares, src
            dec["H12.4a_timing_share"] = [x for x in shares["L0->L1"]]
            dec["H12.4b_write_share"] = [sum((p[0][a] - p[0][b]) / p[3] for a, b in zip(["L2", "L3", "L4", "L5", "L6"], ["L3", "L4", "L5", "L6", "L7"])) for p in per_seed]
            # change instants
            inst_v = []
            for absv, pts, bs, gap, vals, getter in per_seed:
                inst_v.append((mean_of(pv(getter("learned:x5", "native"), envs, inst)), mean_of(pv(getter("omean:rec:x5", "tuned"), envs, inst)),
                               mean_of(pv(getter("P", "oracle1/32"), envs, inst))))
            say("  change-instant probes (k_eff = 0; no write of the current world yet): learned / oracle accumulation (tuned) / true subspace: "
                + " ; ".join(f"{a:.3f} / {b:.3f} / {c:.3f}" for a, b, c in inst_v))
    # capture: bias vs noise of single writes
    say("\n  capture tr(P G) / tr(G) (1 = entirely inside the true subspace), six changing environments: single writes | world-mean geometry at probes")
    caps = {}
    for nm in ("T5", "T10", "T64", "GP5:nr", "GP10:nr", "GP40:nr", "GP5:rc", "GP40:rc"):
        c1 = torch.stack([ideal[f"cap1:{nm}/{e}/{c}"].mean() for e in S.CHG for c in CLS]).mean().item()
        cm = torch.stack([S.capture(ideal[f"M:{nm}/{e}/{c}"], ideal[f"M:P/{e}/{c}"])[keff(e, c)].mean() for e in S.CHG for c in CLS]).mean().item()
        caps[nm] = (c1, cm)
    for s in SEEDS:
        for nex in (5, 10):
            for ctl in ("omean:rec", "omean:nonrec"):
                r = ld(f"{R0}/{split}/s{s}/B_{ctl.replace(':', '_')}_x{nex}.pt")
                c1 = torch.stack([S.capture(r[f"W/{e}/{c}"], ideal[f"Pt/{e}/{c}"]).mean() for e in S.CHG for c in CLS]).mean().item()
                cm = torch.stack([S.capture(r[f"M/{e}/{c}"], ideal[f"M:P/{e}/{c}"])[keff(e, c)].mean() for e in S.CHG for c in CLS]).mean().item()
                caps[f"net {ctl} x{nex} s{s}"] = (c1, cm)
    for k, (c1, cm) in caps.items():
        say(f"    {k:28s} {c1:.3f} | {cm:.3f}")
    dec["capture"] = caps
    DEC[f"0-B/{split}"] = dec
    return dec


# ------------------------------------------------------------------------------------------------ 0-A
def slot_majority(rec, wid):
    """-> maj [N, T]: majority true world of the retrieved slot (from its writes before the close), -1 if none."""
    N, T = rec.shape[:2]
    ns = int(rec[..., 3].max().item()) + 1
    nw = int(wid.max().item()) + 1
    cnt = torch.zeros(N, max(ns, int(rec[..., 5].max().item()) + 1), nw)
    maj = torch.full((N, T), -1, dtype=torch.long)
    ar = torch.arange(N)
    for j in range(T):
        tg = rec[:, j, 5].long()
        c = cnt[ar, tg]
        maj[:, j] = torch.where(c.sum(1) > 0, c.argmax(1), torch.full((N,), -1, dtype=torch.long))
        cnt[ar, rec[:, j, 3].long(), wid[:, j]] += 1
    return maj


def accuracy(split, recs, envs):
    """Detection / trigger / identification / timing for one controller's records {(env, cls): rec [N, 72, 8]}."""
    I = info(split)
    out = {"det": {0: [], 1: [], 3: []}, "trig": {0: [], 1: [], 3: []}}
    dets, chs, rets, fired, fa, outside, ident, lat = [], [], [], [], [], [], [], []
    for e in envs:
        for c in CLS:
            rec = recs[(e, c)]
            T = rec.shape[1]
            ch, seen, wid, k = I[f"change/{e}/{c}"][:, :T], I[f"seen/{e}/{c}"][:, :T], I[f"wid/{e}/{c}"][:, :T], I[f"k/{e}/{c}"][:, :T]
            det, ret = rec[..., 2] > 0, rec[..., 0] > 0
            rt = ch & seen
            maj = slot_majority(rec, wid)
            correct = ret & (maj == wid)
            dets.append(det), chs.append(ch), rets.append(rt), fired.append(correct)
            recent = torch.zeros_like(ch)
            for d in range(4):
                recent[:, d:] |= ch[:, :T - d]
            fa.append(det[~recent & (torch.arange(T)[None] > 0)].float())
            in_ret = seen & (k <= 3)
            outside.append(ret[~in_ret].float())
            ident.append(correct[ret & in_ret].float())
            nx = A.next_change(ch)
            for i, j in rt.nonzero().tolist():
                hit = (correct[i, j:nx[i, j]]).nonzero()
                lat.append(int(hit[0]) if len(hit) else 99)
    det, ch, rt, cr = torch.cat(dets), torch.cat(chs), torch.cat(rets), torch.cat(fired)
    for w in (0, 1, 3):
        out["det"][w] = A.detected(det, ch, w)
        out["trig"][w] = A.detected(cr, rt, w) if rt.any() else float("nan")
    out["false_alarm_rate"] = torch.cat(fa).mean().item()
    out["retrieval_rate_outside_returns"] = torch.cat(outside).mean().item() if outside else float("nan")
    idv = torch.cat(ident)
    out["identification_correct"] = idv.mean().item() if len(idv) else float("nan")
    out["n_retrievals_in_returns"] = len(idv)
    lat = torch.tensor(lat, dtype=torch.float)
    out["latency"] = {"0": (lat == 0).float().mean().item(), "1": (lat == 1).float().mean().item(),
                      "2-3": ((lat >= 2) & (lat <= 3)).float().mean().item(), ">=4": ((lat >= 4) & (lat < 99)).float().mean().item(),
                      "never": (lat == 99).float().mean().item(), "n": len(lat)} if len(lat) else {}
    return out


def recog_auc(split, recs, envs):
    I = info(split)
    pos, neg, zp, zn = [], [], [], []
    for e in envs:
        for c in CLS:
            rec = recs[(e, c)]
            T = rec.shape[1]
            ch, seen = I[f"change/{e}/{c}"][:, :T], I[f"seen/{e}/{c}"][:, :T]
            mg, zs = rec[..., 4], rec[..., 7]
            valid = mg > -99
            later = torch.arange(T)[None] > 0
            pos.append(mg[ch & seen & valid]), neg.append(mg[~ch & valid & later])
            zp.append(zs[ch & later]), zn.append(zs[~ch & later])
    zp, zn = torch.cat(zp), torch.cat(zn)
    ok = lambda t: t[~torch.isnan(t)]
    return A.auc(torch.cat(pos), torch.cat(neg)), A.auc(ok(zp), ok(zn)), len(torch.cat(pos))


def recovery_bins(split, r, envs):
    I = info(split)
    bins = [(0, 0), (1, 1), (2, 3), (4, 999)]
    out = {}
    for ret in (True, False):
        for lo, hi in bins:
            v = []
            for e in envs:
                for c in CLS:
                    k, seen = I[f"k/{e}/{c}"][:, PROBES], I[f"seen/{e}/{c}"][:, PROBES]
                    m = (k >= lo) & (k <= hi) & (seen == ret)
                    v.append(r[f"e/{e}/{c}"][..., 0][m])
            v = torch.cat(v)
            out[("return" if ret else "new/same", f"{lo}-{hi}" if hi < 999 else f">={lo}")] = (v.mean().item() if len(v) else float("nan"), len(v))
    return out


def report_a(split):
    sel = json.load(open(f"{R0}/selected.json"))
    say(f"\n######## 0-A CAUSAL RETRIEVAL ({split}); controllers selected per seed on split a; native e(1-10); contrasts vs 'learned'")
    dec = {"seeds": {}}
    for s in SEEDS:
        o = sel[str(s)]
        ctls = S.a_specs_b(o)
        res = {c: ld(S.fname(split, s, c)) for c in ctls}
        crec, cr = o["crec"], o["crec"].split(":")[4]
        priv = f"mem:o:o:o:{cr}:-:-:-"
        imm = f"lrecall2:i:{cr}"
        simple = o[o["best_simple"]]
        say(f"\n  seed {s}: selected causal retrieval {crec}; tuned simple controls det-n {o['det-n']}, det-r {o['det-r']}, det-m {o['det-m']} "
            f"(best simple on split a: {o['best_simple']})")
        base = res["learned"]
        ds = {}
        for pool, envs in POOLS.items():
            sch = sched(split, envs)
            names = [c for c in ctls if c != "learned"]
            diffs = [sub(pv(from_res(res[c]), envs), pv(from_res(base), envs)) for c in names]
            pts, bs = boot(diffs, sch)
            ds[pool] = dict(zip(names, zip(pts, bs)))
            say(f"   [{pool}] learned {mean_of(pv(from_res(base), envs)):.4f}")
            for c, p, b in zip(names, pts, bs):
                tag = " <- causal retrieval" if c == crec else (" <- matched oracle" if c == priv else (" <- immediate oracle" if c == imm else ""))
                say(f"     {c:34s} {f3(p, *ci(b))}{tag}")
        # fraction of the matched oracle gain
        R = ds["returning"]
        fb = R[crec][1] / R[priv][1]
        f_ = R[crec][0] / R[priv][0]
        fi = R[crec][0] / R[imm][0]
        say(f"   fraction of the matched oracle gain recovered (returning): {f_:.2f} [{ci(fb)[0]:.2f}, {ci(fb)[1]:.2f}]; of the immediate oracle's: {fi:.2f}")
        # recognition beyond retaining alternatives
        sch7 = sched(split, S.ENVS)
        pts, bs = boot([sub(pv(from_res(res[crec]), S.ENVS), pv(from_res(res[simple]), S.ENVS))], sch7)
        lo, hi = ci(bs[0], ALPHA_ADJ)
        k3b = cat(pts[0], lo, hi, 0.005)
        ptsR, bsR = boot([sub(pv(from_res(res[crec]), S.RETURNING), pv(from_res(res[simple]), S.RETURNING))], sched(split, S.RETURNING))
        say(f"   causal retrieval - best simple control ({simple}): all seven {pts[0]:+.4f} [adj {lo:+.4f}, {hi:+.4f}] -> {k3b} (margin 0.005); "
            f"returning {f3(ptsR[0], *ci(bsR[0]))}")
        for e in S.RETURNING:
            p1, b1 = boot([sub(pv(from_res(res[crec]), (e,)), pv(from_res(res[simple]), (e,)))], sched(split, (e,)))
            say(f"     [{e}] causal - simple {f3(p1[0], *ci(b1[0]))}")
        # gate
        pR, bR = R[crec]
        loR, hiR = ci(bR, ALPHA_ADJ)
        pN = ds["non-returning"][crec][0]
        gate = (pR <= -0.010) and (hiR < 0) and (pN <= 0.003)
        say(f"   Stage 1 gate: returning {pR:+.4f} [adj {loR:+.4f}, {hiR:+.4f}], non-returning cost {pN:+.4f} -> {'PASS' if gate else 'not passed'}")
        # factorial
        fac = {}
        for A_ in "oc":
            for T_ in "oc":
                for I_ in "oe":
                    c = [x for x in ctls if x.startswith(f"mem:{A_}:{T_}:{I_}:")][0]
                    fac[(A_, T_, I_)] = R[c][0]
        main = {}
        for pos, nm in ((0, "allocation (memory slots)"), (1, "trigger (when to retrieve)"), (2, "identification (which memory)")):
            d = []
            for key in fac:
                if key[pos] == "o":
                    k2 = list(key)
                    k2[pos] = "c" if pos < 2 else "e"
                    d.append(fac[key] - fac[tuple(k2)])
            main[nm] = sum(d) / len(d)
        say("   factorial on the returning pool (gain vs learned): " + "; ".join(f"{''.join(k)} {v:+.4f}" for k, v in fac.items()))
        say("   main effect of making each part ORACLE (averaged over the other two): " + "; ".join(f"{k} {v:+.4f}" for k, v in main.items()))
        # accuracy
        recs = lambda c, envs: {(e, cl): res[c][f"rec/{e}/{cl}"] for e in envs for cl in CLS}
        acc = accuracy(split, recs(crec, S.ENVS), S.ENVS)
        accR = accuracy(split, recs(crec, S.RETURNING), S.RETURNING)
        say(f"   detection (allocation detector, all seven): changes detected within 0/1/3 tasks {acc['det'][0]:.2f}/{acc['det'][1]:.2f}/{acc['det'][3]:.2f}; "
            f"false-alarm rate per unchanged task {acc['false_alarm_rate']:.3f}")
        say(f"   trigger (returning): returns followed by a CORRECT retrieval within 0/1/3 tasks {accR['trig'][0]:.2f}/{accR['trig'][1]:.2f}/{accR['trig'][3]:.2f}; "
            f"retrieval rate outside the first 4 tasks of returns {acc['retrieval_rate_outside_returns']:.3f} (all seven)")
        say(f"   identification: retrievals in the first 4 tasks of a return that retrieve the true world's memory {accR['identification_correct']:.2f} "
            f"(n = {accR['n_retrievals_in_returns']})")
        say(f"   timing (first correct retrieval after a return): " + ", ".join(f"{k} {v:.2f}" if k != "n" else f"n = {v}" for k, v in accR["latency"].items()))
        aucs = {}
        for c, lab in ((f"mem:o:c:e:{cr}:{crec.split(':')[5]}:-:{crec.split(':')[7]}", "oracle memory"), (crec, "causal memory")):
            a1, a2, npos = recog_auc(split, recs(c, S.RETURNING), S.RETURNING)
            aucs[lab] = a1
            say(f"   recognition AUC ({lab}; first returning task vs unchanged task): {a1:.3f} (n pos {npos}); change-detection AUC of {crec.split(':')[5]} "
                f"on the same streams: {a2:.3f}")
        rb = {c: recovery_bins(split, res[c], S.RETURNING) for c in ("learned", crec, priv, imm)}
        say("   downstream by tasks since the change (returning environments; return segments / new or same world): e(1-10)")
        for key in rb["learned"]:
            say(f"     {key[0]:9s} k {key[1]:5s} " + " | ".join(f"{nm} {rb[c][key][0]:.3f}" for c, nm in (("learned", "learned"), (crec, "causal"),
                                                                                                         (priv, "matched oracle"), (imm, "immediate oracle")))
                + f"  (n {rb['learned'][key][1]})")
        dec["seeds"][s] = dict(crec=crec, simple=simple, dR=pR, dR_adj=(loR, hiR), dN=pN, dPriv=R[priv][0], dImm=R[imm][0], f=f_, f_ci=ci(fb),
                               H3b=(pts[0], lo, hi, k3b), gate=gate, factorial={"".join(k): v for k, v in fac.items()}, main=main,
                               acc=acc, accR=accR, auc=aucs)
    sd = dec["seeds"]
    f_pool = sum(sd[s]["dR"] for s in SEEDS) / sum(sd[s]["dPriv"] for s in SEEDS)
    dec["f_pool"] = f_pool
    dec["H12.2"] = ("supported" if all(sd[s]["auc"]["oracle memory"] >= 0.85 for s in SEEDS) else
                    ("falsified" if any(sd[s]["auc"]["oracle memory"] < 0.75 for s in SEEDS) else "between 0.75 and 0.85"))
    dec["H12.3"] = ("falsified (f < 0.25)" if f_pool < 0.25 else ("supported" if f_pool >= 0.5 and all(sd[s]["dN"] < 0.003 for s in SEEDS) else "partial"))
    cats = [sd[s]["H3b"][3] for s in SEEDS]
    dec["H12.3b"] = "recognition contributes" if all(c == "superior" for c in cats) else ("no contribution (equivalent)" if all(c == "equivalent" for c in cats)
                                                                                        else ("simple control better" if all(c == "inferior" for c in cats) else "inconclusive"))
    dec["gate"] = all(sd[s]["gate"] for s in SEEDS)
    say(f"\n  0-A summary ({split}): pooled fraction of matched oracle gain {f_pool:.2f}; H12.2 {dec['H12.2']}; H12.3 {dec['H12.3']}; "
        f"H12.3b {dec['H12.3b']} ({'/'.join(cats)}); Stage 1 gate {'PASS' if dec['gate'] else 'not passed'}")
    DEC[f"0-A/{split}"] = dec
    return dec


# ------------------------------------------------------------------------------------------------ 0-C
def report_c(split):
    sel = json.load(open(f"{R0}/selected.json"))
    say(f"\n######## 0-C VOLATILITY DOSE-RESPONSE ({split}); 144-task lifetimes; gain = controller - learned (negative = better)")
    dec = {}
    for s in SEEDS:
        o = sel[str(s)]
        r = lambda c: ld(AN.c_file(split, s, c))
        base, nas = r("learned"), r("nassar:0.125:0.3:0.2")
        envc = {e: r(c) for e, c in o["envbest_v"].items()}
        g = {}
        for h in S.HAZ:
            envs = tuple(e for e in S.ENVS_V if e.split("-")[1] == h)
            sch = sched(split, envs, cinfo=True)
            env_get = lambda e, c: envc[e][f"e/{e}/{c}"][..., 0]
            pts, bs = boot([sub(pv(env_get, envs), pv(from_res(base), envs)), sub(pv(from_res(nas), envs), pv(from_res(base), envs))], sch)
            g[h] = (pts, bs)
            say(f"  seed {s} {h} (both variants): learned {mean_of(pv(from_res(base), envs)):.4f}; environment-level oracle {f3(pts[0], *ci(bs[0]))}; "
                f"Nassar {f3(pts[1], *ci(bs[1]))}")
            for e in envs:
                p1, b1 = boot([sub(pv(env_get, (e,)), pv(from_res(base), (e,))), sub(pv(from_res(nas), (e,)), pv(from_res(base), (e,)))], sched(split, (e,), cinfo=True))
                say(f"     {e:16s} env-oracle ({o['envbest_v'][e]}) {f3(p1[0], *ci(b1[0]))}; Nassar {f3(p1[1], *ci(b1[1]))}")
        dec[s] = {h: g[h][0] for h in g}
    res = {}
    for i, nm in ((0, "environment-level oracle"), (1, "Nassar")):
        g8 = sum(dec[s]["h8"][i] for s in SEEDS) / 3
        g2 = sum(dec[s]["h2"][i] for s in SEEDS) / 3
        verdict = "falsified (flat)" if abs(g2 - g8) <= 0.003 else ("supported" if (g2 < 0 and g2 <= 2 * g8 and g8 <= 0) or (g2 < 0 and g8 >= 0) else "not supported")
        res[nm] = (g8, g2, verdict)
        say(f"  H12.5 {nm}: gain at h = 1/8 {g8:+.4f}, h = 1/2 {g2:+.4f} (seeds averaged) -> {verdict}")
    DEC[f"0-C/{split}"] = {"per_seed": dec, "H12.5": res}


# ------------------------------------------------------------------------------------------------ 0-D
def report_d(split="c0"):
    say(f"\n######## 0-D RESTRICTED-ORACLE RATE RESULT on {split} (split-a selections frozen; original p12_head code); six changing environments pooled")
    dec = {}
    for s in SEEDS:
        jobs = AN.d_jobs(s)
        full = {c: ld(AN.d_file(split, s, c, "all")) for c, t in jobs if t == "all"}
        envr = {t: ld(AN.d_file(split, s, c, t)) for c, t in jobs if t != "all" and c.startswith(("const", "floor"))}
        opc = {t: ld(AN.d_file(split, s, c, t)) for c, t in jobs if c.startswith("opiece")}
        base = full["learned"]
        rows = [(c, from_res(full[c]), "causal" if c.split(":")[0] in ("const", "floor", "nassar", "soft") else "restricted oracle") for c in full if c != "learned"]
        rows.append(("environment-level oracle", lambda e, c: envr[e][f"e/{e}/{c}"][..., 0], "restricted oracle"))
        rows.append(("piecewise oracle (seed-0 descent)", lambda e, c: opc[e][f"e/{e}/{c}"][..., 0], "restricted oracle"))
        sch = sched(split, S.CHG)
        pts, bs = boot([sub(pv(g, S.CHG), pv(from_res(base), S.CHG)) for _, g, _ in rows], sch)
        say(f"  seed {s}: learned {mean_of(pv(from_res(base), S.CHG)):.4f}")
        d = {}
        for (nm, _, kind), p, b in zip(rows, pts, bs):
            lo, hi = ci(b, ALPHA_ADJ)
            k = cat(p, lo, hi, 0.01)
            d[nm] = (p, lo, hi, k, kind)
            say(f"     {nm:36s} {f3(p, *ci(b))} [adj {lo:+.4f}, {hi:+.4f}] {k:12s} ({kind})")
        dec[s] = d
    causal = [nm for nm, v in dec[0].items() if v[4] == "causal"]
    sup = [nm for nm in causal if all(dec[s][nm][3] == "superior" for s in SEEDS)]
    eqv = [nm for nm in causal if all(dec[s][nm][3] == "equivalent" for s in SEEDS)]
    verdict = "falsified" if sup else ("supported" if len(eqv) == len(causal) else "partly supported (some causal controllers inconclusive)")
    say(f"  H12.1 (restricted-oracle rate result): causal controllers equivalent within +-0.01 on all seeds: {eqv}; superior: {sup} -> {verdict}")
    say("  The oracle rows are restricted-oracle results: lower bounds on a privileged rate controller's gain, not a ceiling.")
    DEC["0-D"] = {"per_seed": {s: {k: v[:4] for k, v in d.items()} for s, d in dec.items()}, "H12.1": verdict}


def main():
    say("PHASE 12 STAGE 0 REPORT (pre-registration research/rsi_phase12_stage0_plan.md). Evaluation only; Phase 11 and headroom verdicts unchanged.")
    miss = AN.verify(show=True)
    L.extend(AN.L)
    if miss:
        say(f"!! {len(miss)} expected outputs missing: report incomplete")
    for sp in ("b", "c0"):
        report_b(sp)
    for sp in ("b", "c0"):
        report_a(sp)
    for sp in ("b", "c0"):
        report_c(sp)
    report_d("c0")
    open(f"{R0}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(DEC, open(f"{R0}/decisions.json", "w"), indent=1, default=str)
