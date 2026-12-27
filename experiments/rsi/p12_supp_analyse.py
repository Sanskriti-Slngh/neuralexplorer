"""Phase 12 LW follow-up D report: EXPLORATORY (research/rsi_phase12_supp_plan.md). Reads results/rsi/p12/lw/supp; writes
results/rsi/p12/lw/supp/report_supp.txt and summary_supp.json. The registered verdict is unchanged."""
import json
import os

import torch

import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p12_supp as P

ENVS, CLS, SEEDS, PROBES = L.ENVS, L.CLS, L.SEEDS, L.PROBES
SR, TAU = P.SR, P.TAU
OUT, SUM = [], {}
_C = {}
f3 = A.f3
ARMS = P.ARMS
NAME = {"net": "net", "dir": "dir", "rw": "rw", "supp_t": "supp@tuned", "supp_m": "supp@matched"}
SPLITS = ("c1", "b")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def ld(sp, sd):
    f = f"{SR}/{sp}/mech_s{sd}.pt"
    if f not in _C:
        _C[f] = torch.load(f, weights_only=True)
    return _C[f]


def tags():
    return [(e, c) for e in ENVS for c in CLS]


def derive(d, name, fn):
    """d[name/env/cls] = fn(env, cls) for every stratum (cached in d)."""
    if f"{name}/{ENVS[0]}/{CLS[0]}" not in d:
        for e, c in tags():
            d[f"{name}/{e}/{c}"] = fn(e, c)


def mean_ci(d, key, mask=None, idx=0, raw=True):
    return XA.con(d, key + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)


def diff_ci(d, kA, kB, mask=None, idx=0, raw=False, maskB=None):
    sa, ca, sch = XA.strata(d, kA + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)
    sb, cb, _ = XA.strata(d, kB + "/{env}/{cls}", mask=maskB or mask, idx=idx, raw=raw)
    return A.boot_ratio([(1, sa, ca), (-1, sb, cb)], sch)


def cons(rs, sign):
    """all CIs exclude 0 in the direction sign (-1: below 0, +1: above 0)."""
    return all((r[2] < 0) if sign < 0 else (r[1] > 0) for r in rs)


def wmask(a, extra=None):
    """valid writes; extra(d, e, c) -> [N, 72] bool."""
    def f(d, e, c):
        m = d[f"w_valid|{a}/{e}/{c}"]
        return m & extra(d, e, c) if extra is not None else m
    return f


R2 = lambda a: (lambda d, e, c: d[f"w_r2|{a}/{e}/{c}"])
R1 = lambda a: (lambda d, e, c: ~d[f"w_r2|{a}/{e}/{c}"])
K1 = lambda d, e, c: d[f"kk/{e}/{c}"] >= 1


def AND(*fs):
    def f(d, e, c):
        m = fs[0](d, e, c)
        for g in fs[1:]:
            m = m & g(d, e, c)
        return m
    return f


# ------------------------------------------------------------------------------------------------ 1. selection
def sec_sel():
    say("######## 1a. Suppression writer lam selection on development split a only (R*, e(1-10), 7 envs x 4 classes, all probes)")
    for sd in SEEDS:
        j = json.load(open(f"{SR}/a/sel_s{sd}.json"))
        say(f"  seed {sd}: " + " ".join(f"{float(k):.1f}:{v:.4f}" for k, v in j["scores"].items()) + f" | stored net {j['net_score_stored']:.4f}"
            f" (lam 0 geometry check {j['lam0_check']:.1e})")
        say(f"          -> lam_tuned {j['lam_tuned']}; dir writer median per-write log-odds suppression {j['sigma_med_dir']:.3f} (mean"
            f" {j['sigma_mean_dir']:.3f}) -> lam_matched {j['lam_matched']:.3f}; writer dir@sel score on a "
            f"{json.load(open(f'{L.RL}/selected.json'))[str(sd)]['dir_scores'][str(json.load(open(f'{L.RL}/selected.json'))[str(sd)]['dir'])]:.4f}")
        SUM[f"sel/{sd}"] = {k: j[k] for k in ("lam_tuned", "lam_matched", "sigma_med_dir")}


# ------------------------------------------------------------------------------------------------ 1b. downstream comparison
def sec_down():
    say("\n######## 1b. Downstream comparison (identical evaluation: GP R* and Q7's own learner, fresh states), e(1-10) unless noted")
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        say(f"\n  ==== split {sp} (trajectory checks vs stored: " + "; ".join(", ".join(f"{a} {v:.1e}" for a, v in d["meta"]["traj_check"].items()) for d in ds) + ")")
        for lr in ("gp", "own"):
            for idx, lab in ((0, "e(1-10)"), (1, "e(1-3)")):
                lv = {a: [XA.con(d, f"{lr}|{a}" + "/{env}/{cls}", idx=idx)[0] for d in ds] for a in ARMS}
                say(f"  [{lr}, {lab}] levels: " + " ".join(f"{NAME[a]} " + "/".join(f"{x:.4f}" for x in lv[a]) for a in ARMS))
                for A_, B_ in (("dir", "net"), ("supp_t", "net"), ("supp_m", "net"), ("rw", "net"), ("dir", "supp_t"), ("dir", "supp_m")):
                    r = [diff_ci(d, f"{lr}|{A_}", f"{lr}|{B_}", idx=idx) for d in ds]
                    say(f"    {NAME[A_]} - {NAME[B_]}: " + " ; ".join(f3(x) for x in r))
                    SUM[f"down/{sp}/{lr}/{idx}/{A_}-{B_}"] = r
                for s_ in ("supp_t", "supp_m"):
                    sh = [(SUM[f"down/{sp}/{lr}/{idx}/{s_}-net"][i][0] / SUM[f"down/{sp}/{lr}/{idx}/dir-net"][i][0]) for i in range(3)]
                    say(f"    share of the writer's gain captured by {NAME[s_]}: " + " / ".join(f"{x:.2f}" for x in sh))
                    SUM[f"share/{sp}/{lr}/{idx}/{s_}"] = sh
                if idx == 0:
                    for rk in (1, 2):
                        r = [diff_ci(d, f"{lr}|dir", f"{lr}|supp_t", mask=A.rmask(rk)) for d in ds]
                        say(f"    rank-{rk} dir - supp@tuned: " + " ; ".join(f3(x) for x in r))


# ------------------------------------------------------------------------------------------------ 2. selectivity
def sec_sel2():
    say("\n######## 2. Selective discovery vs generic suppression (rank-2 worlds, every valid write; network estimate vs arm's write on")
    say("  the same write; u1 from the arm's own geometry). Pure suppression: Delta log kappa = 0 when u1 lies in the true subspace")
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        say(f"\n  ==== split {sp}")
        for sub, extra in (("all valid writes", None), ("k >= 1 (as B3)", K1)):
            say(f"  [{sub}]")
            for a in ("dir", "rw", "supp_t", "supp_m"):
                mk = wmask(a, AND(R2(a), extra) if extra else R2(a))
                agg = []
                for d in ds:
                    v = {k: mean_ci(d, f"w_{k}|{a}", mask=mk)[0] for k in ("rho1_n", "rho1_w", "rho2_n", "rho2_w", "share_n", "share_w")}
                    pred = v["rho2_n"] * (1 - v["rho1_w"]) / (1 - v["rho1_n"])
                    agg.append(f"rho1 {v['rho1_n']:.3f}->{v['rho1_w']:.3f} rho2 {v['rho2_n']:.3f}->{v['rho2_w']:.3f} (proportional {pred:.4f} vs {v['rho2_w']:.4f})")
                say(f"    {NAME[a]:12s} aggregate: " + " | ".join(agg))
                for d in ds:
                    derive(d, f"dshare|{a}", lambda e, c, d=d: d[f"w_share_w|{a}/{e}/{c}"] - d[f"w_share_n|{a}/{e}/{c}"])
                    derive(d, f"dlkpos|{a}", lambda e, c, d=d: (d[f"w_dlogk|{a}/{e}/{c}"] > 0).float())
                rk = [mean_ci(d, f"w_dlogk|{a}", mask=mk) for d in ds]
                rs = [mean_ci(d, f"dshare|{a}", mask=mk) for d in ds]
                fp = [mean_ci(d, f"dlkpos|{a}", mask=mk)[0] for d in ds]
                say(f"      Delta log kappa (v2 vs mean irrelevant direction): " + " ; ".join(f3(x) for x in rk))
                say(f"      share2(w) - share2(n) (v2's share of the weight left after u1): " + " ; ".join(f3(x) for x in rs))
                say(f"      fraction of writes with Delta log kappa > 0: " + " / ".join(f"{x:.3f}" for x in fp))
                SUM[f"selec/{sp}/{sub[:3]}/{a}"] = dict(dlogk=rk, dshare=rs, fpos=fp)
        rk, rs = SUM[f"selec/{sp}/all/dir"]["dlogk"], SUM[f"selec/{sp}/all/dir"]["dshare"]
        rd = "SELECTIVE" if cons(rk, 1) and cons(rs, 1) else ("ANTI-SELECTIVE" if cons(rk, -1) and cons(rs, -1) else "GENERIC")
        SUM[f"selec_read/{sp}"] = rd
        say(f"  -> reading (dir, all valid rank-2 writes): {rd}")
    rd = [SUM[f"selec_read/{sp}"] for sp in SPLITS]
    SUM["selec_read"] = rd[0] if rd[0] == rd[1] else "GENERIC"
    say(f"  -> overall (must agree on c1 and b): {SUM['selec_read']}")


# ------------------------------------------------------------------------------------------------ 3a/3b. conditional suppression
def bins_contrast(d, key, mhi, mlo):
    sa, ca, sch = XA.strata(d, key + "/{env}/{cls}", mask=mhi, raw=True)
    sb, cb, _ = XA.strata(d, key + "/{env}/{cls}", mask=mlo, raw=True)
    return A.boot_ratio([(1, sa, ca), (-1, sb, cb)], sch)


def sec_mech():
    say("\n######## 3a. Does the writer suppress the dominant direction more when it is misleading? sigma = logit(rho1_n) - logit(rho1_w)")
    say("  (m = off-subspace mass of u1; supp@tuned has a constant sigma = -2 log(1 - lam) by construction)")
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        say(f"\n  ==== split {sp}")
        for a in ("dir", "rw", "supp_t"):
            mb = {nm: (lambda lo, hi: (lambda d, e, c: (d[f"w_m|{a}/{e}/{c}"] >= lo) & (d[f"w_m|{a}/{e}/{c}"] < hi)))(lo, hi)
                  for nm, lo, hi in (("m<0.1", -1, 0.1), ("0.1-0.5", 0.1, 0.5), ("m>=0.5", 0.5, 9))}
            row = []
            for nm, f in mb.items():
                v = [mean_ci(d, f"w_sigma|{a}", mask=wmask(a, f))[0] for d in ds]
                cnt = [sum(int(wmask(a, f)(d, e, c).sum()) for e, c in tags()) for d in ds]
                row.append(f"{nm} {'/'.join(f'{x:.3f}' for x in v)} (n {'/'.join(str(x) for x in cnt)})")
            say(f"  {NAME[a]:12s} sigma by m: " + "; ".join(row))
            r = [bins_contrast(d, f"w_sigma|{a}", wmask(a, mb["m>=0.5"]), wmask(a, mb["m<0.1"])) for d in ds]
            say(f"      sigma(m >= 0.5) - sigma(m < 0.1): " + " ; ".join(f3(x) for x in r))
            SUM[f"mis/{sp}/{a}"] = r
            k0 = lambda d, e, c: (d[f"kk/{e}/{c}"] == 0)
            r = [bins_contrast(d, f"w_sigma|{a}", wmask(a, k0), wmask(a, K1)) for d in ds]
            lv = [mean_ci(d, f"w_sigma|{a}", mask=wmask(a, k0))[0] for d in ds]
            say(f"      first write in a new world (k = 0; sigma {'/'.join(f'{x:.3f}' for x in lv)}) - k >= 1: " + " ; ".join(f3(x) for x in r))
            SUM[f"k0/{sp}/{a}"] = r
        SUM[f"mis_read/{sp}"] = cons(SUM[f"mis/{sp}/dir"], 1)
        say(f"  -> dir suppresses more when u1 is misleading (contrast > 0 on all seeds): {SUM[f'mis_read/{sp}']}")

    say("\n######## 3b. Does suppression vary with evidence that another direction is relevant? (u1 correct: m < 0.1)")
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        say(f"\n  ==== split {sp}")
        good = lambda a: (lambda d, e, c: d[f"w_m|{a}/{e}/{c}"] < 0.1)
        for a in ("dir", "rw"):
            for ev in ("e_true", "e_net"):
                rr = []
                for d in ds:
                    base = wmask(a, AND(R2(a), good(a)))
                    vals = torch.cat([d[f"w_{ev}|{a}/{e}/{c}"][base(d, e, c)] for e, c in tags()])
                    q1, q2 = torch.quantile(vals, torch.tensor([1 / 3, 2 / 3])).tolist()
                    lo = wmask(a, AND(R2(a), good(a), lambda d_, e, c: d_[f"w_{ev}|{a}/{e}/{c}"] < q1))
                    hi = wmask(a, AND(R2(a), good(a), lambda d_, e, c: d_[f"w_{ev}|{a}/{e}/{c}"] >= q2))
                    r = bins_contrast(d, f"w_sigma|{a}", hi, lo)
                    rr.append((r, q1, q2, mean_ci(d, f"w_sigma|{a}", mask=lo)[0], mean_ci(d, f"w_sigma|{a}", mask=hi)[0]))
                say(f"  {NAME[a]:4s} {ev:6s} tertile cuts " + " / ".join(f"{x[1]:.3f},{x[2]:.3f}" for x in rr) +
                    "; sigma low " + "/".join(f"{x[3]:.3f}" for x in rr) + " high " + "/".join(f"{x[4]:.3f}" for x in rr))
                say(f"       sigma(top) - sigma(bottom tertile): " + " ; ".join(f3(x[0]) for x in rr))
                SUM[f"evid/{sp}/{a}/{ev}"] = [x[0] for x in rr]
            v = [mean_ci(d, f"w_sigma|{a}", mask=wmask(a, AND(R1(a), good(a)))) for d in ds]
            say(f"  {NAME[a]:4s} rank-1 worlds, u1 correct (no other relevant direction): sigma " + " ; ".join(f3(x) for x in v))
            SUM[f"r1good/{sp}/{a}"] = v
        SUM[f"evid_read/{sp}"] = cons(SUM[f"evid/{sp}/dir/e_true"], 1)
        say(f"  -> dir suppresses more with more true evidence for another direction (all seeds): {SUM[f'evid_read/{sp}']}")


# ------------------------------------------------------------------------------------------------ 3c. harmful vs beneficial
def sec_harm():
    say("\n######## 3c. Harmful vs beneficial corrections")
    say("  downstream, per probe geometry: Delta = e_arm - e_net (e(1-10)); beneficial < -0.005, harmful > +0.005; sign with |Delta| > 1e-4")
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        say(f"\n  ==== split {sp}")
        for lr in ("gp", "own"):
            for a in ("dir", "rw", "supp_t", "supp_m"):
                cells = []
                for d in ds:
                    dl = {t: XA.metric(d[f"{lr}|{a}/{t[0]}/{t[1]}"], 0) - XA.metric(d[f"{lr}|net/{t[0]}/{t[1]}"], 0) for t in tags()}
                    x = torch.cat([v.flatten() for v in dl.values()])
                    ben, harm = x < -0.005, x > 0.005
                    pos, neg = (x > 1e-4).float().mean().item(), (x < -1e-4).float().mean().item()
                    cells.append(f"ben {ben.float().mean():.3f} (mean {x[ben].mean() if ben.any() else 0:+.4f}) harm {harm.float().mean():.3f} "
                                 f"(mean {x[harm].mean() if harm.any() else 0:+.4f}) better/worse {neg:.3f}/{pos:.3f}")
                    SUM.setdefault(f"harm/{sp}/{lr}/{a}", []).append(dict(ben=ben.float().mean().item(), harm=harm.float().mean().item(),
                                                                         better=neg, worse=pos))
                say(f"  [{lr}] {NAME[a]:12s} " + " | ".join(cells))
        say("  per write (distance to the task's normalised true projector; +-1e-3): beneficial / harmful fractions by rank")
        for a in ("dir", "rw", "supp_t", "supp_m"):
            row = []
            for rk, msk in (("r1", R1(a)), ("r2", R2(a))):
                v = []
                for d in ds:
                    mk = wmask(a, msk)
                    bn = torch.cat([((d[f"w_dist_w|{a}/{e}/{c}"] < d[f"w_dist_n|{a}/{e}/{c}"] - 1e-3) & mk(d, e, c)).flatten() for e, c in tags()]).float().sum()
                    hm = torch.cat([((d[f"w_dist_w|{a}/{e}/{c}"] > d[f"w_dist_n|{a}/{e}/{c}"] + 1e-3) & mk(d, e, c)).flatten() for e, c in tags()]).float().sum()
                    n = sum(int(mk(d, e, c).sum()) for e, c in tags())
                    v.append(f"{bn / n:.3f}/{hm / n:.3f}")
                row.append(f"{rk} " + " ".join(v))
            say(f"    {NAME[a]:12s} " + "; ".join(row))


# ------------------------------------------------------------------------------------------------ 3d. B3 excluding divergent
def sec_b3():
    say("\n######## 3d. B3 classes recomputed on full-batch trajectories; with and without numerically divergent streams")
    x2 = json.load(open(f"{L.RL}/x2/summary_x2.json")) if os.path.exists(f"{L.RL}/x2/summary_x2.json") else {}
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        ndiv = [sum(int(d[f"div/{e}/{c}"].sum()) for e, c in tags()) for d in ds]
        where = [sorted({f"{e}/{c}" for e, c in tags() if d[f"div/{e}/{c}"].any()}) for d in ds]
        say(f"\n  ==== split {sp}: divergent streams (of {sum(len(ds[0][f'r/{e}/{c}']) for e, c in tags())}) " + " / ".join(str(x) for x in ndiv)
            + "; strata " + " | ".join(",".join(w) if w else "-" for w in where))
        for d in ds:
            for a in ARMS:
                for e, c in tags():
                    E5, W_, R_ = d[f"b3_E5|{a}/{e}/{c}"], d[f"b3_W|{a}/{e}/{c}"], d[f"b3_R|{a}/{e}/{c}"]
                    rec = R_ >= TAU
                    ins = ~rec & (E5 < TAU)
                    est = ~rec & ~ins & (W_ < TAU)
                    ret = ~rec & ~ins & ~est
                    for nm, v in (("rec", rec), ("ins", ins), ("est", est), ("ret", ret)):
                        d[f"cls_{nm}|{a}/{e}/{c}"] = v.float()
        for excl in (False, True):
            say(f"  [{'excluding divergent streams' if excl else 'all streams'}]")
            for a in ("net", "dir", "supp_t", "supp_m"):
                mk = (lambda a_: (lambda d, e, c: d[f"b3_valid|{a_}/{e}/{c}"] & (~d[f"div/{e}/{c}"][:, None] if excl else True)))(a)
                row = []
                for nm in ("rec", "ins", "est", "ret"):
                    v = [mean_ci(d, f"cls_{nm}|{a}", mask=mk)[0] for d in ds]
                    row.append(f"{nm} {'/'.join(f'{x:.3f}' for x in v)}")
                    SUM[f"b3/{sp}/{int(excl)}/{a}/{nm}"] = v
                say(f"    {NAME[a]:12s} " + "; ".join(row))
            mk = lambda d, e, c: d[f"b3_valid|net/{e}/{c}"] & (~d[f"div/{e}/{c}"][:, None] if excl else True)
            for s_ in ("dir", "supp_t", "supp_m"):
                r = [diff_ci(d, f"cls_rec|{s_}", "cls_rec|net", mask=mk, raw=True) for d in ds]
                say(f"    {NAME[s_]} - net fraction recovered: " + " ; ".join(f3(x) for x in r))
            r = [diff_ci(d, "cls_rec|dir", "cls_rec|supp_t", mask=mk, raw=True) for d in ds]
            say(f"    dir - supp@tuned fraction recovered: " + " ; ".join(f3(x) for x in r))
        if x2:
            say(f"  published B3 (rank-2-subset trajectories): net rec " + "/".join(f"{x:.3f}" for x in x2[f"B3/{sp}/net/rec"]) +
                ", dir rec " + "/".join(f"{x:.3f}" for x in x2[f"B3/{sp}/dir/rec"]))


# ------------------------------------------------------------------------------------------------ 3e. presence
def sec_pres():
    say("\n######## 3e. Why do identity and random geometries beat the learned model on 'second-direction presence'?")
    say("  rank-2 probes with k_eff >= 1. present2 = s2 >= tau uses only the eigenvalues inside the true subspace; selective presence")
    say("  additionally requires the weaker true direction to outweigh every irrelevant direction. gp = R* e(1-10)")
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        say(f"\n  ==== split {sp}")
        mk = lambda d, e, c: (d[f"r/{e}/{c}"] == 2)[:, None] & (d[f"keff/{e}/{c}"] >= 1)
        for g in ARMS + ("I", "rand4", "rand2"):
            dd = ds if g in ARMS else ds[:1]
            for d in dd:
                derive(d, f"pg_selpresf|{g}", lambda e, c, d=d: d[f"pg_selpres|{g}/{e}/{c}"].float())
                derive(d, f"pg_offm|{g}", lambda e, c, d=d: 1 - d[f"pg_on|{g}/{e}/{c}"])
            vals = {k: [mean_ci(d, f"pg_{k}|{g}", mask=mk)[0] for d in dd] for k in ("on", "s2", "present2", "selpresf", "cmin", "offmax")}
            gp = [XA.con(d, f"gp|{g}" + "/{env}/{cls}", mask=mk)[0] for d in dd]
            say(f"  {NAME.get(g, g):12s} on-subspace " + "/".join(f"{x:.3f}" for x in vals["on"]) + " s2 " + "/".join(f"{x:.3f}" for x in vals["s2"])
                + " present2 " + "/".join(f"{x:.3f}" for x in vals["present2"]) + " SELECTIVE presence " + "/".join(f"{x:.3f}" for x in vals["selpresf"])
                + " c_min " + "/".join(f"{x:.3f}" for x in vals["cmin"]) + " max irrelevant " + "/".join(f"{x:.3f}" for x in vals["offmax"])
                + " gp " + "/".join(f"{x:.4f}" for x in gp))
            SUM[f"pres/{sp}/{g}"] = dict(vals, gp=gp)


# ------------------------------------------------------------------------------------------------ post hoc (descriptive)
def sec_posthoc():
    say("\n######## POST HOC (descriptive, defined after seeing 3a-3b): dir's sigma by world rank x misleadingness m")
    for sp in SPLITS:
        ds = [ld(sp, sd) for sd in SEEDS]
        for rk, rm in ((1, R1("dir")), (2, R2("dir"))):
            row = []
            for nm, lo, hi in (("m<0.1", -1, 0.1), ("0.1-0.5", 0.1, 0.5), ("m>=0.5", 0.5, 9)):
                f = (lambda lo, hi: (lambda d, e, c: (d[f"w_m|dir/{e}/{c}"] >= lo) & (d[f"w_m|dir/{e}/{c}"] < hi)))(lo, hi)
                v = [mean_ci(d, "w_sigma|dir", mask=wmask("dir", AND(rm, f))) for d in ds]
                row.append(f"{nm} " + " ; ".join(f3(x) for x in v))
                SUM[f"posthoc/{sp}/r{rk}/{nm}"] = v
            say(f"  {sp} rank-{rk}: " + " | ".join(row))


# ------------------------------------------------------------------------------------------------ 4. decision
def sec_decide():
    say("\n######## 4. Decision (frozen rule, supp@tuned; e(1-10), both learners, all three seeds)")
    outp = all(cons(SUM[f"down/{sp}/{lr}/0/dir-supp_t"], -1) for sp in SPLITS for lr in ("gp", "own"))
    repro = all(min(SUM[f"share/c1/{lr}/0/supp_t"]) >= 0.8 for lr in ("gp", "own")) and not outp
    rd = "OUTPERFORMS" if outp else ("REPRODUCES" if repro else "PARTIAL")
    SUM["decision"] = rd
    say(f"  dir - supp@tuned < 0 (CI) on all seeds, both learners, c1 and b: {outp}")
    say(f"  share captured by supp@tuned on c1 (gp / own): " + " | ".join("/".join(f"{x:.2f}" for x in SUM[f"share/c1/{lr}/0/supp_t"]) for lr in ("gp", "own")))
    say(f"  -> {rd}")


def main():
    need = [f"{SR}/a/sel_s{sd}.json" for sd in SEEDS] + [f"{SR}/{sp}/mech_s{sd}.pt" for sp in SPLITS for sd in SEEDS]
    miss = [f for f in need if not os.path.exists(f)]
    say(f"PHASE 12 LW FOLLOW-UP D (EXPLORATORY; registered verdict unchanged): COVERAGE {len(need) - len(miss)} of {len(need)} outputs")
    for f in miss:
        say("  MISSING", f)
    if miss:
        return
    cpu = sum(json.load(open(f"{SR}/a/sel_s{sd}.json"))["cpu_s"] for sd in SEEDS) + sum(ld(sp, sd)["meta"]["cpu_s"] for sp in SPLITS for sd in SEEDS)
    say(f"  compute: {cpu / 3600:.2f} CPU-h")
    SUM["cpu_h"] = cpu / 3600
    sec_sel(); sec_down(); sec_sel2(); sec_mech(); sec_harm(); sec_b3(); sec_pres(); sec_posthoc(); sec_decide()
    open(f"{SR}/report_supp.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(SUM, open(f"{SR}/summary_supp.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
