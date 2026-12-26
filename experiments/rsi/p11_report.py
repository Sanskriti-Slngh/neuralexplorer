"""Phase 11 report: applies research/rsi_phase11_plan.md (pre-registered) mechanically.
Usage: .venv/bin/python p11_report.py [SET]   (SET test | conf; default test) -> results/rsi/p11/report_SET.txt, decisions_SET.json
"""
import json
import math
import os
import sys

import torch

import p10_report as RP
import p11_drift as DR
import p11_stat as ST

R11 = DR.R11
NB = 2000
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
SEEDS = (0, 1, 2)


def cboot(ds, scheds, g, alpha=0.05):
    point = torch.stack([d.mean() for d in ds]).mean().item()
    stats = []
    for d, sc in zip(ds, scheds):
        S = int(sc.max()) + 1
        cs = torch.zeros(S).index_add_(0, sc, d)
        cn = torch.zeros(S).index_add_(0, sc, torch.ones_like(d))
        idx = torch.randint(S, (NB, S), generator=g)
        stats.append(cs[idx].sum(1) / cn[idx].sum(1).clamp(min=1))
    bs = torch.stack(stats).mean(0)
    return point, bs.quantile(alpha / 2).item(), bs.quantile(1 - alpha / 2).item()


cat = RP.cat
f3 = RP.f3


class Drift:
    def __init__(self, set_name):
        self.E = torch.load(f"{R11}/drift_errs/{set_name}.pt", weights_only=False)
        self.cls = self.E["meta"]["classes"]
        self.tj = json.load(open(f"{R11}/drift_tuned.json"))

    def key(self, arm, ro, seed, env, c):
        k = f"{arm}|{ro}/{seed}/{env}/{c}"
        if arm in ("identity", "oracle"):                            # reference rows carry no readout or seed
            return f"{arm}/-/{env}/{c}"
        return k if k in self.E else f"{arm}|{ro}/-/{env}/{c}"

    def per_stream(self, arm, ro, seed, env, c, sel=None):
        x = self.E[self.key(arm, ro, seed, env, c)]                  # [N, 18] or [N, 3]
        if sel is None:
            return x.mean(1)
        m = sel(env, c).float()
        return (x * m).sum(1) / m.sum(1).clamp(min=1), m.sum(1) > 0

    def contrast(self, a, b, seed, envs, g, ro="native", rob=None, alpha=0.05, sel=None):
        ds, ss = [], []
        for env in envs:
            for c in self.cls:
                sc = self.E[f"sched/{env}/{c}"].long()
                if sel is None:
                    d = self.per_stream(a, ro, seed, env, c) - self.per_stream(b, rob or ro, seed, env, c)
                    ds.append(d), ss.append(sc)
                else:
                    xa, ok = self.per_stream(a, ro, seed, env, c, sel)
                    xb, _ = self.per_stream(b, rob or ro, seed, env, c, sel)
                    if ok.sum() > 0:
                        ds.append((xa - xb)[ok]), ss.append(sc[ok])
        return cboot(ds, ss, g, alpha)

    def mean(self, arm, ro, seed, envs, sel=None):
        v = []
        for env in envs:
            for c in self.cls:
                if sel is None:
                    v.append(self.per_stream(arm, ro, seed, env, c).mean())
                else:
                    x, ok = self.per_stream(arm, ro, seed, env, c, sel)
                    if ok.any():
                        v.append(x[ok].mean())
        return torch.stack(v).mean().item()

    def bins(self):
        """Selectors over probe positions for abrupt/recurring: before (next change 1-4 tasks ahead), k 0-3, 4-7, 8-15, >= 16 tasks since
        the last change (probes before the first change are excluded from the k bins)."""
        P = torch.tensor(DR.PROBES)

        def info(env, c):
            ch = self.E[f"change/{env}/{c}"]                           # [N, 73], ch[:, t]: a new world starts at position t
            pos = torch.arange(ch.shape[1])
            last = torch.where(ch, pos, torch.full_like(pos, -10 ** 6)).cummax(1).values[:, P]         # last change <= p
            big = torch.full_like(pos, 10 ** 6)
            nxt = torch.stack([torch.where(ch[:, p + 1:], pos[p + 1:], big[p + 1:]).min(1).values if p + 1 < ch.shape[1]
                               else torch.full((len(ch),), 10 ** 6) for p in DR.PROBES], 1)            # first change > p
            return last, nxt

        def mk(lo, hi, before=False):
            def sel(env, c):
                last, nxt = info(env, c)
                if before:
                    return (nxt - P[None] >= 1) & (nxt - P[None] <= 4)
                k = P[None] - last
                return (last >= 0) & (k >= lo) & (k <= hi)
            return sel
        return {"before (change in 1-4)": mk(0, 0, True), "k 0-3": mk(0, 3), "k 4-7": mk(4, 7), "k 8-15": mk(8, 15), "k >= 16": mk(16, 10 ** 6)}


def table(D, rows, envs, g, title, sel=None, alpha_family=True):
    """rows: list of (label, a, b, ro, rob). Bonferroni over the table."""
    m = len(rows)
    say(f"\n  {title}  (95% intervals; [adj] = Bonferroni-adjusted for m = {m})")
    flagged = []
    for label, a, b, ro, rob in rows:
        cs = [D.contrast(a, b, s, envs, g, ro, rob, sel=sel) for s in SEEDS]
        ca = [D.contrast(a, b, s, envs, g, ro, rob, alpha=0.05 / m, sel=sel) for s in SEEDS] if alpha_family else cs
        k = [cat(*c) for c in cs]
        ka = [cat(*c) for c in ca]
        say(f"    {label:52s} " + " ; ".join(f"{f3(c)} {kk}" for c, kk in zip(cs, k)) + f"  [adj: {'/'.join(ka)}]")
        if all(x == "superior" for x in ka) or all(x == "inferior" for x in ka):
            flagged.append(label)
    return flagged


def drift_report(set_name, dec):
    D = Drift(set_name)
    tj = D.tj
    g = torch.Generator().manual_seed(1111)
    C = tj["Cstar"]
    say(f"######## CHANGING ENVIRONMENTS ({set_name}); C* = {C} {tj['conv_config'][C]} (dev native {tj['conv_dev'][C]:.4f}); conventional dev scores "
        + ", ".join(f"{k} {v:.4f}" for k, v in tj["conv_dev"].items()) + f"; eps_dev {tj['eps_dev']}")
    say("  absolute primary metric (native readout, mean e(1-10) over probes, classes, changing environments) per seed:")
    arms = ["Q7-drift", "Count-drift", "Rate-drift", "Q7", "Q7-drift:rmean", "Q7-drift:rshuffle", "Q7-drift:rate", "Q7-drift:eps=dev", "Q7-drift:eps=e2"]
    for a in arms:
        say(f"    {a:20s} " + " / ".join(f"{D.mean(a, 'native', s, DR.CHANGING):.3f}" for s in SEEDS)
            + " | stationary " + " / ".join(f"{D.mean(a, 'native', s, ('stationary',)):.3f}" for s in SEEDS))
    for r in DR.GRIDS:
        say(f"    {r:20s} {D.mean(r, 'native', 0, DR.CHANGING):.3f} | stationary {D.mean(r, 'native', 0, ('stationary',)):.3f}")
    say(f"    identity {D.mean('identity', 'native', 0, DR.CHANGING):.3f} | oracle {D.mean('oracle', 'native', 0, DR.CHANGING):.3f} (changing)")
    # primary
    say("\n  PRIMARY (pre-registered; native readout; changing environments pooled):")
    p1 = [D.contrast("Q7-drift", "Count-drift", s, DR.CHANGING, g) for s in SEEDS]
    p2 = [D.contrast("Q7-drift", C, s, DR.CHANGING, g) for s in SEEDS]
    for nm, cs in (("P1 Q7-drift - Count-drift", p1), (f"P2 Q7-drift - C* ({C})", p2)):
        say(f"    {nm:34s} " + " ; ".join(f"{f3(c)} {cat(*c)}" for c in cs))
    ok1, ok2 = all(cat(*c) == "superior" for c in p1), all(cat(*c) == "superior" for c in p2)
    dec["P1"], dec["P2"] = [cat(*c) for c in p1], [cat(*c) for c in p2]
    dec["primary_success"] = ok1 and ok2
    say(f"    -> PRIMARY {'SUCCESS' if ok1 and ok2 else 'NOT MET'} (P1 {'superior on all seeds' if ok1 else 'not superior on all seeds'}; P2 {'superior on all seeds' if ok2 else 'not superior on all seeds'})")
    flags = []
    # secondary
    for env in DR.ENVS:
        flags += table(D, [(f"[{env}] Q7-drift - Count-drift", "Q7-drift", "Count-drift", "native", None),
                           (f"[{env}] Q7-drift - C*", "Q7-drift", C, "native", None),
                           (f"[{env}] Q7-drift - Rate-drift", "Q7-drift", "Rate-drift", "native", None),
                           (f"[{env}] Q7-drift - Q7 (stationary-trained)", "Q7-drift", "Q7", "native", None)], (env,), g, f"per environment: {env}")
    rows = [("intact - r-mean (experience dependence of eta)", "Q7-drift", "Q7-drift:rmean", "native", None),
            ("intact - r-shuffle", "Q7-drift", "Q7-drift:rshuffle", "native", None),
            ("intact - rate transplant (learned eta schedule)", "Q7-drift", "Q7-drift:rate", "native", None),
            ("intact - eps at dev-optimal fixed", "Q7-drift", "Q7-drift:eps=dev", "native", None),
            ("intact - eps = e^2", "Q7-drift", "Q7-drift:eps=e2", "native", None)]
    flags += table(D, rows, DR.CHANGING, g, "interventions and eps / eta separation (changing environments pooled)")
    rows = []
    for ro in ("sqrt", "lin", "tuned"):
        rows += [(f"P1 at readout {ro}", "Q7-drift", "Count-drift", ro, None), (f"P2 at readout {ro}", "Q7-drift", C, ro, None)]
    rows += [("P1 own learner (positions 24, 48, 72)", "Q7-drift", "Count-drift", "own", None)]
    flags += table(D, rows, DR.CHANGING, g, "other levels of evidence (I tuned, III sqrt / lin, II(b) own learner)")
    say("  native - tuned per arm (changing pooled; how much external calibration changes each arm): " + " | ".join(
        f"{a} {D.mean(a, 'native', 0 if a in DR.GRIDS else 0, DR.CHANGING) - D.mean(a, 'tuned', 0, DR.CHANGING):+.3f}" for a in ["Q7-drift", "Count-drift", "Rate-drift", "Q7", C]))
    # recovery
    bins = D.bins()
    say("\n  recovery curves (abrupt + recurring; native; mean e(1-10) per bin, seeds averaged):")
    for b, sel in bins.items():
        say(f"    {b:24s} " + " | ".join(f"{a} {sum(D.mean(a, 'native', s, ('abrupt', 'recurring'), sel) for s in SEEDS) / 3:.3f}"
                                     for a in ["Q7-drift", "Count-drift", "Rate-drift", C, "oracle"]))
    for b, sel in bins.items():
        flags += table(D, [(f"[{b}] Q7-drift - Count-drift", "Q7-drift", "Count-drift", "native", None),
                           (f"[{b}] Q7-drift - C*", "Q7-drift", C, "native", None)], ("abrupt", "recurring"), g, f"recovery bin {b}", sel=sel)
    flags += table(D, [("[stationary] Q7-drift - Count-drift (cost of updating)", "Q7-drift", "Count-drift", "native", None),
                       ("[stationary] Q7-drift - Rate-drift", "Q7-drift", "Rate-drift", "native", None)], ("stationary",), g, "cost of unnecessary updating (stationary)")
    flags += table(D, [("[k >= 16] Q7-drift - Count-drift", "Q7-drift", "Count-drift", "native", None),
                       ("[k >= 16] Q7-drift - Rate-drift", "Q7-drift", "Rate-drift", "native", None)], ("abrupt", "recurring"), g,
                   "cost of updating in long stable periods", sel=bins["k >= 16"])
    # natural behaviour
    say("\n  natural update behaviour (eta and r at every write; test streams):")
    for arm in ("Q7-drift", "Q7"):
        for s in SEEDS:
            m = DR.build_arm(arm, s)
            with torch.no_grad():
                c0 = m.ctx(torch.tensor([[49.0]]), torch.tensor([[0.0]]), torch.tensor([48.0]))
                c1 = m.ctx(torch.tensor([[49.0]]), torch.tensor([[1.0]]), torch.tensor([48.0]))
                base = math.log((1 / 49) / (1 - 1 / 49))
                e0 = torch.sigmoid(base + m.q_net(c0)[0, 0, 0]).item()
                e1 = torch.sigmoid(base + m.q_net(c1)[0, 0, 0]).item()
            row = []
            for envs in (("stationary",), DR.CHANGING):
                eta = torch.cat([D.E[f"{arm}|eta/{s}/{e}/{c}"] for e in envs for c in D.cls])
                r = torch.cat([D.E[f"{arm}|r/{s}/{e}/{c}"] for e in envs for c in D.cls])
                q = eta[:, 48].quantile(torch.tensor([0.05, 0.5, 0.95]))
                rq = r[:, 48].quantile(torch.tensor([0.05, 0.5, 0.95]))
                row.append(f"{'stationary' if len(envs) == 1 else 'changing'}: eta@48 5/50/95% {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}, r@48 {rq[0]:.3f}/{rq[1]:.3f}/{rq[2]:.3f}, realised range {q[2] - q[0]:.3f}")
            ev = []
            for e in ("abrupt", "recurring"):
                for c in D.cls:
                    ch = D.E[f"change/{e}/{c}"][:, :72]
                    eta = D.E[f"{arm}|eta/{s}/{e}/{c}"]
                    r = D.E[f"{arm}|r/{s}/{e}/{c}"]
                    for i, t in zip(*torch.nonzero(ch, as_tuple=True)):
                        if 4 <= t <= 67:
                            ev.append(torch.stack([eta[i, t - 4:t].mean(), eta[i, t:t + 4].mean(), r[i, t - 4:t].mean(), r[i, t:t + 4].mean()]))
            ev = torch.stack(ev).mean(0) if ev else torch.zeros(4)
            say(f"    {arm} seed {s}: checkpoint eta@48 r=0 -> 1: {e0:.3f} -> {e1:.3f} (range {e1 - e0:.3f}); " + "; ".join(row)
                + f"; event-locked eta before/after a change {ev[0]:.3f}/{ev[1]:.3f}, r {ev[2]:.3f}/{ev[3]:.3f}")
            etaall = torch.cat([D.E[f"{arm}|eta/{s}/{e}/{c}"][:, 48] for e in DR.ENVS for c in D.cls])
            qa = etaall.quantile(torch.tensor([0.05, 0.95]))
            dec.setdefault("exercised", {})[f"{arm}/{s}"] = dict(realised=(qa[1] - qa[0]).item(), checkpoint=e1 - e0,
                                                                exercised=bool((qa[1] - qa[0]).item() >= 0.5 * abs(e1 - e0)))
            say(f"      -> realised 5-95% eta range at N = 48 (all environments) {(qa[1] - qa[0]).item():.3f} vs checkpoint range {e1 - e0:.3f}: "
                f"sensitivity {'EXERCISED' if (qa[1] - qa[0]).item() >= 0.5 * abs(e1 - e0) else 'not exercised'} (rule: >= half)")
    dec["flags_drift"] = flags
    say(f"\n  secondary contrasts superior/inferior at the Bonferroni-adjusted level on all seeds (need confirmation on p11-drift-conf): {flags}")


def stat_report(dec, set_name="test"):
    p = f"{R11}/stat_errs/{set_name}.pt"
    if not os.path.exists(p):
        say("\n######## STATIONARY BLOCK: not yet available")
        return
    E = torch.load(p, weights_only=False)
    g = torch.Generator().manual_seed(2222)
    sched = [E[f"sched/{c}"].long() for c in ST.W.HELD]

    def has(a):
        return f"{a}|native/0/{ST.W.HELD[0]}" in E

    def mean(a, ro, s):
        return torch.stack([E[f"{a}|{ro}/{s}/{c}"].mean() for c in ST.W.HELD]).mean().item()

    def con(a, b, s, ro, rob=None, alpha=0.05):
        return cboot([E[f"{a}|{ro}/{s}/{c}"] - E[f"{b}|{rob or ro}/{s}/{c}"] for c in ST.W.HELD], sched, g, alpha)

    say(f"\n######## STATIONARY BLOCK (secondary; p11-{set_name}; Phase 10 primary cell)")
    arms = ["Q7", "Q7init"] + ST.CELLS + list(ST.TRAINED)
    say("  absolute e(1-10) (seeds averaged): native / sqrt / lin / tuned / own learner")
    for a in arms:
        if has(a):
            say(f"    {a:16s} " + " / ".join(f"{sum(mean(a, ro, s) for s in SEEDS) / 3:.3f}" for ro in ("native", "sqrt", "lin", "tuned"))
                + (f" / {sum(mean(a, 'own', s) for s in SEEDS) / 3:.3f}" if f"{a}|own/0/{ST.W.HELD[0]}" in E else ""))
    rows = [("K1 Q7 - T-eps-dev (native)", "Q7", "T-eps-dev", "native"), ("K3 Q7 - T-frozen-pred (native)", "Q7", "T-frozen-pred", "native"),
            ("K3 Q7 - T-frozen-pred (tuned)", "Q7", "T-frozen-pred", "tuned"), ("K4 Q7 - Q7init (tuned, level I)", "Q7", "Q7init", "tuned"),
            ("K4 Q7 - Q7init (native)", "Q7", "Q7init", "native"), ("K6 Q7 - T-eps-dev (own learner)", "Q7", "T-eps-dev", "own"),
            ("K6 Q7 - Q7init (own learner)", "Q7", "Q7init", "own"), ("K7 Q7 - Count-stat (native)", "Q7", "Count-stat", "native"),
            ("Q7 - T-rate (native)", "Q7", "T-rate", "native"), ("Q7 - T-eps-weak (native)", "Q7", "T-eps-weak", "native"),
            ("Q7 - T-eps-strong (native)", "Q7", "T-eps-strong", "native"), ("Q7 - cell:TLd (native; transplant, dev eps)", "Q7", "cell:TLd", "native"),
            ("Q7 - cell:IFl (native; trained eps into untrained, = A5:IIT)", "Q7", "cell:IFl", "native")]
    rows = [r for r in rows if has(r[1]) and has(r[2])]
    m = len(rows)
    flags = []
    for label, a, b, ro in rows:
        if ro == "own" and f"{b}|own/0/{ST.W.HELD[0]}" not in E:
            continue
        cs = [con(a, b, s, ro) for s in SEEDS]
        ca = [con(a, b, s, ro, alpha=0.05 / m) for s in SEEDS]
        ka = [cat(*c) for c in ca]
        say(f"    {label:56s} " + " ; ".join(f"{f3(c)} {cat(*c)}" for c in cs) + f"  [adj: {'/'.join(ka)}]")
        if all(x == "superior" for x in ka) or all(x == "inferior" for x in ka):
            flags.append(label)
    say("  K5 native - tuned per arm: " + " | ".join(f"{a} {sum(mean(a, 'native', s) - mean(a, 'tuned', s) for s in SEEDS) / 3:+.3f}" for a in arms if has(a)))
    dec["flags_stat"] = flags


def main():
    set_name = sys.argv[1] if len(sys.argv) > 1 else "test"
    dec = {}
    say(f"PHASE 11 REPORT (rules: research/rsi_phase11_plan.md, pre-registered). Set: {set_name}. Phase 10's registered verdict is unchanged.")
    if os.path.exists(f"{R11}/drift_errs/{set_name}.pt"):
        drift_report(set_name, dec)
    if set_name in ("test", "conf"):
        stat_report(dec, set_name)
    if "primary_success" in dec:
        dec["D8"] = dec["primary_success"]
        say(f"\n== DECISION: primary {'SUCCESS -> D = 8 replication (section 8)' if dec['primary_success'] else 'NOT MET -> no D = 8 replication'}")
    open(f"{R11}/report_{set_name}.txt", "w").write("\n".join(L) + "\n")
    json.dump(dec, open(f"{R11}/decisions_{set_name}.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
