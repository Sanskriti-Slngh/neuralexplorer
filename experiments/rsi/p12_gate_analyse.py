"""Phase 12 LW follow-up E report: EXPLORATORY (research/rsi_phase12_gate_plan.md). Reads results/rsi/p12/lw/gate; writes
results/rsi/p12/lw/gate/report_gate.txt and summary_gate.json. The registered verdict is unchanged."""
import json
import os

import torch

import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p12_gate as Q

ENVS, CLS, SEEDS = L.ENVS, L.CLS, L.SEEDS
GR = Q.GR
OUT, SUM = [], {}
_C = {}
f3 = A.f3
SPLITS = ("c1", "b")
AL = (0.0, 0.5, 1.0, 1.5, 2.0)


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def ld(f):
    if f not in _C:
        _C[f] = torch.load(f, weights_only=True)
    return _C[f]


def tags():
    return [(e, c) for e in ENVS for c in CLS]


def diff(d, kA, kB, mask=None, idx=0, raw=False):
    sa, ca, sch = XA.strata(d, kA + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)
    sb, cb, _ = XA.strata(d, kB + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)
    return A.boot_ratio([(1, sa, ca), (-1, sb, cb)], sch)


def lvl(d, k, mask=None, idx=0, raw=False):
    return XA.con(d, k + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)


def cons(rs, sign):
    return all((r[2] < 0) if sign < 0 else (r[1] > 0) for r in rs)


# ------------------------------------------------------------------------------------------------ Gate 0
def gate():
    say("######## G1. Conditional suppression rule: tuning on split a (schedules 0-4), R* e(1-10)")
    for sd in SEEDS:
        j = json.load(open(f"{GR}/a/tune_s{sd}.json"))
        sc = sorted(j["scores"].items(), key=lambda kv: kv[1])
        fixed = {k: v for k, v in j["scores"].items() if k.endswith("0.0, 0.0)")}
        say(f"  seed {sd}: net {j['net_half']:.5f} dir {j['dir_half']:.5f} | best {tuple(j['best'])} {j['scores'][str(tuple(j['best']))]:.5f}"
            f" | top: " + "; ".join(f"{k} {v:.5f}" for k, v in sc[:4]))
        say(f"          fixed-lambda row (b = c = 0): " + "; ".join(f"{k} {v:.5f}" for k, v in sorted(fixed.items())) +
            f" | standardisation x1 {j['std'][0]:.2f}+-{j['std'][1]:.2f}, x2 {j['std'][2]:.2f}+-{j['std'][3]:.2f}")
        cap = (j["net_half"] - j["scores"][str(tuple(j["best"]))]) / (j["net_half"] - j["dir_half"])
        say(f"          share of the writer's split-a gain captured by the tuned rule: {cap:.2f}")
        SUM[f"tune/{sd}"] = dict(best=j["best"], share_a=cap)

    say("\n######## G2. Downstream (identical evaluation; net, dir, supp@tuned from follow-up D on the same streams)")
    for sp in SPLITS:
        ds = [ld(f"{GR}/{sp}/cond_s{sd}.pt") for sd in SEEDS]
        say(f"\n  ==== split {sp} (pairing checks " + ", ".join(f"{d['meta']['pair_check']:.1e}" for d in ds) + ")")
        for lr in ("gp", "own"):
            for idx, lab in ((0, "e(1-10)"), (1, "e(1-3)")):
                lv = {a: [lvl(d, f"{lr}|{a}", idx=idx)[0] for d in ds] for a in ("net", "dir", "supp_t", "cond")}
                say(f"  [{lr}, {lab}] levels: " + " ".join(f"{a} " + "/".join(f"{x:.4f}" for x in v) for a, v in lv.items()))
                for A_, B_ in (("cond", "net"), ("dir", "cond"), ("cond", "supp_t"), ("dir", "net")):
                    r = [diff(d, f"{lr}|{A_}", f"{lr}|{B_}", idx=idx) for d in ds]
                    say(f"    {A_} - {B_}: " + " ; ".join(f3(x) for x in r))
                    SUM[f"g/{sp}/{lr}/{idx}/{A_}-{B_}"] = r
                sh = [SUM[f"g/{sp}/{lr}/{idx}/cond-net"][i][0] / SUM[f"g/{sp}/{lr}/{idx}/dir-net"][i][0] for i in range(3)]
                say(f"    share of the writer's gain captured by cond: " + " / ".join(f"{x:.2f}" for x in sh))
                SUM[f"gshare/{sp}/{lr}/{idx}"] = sh
                if idx == 0:
                    for rk in (1, 2):
                        r = [diff(d, f"{lr}|dir", f"{lr}|cond", mask=A.rmask(rk)) for d in ds]
                        rc = [diff(d, f"{lr}|cond", f"{lr}|net", mask=A.rmask(rk)) for d in ds]
                        say(f"    rank-{rk}: cond - net " + " ; ".join(f3(x) for x in rc) + " | dir - cond " + " ; ".join(f3(x) for x in r))

    say("\n######## G3. What the tuned rule does: mean lambda by world rank x misleadingness m (lambda < 0 sharpens, > 0 suppresses)")
    for sp in SPLITS:
        for sd in SEEDS:
            d = ld(f"{GR}/{sp}/cond_s{sd}.pt")
            row = []
            for rk in (1, 2):
                for nm, lo, hi in (("m<0.1", -1, 0.1), ("0.1-0.5", 0.1, 0.5), ("m>=0.5", 0.5, 9)):
                    v = torch.cat([d[f"lam/{e}/{c}"][((d[f"r/{e}/{c}"] == rk)[:, None] & (d[f"m/{e}/{c}"] >= lo) & (d[f"m/{e}/{c}"] < hi)
                                                       & (d[f"lam/{e}/{c}"] != 0))] for e, c in tags()])
                    row.append(f"r{rk} {nm} {v.mean():+.3f}")
            say(f"  {sp} seed {sd} cfg {tuple(d['meta']['cfg'])}: " + " | ".join(row))

    say("\n######## G4. Gate 0 reading (frozen): share = (net - cond) / (net - dir), c1, e(1-10), both learners, all seeds")
    shs = SUM["gshare/c1/gp/0"] + SUM["gshare/c1/own/0"]
    rd = "RULE CAPTURES" if min(shs) >= 0.8 else ("WRITER BEYOND" if max(shs) < 0.5 else "BETWEEN")
    SUM["gate_read"] = rd
    say(f"  shares gp {'/'.join(f'{x:.2f}' for x in SUM['gshare/c1/gp/0'])} own {'/'.join(f'{x:.2f}' for x in SUM['gshare/c1/own/0'])} -> {rd}")


# ------------------------------------------------------------------------------------------------ alpha
def metric_arrays(d, lr):
    """per stratum: errors [N, 18] for every alpha."""
    return {t: torch.stack([XA.metric(d[f"{lr}|a{al}/{t[0]}/{t[1]}"], 0) for al in AL], 0) for t in tags()}


def alpha():
    say("\n######## A1. Writer residual strength alpha (0 = network write, 1 = trained writer): levels, e(1-10)")
    astar = {}
    for lr in ("gp", "own"):
        for sp in ("b", "c1"):
            ds = [ld(f"{GR}/{sp}/alpha_s{sd}.pt") for sd in SEEDS]
            lv = {al: [lvl(d, f"{lr}|a{al}")[0] for d in ds] for al in AL}
            say(f"  [{lr}] {sp} (a1 checks " + ", ".join(f"{d['meta']['a1_check']:.1e}" for d in ds) + "): "
                + " ".join(f"a{al} " + "/".join(f"{x:.4f}" for x in v) for al, v in lv.items()))
            for rk in (1, 2):
                lvr = {al: [lvl(d, f"{lr}|a{al}", mask=A.rmask(rk))[0] for d in ds] for al in AL}
                say(f"      rank {rk}: " + " ".join(f"a{al} " + "/".join(f"{x:.4f}" for x in v) for al, v in lvr.items()))
            if sp == "b":
                astar[lr] = [AL[min(range(len(AL)), key=lambda i: lv[AL[i]][k])] for k in range(3)]
                say(f"      -> global alpha* selected on b: {astar[lr]}")
    SUM["astar"] = astar

    say("\n######## A2. Headroom on c1 against the global alpha* (gain = e(alpha*) - e(policy); positive = better than alpha*)")
    for lr in ("gp", "own"):
        ds = [ld(f"{GR}/c1/alpha_s{sd}.pt") for sd in SEEDS]
        rows = {k: [] for k in ("a1", "lag", "stratum", "stream", "probe")}
        for k_, d in enumerate(ds):
            ai = AL.index(astar[lr][k_])
            Ea = metric_arrays(d, lr)
            for t, Et in Ea.items():
                tag = f"{t[0]}/{t[1]}"
                es = Et[ai]
                since = d[f"since/{tag}"]
                prev_best = Et[:, :, :-1].argmin(0)                                  # [N, 17] best alpha at probe i-1
                choice = torch.full_like(es, ai, dtype=torch.long)
                ok = since[:, 1:] >= 4
                choice[:, 1:] = torch.where(ok, prev_best, torch.full_like(prev_best, ai))
                lag = Et.gather(0, choice[None])[0]
                strat = Et[Et.mean((1, 2)).argmin()]
                stream = Et.gather(0, Et.mean(2).argmin(0)[None, :, None].expand(1, *es.shape))[0]
                probe = Et.min(0).values
                d[f"h_a1|{lr}/{tag}"] = es - Et[AL.index(1.0)]
                d[f"h_lag|{lr}/{tag}"], d[f"h_stratum|{lr}/{tag}"] = es - lag, es - strat
                d[f"h_stream|{lr}/{tag}"], d[f"h_probe|{lr}/{tag}"] = es - stream, es - probe
                d[f"lagused|{lr}/{tag}"] = (choice != ai).float()
            for k in rows:
                rows[k].append(lvl(d, f"h_{k}|{lr}", raw=True))
        used = [lvl(d, f"lagused|{lr}", raw=True)[0] for d in ds]
        say(f"  [{lr}] alpha* {astar[lr]}")
        say(f"    alpha = 1 (trained writer) vs alpha*: e(alpha*) - e(1) " + " ; ".join(f3(x) for x in rows["a1"]))
        say(f"    H_lag (causal, previous probe in the same world; deviates from alpha* at {'/'.join(f'{x:.2f}' for x in used)} of probes): "
            + " ; ".join(f3(x) for x in rows["lag"]))
        for k in ("stratum", "stream", "probe"):
            say(f"    oracle per {k} (in-sample, optimistic): " + " ; ".join(f3(x) for x in rows[k]))
        for rk in (1, 2):
            r = [lvl(d, f"h_lag|{lr}", raw=True, mask=A.rmask(rk)) for d in ds]
            say(f"    H_lag rank {rk}: " + " ; ".join(f3(x) for x in r))
        SUM[f"head/{lr}"] = rows
    lag = SUM["head/gp"]["lag"]
    rd = "HEADROOM" if all(x[0] >= 0.003 and x[1] > 0 for x in lag) else ("NO HEADROOM" if all(x[0] < 0.003 for x in lag) else "MIXED")
    SUM["alpha_read"] = rd
    say(f"\n  -> alpha reading (frozen; GP H_lag >= 0.003 with CI > 0 on all seeds): {rd}")


def main():
    need = ([f"{GR}/a/tune_s{sd}.json" for sd in SEEDS] + [f"{GR}/{sp}/{k}_s{sd}.pt" for sp in SPLITS for k in ("cond", "alpha") for sd in SEEDS])
    miss = [f for f in need if not os.path.exists(f)]
    say(f"PHASE 12 LW FOLLOW-UP E (EXPLORATORY; registered verdict unchanged): COVERAGE {len(need) - len(miss)} of {len(need)} outputs")
    for f in miss:
        say("  MISSING", f)
    if miss:
        return
    cpu = sum(json.load(open(f"{GR}/a/tune_s{sd}.json"))["cpu_s"] for sd in SEEDS) + sum(
        ld(f"{GR}/{sp}/{k}_s{sd}.pt")["meta"]["cpu_s"] for sp in SPLITS for k in ("cond", "alpha") for sd in SEEDS)
    SUM["cpu_h"] = cpu / 3600
    say(f"  compute: {cpu / 3600:.2f} CPU-h")
    gate()
    alpha()
    open(f"{GR}/report_gate.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(SUM, open(f"{GR}/summary_gate.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
