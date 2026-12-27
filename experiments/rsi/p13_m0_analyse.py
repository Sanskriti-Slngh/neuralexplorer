"""Phase 13 M0 report (research/rsi_phase13_m0_plan.md; readings frozen there). -> results/rsi/p13/m0/report_m0.txt, summary_m0.json"""
import json
import os

import torch

import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p13_m0 as M
import p13_mech as Q

ENVS, CLS, SEEDS = L.ENVS, L.CLS, L.SEEDS
OUT, SUM, _C = [], {}, {}
f3 = A.f3
SPLITS = ("c1", "b")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def ld(sp, sd):
    f = f"{M.OUTD}/{sp}/m0_s{sd}.pt"
    if f not in _C:
        _C[f] = torch.load(f, weights_only=True)
    return _C[f]


def diff(d, kA, kB, mask=None, idx=0, raw=False):
    sa, ca, sch = XA.strata(d, kA + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)
    sb, cb, _ = XA.strata(d, kB + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)
    return A.boot_ratio([(1, sa, ca), (-1, sb, cb)], sch)


def lvl(d, k, mask=None, idx=0, raw=False):
    return XA.con(d, k + "/{env}/{cls}", mask=mask, idx=idx, raw=raw)[0]


def reading(R, int_net, dir_int):
    if all(r >= 0.8 for r in R) and sum(x[1] <= 0 <= x[2] or x[1] > 0 for x in dir_int) >= 2:
        return "CARRIES THE GAIN"
    if all(r <= 0.2 for r in R) and sum(x[1] <= 0 <= x[2] for x in int_net) >= 2:
        return "CARRIES NONE"
    return "PARTIAL"


def main():
    need = [f"{M.OUTD}/{sp}/m0_s{sd}.pt" for sp in SPLITS for sd in SEEDS]
    miss = [f for f in need if not os.path.exists(f)]
    say(f"PHASE 13 M0 (mechanism interventions, D = 4, evaluation only): COVERAGE {len(need) - len(miss)} of {len(need)} outputs")
    for f in miss:
        say("  MISSING", f)
    if miss:
        return
    cpu = sum(ld(sp, sd)["meta"]["cpu_s"] for sp in SPLITS for sd in SEEDS)
    SUM["cpu_h"] = cpu / 3600
    say(f"  compute {cpu / 3600:.2f} CPU-h; pairing checks " + ", ".join(f"{ld(sp, sd)['meta']['pair_check']:.1e}" for sp in SPLITS for sd in SEEDS))
    say("  gain retained R = (e_net - e_int) / (e_net - e_dir); CIs for e_int - e_net and e_dir - e_int (cluster bootstrap)")
    for lr in ("gp", "own"):
        for sp in SPLITS:
            ds = [ld(sp, sd) for sd in SEEDS]
            base = [diff(d, f"{lr}|dir", f"{lr}|net") for d in ds]
            say(f"\n  ==== [{lr}] split {sp}: dir - net " + " ; ".join(f3(x) for x in base))
            for k in Q.KINDS:
                inet = [diff(d, f"{lr}|{k}", f"{lr}|net") for d in ds]
                dint = [diff(d, f"{lr}|dir", f"{lr}|{k}") for d in ds]
                R = [inet[i][0] / base[i][0] for i in range(3)]
                rd = reading(R, inet, dint)
                SUM[f"{lr}/{sp}/{k}"] = dict(R=R, int_net=inet, dir_int=dint, reading=rd)
                say(f"  {k:11s} R {'/'.join(f'{x:+.2f}' for x in R)} | int - net " + " ; ".join(f3(x) for x in inet) + f" | -> {rd}")
            add = [SUM[f"{lr}/{sp}/matched_u1"]["R"][i] + SUM[f"{lr}/{sp}/complement"]["R"][i] for i in range(3)]
            say(f"  additivity R(matched_u1) + R(complement): {'/'.join(f'{x:.2f}' for x in add)}")
    say("\n  geometry checks (c1, seed 0): mean rho1 of the write / v2 share (rank-2 writes) / rank-2 recovery (s2 >= 0.05, k_eff >= 1)")
    d = ld("c1", 0)
    for k in Q.KINDS:
        vm = lambda d_, e, c: d_[f"w_valid|{k}/{e}/{c}"]
        r2 = lambda d_, e, c: d_[f"w_valid|{k}/{e}/{c}"] & d_[f"w_r2|{k}/{e}/{c}"]
        for e in ENVS:
            for c in CLS:
                d[f"rec|{k}/{e}/{c}"] = (d[f"s2|{k}/{e}/{c}"] >= 0.05).float()
        pm = lambda d_, e, c: (d_[f"r/{e}/{c}"] == 2)[:, None] & (d_[f"keff/{e}/{c}"] >= 1)
        say(f"  {k:11s} rho1 net-est {lvl(d, f'w_rho1_n|{k}', mask=vm, raw=True):.3f} -> write {lvl(d, f'w_rho1_w|{k}', mask=vm, raw=True):.3f}; "
            f"share2 {lvl(d, f'w_share_n|{k}', mask=r2, raw=True):.3f} -> {lvl(d, f'w_share_w|{k}', mask=r2, raw=True):.3f}; "
            f"recovery {lvl(d, f'rec|{k}', mask=pm, raw=True):.3f}")
    say("\n  no_history by tasks since change (GP, c1): R at since <= 3 vs >= 8")
    for sd in SEEDS:
        d = ld("c1", sd)
        out = []
        for nm, f in (("<=3", lambda d_, e, c: d_[f"since/{e}/{c}"] <= 3), (">=8", lambda d_, e, c: d_[f"since/{e}/{c}"] >= 8)):
            a_ = diff(d, "gp|no_history", "gp|net", mask=f)[0]
            b_ = diff(d, "gp|dir", "gp|net", mask=f)[0]
            out.append(f"{nm}: R {a_ / b_:+.2f} (dir - net {b_:+.4f})")
        say(f"  seed {sd}: " + " | ".join(out))
    say("\n  DESCRIPTIVE (added after seeing R; R is unstable where dir - net is small): no_history - dir with CIs, by tasks since change")
    for lr in ("gp", "own"):
        for sp in SPLITS:
            rows = []
            for nm, f in (("<=3", lambda d_, e, c: d_[f"since/{e}/{c}"] <= 3), ("4-7", lambda d_, e, c: (d_[f"since/{e}/{c}"] >= 4) & (d_[f"since/{e}/{c}"] <= 7)),
                          (">=8", lambda d_, e, c: d_[f"since/{e}/{c}"] >= 8)):
                r = [diff(ld(sp, sd), f"{lr}|no_history", f"{lr}|dir", mask=f) for sd in SEEDS]
                rows.append(f"{nm}: " + " ; ".join(f3(x) for x in r))
                SUM[f"nohist_minus_dir/{lr}/{sp}/{nm}"] = r
            say(f"  [{lr}] {sp} " + " | ".join(rows))
    open(f"{M.OUTD}/report_m0.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(SUM, open(f"{M.OUTD}/summary_m0.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
