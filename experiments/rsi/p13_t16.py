"""Phase 13 stage T16a driver (research/rsi_phase13_plan.md sections 5 and 7). Run with RSI_D=16: every result goes under
results/rsi/p13/d16/ (p2_tasks.result_root). Training itself uses the existing entry points (p4_pretrain.py, p11_train.py,
p12_lw.py train/eval); this module adds conventional and suppression tuning on split a, selection with the frozen early-exit rule,
evaluation on split b, and the report.

  conv SPLIT RULE      every configuration of RULE (R-evid, R-sched, R-mean) on SPLIT (a: all configurations; b: the selected one)
  supp SEED SPLIT      fixed dominant-direction suppression, lam in {0, 0.1, 0.2, 0.3} (a) or the selected lam (b)
  select               split a: writer checkpoints (R*, e(1-10), all envs and classes; ties -> earlier step), conventional
                       configurations and lam; early-exit rule: min over seeds of (net - dir@sel) on split a < 0.003 -> EXIT
  refs SPLIT           identity and oracle-subspace geometries through the same readout (headroom fraction)
  evalb SEED           split b: net, dir@sel, rw@sel (p12_lw.run_eval)
  report               T16a report on split b -> results/rsi/p13/d16/t16a/report_t16a.txt
Selection and evaluation use the Phase 12 R* readout (d0.125:0.5), which does not depend on the network: identical downstream
evaluation for every arm. Errors are NMSE (/ ERR_NORM = 4).
"""
import json
import os
import sys
import time

import torch

import p11_drift as DR
import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p12_s0 as S
import p12_s0e as E
import p12_supp as P
from p2_tasks import ERR_NORM

D, ENVS, CLS, SEEDS, PROBES = L.D, L.ENVS, L.CLS, L.SEEDS, L.PROBES
T16 = f"{L.RL}/../../t16a"
RULES = ("R-evid", "R-sched", "R-mean")
LAMS = (0.0, 0.1, 0.2, 0.3)
STEPS = tuple(range(0, 2001, 250))
EXIT_GAIN = 0.003


def rstar(s, Ms):
    return S.probe_e(s, Ms, E.readout_fn(L.RSTAR, None))                         # [N, P, 2]: e(1-10), e(1-3)


def score_of(per):
    return torch.stack(per).mean().item()


def run_conv(split, rule):
    out = f"{T16}/{split}/conv_{rule}.pt"
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.set_num_threads(1)
    t0 = time.process_time()
    cfgs = DR.configs(rule) if split == "a" else [json.load(open(f"{T16}/selected.json"))["conv"][rule]]
    res = {"meta": dict(split=split, rule=rule, cfgs=cfgs, D=D)}
    for ci, c in enumerate(cfgs):
        per = []
        for env in ENVS:
            for cls in CLS:
                s = L.eval_streams(cls, split, env)
                Ms = DR.conv_traj(s["xp"], s["yp"], rule, c)
                e = rstar(s, Ms)
                per.append(e[..., 0].mean())
                if split == "b":
                    res[f"e/{env}/{cls}"], res[f"M/{env}/{cls}"] = e, Ms
                    res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"], res[f"sched/{env}/{cls}"] = S.k_eff(s), s["r"], s["sched"]
        res[f"score/{ci}"] = score_of(per)
        print(time.strftime("%H:%M"), "conv", split, rule, ci, f"{res[f'score/{ci}']:.4f}", flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)


def run_supp(seed, split):
    out = f"{T16}/{split}/supp_s{seed}.pt"
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.set_num_threads(1)
    t0 = time.process_time()
    lams = LAMS if split == "a" else (json.load(open(f"{T16}/selected.json"))["supp"][str(seed)],)
    res = {"meta": dict(split=split, seed=seed, lams=lams, D=D)}
    for lam in lams:
        per = []
        for env in ENVS:
            for cls in CLS:
                s = L.eval_streams(cls, split, env)
                Ms, _ = L.traj(L.load_lw(seed, P.SuppWriter(lam)), s, "w")
                e = rstar(s, Ms)
                per.append(e[..., 0].mean())
                if split == "b":
                    res[f"e/{env}/{cls}"] = e
                    res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"], res[f"sched/{env}/{cls}"] = S.k_eff(s), s["r"], s["sched"]
        res[f"score/{lam}"] = score_of(per)
        print(time.strftime("%H:%M"), "supp", split, seed, lam, f"{res[f'score/{lam}']:.4f}", flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)


def run_refs(split):
    out = f"{T16}/{split}/refs.pt"
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.set_num_threads(1)
    res = {"meta": dict(split=split, D=D)}
    for env in ENVS:
        for cls in CLS:
            s = L.eval_streams(cls, split, env)
            N = len(s["xp"])
            res[f"e/I/{env}/{cls}"] = rstar(s, torch.eye(D).expand(N, len(PROBES), D, D).clone())
            res[f"e/P/{env}/{cls}"] = rstar(s, s["Up"] @ s["Up"].mT)
            res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"], res[f"sched/{env}/{cls}"] = S.k_eff(s), s["r"], s["sched"]
    E.save(res, out)


def score_eval(seed, split, arm):
    d = torch.load(L.fname_eval(split, seed, arm), weights_only=True)
    return A.score(d)


def select():
    sel = {"D": D, "dir": {}, "rw": {}, "net_a": {}, "conv": {}, "conv_score": {}, "supp": {}, "supp_score": {}, "scores": {}}
    for sd in SEEDS:
        sel["net_a"][str(sd)] = score_eval(sd, "a", "net")
        for k in ("dir", "rw"):
            sc = {st: score_eval(sd, "a", f"{k}@{st}") for st in STEPS}
            best = min(sc, key=lambda st: (round(sc[st], 6), st))
            sel[k][str(sd)], sel["scores"][f"{k}/{sd}"] = best, sc
        d = torch.load(f"{T16}/a/supp_s{sd}.pt", weights_only=True)
        sc = {lam: d[f"score/{lam}"] for lam in LAMS}
        sel["supp"][str(sd)] = min(sc, key=lambda l: (round(sc[l], 6), l))
        sel["supp_score"][str(sd)] = sc
    for rule in RULES:
        d = torch.load(f"{T16}/a/conv_{rule}.pt", weights_only=True)
        cfgs = d["meta"]["cfgs"]
        sc = [d[f"score/{i}"] for i in range(len(cfgs))]
        bi = min(range(len(cfgs)), key=lambda i: (round(sc[i], 6), i))
        sel["conv"][rule], sel["conv_score"][rule] = cfgs[bi], sc[bi]
    gains = [sel["net_a"][str(sd)] - sel["scores"][f"dir/{sd}"][sel["dir"][str(sd)]] for sd in SEEDS]
    sel["exit_gains_a"] = gains
    sel["decision"] = "EXIT (no learnable gain at D = 16)" if min(gains) < EXIT_GAIN else "CONTINUE"
    json.dump(sel, open(f"{T16}/selected.json", "w"), indent=1)
    print(json.dumps({k: sel[k] for k in ("dir", "rw", "supp", "conv_score", "exit_gains_a", "decision")}, indent=1))


def report():
    out, say = [], None
    def say(*a):
        s_ = " ".join(str(x) for x in a)
        print(s_, flush=True)
        out.append(s_)
    sel = json.load(open(f"{T16}/selected.json"))
    say(f"PHASE 13 T16a (D = {D}; NMSE = MSE / {ERR_NORM}; GP R* readout, identical for every arm)")
    say(f"  selection on split a: dir steps {sel['dir']}, rw steps {sel['rw']}, supp lam {sel['supp']}")
    say(f"  split-a gains net - dir@sel: {[round(x, 4) for x in sel['exit_gains_a']]} -> {sel['decision']} (exit if any < {EXIT_GAIN})")
    say(f"  conventional configurations (split a scores): " + "; ".join(f"{r} {sel['conv_score'][r]:.4f} {sel['conv'][r]}" for r in RULES))
    refs = torch.load(f"{T16}/b/refs.pt", weights_only=True)
    for sd in SEEDS:
        net = torch.load(L.fname_eval("b", sd, "net"), weights_only=True)
        d = {k: v for k, v in net.items() if not k.startswith(L.RSTAR)}
        for env in ENVS:
            for cls in CLS:
                d[f"net/{env}/{cls}"] = net[f"{L.RSTAR}/{env}/{cls}"]
                for k in ("dir", "rw"):
                    d[f"{k}/{env}/{cls}"] = torch.load(L.fname_eval("b", sd, f"{k}@{sel[k][str(sd)]}"), weights_only=True)[f"{L.RSTAR}/{env}/{cls}"]
                d[f"supp/{env}/{cls}"] = torch.load(f"{T16}/b/supp_s{sd}.pt", weights_only=True)[f"e/{env}/{cls}"]
                for rule in RULES:
                    d[f"{rule}/{env}/{cls}"] = torch.load(f"{T16}/b/conv_{rule}.pt", weights_only=True)[f"e/{env}/{cls}"]
                d[f"I/{env}/{cls}"], d[f"P/{env}/{cls}"] = refs[f"e/I/{env}/{cls}"], refs[f"e/P/{env}/{cls}"]
        raw = lambda k: XA.strata(d, k + "/{env}/{cls}", raw=True, idx=0)
        def con(a, b):
            sa, ca, sch = XA.strata(d, a + "/{env}/{cls}", raw=True)
            sb, cb, _ = XA.strata(d, b + "/{env}/{cls}", raw=True)
            return A.boot_ratio([(1, sa, ca), (-1, sb, cb)], sch)
        for k in ("net", "dir", "rw", "supp", "I", "P") + RULES:
            for e in ENVS:
                for c in CLS:
                    d[f"{k}10/{e}/{c}"] = d[f"{k}/{e}/{c}"][..., 0]
        lv = {k: XA.con(d, f"{k}10" + "/{env}/{cls}", raw=True)[0] for k in ("net", "dir", "rw", "supp", "I", "P") + RULES}
        say(f"\n  seed {sd} levels e(1-10): " + " ".join(f"{k} {v:.4f}" for k, v in lv.items()))
        # C* (plan section 5) = best conventional arm on split a, fixed suppression included (v1 of this report used RULES only;
        # corrected 2026-12-28, see research/rsi_phase13_t16a_findings.md)
        ca = {r: sel["conv_score"][r] for r in RULES}
        ca["supp"] = sel["supp_score"][str(sd)][str(sel["supp"][str(sd)])]
        cstar = min(ca, key=ca.get)
        say(f"    C* candidates on split a: " + ", ".join(f"{k} {v:.4f}" for k, v in ca.items()) + f" -> C* = {cstar}")
        for a, b in (("dir", "net"), ("rw", "net"), ("dir", "rw"), ("dir", "supp"), ("dir", cstar), ("net", cstar)):
            say(f"    {a} - {b}: " + f"{A.f3(con(a + '10', b + '10'))}")
        hf = (lv[cstar] - lv["dir"]) / (lv["I"] - lv["P"])
        say(f"    headroom fraction HF(dir vs C* = {cstar}) = {hf:+.3f}; HF(dir vs net) = {(lv['net'] - lv['dir']) / (lv['I'] - lv['P']):+.3f}")
        for b in ("net", cstar):                                               # CE6 (plan section 9): typical-case vs rescue
            g = per_stream_gain(d, b, "dir")
            say(f"    CE6 per-stream gain {b} - dir: " + ce6_text(g))
        say(f"    CE9 a-to-b: split-a gain net - dir@sel {sel['exit_gains_a'][SEEDS.index(sd)]:+.4f}; split-b level gain {lv['net'] - lv['dir']:+.4f}")
    os.makedirs(T16, exist_ok=True)
    open(f"{T16}/report_t16a.txt", "w").write("\n".join(out) + "\n")


def per_stream_gain(d, a, b):
    """Paired per-stream gains a - b in e(1-10) (mean over probes), pooled over every (env, class) stratum: same streams for both."""
    return torch.cat([(d[f"{a}/{e}/{c}"][..., 0].mean(-1) - d[f"{b}/{e}/{c}"][..., 0].mean(-1)).flatten() for e in ENVS for c in CLS])


def ce6_text(g):
    gs = g.sort().values
    k = int(0.1 * len(gs))
    return (f"mean {g.mean().item():+.4f}, median {g.median().item():+.4f}, 10%-trimmed mean {gs[k:len(gs) - k].mean().item():+.4f}, "
            f"dir better on {(g > 0).float().mean().item():.1%} of {len(g)} streams")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "conv":
        run_conv(sys.argv[2], sys.argv[3])
    elif cmd == "supp":
        run_supp(int(sys.argv[2]), sys.argv[3])
    elif cmd == "select":
        select()
    elif cmd == "refs":
        run_refs(sys.argv[2])
    elif cmd == "evalb":                                                       # split b: net and the selected writer checkpoints
        sel = json.load(open(f"{T16}/selected.json"))
        sd = int(sys.argv[2])
        L.run_eval(sd, "b", ["net", f"dir@{sel['dir'][str(sd)]}", f"rw@{sel['rw'][str(sd)]}"])
        os.makedirs(f"{T16}/b", exist_ok=True)
        open(f"{T16}/b/evalb_s{sd}.done", "w").write("ok\n")
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)
