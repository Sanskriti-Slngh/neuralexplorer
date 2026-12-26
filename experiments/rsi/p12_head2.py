"""Phase 12 headroom study, ADDITIONAL EXPLORATORY ANALYSES after code review (research/rsi_phase12_headroom_plan.md, addendum 2).
The original controllers, code (p12_head.py) and results (results/rsi/p12/head/) are unchanged; these write to results/rsi/p12/head2/.

New privileged / causal controllers on the same frozen Q7-drift networks:
  precall:F:CN:CR:MODE   ORACLE memory that PRESERVES retrieved geometry (review point 2). New world: eta = CN at its first task, then
                         max(F, 1/(k+1)). Return to a world seen before: the accumulator stored when that world was last left is
                         retrieved; MODE i = immediately (before the first returning task, so that task and its probe already use it),
                         MODE a = after observing the first returning task (its close starts from the retrieved accumulator). At the
                         returning task's close eta = CR (CR = 0 keeps the retrieved accumulator untouched in MODE a); afterwards
                         eta = max(F, 1/(k_eff+1)) with k_eff counting every task ever spent in that world (the schedule continues).
  lrecall2:MODE:CR       the network's own eta everywhere except the returning task (eta = CR, or 'net' for its own), with oracle
                         retrieval in MODE i | a (memory without regulation)
  opiece:c0:c1:c2:c3:c4:c5   ORACLE piecewise schedule over k = tasks of the current world already written (bins 0, 1, 2-3, 4-7,
                         8-15, >= 16), tuned per environment by coordinate descent (review point 1: a richer privileged family)
Usage: .venv/bin/python p12_head2.py run SEED SPLIT ENVS CTL[,CTL...]      (ENVS comma list or 'returning' | 'changing')
       .venv/bin/python p12_head2.py cd SEED ENV                            coordinate descent of opiece on split a
"""
import json
import os
import sys
import time

import torch

import p12_head as H
import p6_tasks as W
import p11_drift as DR

R2 = f"{H.R12}/head2"
RETURNING = ("recurring", "svs-rec", "rec3")
CHG = ("gradual", "abrupt", "recurring", "svs", "svs-rec", "rec3")
KBINS = (0, 1, 2, 4, 8, 16)
VALS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0)


def kbin(k):
    b = torch.zeros_like(k, dtype=torch.long)
    for i, lo in enumerate(KBINS):
        b = torch.where(k >= lo, torch.full_like(b, i), b)
    return b


class CtlQ2(H.CtlQ):
    def start_life(self, Bt, ctl, info, zstats=None):
        super().start_life(Bt, ctl, info, zstats)
        self.visits = torch.zeros(Bt, 3 * H.KW)

    def control(self, st, sig, eta_net, Mold, j, info, first):
        kind, *a = self.ctl.split(":")
        Bt = len(eta_net)
        ar = torch.arange(Bt)
        if kind == "opiece":
            c = torch.tensor([float(x) for x in a])
            return c[kbin(info["k"][:, j])], Mold
        if kind in ("precall", "lrecall2"):
            ch, seen, wid = info["change"][:, j], info["seen"][:, j], info["wid"][:, j]
            ret = ch & seen
            mode = a[-1] if kind == "precall" else a[0]
            if mode == "a":
                Mold = torch.where(ret[:, None, None], self.bank[ar, wid], Mold)
            keff = self.visits[ar, wid]
            self.visits[ar, wid] += 1
            if kind == "lrecall2":
                cr = eta_net if a[1] == "net" else torch.full((Bt,), float(a[1]))
                return torch.where(ret, cr, eta_net), Mold
            F, CN, CR = float(a[0]), float(a[1]), float(a[2])
            sched = torch.maximum(torch.full((Bt,), F), 1 / (keff + 1))
            eta = torch.where(ch & ~seen, torch.full((Bt,), CN), torch.where(ret, torch.full((Bt,), CR), sched))
            return eta, Mold
        return super().control(st, sig, eta_net, Mold, j, info, first)

    def close(self, st):
        out = super().close(st)
        if not self.flushing:
            return out
        kind, *a = self.ctl.split(":")
        mode = (a[-1] if kind == "precall" else a[0]) if kind in ("precall", "lrecall2") else None
        j, info = self.j, self.info
        if mode == "i" and j + 1 < info["change"].shape[1]:
            # immediate oracle retrieval: the bank already holds this world's final accumulator (written in super().close)
            nxt = info["change"][:, j + 1] & info["seen"][:, j + 1]
            ar = torch.arange(len(nxt))
            Mr = self.bank[ar, info["wid"][:, j + 1]]
            Macc = torch.where(nxt[:, None, None], Mr, out["Macc"])
            out.update(Macc=Macc, Q=torch.where(nxt[:, None, None], self.Qof(Macc), out["Q"]))
        return out


def load_net(seed):
    m = CtlQ2("full").eval()
    m.load_state_dict(torch.load(DR.ckpt("Q7-drift", seed), weights_only=True))
    return m


def envtag(envs):
    envs = tuple(envs)
    return {RETURNING: "returning", CHG: "changing", tuple(H.ENVS12): "all"}.get(envs, "+".join(envs))


def fname(split, seed, ctl, envs):
    """The environment set is part of the name (review): two environments whose selected schedules coincide get separate files."""
    return f"{R2}/{split}/s{seed}/{ctl.replace(':', '_')}@{envtag(envs)}.pt"


def evaluate(m, ctl, split, envs):
    eps = m.log_eps.exp().item()
    res = {}
    for env in envs:
        for cls in W.HELD:
            s = H.streams(cls, split, env)
            Ms, rec = H.traj(m, s, ctl)
            res[f"e/{env}/{cls}"] = H.probe_summary(s, Ms, lambda M_: DR.G_native_net(M_, eps))
            res[f"rec/{env}/{cls}"] = rec[..., 6:8]
    return res


def score(res, envs):
    return torch.stack([res[f"e/{e}/{c}"][..., 0].mean() for e in envs for c in W.HELD]).mean().item()


def env_list(x):
    return {"returning": RETURNING, "changing": CHG, "all": H.ENVS12}.get(x, tuple(x.split(",")))


def run(seed, split, envs, ctls):
    m = load_net(seed)
    for ctl in ctls:
        out = fname(split, seed, ctl, envs)
        if os.path.exists(out):
            continue
        t0 = time.process_time()
        res = evaluate(m, ctl, split, envs)
        res["meta"] = dict(ctl=ctl, seed=seed, split=split, envs=list(envs), cpu_s=time.process_time() - t0)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save(res, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(time.strftime("%H:%M"), split, seed, ctl, ",".join(envs), f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


def coord_descent(seed, env, sweeps=2, tol=0.001):
    """Coordinate descent of the 6-bin oracle schedule for one environment on split a; every evaluated point is kept."""
    out = f"{R2}/cd/s{seed}_{env}.json"
    if os.path.exists(out):
        return
    m = load_net(seed)
    seen = {}
    t0 = time.process_time()

    def f(c):
        key = "opiece:" + ":".join(f"{x:g}" for x in c)
        if key not in seen:
            seen[key] = score(evaluate(m, key, "a", (env,)), (env,))
        return seen[key]

    c = [1.0, 0.6, 0.35, 0.2, 0.2, 0.2]
    best, trace = f(c), []
    for sw in range(sweeps):
        start = best
        for i in range(len(c)):
            for v in VALS:
                cand = c[:i] + [v] + c[i + 1:]
                if f(cand) < best - 1e-9:
                    best, c = f(cand), cand
        trace.append(dict(sweep=sw, best=best, c=list(c)))
        print(time.strftime("%H:%M"), "cd", seed, env, "sweep", sw, f"{best:.4f}", c, flush=True)
        if start - best < tol:
            break
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(seed=seed, env=env, best=best, c=c, trace=trace, evaluated=seen, cpu_s=time.process_time() - t0), open(out, "w"), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    if a[1] == "run":
        run(int(a[2]), a[3], env_list(a[4]), a[5].split(","))
    elif a[1] == "cd":
        coord_descent(int(a[2]), a[3])
    print("done", a[1:])
