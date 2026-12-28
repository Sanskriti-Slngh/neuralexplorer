"""Phase 13 R0 pilot (research/rsi_phase13_r0_plan.md). Run with RSI_D=16. Seed 0 training only; evaluation on split a (exploratory).

Arms (all trained by train_r0 with the T16a schedule: 2,000 steps, the same training streams, checkpoints every 250):
  dirA   DirWriter, future-error loss + PRIVILEGED auxiliary direction loss (1 - cos(Gw, T5)), beta 1
  dirH   DirWriterH (hid 256, equivariant spectral inputs), future-error loss only
  dirAH  DirWriterH, future-error + privileged auxiliary loss
  dirS   DirWriter, privileged auxiliary loss only (diagnostic; never a P1 arm)
Privileged supervision is structurally separated: arms without the auxiliary loss train on p12_lw.train_batch (no true gradients exist
in those batches); arms with it train on train_batch_g, which reproduces train_batch exactly and adds the true gradients at the 5 stored
inputs. At evaluation every writer sees only the causal inputs (x, y, the network's gradients, the current geometry).

  train KIND STEPS       seed 0
  eval KIND              split a, checkpoints 0..2000 step 250 (p12_lw.run_eval)
  mech SEED KIND STEP    split a: the writer at STEP with matched_u1 and complement, and write cosines to the true-gradient write
  report                 -> results/rsi/p13/r0/report.txt and gate.json
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn

import p10_geom as G
import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p12_s0 as S
import p12_supp as P
import p13_head as HD
import p13_mech as Q
import p13_reach as RC

D, ENVS, CLS = L.D, L.ENVS, L.CLS
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/rsi/p13/r0"))
STEPS = tuple(range(0, 2001, 250))
BETA = 1.0
ARMS = {"dirA": ("dir", 1.0, BETA), "dirH": ("dirH", 1.0, 0.0), "dirAH": ("dirH", 1.0, BETA), "dirS": ("dir", 0.0, BETA)}
GATE_RHO, GATE_DIFF = 0.15, -0.005


# ------------------------------------------------------------------------------------------------ writer with spectral inputs
class DirWriterH(nn.Module):
    """DirWriter with 256 hidden units and three more input vectors x Mp, g Mp, b Mp, where Mp = unit(Mh^4) is a smooth spectral
    function of the current geometry (a soft projector onto its dominant subspace). Mp is a polynomial in Mcur: no eigenvectors, so no sign
    ambiguity; continuous at repeated eigenvalues; zero for an empty geometry. Rotation-equivariant like DirWriter."""
    NV = 10

    def __init__(self, seed, hid=256, init_scale=0.1):
        super().__init__()
        gen = torch.Generator().manual_seed(2_000 + seed)
        self.iu = L.tri(self.NV)
        ni = 2 * (len(self.iu[0]) + 2)
        self.mlp = nn.Sequential(nn.Linear(ni, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, self.NV))
        L.init_params(self, gen, init_scale)

    def forward(self, x, y, g, Mcur, Gnet):
        B, n, _ = x.shape
        gh = g / g.square().sum(-1).mean(1).sqrt().clamp(min=1e-9)[:, None, None]
        Mh = L.unit_or_zero(Mcur)
        M2 = Mh @ Mh
        Mp = L.unit_or_zero(M2 @ M2)
        yb, sd = y.mean(1, keepdim=True), y.std(1, keepdim=True)
        yc = (y - yb) / (sd + 1e-3)
        b = (yc[..., None] * x).mean(1)
        gb = gh.mean(1)
        bx = lambda v: v[:, None].expand(B, n, D)
        bM, bP = (b[:, None] @ Mh)[:, 0], (b[:, None] @ Mp)[:, 0]
        V = torch.stack([x, gh, x @ Mh, gh @ Mh, bx(b), bx(bM), bx(gb), x @ Mp, gh @ Mp, bx(bP)], 2)
        gram = (V @ V.mT)[..., self.iu[0], self.iu[1]]
        inv = torch.cat([gram, yc[..., None], sd.expand(B, n)[..., None]], -1)
        ctx = inv.mean(1, keepdim=True).expand_as(inv)
        c = self.mlp(torch.cat([inv, ctx], -1))
        gp = gh + (c[..., None] * V).sum(2)
        return G.unitF(gp.mT @ gp)


L.WRITERS.update(dirA=L.DirWriter, dirS=L.DirWriter, dirH=DirWriterH, dirAH=DirWriterH)


# ------------------------------------------------------------------------------------------------ training streams with true gradients
def streams_train1g(N, tag, env, j):
    """p12_lw.streams_train1 (identical draws) plus the true gradients at the 5 stored inputs of every task (independent generator)."""
    g = torch.Generator().manual_seed(S.DR.seed10(f"{tag}/{env}/s{j}", "train"))
    g2 = torch.Generator().manual_seed(S.DR.seed10(f"{tag}/{env}/s{j}/extra", "train"))
    g3 = torch.Generator().manual_seed(S.DR.seed10(f"{tag}/{env}/s{j}/smooth", "train"))
    U0, r = L.W.draw_world(N, g)
    Ut, change, wid, seen, k = L.H.env_worlds12(env, N, g, U0, r)
    xs, ys, xe, ye, xq, yq, go = [], [], [], [], [], [], []
    for f in range(L.P11 // L.RUN):
        kk = L.W.TRAIN[int(torch.randint(len(L.W.TRAIN), (1,), generator=g))]
        Sf = L.W.draw_family(kk, N, g)
        a, w = L.W.draw_tasks(kk, Sf, N, L.RUN, g)
        for i in range(L.RUN):
            t = f * L.RUN + i
            ai, wi = a[:, i:i + 1], w[:, i:i + 1]
            x, y, _ = L.W.observe(kk, Sf, ai, wi, L.T.SHORT, g, Ut[:, t], r)
            x2 = torch.randn(N, 1, L.N_EXTRA, D, generator=g2)
            e2 = torch.randn(N, 1, L.N_EXTRA, generator=g2)
            _, y2, _ = L.W.observe(kk, Sf, ai, wi, L.N_EXTRA, g2, Ut[:, t], r, x=x2, eps=e2)
            q = torch.randn(N, 1, L.N_Q, D, generator=g2)
            xs.append(x), ys.append(y)
            xe.append(torch.cat([x, x2], 2)), ye.append(torch.cat([y, y2], 2))
            xq.append(q), yq.append(L.W.values(kk, Sf, ai, wi, q, Ut[:, t], r))
            go.append(S.true_grad(kk, Sf, ai, wi, x, Ut[:, t], r, g3))
    return dict(xp=torch.cat(xs, 1), yp=torch.cat(ys, 1), ids=L.W.cyc_ids(N, g, L.P11 + 1), xe=torch.cat(xe, 1), ye=torch.cat(ye, 1),
                xq=torch.cat(xq, 1), yq=torch.cat(yq, 1), go=torch.cat(go, 1))


def train_batch_g(seed, step):
    parts = [streams_train1g(L.PER_ENV, f"{L.TRAIN_TAG}/{seed}/{step}", env, 0) for env in ENVS]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


# ------------------------------------------------------------------------------------------------ auxiliary direction loss
def t5_target(go):
    """go [B, T, 5, D] -> T5 [B, T, D, D] (AGOP of the true gradients) and valid [B, T] (non-zero target)."""
    A_ = go.mT @ go
    n = A_.flatten(-2).norm(dim=-1)
    valid = n > 1e-8
    return A_ / n.clamp(min=1e-8)[..., None, None], valid


def aux_loss(Gwl, go):
    """Mean over tasks with a non-zero target of 1 - cos_F(Gw_t, T5_t). Gwl: the writer's writes in task order (72 x [B, D, D])."""
    Gw = torch.stack(Gwl, 1)
    Tt, valid = t5_target(go)
    assert Gw.shape == Tt.shape, (Gw.shape, Tt.shape)
    cos = (Gw * Tt).sum((-2, -1)) / (Gw.flatten(-2).norm(dim=-1).clamp(min=1e-8) * Tt.flatten(-2).norm(dim=-1).clamp(min=1e-8))
    v = valid.float()
    return ((1 - cos) * v).sum() / v.sum().clamp(min=1.0)


def tdir(kind, seed=0):
    return L.tdir(seed, kind)


def train_r0(kind, steps, seed=0):
    base, w_down, w_aux = ARMS[kind]
    torch.set_num_threads(1)
    out = tdir(kind, seed)
    os.makedirs(out, exist_ok=True)
    wr = L.WRITERS[kind](seed)
    m = L.load_lw(seed, wr)
    net_sd = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("writer.")}
    torch.save(wr.state_dict(), f"{out}/step_000000.pt")
    opt = torch.optim.Adam(wr.parameters(), lr=L.LR)
    log, t0 = [], time.process_time()
    for step in range(1, steps + 1):
        s = train_batch_g(seed, step) if w_aux > 0 else L.train_batch(seed, step)    # no true gradients exist without the aux loss
        _, Ml = L.traj(m, s, "w", train=True)
        ld = L.lw_loss(Ml, s) if w_down > 0 else torch.zeros(())
        la = aux_loss(m.Gwl, s["go"]) if w_aux > 0 else torch.zeros(())
        loss = w_down * ld + w_aux * la
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(wr.parameters(), L.CLIP).item()
        if not all(torch.isfinite(p.grad).all() for p in wr.parameters() if p.grad is not None):
            raise SystemExit(f"non-finite gradient at step {step}")
        opt.step()
        log.append(dict(step=step, loss=loss.item(), down=ld.item(), aux=la.item(), gnorm=gn))
        if step % 25 == 0:
            r = log[-25:]
            print(time.strftime("%H:%M"), kind, seed, step, f"down {sum(l['down'] for l in r) / 25:.4f} aux {sum(l['aux'] for l in r) / 25:.4f}",
                  f"g {gn:.3f}", f"{time.process_time() - t0:.0f} cpu-s", flush=True)
        if step % L.CK_EVERY == 0 or step == steps:
            torch.save(wr.state_dict(), f"{out}/step_{step:06d}.pt")
    for k, v in m.state_dict().items():
        if not k.startswith("writer."):
            assert torch.equal(v, net_sd[k]), k
    json.dump(dict(seed=seed, kind=kind, steps=steps, lr=L.LR, w_down=w_down, w_aux=w_aux, privileged_supervision=w_aux > 0,
                   cpu_s=time.process_time() - t0, log=log, network_unchanged=True), open(f"{out}/done.json", "w"))


# ------------------------------------------------------------------------------------------------ evaluation and mechanism
def run_mech(seed, kind, step):
    out = f"{ROOT}/mech_{kind}_s{seed}.pt"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    t0 = time.process_time()
    res = {"meta": dict(seed=seed, kind=kind, step=step, split="a")}
    for env in ENVS:
        for cls in CLS:
            s = L.eval_streams(cls, "a", env)
            sx = S.streamsx(cls, "a", env)
            HD.check_pairing(s, sx)
            for tag, inner in (("arm", L.load_writer(seed, kind, step)),
                               ("matched_u1", Q.Intervene(L.load_writer(seed, kind, step), "matched_u1", seed)),
                               ("complement", Q.Intervene(L.load_writer(seed, kind, step), "complement", seed))):
                w = RC.CosRec(inner, sx)
                m = L.load_lw(seed, w)
                w.m = m
                Ms, _ = L.traj(m, s, "w")
                res[f"{tag}/{env}/{cls}"], res[f"cos/{tag}/{env}/{cls}"] = HD.rstar(s, Ms), sum(w.cos) / len(w.cos)
            res[f"sched/{env}/{cls}"] = s["sched"]
        print(time.strftime("%H:%M"), "mech", seed, kind, env, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    HD.save(res, out)


def strata_from(files, key_of):
    d = {}
    for e in ENVS:
        for c in CLS:
            for name, (f, k) in files.items():
                d[f"{name}/{e}/{c}"] = f[k.format(env=e, cls=c)][..., 0]
            d[f"sched/{e}/{c}"] = key_of[f"sched/{e}/{c}"]
    return d


def report():
    lines = []
    def say(*a):
        s_ = " ".join(str(x) for x in a)
        print(s_, flush=True)
        lines.append(s_)
    rc = torch.load(f"{RC.ROOT}/s0.pt", weights_only=True)                          # split a: net (writer path), dir@sel, t5
    sel_dir = HD.dir_step(0)
    say("PHASE 13 R0 PILOT (D = 16, seed 0, split a: EXPLORATORY selection; GP R* readout, e(1-10))")
    say(f"  references (reachability run, same streams): net {XA.con({**strata_from({'x': (rc, 'net/{env}/{cls}')}, rc)}, 'x/{env}/{cls}', raw=True)[0]:.4f}")
    h5 = None
    sel, rows = {}, {}
    for kind in ARMS:
        sc = {st: A.score(torch.load(L.fname_eval("a", 0, f"{kind}@{st}"), weights_only=True)) for st in STEPS}
        best = min(sc, key=lambda st: (round(sc[st], 6), st))
        sel[kind] = best
        ev = torch.load(L.fname_eval("a", 0, f"{kind}@{best}"), weights_only=True)
        d = strata_from({"net": (rc, "net/{env}/{cls}"), "dir": (rc, "dir/{env}/{cls}"), "t5": (rc, "t5/{env}/{cls}"),
                         "X": (ev, L.RSTAR + "/{env}/{cls}")}, rc)
        h5 = XA.con(d, "net/{env}/{cls}", "t5/{env}/{cls}", raw=True)
        gx = XA.con(d, "net/{env}/{cls}", "X/{env}/{cls}", raw=True)
        xd = XA.con(d, "X/{env}/{cls}", "dir/{env}/{cls}", raw=True)
        rows[kind] = dict(step=best, rho=gx[0] / h5[0], gain=gx, x_minus_dir=xd, curve=sc)
        say(f"  {kind:<5} selected step {best}: net - X {A.f3(gx)}, rho {gx[0] / h5[0]:+.3f}; X - dir@{sel_dir} {A.f3(xd)}")
        say("        split-a curve: " + " ".join(f"{st}:{v:.4f}" for st, v in sc.items()))
    say(f"  H_priv5 (a) = {A.f3(h5)}")
    cand = [k for k in ("dirA", "dirH", "dirAH")]
    xs = min(cand, key=lambda k: -rows[k]["rho"])
    ok = rows[xs]["rho"] >= GATE_RHO and rows[xs]["x_minus_dir"][0] <= GATE_DIFF and rows[xs]["x_minus_dir"][2] < 0
    say(f"\n  GATE (frozen): X* = {xs} (best rho among dirA, dirH, dirAH); rho {rows[xs]['rho']:+.3f} (>= {GATE_RHO}?), X* - dir "
        f"{A.f3(rows[xs]['x_minus_dir'])} (<= {GATE_DIFF} with CI < 0?) -> {'PASS: propose R1' if ok else 'NOT PASSED'}")
    say("\n  attribution at the selected checkpoints (retention R = (e_net - e_interv) / (e_net - e_arm); cosines to the true-gradient write)")
    say(f"    net cos {sum(rc[f'cos/net/{e}/{c}'] for e in ENVS for c in CLS) / 28:.3f}; dir cos {sum(rc[f'cos/dir/{e}/{c}'] for e in ENVS for c in CLS) / 28:.3f}")
    attrib = {}
    for kind in ["dir"] + list(ARMS):
        f = f"{ROOT}/mech_{kind}_s0.pt"
        if not os.path.exists(f):
            continue
        mf = torch.load(f, weights_only=True)
        d = strata_from({"net": (rc, "net/{env}/{cls}"), "arm": (mf, "arm/{env}/{cls}"), "mu": (mf, "matched_u1/{env}/{cls}"),
                         "co": (mf, "complement/{env}/{cls}")}, rc)
        lv = {k: XA.con(d, k + "/{env}/{cls}", raw=True)[0] for k in ("net", "arm", "mu", "co")}
        gain = lv["net"] - lv["arm"]
        cos = {t: sum(mf[f"cos/{t}/{e}/{c}"] for e in ENVS for c in CLS) / 28 for t in ("arm", "matched_u1", "complement")}
        attrib[kind] = dict(step=mf["meta"]["step"], gain=gain, R_matched_u1=(lv["net"] - lv["mu"]) / gain if abs(gain) > 1e-9 else None,
                            R_complement=(lv["net"] - lv["co"]) / gain if abs(gain) > 1e-9 else None, cos=cos,
                            privileged=ARMS.get(kind, (None, 0, 0))[2] > 0)
        a = attrib[kind]
        fmt = lambda v: "n/a" if v is None else f"{v:+.2f}"
        say(f"    {kind:<5}@{a['step']}: gain {gain:+.4f}; R(matched_u1: regulation of the dominant direction) {fmt(a['R_matched_u1'])}; "
            f"R(complement: other directions) {fmt(a['R_complement'])}; cos arm {cos['arm']:.3f}; privileged supervision {a['privileged']}")
    os.makedirs(ROOT, exist_ok=True)
    json.dump(dict(selected=sel, rows={k: dict(step=v["step"], rho=v["rho"], gain=list(v["gain"]), x_minus_dir=list(v["x_minus_dir"]))
                                       for k, v in rows.items()}, xstar=xs, gate_pass=ok, attribution=attrib, exploratory=True),
              open(f"{ROOT}/gate.json", "w"), indent=1)
    open(f"{ROOT}/report.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train_r0(sys.argv[2], int(sys.argv[3]))
    elif cmd == "eval":
        L.run_eval(0, "a", [f"{sys.argv[2]}@{st}" for st in STEPS])
    elif cmd == "mech":
        run_mech(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif cmd == "mechsel":                                                      # the arm at its split-a selected checkpoint
        kind = sys.argv[2]
        sc = {st: A.score(torch.load(L.fname_eval("a", 0, f"{kind}@{st}"), weights_only=True)) for st in STEPS}
        run_mech(0, kind, min(sc, key=lambda st: (round(sc[st], 6), st)))
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)
