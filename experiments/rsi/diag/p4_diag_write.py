"""Diagnostic (no training): what the end-of-task write does in a trained multi-slot model, over 12-task histories of one family.

Per task end (the write that the next task starts from), for streams of the same 12-task test histories as p4_eval:
  allocation   share of task ends with a hard slot replacement; soft allocation value
  survival     share of slots never replaced over the 12 tasks; mean run length (tasks) between replacements
  use          mean responsibility of fresh / each slot; effective number of slots used (exp entropy of mean use)
  gradients    |dNLL/dA|, |dNLL/dB| for the fresh path and the existing slots
  adapter      |change of the effective adapter weights A B^T| per write, against |A B^T| and the backbone's |W|
  features     RMS change of a slot's tanh features on 256 fixed inputs per write, relative to their RMS
  prior        does an adapter change invalidate the prior (mu, Sig), which was estimated in the old features? Log evidence per
               example of the NEXT task under the written prior, with the new features minus with the old features (nats; > 0:
               the new features fit the written prior better)
Usage: RSI_OUT=<p4 dir> .venv/bin/python diag/p4_diag_write.py WEIGHTS ARCH [ARCH WEIGHTS ...] (pairs: ARCH=WEIGHTS)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F

import p4_model as PM
import p4_tasks as T
from p2_tasks import D
from p4_eval import read
from p4_train import build

KINDS = ("relu", "sine", "relu-wide", "sine-two", "tree", "mixture")
NS = 200
orig_close, orig_grad = PM.Multi.close, PM.Multi.adapter_grad


def close(self, st):
    out = orig_close(self, st)
    if getattr(self, "_rec", False):
        self._io = (st, out)
    return out


def adapter_grad(self, st):
    gA, gB = orig_grad(self, st)
    if getattr(self, "_rec", False):
        self._g = (gA.flatten(2).norm(dim=-1), gB.flatten(2).norm(dim=-1))
    return gA, gB


PM.Multi.close, PM.Multi.adapter_grad = close, adapter_grad


def hard_mask(m, st):
    r = torch.softmax(st["ell"], 1)
    a_thr = torch.zeros_like(r[:, 0])
    if m.mode.startswith("bank"):
        a_thr = m.alloc_net(m.ctx(st["n"].min(1).values, r[:, 0], st["N"])[:, None])[:, 0, 0]
    alloc = torch.sigmoid(12 * (r[:, 0] - 0.5) + a_thr)
    oldest = F.one_hot(st["age"].argmax(1), m.M).bool()
    h = alloc > 0.5 if m.fix_alloc else alloc > 0
    return oldest & h[:, None], alloc, r


def evidence(m, x, y, A, B, mu, Sig):
    """Log evidence per example of tasks (x [n, k, D], y [n, k]) for every slot: features phi(x; A_j, B_j), prior N(mu_j, Sig_j)."""
    f = m.phi(x, A, B)                                                  # [n, M, k, F]
    r = y[:, None] - m.base(f) - (f @ mu[..., None])[..., 0]
    K = f @ Sig @ f.mT + m.log_lam.exp() * torch.eye(x.shape[1])
    L = torch.linalg.cholesky(K)
    a = torch.cholesky_solve(r[..., None], L)[..., 0]
    ll = -0.5 * (r * a).sum(-1) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) - 0.5 * x.shape[1] * 1.8379
    return ll / x.shape[1]                                              # [n, M]


@torch.no_grad()
def run(m, kind):
    t = T.test_within(kind, NS)
    g = torch.Generator().manual_seed(5)
    xfix = torch.randn(1, 256, D, generator=g).expand(NS, -1, -1)
    W = m.bb.hid.weight
    st, rec = None, []
    for i in range(T.N_HIST):
        m._rec = True
        st = read(m, st, t["x"][:, i], t["y"][:, i], t["ids"][:, i], float(i == 0), 1.0)
        m._rec = False
        s_in, out = m._io
        hard, alloc, r = hard_mask(m, s_in)
        dW = (out["A"] @ out["B"].mT - s_in["A"] @ s_in["B"].mT).flatten(2).norm(dim=-1)       # [n, M]
        ABn = (s_in["A"] @ s_in["B"].mT).flatten(2).norm(dim=-1)
        f0 = m.phi(xfix, s_in["A"], s_in["B"])[..., D:]
        f1 = m.phi(xfix, out["A"], out["B"])[..., D:]
        dfeat = (f1 - f0).square().mean((-1, -2)).sqrt() / f0.square().mean((-1, -2)).sqrt()
        row = dict(hard=hard, alloc=alloc, r=r, dW=dW, ABn=ABn, dfeat=dfeat)
        if i + 1 < T.N_HIST:  # prior invalidation: next task under the written prior, new vs old features
            xn, yn = t["x"][:, i + 1], t["y"][:, i + 1]
            e_new = evidence(m, xn, yn, out["A"], out["B"], out["mu"], out["Sig"])
            e_old = evidence(m, xn, yn, s_in["A"], s_in["B"], out["mu"], out["Sig"])
            row["dev"] = e_new - e_old
        if hasattr(m, "_g") and m.mode in ("om", "bank", "bank1"):
            row["gA"], row["gB"] = m._g
        rec.append(row)
    return rec


def summarise(m, rec):
    Wn = m.bb.hid.weight.norm().item()
    H = torch.stack([r["hard"] for r in rec], 1)                       # [n, tasks, M]
    rep = H.any(-1).float().mean().item()
    never = (~H.any(1)).float().mean().item()
    runs = []                                                            # run lengths between replacements, per slot
    for s in range(H.shape[0]):
        for j in range(H.shape[2]):
            ev = torch.nonzero(H[s, :, j])[:, 0].tolist()
            pts = [-1] + ev + [H.shape[1]]
            runs += [b - a for a, b in zip(pts, pts[1:])]
    use = torch.stack([r["r"] for r in rec], 1).mean((0, 1))           # fresh, slots
    us = use[1:] / use[1:].sum()
    eff = torch.exp(-(us * us.clamp(min=1e-9).log()).sum()).item()
    hardk = H.float()
    written = ~H                                                         # slots updated in place (not replaced)
    st = lambda key: torch.stack([r[key] for r in rec], 1)
    dW, ABn, df = st("dW"), st("ABn"), st("dfeat")
    out = dict(replaced_share=rep, alloc_median=torch.stack([r["alloc"] for r in rec], 1).median().item(),
               slots_never_replaced=never, mean_run=sum(runs) / len(runs), use_fresh=use[0].item(),
               use_slots=[round(u, 3) for u in use[1:].tolist()], eff_slots=eff,
               dW_inplace=dW[written].mean().item() if written.any() else float("nan"),
               dW_rel_W=(dW[written].mean().item() / Wn) if written.any() else float("nan"),
               AB_norm=ABn.mean().item(), W_norm=Wn,
               dfeat_inplace=df[written].mean().item() if written.any() else float("nan"),
               dfeat_replaced=df[hardk.bool()].mean().item() if hardk.any() else float("nan"))
    if "dev" in rec[0]:
        dv = torch.stack([r["dev"] for r in rec if "dev" in r], 1)
        wm = written[:, :dv.shape[1]]
        out["prior_new_minus_old_nats"] = dv[wm].mean().item() if wm.any() else float("nan")
        out["prior_new_minus_old_q10"] = dv[wm].quantile(0.1).item() if wm.any() else float("nan")
    if "gA" in rec[0]:
        gA, gB = st("gA"), st("gB")
        out.update(gA_fresh=gA[..., 0].mean().item(), gB_fresh=gB[..., 0].mean().item(),
                   gA_slots=gA[..., 1:].mean().item(), gB_slots=gB[..., 1:].mean().item())
    return out


def main():
    pairs = [a.split("=", 1) for a in sys.argv[1:]]
    torch.set_num_threads(1)
    for arch, w in pairs:
        m = build(arch).eval()
        m.load_state_dict(torch.load(w, weights_only=True))
        for kind in KINDS:
            s = summarise(m, run(m, kind))
            print(arch, kind, " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()), flush=True)


if __name__ == "__main__":
    main()
