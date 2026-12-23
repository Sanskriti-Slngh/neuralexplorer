"""Diagnostic (no training): what the end-of-task write does in trained Phase 4 multi-slot models.

For each task end in a 12-task history it records: the soft allocation value, whether the oldest slot is hard-replaced
(new_slot > 0), the fresh learner's responsibility, how much each slot's prior mean survives the write, and the norms of the
adapter gradients (fresh path vs existing slots) and of the adapter change.
Usage: RSI_OUT=<p4 dir> .venv/bin/python diag/p4_diag_slots.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
import p4_tasks as T
import p4_model as PM
from p4_train import build
from p4_eval import read
from p4_model import P4

rec = []
orig_close, orig_grad = PM.Multi.close, PM.Multi.adapter_grad


def close(self, st):
    out = orig_close(self, st)
    if getattr(self, "_rec", False) and (st["on"] > 0).any():
        r = torch.softmax(st["ell"], 1)
        a_thr = torch.zeros_like(r[:, 0])
        if self.mode.startswith("bank"):
            a_thr = self.alloc_net(self.ctx(st["n"].min(1).values, r[:, 0], st["N"])[:, None])[:, 0, 0]
        alloc = torch.sigmoid(12 * (r[:, 0] - 0.5) + a_thr)
        j = st["age"].argmax(1)
        mu_old, mu_new = st["mu"], out["mu"]
        keep = ((mu_new * mu_old).sum(-1) / (mu_old.norm(dim=-1).square() + 1e-9))  # projection of new mean on old
        self._last = dict(alloc=alloc, r0=r[:, 0], j=j, keep=keep, nold=mu_old.norm(dim=-1), dA=(out["A"] - st["A"]).flatten(2).norm(dim=-1),
                          Anorm=st["A"].flatten(2).norm(dim=-1), Bnorm=st["B"].flatten(2).norm(dim=-1))
    return out


def adapter_grad(self, st):
    gA, gB = orig_grad(self, st)
    if getattr(self, "_rec", False):
        self._g = (gA.flatten(2).norm(dim=-1), gB.flatten(2).norm(dim=-1))
    return gA, gB


PM.Multi.close, PM.Multi.adapter_grad = close, adapter_grad


@torch.no_grad()
def run(arch, kind, N=200):
    m = build(arch).eval()
    m.load_state_dict(torch.load(f"{P4}/main_{arch.rsplit('-', 1)[0]}_{arch[-1]}/step_020000.pt", weights_only=True))
    t = T.test_within(kind, N)
    st, rows = None, []
    for i in range(T.N_HIST):
        m._rec = i > 0  # the write at the start of task i closes task i-1
        st = read(m, st, t["x"][:, i], t["y"][:, i], t["ids"][:, i], float(i == 0), 1.0)
        if i > 0:
            L = m._last
            hard = F.one_hot(L["j"], m.M).bool()
            row = dict(alloc=L["alloc"].median().item(), hard_frac=(L["alloc"] > 0).float().mean().item(),
                       r0=L["r0"].mean().item(),
                       keep_replaced=L["keep"][hard].median().item(),
                       keep_others=L["keep"][~hard].median().item() if m.M > 1 else float("nan"),
                       same_slot=None, A=L["Anorm"].mean().item(), B=L["Bnorm"].mean().item(), dA=L["dA"].mean().item())
            if hasattr(m, "_g"):
                gA, gB = m._g
                row.update(gA_fresh=gA[:, 0].abs().max().item(), gB_fresh=gB[:, 0].abs().max().item(),
                           gA_slots=gA[:, 1:].mean().item(), gB_slots=gB[:, 1:].mean().item())
            rows.append((row, L["j"].clone()))
    js = torch.stack([j for _, j in rows], 1)  # [N, tasks]
    same = (js[:, 1:] == js[:, :-1]).float().mean().item()
    return rows, same


for arch in ("p4-bank-0", "p4-om-0", "p4-bank1-0", "p4-bankfix-0"):
    for kind in ("sine", "tree", "mixture"):
        rows, same = run(arch, kind)
        f = lambda k: "/".join(f"{r[k]:.3g}" for r, _ in rows[::3]) if k in rows[0][0] else "-"
        print(f"{arch:13s} {kind:8s} alloc(median) {f('alloc')} | hard reset share {f('hard_frac')} | fresh resp {f('r0')}"
              f" | replaced slot keeps {f('keep_replaced')} others keep {f('keep_others')} | same slot replaced next task {same:.2f}")
        print(f"{'':22s} |A| {f('A')} |B| {f('B')} |dA| {f('dA')} | grad fresh A,B max {f('gA_fresh')},{f('gB_fresh')} slots {f('gA_slots')},{f('gB_slots')}")
