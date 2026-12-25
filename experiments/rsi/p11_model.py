"""Phase 11 model variants (research/rsi_phase11_plan.md section 2): p7_model.MultiQ ("Q7") with the accumulation-rate / recursion-strength
variants, plus evaluation-only interventions and recording of the rate eta and the fresh-path responsibility r at every task close.

  full        Phase 7 Q7 (learned rate network with context [nfeat(N+1), r, nfeat(N), 1]; learned eps)
  count       identical, but the rate network's r input is replaced by 0 (task-count information only)
  rate        eta = 1/(N+1) exactly (rate network frozen at its zero-output initialisation); learned eps
  eps=V       log eps frozen at log V; learned rate network
  frozenpred  every parameter except q_net.* and log_eps frozen at initialisation
Arch names: p11-<variant>-<seed>.  Interventions (evaluation): model.r_mode = None | "mean" (r -> r_table[N]) | "shuffle" (r permuted
within the batch at each close, generator model.r_gen). Recording: model.record = [] collects (N, r, eta, on) per close.
"""
import math

import torch

import p4_model as PM
import p7_model as Q7


class MultiQ11(Q7.MultiQ):
    def __init__(self, variant, seed=None):
        super().__init__("Q7", seed)
        self.variant = variant
        self.r_mode, self.r_table, self.r_gen, self.record = None, None, None, None
        if variant.startswith("eps="):
            self.log_eps.data.fill_(math.log(float(variant[4:])))
            self.log_eps.requires_grad_(False)
        elif variant == "rate":
            for p in self.q_net.parameters():
                p.requires_grad_(False)
        elif variant == "frozenpred":
            for n, p in self.named_parameters():
                if not (n.startswith("q_net.") or n == "log_eps"):
                    p.requires_grad_(False)
        else:
            assert variant in ("full", "count"), variant

    def rate(self, st):
        r0 = torch.softmax(st["ell"], 1)[:, :1]
        r_in = torch.zeros_like(r0) if self.variant == "count" else r0
        if self.r_mode == "mean":
            r_in = self.r_table[st["N"].long().clamp(max=len(self.r_table) - 1)][:, None].to(r0)
        elif self.r_mode == "shuffle":
            r_in = r_in[torch.randperm(len(r_in), generator=self.r_gen)]
        c = self.ctx(st["N"][:, None] + 1, r_in, st["N"])
        base = torch.logit((1.0 / (st["N"] + 1)).clamp(1e-4, 1 - 1e-4))
        eta = torch.sigmoid(base + self.q_net(c)[:, 0, 0])
        return eta, r0[:, 0]

    def close(self, st):
        out = PM.Multi.close(self, st)
        on = st["on"] > 0
        G = self.task_agop(st)
        eta, r0 = self.rate(st)
        if self.record is not None:
            self.record.append((st["N"].detach().clone(), r0.detach().clone(), eta.detach().clone(), on.clone()))
        Macc = (1 - eta)[:, None, None] * st["Macc"] + eta[:, None, None] * G
        Macc = torch.where(on[:, None, None], Macc, st["Macc"])
        out.update(Macc=Macc, Q=torch.where(on[:, None, None], self.Qof(Macc), st["Q"]))
        return out


def build(arch):
    p = arch.split("-")
    if p[0] == "p7":
        return Q7.build(arch)
    assert p[0] == "p11", arch
    return MultiQ11(p[1], int(p[2]))
