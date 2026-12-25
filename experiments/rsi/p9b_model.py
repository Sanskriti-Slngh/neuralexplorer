"""Phase 9 Branch B (research/rsi_phase9_plan.md): Q7 trained with randomised history removal (B-rand).
In training only, at each new task after a stream's first, with probability P_RM the whole lifetime state (bank, Q, Macc, N, every
lifetime entry) is replaced by its initial values before the task begins, so the network must learn well both with and without
accumulated geometry. At evaluation (model.eval()) nothing is removed: the model is p7_model.MultiQ exactly.
Arch names: p9b-orig-S (p7 MultiQ, Q7 mode), p9b-fresh-S (MultiQ; the fresh-start objective is in the streams), p9b-rand-S.
"""
import torch

import p7_model as Q7

P_RM = 0.15


class MultiQR(Q7.MultiQ):
    def __init__(self, seed=None):
        super().__init__("Q7", seed)

    def close(self, st):
        life = super().close(st)
        if self.training:
            Bt = len(st["on"])
            rm = (torch.rand(Bt) < P_RM) & (st["on"] > 0)          # a previous task exists in this stream
            init = self.init_state(Bt)
            life = {k: torch.where(rm.view(-1, *[1] * (v.dim() - 1)), init[k], v) if k in init else v for k, v in life.items()}
        return life


def build(arch):
    p = arch.split("-")
    assert p[0] == "p9b", arch
    return MultiQR(int(p[2])) if p[1] == "rand" else Q7.MultiQ("Q7", int(p[2]))
