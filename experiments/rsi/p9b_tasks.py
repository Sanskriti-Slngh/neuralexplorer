"""Phase 9 Branch B streams: p7_tasks.batch_world7 unchanged (B-orig, B-rand), and for B-fresh the same streams with every query of
each stream's FIRST task (no experience: Q = I, empty bank) weighted x W_FIRST = 10 on top of the Phase 7 weights."""
import torch

import p7_tasks as P7

W_FIRST = 10.0


def batch_fresh(B, g, n_ex):
    demos, q, yq, weight = P7.batch_world7(B, g, n_ex)
    te = P7.LAST["te"]                                              # task index of every example position
    first = torch.cat([te[:, :1] == 0, te == 0], 1)                 # [B, n_ex + 1]: queries at position t belong to task te[t-1] / te[t]
    w = weight * (1 + (W_FIRST - 1) * first[..., None].float())
    P7.LAST.update(weight=w)
    return demos, q, yq, w
