"""Task 9F: low-rank editable adapter on the generator's coord2 layer (the network part 9E found most influential).

coord2 is nn.Linear(H, H), H = 32, inside UpdateGenerator's coordinate MLP:  h2 = GELU(G2 * coord2(h1) + B2).
LoRACoord2 wraps the ORIGINAL nn.Linear (weights untouched, kept as `.base`) and adds  (h1 A^T) B^T  with
A in R^{r x 32} (seeded uniform(+-1/sqrt(32)), the solver EditSpace convention) and B in R^{32 x r} (zeros).
At initialisation B = 0, so the generator is EXACTLY G1 (bitwise; tested). The merged equivalent is
coord2.weight + B A (tested). No other part of the generator (FiLM, conventional update term, objective) changes.

Editable interfaces (srsi_meta.selfmod.IFACES), entries (parameter name, 2-D adapter shape, reference-norm parameter):
    I0  the original 70 parameters
    I1  I0 + coord2.lora_A (2 x 32) + coord2.lora_B (32 x 2)          = 198 parameters
    I2  I0 + coord2.lora_A (4 x 32) + coord2.lora_B (32 x 4)          = 326 parameters
Reference norms (context feature 'rel' = ||Delta_l|| / ref_l): own norm for every tensor, except lora_B (zero at
initialisation), which uses ||coord2.base.weight|| (the matrix its edit modifies).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from srsi_meta import selfmod as S

LORA_SEED = 9_0060


class LoRACoord2(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, seed: int = LORA_SEED):
        super().__init__()
        self.base, self.rank = base, rank
        g = torch.Generator().manual_seed(seed + rank)
        bound = 1.0 / base.in_features ** 0.5
        A = (torch.rand(rank, base.in_features, generator=g, dtype=torch.float64) * 2 - 1) * bound
        self.lora_A = nn.Parameter(A.to(base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B)

    def merged_weight(self):
        return self.base.weight + self.lora_B @ self.lora_A


def attach(gen, rank):
    """Attach the adapter in place (after loading any checkpoint). Idempotent check: refuses a second attachment."""
    if isinstance(gen.coord2, LoRACoord2):
        raise ValueError("coord2 already has a LoRA adapter")
    gen.coord2 = LoRACoord2(gen.coord2, rank).to(device=gen.log_alpha.device, dtype=gen.log_alpha.dtype)
    return gen


def iface(rank):
    return S.SELF_TENSORS + (("coord2.lora_A", (rank, 32), None), ("coord2.lora_B", (32, rank), "coord2.base.weight"))


S.IFACES["I1"] = iface(2)
S.IFACES["I2"] = iface(4)
RANK = {"I0": 0, "I1": 2, "I2": 4}


def prepare(gen, name):
    """Return `gen` equipped for interface `name` (I0: unchanged; I1/I2: LoRA attached)."""
    return attach(gen, RANK[name]) if RANK[name] else gen
