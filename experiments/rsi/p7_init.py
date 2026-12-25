"""Write untrained reference weights (Q7init) for a given architecture: initialisation only, no training.
Usage: .venv/bin/python p7_init.py ARCH SEED OUT.pt
"""
import os
import sys

import torch

import p7_model

if __name__ == "__main__":
    arch, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    torch.manual_seed(seed)
    m = p7_model.build(arch)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(m.state_dict(), out)
    print("wrote", out, arch, "seed", seed, sum(p.numel() for p in m.parameters()), "params")
