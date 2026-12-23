"""B1, conventional LoRA: tune the plain-gradient adapter (rate, steps) on validation streams of training kinds, per mode.

Usage: .venv/bin/python p3_lora.py SEED  -> results/rsi/p3/lora_SEED.json
Same validation streams as p2_train.validate (never used for any training).
"""
import itertools
import json
import sys

import torch

from p2_tasks import batch
from p2_train import loss_of
from p3_model import P3, Lora

RATES, STEPS, MODES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3), (5, 20, 100, 300), ("reset", "carry", "mark")


@torch.no_grad()
def val(m):
    g = torch.Generator().manual_seed(77_000_001)
    return sum(loss_of(m, batch("switch", 200, 3, g)).item() for _ in range(2)) / 2


def main():
    seed = int(sys.argv[1])
    torch.set_num_threads(1)
    out = {}
    for mode in MODES:
        res = {f"{lr}-{st}": val(Lora(mode, seed, lr, st)) for lr, st in itertools.product(RATES, STEPS)}
        res = {k: (v if v == v else 1e9) for k, v in res.items()}
        best = min(res, key=res.get)
        out[mode] = {"val": res, "best": best}
        print(mode, "best", best, round(res[best], 4), flush=True)
    json.dump(out, open(f"{P3}/lora_{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
