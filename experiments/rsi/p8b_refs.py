"""References (fresh GP, oracle, AGOP; p6_refs unchanged) on the Phase 8b variable-length diagnostic streams.
Usage: .venv/bin/python p8b_refs.py N OUT_DIR [VAR_TAG]
"""
import os
import sys

import torch

import p6_refs
import p6_tasks as W
import p8b_tasks as V

if __name__ == "__main__":
    torch.set_num_threads(1)
    N, out = int(sys.argv[1]), sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "var9"
    W.cross_streams = lambda kind, n, r=None: V.cross_streams_var(kind, n, r, tag=tag)
    res, lines = p6_refs.run(N)
    os.makedirs(out, exist_ok=True)
    torch.save(res, f"{out}/refs.pt")
    open(f"{out}/refs.txt", "w").write(f"variable-length streams, tag {tag}\n" + "\n".join(lines) + "\n")
