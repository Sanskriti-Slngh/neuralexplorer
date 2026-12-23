"""Summary of the 5,000-step diagnostic runs (results/rsi/p4/diag5k): adaptation gains after 1, 2, 4, 8 and 12 tasks, share of the
told gap after 12, and harm after switches, from p4_eval files. Same definitions as p4_report.py (early error = mean after 1 to 3
probe examples; gains in % of the model's own fresh early error). Development and training kinds only.
Usage: RSI_OUT=<p4 dir> .venv/bin/python diag/p4_diag_summary.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

import p4_tasks as T
from p4_model import P4

MODELS = [("bank (original)", "diag5k/main_p4-bank_0"), ("bank + A", "diag5k/main_p4-bankA_0"), ("bank + I", "diag5k/main_p4-bankI_0"),
          ("bank + A + I", "diag5k/main_p4-bankAI_0"), ("OM (original)", "diag5k/main_p4-om_0"), ("OM + A + I", "diag5k/main_p4-omAI_0"),
          ("[Phase 4 bank, 20k]", "main_p4-bank_0"), ("[Phase 4 OM, 20k]", "main_p4-om_0")]
KINDS = ("relu", "sine", "relu-wide", "sine-two", "tree", "tree-deep", "mixture", "line", "plane")
early = lambda e: e[..., 1:4].mean(-1)
ref = torch.load(f"{P4}/refs_dev.pt", weights_only=False)


def boot(x, R=1000):
    g = torch.Generator().manual_seed(0)
    mm = x[torch.randint(len(x), (R, len(x)), generator=g)].mean(1)
    return mm.quantile(0.025).item(), mm.quantile(0.975).item()


R = {n: torch.load(f"{P4}/{d}/eval.pt", weights_only=False) for n, d in MODELS if os.path.exists(f"{P4}/{d}/eval.pt")}
print("=== Gain after 1 / 2 / 4 / 8 / 12 tasks (% of own fresh early error); share of the told gap after 12 [95% interval of gain12]")
for kind in KINDS:
    told = early(ref[f"within:{kind}"]["told"]).mean()
    for n, r in R.items():
        e = early(r[f"within:{kind}"]["err"])
        m = e.mean(0)
        g = [100 * (1 - m[i] / m[0]).item() for i in range(1, 6)]
        lo, hi = boot((e[:, 0] - e[:, 5]) / e[:, 0].mean())
        share = ((m[0] - m[5]) / (m[0] - told)).item()
        print(f"{kind:10s} {n:22s} fresh {m[0]:.3f} gains " + " / ".join(f"{x:5.1f}" for x in g)
              + f"  share {100 * share:4.0f}%  [{100 * lo:.1f}, {100 * hi:.1f}]")
print("\n=== Harm after 8 tasks of relu / tree / sine, then a development kind: announced early harm (% of fresh), unannounced settled harm")
for n, r in R.items():
    cells = []
    for k in T.DEV:
        ann = sum((early(r[f"switch:{o}/{k}/announced"]["err"][:, 1]).mean() / early(r[f"switch:{o}/{k}/announced"]["err"][:, 0]).mean() - 1).item()
                  for o in ("relu", "tree", "sine")) / 3
        un = sum((r[f"switch:{o}/{k}/unannounced"]["err"][:, 1, 10] - r[f"switch:{o}/{k}/unannounced"]["err"][:, 0, 10]).mean().item()
                 for o in ("relu", "tree", "sine")) / 3
        cells.append(f"{k} {100 * ann:5.1f}% {un:+.3f}")
    print(f"{n:22s} " + " | ".join(cells))
print("\n=== Training: final validation loss")
import json
for n, d in MODELS:
    p = f"{P4}/{d}/done.json"
    if os.path.exists(p):
        j = json.load(open(p))
        print(f"{n:22s} steps {j['steps']} val {j['val'][-1][1]:.4f} cpu h {j['cpu_seconds'] / 3600:.2f}")
