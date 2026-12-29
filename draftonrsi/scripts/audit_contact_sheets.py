"""Contact sheets for TRAINING_AUDIT.md: per generator, demo 1 (in -> out) and query -> target."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data import privileged, selection_v2 as C  # noqa: E402
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402
from srsi_data.viz import draw  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs_audit"

with CPUBudget(OUT / "cpu_ledger.json", 900, "audit_contact_sheets"):
    d = ARCData(V2_ROOT)
    for split in ("base", "metatrain"):
        meta = d.research_metadata(split); tg = privileged.load_targets(d, split, purpose="audit")
        gens = C.SPLITS[split][2]
        fig, axes = plt.subplots(len(gens), 4, figsize=(5.2, 1.25 * len(gens)))
        for i, (g, tags) in enumerate(gens):
            u = sorted(r["uid"] for r in meta.values() if r["gen_id"] == g and r["partition"] == "train")[3]
            e = d.episodes(split, uids=[u])[0]
            (a, b), q, t = e.demos[0], e.queries[0], tg[u][0]
            for j, (grid, ttl) in enumerate([(a, "demo in"), (b, "demo out"), (q, "query"), (t, "target")]):
                draw(axes[i, j], grid, ttl if i == 0 else None)
            axes[i, 0].set_ylabel(f"{g.split('/')[-1][4:12]}\n{tags[0]}", fontsize=6, rotation=0, ha="right", va="center")
        fig.tight_layout(h_pad=0.3, w_pad=0.3)
        fig.savefig(OUT / f"contact_sheet_{split}.png", dpi=110); plt.close(fig)
        print(split, len(gens))
