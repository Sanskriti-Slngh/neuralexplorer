"""Task 5A extras (CPU): full rebuild reproducibility, enumeration cost, visual examples."""
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data import privileged  # noqa: E402
from srsi_data.loader import ARCData  # noqa: E402
from srsi_data.viz import draw  # noqa: E402
from srsi_env import identify  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "env_p0_v1"
OUT = ROOT / "runs5a"
SCRATCH = Path("/private/tmp/claude-501/s/669589792267/scratchpad/env_rebuild")


def rebuild_compare():
    r = subprocess.run([sys.executable, "-m", "srsi_env.build", "--out", str(SCRATCH), "--ledger", str(OUT / "cpu_ledger.json")],
                       cwd=ROOT, capture_output=True, text=True, env={"PYTHONHASHSEED": "77", "PATH": "/usr/bin:/bin"})
    if r.returncode != 0:
        return {"error": r.stderr[-400:]}
    diffs = []
    for p in sorted(DATA.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        q = SCRATCH / p.relative_to(DATA)
        if p.suffix == ".npz":
            a, b = np.load(p), np.load(q)
            if set(a.files) != set(b.files) or any(not np.array_equal(a[k], b[k]) for k in a.files):
                diffs.append(str(p.relative_to(DATA)))
        elif p.read_bytes() != q.read_bytes():
            diffs.append(str(p.relative_to(DATA)))
    return {"files_compared": sum(1 for p in DATA.rglob("*") if p.is_file()) - 1, "differing": diffs}


def enumeration_cost(d):
    meta = d.research_metadata("dev")
    eps = {e.uid: e for e in d.episodes("dev")}
    tg = privileged.load_targets(d, "dev", purpose="audit")
    t_check, t_unord, ncons = [], [], []
    for u, m in sorted(meta.items()):
        e = eps[u]
        t0 = time.process_time(); r = identify.check(list(e.demos), e.queries[0]); t_check.append(time.process_time() - t0)
        ncons.append(r["n_consistent"])
        if m["kind"] == "pairing":
            t0 = time.process_time(); identify.unordered_check([a for a, _ in e.demos], [b for _, b in e.demos], e.queries[0])
            t_unord.append(time.process_time() - t0)
    pct = lambda v: {p: float(np.percentile(v, p)) for p in (50, 90, 99)}
    return {"programs_in_bound": "(spatial word, colour map) pairs with |s| + d(phi) <= 2: 2341 + 5 x 73 + 25 = 2731; these cover all 6,007 explicit token sequences of <= 2 operations",
            "check_ms": {k: 1000 * v for k, v in pct(t_check).items()}, "unordered_check_ms_pairing": {k: 1000 * v for k, v in pct(t_unord).items()},
            "n_consistent_programs": pct(ncons), "n_dev_episodes": len(t_check)}


def examples(d):
    meta = d.research_metadata("train")
    eps = {e.uid: e for e in d.episodes("train")}
    tg = privileged.load_targets(d, "train", purpose="audit")
    figs = OUT / "examples"; figs.mkdir(exist_ok=True)
    # Level 1: one episode per op type; prefer non-square queries
    by_op = {}
    for u, m in sorted(meta.items()):
        if m["kind"] == "single" and m["op_type"] not in by_op and eps[u].queries[0].shape[0] != eps[u].queries[0].shape[1]:
            by_op[m["op_type"]] = u
    def episode_row(axes, e, t, label):
        cols = [(g, f"demo {i} in") for i, (g, _) in enumerate(e.demos)]
        for i, (a, b) in enumerate(e.demos):
            draw(axes[0, i], a, f"demo {i} in {a.shape[0]}x{a.shape[1]}"); draw(axes[1, i], b, f"out {b.shape[0]}x{b.shape[1]}")
        j = len(e.demos)
        draw(axes[0, j], e.queries[0], "QUERY"); draw(axes[1, j], t, "answer (hidden)")
        for k in range(j + 1, axes.shape[1]):
            axes[0, k].axis("off"); axes[1, k].axis("off")
        axes[0, 0].set_ylabel(label, fontsize=7, rotation=0, ha="right", va="center")
    for op, u in by_op.items():
        e = eps[u]
        fig, ax = plt.subplots(2, len(e.demos) + 1, figsize=(1.6 * (len(e.demos) + 1), 3.2), squeeze=False)
        episode_row(ax, e, tg[u][0], "")
        fig.suptitle(f"Level 1 single operation | program (hidden from model): {meta[u]['program']}", fontsize=8)
        fig.tight_layout(); fig.savefig(figs / f"L1_{op}.png", dpi=110); plt.close(fig)
    # complete groups: contrastive (geom, recol, mixed) and pairing
    groups = {}
    for u, m in meta.items():
        if m["kind"] != "single":
            groups.setdefault((m["kind"], m["subkind"]), {}).setdefault(m["unit"], []).append(u)
    for (kind, sub), units in sorted(groups.items(), key=lambda kv: str(kv[0])):
        unit = sorted(units, key=lambda k: -len(units[k]))[0]
        us = sorted(units[unit], key=lambda u: meta[u]["member"])
        nd = len(eps[us[0]].demos)
        fig, ax = plt.subplots(2 * len(us), nd + 1, figsize=(1.6 * (nd + 1), 3.0 * len(us)), squeeze=False)
        for i, u in enumerate(us):
            episode_row(ax[2 * i:2 * i + 2], eps[u], tg[u][0], f"member {i}\n{meta[u]['program']}")
        title = {"pairing": "Pairing-dependent group: identical demo inputs, identical UNORDERED demo outputs, same query; only the pairing differs",
                 "contrastive": f"Contrastive group ({sub}): identical demo inputs and query, different demo outputs and answers"}[kind]
        fig.suptitle(title, fontsize=8)
        fig.tight_layout(); fig.savefig(figs / f"L2_{kind}{'_' + sub if sub else ''}.png", dpi=110); plt.close(fig)
    # held-out recolouring parameter example (dev)
    md = d.research_metadata("dev"); ed = {e.uid: e for e in d.episodes("dev")}
    tdv = privileged.load_targets(d, "dev", purpose="audit")
    u = next(u for u, m in sorted(md.items()) if m["heldout_param"] and m["kind"] == "single")
    e = ed[u]
    fig, ax = plt.subplots(2, len(e.demos) + 1, figsize=(1.6 * (len(e.demos) + 1), 3.2), squeeze=False)
    episode_row(ax, e, tdv[u][0], "")
    fig.suptitle(f"Held-out recolouring parameter (dev only): {md[u]['program']}", fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "heldout_recol_dev.png", dpi=110); plt.close(fig)
    return sorted(p.name for p in figs.iterdir())


def main():
    with CPUBudget(OUT / "cpu_ledger.json", 900, "env_extras"):
        t0 = time.process_time()
        d = ARCData(DATA)
        out = {"enumeration_cost": enumeration_cost(d), "examples": examples(d)}
        out["cpu_s_extras_excl_rebuild"] = round(time.process_time() - t0, 2)
    out["rebuild_reproducibility"] = rebuild_compare()
    (OUT / "extras.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
