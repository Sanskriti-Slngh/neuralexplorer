"""S1 diagnostic, extra checks (addendum to reports/LOOPED_RSI_S1_DIAG_PREREG.md, user-approved 2027-01-01):
  X1  check 1 on the same 8 ARC-AGI-1 training tasks, scored at EVERY supervision step and at the model's own halting step;
  X2  the same per-step check 1 on 8 fixed ARC-Mini v3 BASE tasks (pretraining data, grids <= 10x10).
Mac only, existing checkpoint; reads only the stores pretraining read (manifest-verified). Units: e1s (per ARC-AGI-1 task),
m1s (per ARC-Mini task), each under srsi_lrsi.budget.guarded; results in runs_lrsi/s1/diag/extra.jsonl (resumable).

  python scripts/lrsi_s1_diag_extra.py --cap-s <approved cap>
"""
import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lrsi_s1_diag import OUT, RUN, load_training, models, selected  # noqa: E402
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.diag import evaluate_steps, first_prefix, summarise_steps  # noqa: E402
from srsi_lrsi.fast_state import augmentations, seed_of  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402

N_AUG, N_EVAL, RESERVE = 8, 16, 300.0
N_ARC_AGI1 = 40000                       # 400 tasks x 100 augmentations: ARC-Mini rows start here, 8 per task


def _jl(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_arcmini(root=ARCMINI_ROOT):
    man = json.loads((RUN / "pretrain" / "data_manifest.json").read_text())
    vis, priv = Path(root) / "visible" / "base.jsonl.gz", Path(root) / "privileged" / "base.jsonl.gz"
    for p in (vis, priv):
        want = [h for k, h in man["files"].items() if k.endswith("/".join(p.parts[-2:]))]
        if want != [hashlib.sha256(p.read_bytes()).hexdigest()]:
            raise RuntimeError(f"{p} does not match the pretraining manifest")
    rows = _jl(vis)
    if [r["uid"] for r in rows] != man["arcmini_base"]:
        raise RuntimeError("ARC-Mini base order differs from the pretraining manifest")
    tg = {r["uid"]: r["target"] for r in _jl(priv)}
    order = np.random.default_rng(seed_of("lrsi-s1-diag-arcmini")).permutation(len(rows))[:8]
    out = []
    for k in order:
        r = rows[k]
        demos = [(np.asarray(a, np.int8), np.asarray(b, np.int8)) for a, b in r["demos"]]
        out.append({"k": int(k), "uid": r["uid"], "demos": demos, "tests": [(np.asarray(r["query"], np.int8), np.asarray(tg[r["uid"]], np.int8))]})
    return out


def check(t, src, M, dev):
    ema, live, base, table = M
    if src == "arcagi1":
        P = augmentations(100, seed_of("pretrain", "arcagi1", t["uid"]))[:N_AUG]
        pids = [100 * t["i"] + j for j in range(N_AUG)]
    else:
        P = augmentations(N_AUG, seed_of("pretrain", "arcmini", t["uid"]))
        pids = [N_ARC_AGI1 + N_AUG * t["k"] + j for j in range(N_AUG)]
    rows = table[pids].to(dev)
    pairs = t["demos"] + t["tests"]
    rec = {"uid": t["uid"], "source": src, "unit": "e1s" if src == "arcagi1" else "m1s", "pids": pids,
           "row_norms": [float(x) for x in rows.norm(dim=1).cpu()], "rows_never_updated": int((rows.abs().sum(1) == 0).sum()),
           "n_pairs": len(pairs), "max_side": int(max(max(g.shape) for pr in pairs for g in pr))}
    for name, m, pref in (("own_row_ema", ema, list(first_prefix(ema.phi0.value.detach(), rows))),
                          ("own_row_live", live, list(first_prefix(live.phi0.value.detach(), rows))),
                          ("a0_prefix", base, [base.phi0.value.detach()] * N_AUG)):
        r = evaluate_steps(m, pref, pairs, P, N_EVAL, dev)
        rec[name] = {"summary": summarise_steps(r), "per_pair": r}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--only", default="arcagi1,arcmini")
    a = ap.parse_args()
    tasks, _ = load_training()
    units = []
    if "arcagi1" in a.only:
        units += [("arcagi1", t) for t in selected(tasks, 8)]
    if "arcmini" in a.only:
        mini = load_arcmini()
        (OUT / "arcmini_tasks.json").write_text(json.dumps([{"uid": t["uid"], "store_index": t["k"]} for t in mini], indent=1))
        units += [("arcmini", t) for t in mini]
    ema, live, base, table, step, err = models(a.device)
    print(f"verified: stores match the pretraining manifest; row mapping checked (phi0 error {err:.2e}); step {step}", flush=True)
    res = OUT / "extra.jsonl"
    done = {(json.loads(l)["uid"], json.loads(l)["unit"]) for l in res.read_text().splitlines() if l.strip()} if res.exists() else set()
    for src, t in units:
        unit = "e1s" if src == "arcagi1" else "m1s"
        if (t["uid"], unit) in done:
            continue
        with budget.guarded(f"s1_diag_{unit}", budget.LEDGER, a.cap_s, RESERVE, power_check=True, uid=t["uid"], device=a.device) as x:
            t0 = time.time()
            rec = check(t, src, (ema, live, base, table), a.device)
            rec["seconds"] = time.time() - t0; x["unit_s"] = round(rec["seconds"], 1)
        with open(res, "a") as f:
            f.write(json.dumps(rec) + "\n")
        s = {k: {q: rec[k]["summary"][q] for q in ("best_step_exact", "halt_exact", "halt_step_mean", "any_step_exact")}
             | {"step16_exact": rec[k]["summary"]["per_step"][-1]["exact"]} for k in ("own_row_ema", "own_row_live", "a0_prefix")}
        print(f"[{t['uid']} {unit}] {rec['seconds']:.0f}s never_updated {rec['rows_never_updated']} " + json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
