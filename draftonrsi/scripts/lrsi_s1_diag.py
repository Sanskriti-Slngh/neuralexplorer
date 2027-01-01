"""S1 diagnostic driver (reports/LOOPED_RSI_S1_DIAG_PREREG.md). Mac only, existing checkpoint, ARC-AGI-1 TRAINING tasks only.

  python scripts/lrsi_s1_diag.py --verify-only
  python scripts/lrsi_s1_diag.py --n-tasks 1            # pilot: the first preregistered task, all units
  python scripts/lrsi_s1_diag.py --n-tasks 8            # the full set (needs Mac budget beyond the current cap)
  python scripts/lrsi_s1_diag.py --summary

Units per task, in order: e1 (original learned embeddings), pre (A0 prefix on the fixed examples), a, b, c, d (adaptation).
Each unit is run under srsi_lrsi.budget.guarded on the Mac ledger (AC power, cumulative cap) and appended to results.jsonl;
done units are skipped (resumable). The Gate B artefacts are never written.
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
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.act import adapt_act  # noqa: E402
from srsi_lrsi.diag import adapt_prefix, evaluate, first_prefix, prefixes_for, summarise  # noqa: E402
from srsi_lrsi.fast_state import augmentations, seed_of  # noqa: E402
from srsi_lrsi.pretrain import SPLIT, load_base  # noqa: E402
from srsi_lrsi.sources import ARCAGI1_ROOT  # noqa: E402
from srsi_lrsi.trm_lite import TRMConfig, TRMLite  # noqa: E402

RUN = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s1"
OUT = RUN / "diag"
UNITS = ["e1", "pre", "a", "b", "c", "d"]
RESERVE = {"e1": 300.0, "pre": 120.0, "a": 500.0, "b": 500.0, "c": 500.0, "d": 500.0}
COND = {"a": ("full", False, "A"), "b": ("first", False, "A"), "c": ("first", False, "V"), "d": ("first", True, "V")}
G = dict(K=100, batch=32, lr=1e-2, n_max=16, n_eval=16, n_aug=8)
MICRO, MICRO_ABOVE = 16, 24   # user-approved deviation (2027-01-01): batches > 24 run as 2 x 16 with gradient accumulation


def _jl(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_training(root=ARCAGI1_ROOT):
    """The ARC-AGI-1 TRAINING store (learner view + training test outputs), verified against the pretraining manifest."""
    man = json.loads((RUN / "pretrain" / "data_manifest.json").read_text())
    vis, priv = Path(root) / "visible" / "training.jsonl.gz", Path(root) / "privileged" / "training.jsonl.gz"
    for p in (vis, priv):
        want = [h for k, h in man["files"].items() if k.endswith("/".join(p.parts[-2:]))]
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if want != [got]:
            raise RuntimeError(f"{p} does not match the pretraining manifest")
    rows = _jl(vis)
    outs = {r["uid"]: r["test_outputs"] for r in _jl(priv)}
    if [r["uid"] for r in rows] != man["arcagi1_training"]:
        raise RuntimeError("training-store order differs from the pretraining manifest (row mapping would be wrong)")
    sp = json.loads(SPLIT.read_text())
    if {r["uid"] for r in rows} & (set(sp["dev"]) | set(sp["confirm"])):
        raise PermissionError("development or confirmation id in the training store")
    tasks = []
    for i, r in enumerate(rows):
        demos = [(np.asarray(x, np.int8), np.asarray(y, np.int8)) for x, y in r["demos"]]
        tests = [(np.asarray(x, np.int8), np.asarray(y, np.int8)) for x, y in zip(r["test_inputs"], outs[r["uid"]])]
        tasks.append({"i": i, "uid": r["uid"], "demos": demos, "tests": tests})
    return tasks, man


def selected(tasks, n):
    order = np.random.default_rng(seed_of("lrsi-s1-diag-tasks")).permutation(len(tasks))
    return [tasks[k] for k in order[:n]]


def models(device):
    st = torch.load(RUN / "pretrain" / "last.pt", map_location="cpu", weights_only=False)
    cfg = TRMConfig(**st["cfg"])
    ema = TRMLite(cfg); ema.load_state_dict(st["ema"]); ema.eval()
    live = TRMLite(cfg); live.load_state_dict(st["model"]); live.eval()
    base, ck = load_base(RUN / "base.pt", "cpu"); base.eval()
    table = st["table"]
    # base.pt's phi0 = EMA phi0 + mean of the ARC-AGI-1 rows 0..39,999: confirms the row mapping end to end
    want = st["ema"]["phi0.base.weight"].clone(); want[0] += table[:40000].mean(0)
    err = float((base.phi0.value.detach() - want).abs().max())
    if err > 1e-5 or ck["data_sha256"] != st["data_sha256"]:
        raise RuntimeError(f"base.pt does not match last.pt (phi0 error {err})")
    return ema.to(device), live.to(device), base.to(device), table, st["step"], err


def _split_summary(recs, flags):
    return {"all": summarise(recs), "demos": summarise([r for r, f in zip(recs, flags) if not f]),
            "tests": summarise([r for r, f in zip(recs, flags) if f])}


def run_unit(unit, t, M, dev):
    ema, live, base, table = M
    uid, n = t["uid"], G["n_aug"]
    rec = {"uid": uid, "unit": unit}
    if unit == "e1":
        P = augmentations(100, seed_of("pretrain", "arcagi1", uid))[:n]
        rows = table[[100 * t["i"] + j for j in range(n)]].to(dev)
        pairs = t["demos"] + t["tests"]; flags = [False] * len(t["demos"]) + [True] * len(t["tests"])
        rec["row_norms"] = [float(x) for x in rows.norm(dim=1).cpu()]
        rec["rows_never_updated"] = int((rows.abs().sum(1) == 0).sum())
        for name, m in (("own_row_ema", ema), ("own_row_live", live)):
            pref = list(first_prefix(m.phi0.value.detach(), rows))
            r = evaluate(m, pref, pairs, P, G["n_eval"], dev)
            rec[name] = {"summary": _split_summary(r, flags), "per_pair": r}
        r = evaluate(base, [base.phi0.value.detach()] * n, pairs, P, G["n_eval"], dev)
        rec["a0_prefix"] = {"summary": _split_summary(r, flags), "per_pair": r}
        return rec
    V = augmentations(n, seed_of("gateb-vote", uid))
    A = augmentations(n, seed_of("gateb-adapt", uid))
    adapt_demos, held = t["demos"][:-1], t["demos"][-1:] + t["tests"]
    rec["n_adapt_demos"], rec["n_heldout"] = len(adapt_demos), len(held)
    if unit == "pre":
        pref = [base.phi0.value.detach()] * n
        rec["demos_V"] = {"summary": summarise(r := evaluate(base, pref, adapt_demos, V, G["n_eval"], dev)), "per_pair": r}
        rec["demos_A"] = {"summary": summarise(r := evaluate(base, pref, adapt_demos, A, G["n_eval"], dev)), "per_pair": r}
        rec["heldout_V"] = {"summary": summarise(r := evaluate(base, pref, held, V, G["n_eval"], dev)), "per_pair": r}
        return rec
    mode, sep, which = COND[unit]
    augs = A if which == "A" else V
    seed = seed_of("gateb-sampler", uid)
    t0 = time.perf_counter()
    B = min(G["batch"], len(adapt_demos) * len(augs))
    micro = MICRO if B > MICRO_ABOVE else None                # memory: batch 32 thrashes this Mac (6e02f1e3 only)
    rec["batch"], rec["micro_batch"] = B, micro
    if unit == "a" and micro is None:                       # Gate B's A1 procedure itself, unchanged
        p, log = adapt_act(base, adapt_demos, augs, G["K"], G["batch"], G["lr"], G["n_max"], seed, dev)
    else:                                                   # a with micro: the same objective via adapt_prefix(full) + accumulation
        p, log = adapt_prefix(base, adapt_demos, augs, G["K"], G["batch"], G["lr"], G["n_max"], seed, dev, mode=mode, separate=sep,
                              micro=micro)
    rec["adapt_s"] = time.perf_counter() - t0
    rec["adapt_lm_first_last"] = [log["lm"][0], log["lm"][-1]]
    rec["param_sha256"] = hashlib.sha256(p.cpu().numpy().tobytes()).hexdigest()
    pref = prefixes_for(base, p, mode, sep, n)
    rec["demos_V"] = {"summary": summarise(r := evaluate(base, pref, adapt_demos, V, G["n_eval"], dev)), "per_pair": r}
    rec["heldout_V"] = {"summary": summarise(r := evaluate(base, pref, held, V, G["n_eval"], dev)), "per_pair": r}
    if which == "A":
        rec["demos_A"] = {"summary": summarise(r := evaluate(base, pref, adapt_demos, A, G["n_eval"], dev)), "per_pair": r}
    return rec


def done_units(path):
    return {(json.loads(l)["uid"], json.loads(l)["unit"]) for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--units", default=",".join(UNITS))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--cap-s", type=float, default=budget.CAP_S)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, man = load_training()
    sel = selected(tasks, 8)
    (OUT / "tasks.json").write_text(json.dumps([{"uid": t["uid"], "store_index": t["i"], "n_demos": len(t["demos"]),
                                                  "n_tests": len(t["tests"])} for t in sel], indent=1))
    ema, live, base, table, step, err = models(a.device)
    print(f"verified: stores match the pretraining manifest; row mapping checked (phi0 error {err:.2e}); step {step}; "
          f"tasks {[t['uid'] for t in sel]}", flush=True)
    if a.verify_only:
        return
    res = OUT / "results.jsonl"
    for t in sel[:a.n_tasks]:
        for unit in a.units.split(","):
            if (t["uid"], unit) in done_units(res):
                continue
            with budget.guarded(f"s1_diag_{unit}", budget.LEDGER, a.cap_s, RESERVE[unit], power_check=True, uid=t["uid"],
                                device=a.device) as extra:
                t0 = time.time()
                rec = run_unit(unit, t, (ema, live, base, table), a.device)
                rec["seconds"] = time.time() - t0; rec["device"] = a.device
                extra["unit_s"] = round(rec["seconds"], 1)
            with open(res, "a") as f:
                f.write(json.dumps(rec) + "\n")
            s = {k: v["summary"] for k, v in rec.items() if isinstance(v, dict) and "summary" in v}
            print(f"[{t['uid']} {unit}] {rec['seconds']:.0f}s " + json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
