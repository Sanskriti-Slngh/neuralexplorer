"""Loop pilot (reports/LOOPED_RSI_V2_LOOP_PROPOSAL.md + addendum): A0 (current objective), A1 (two-loop credit, primary),
A2 (late-weighted supervision, secondary), each fine-tuned from the preserved 5-pass checkpoint on the Mac. Read-only on the
baseline; every output goes to runs_lrsi/v2/loop_pilot/<arm>/.

Per arm: identical start (weights, EMA, optimiser, sampler and RNG state from runs_lrsi/v2/v1/last.pt; fresh batch-64 slot
groups), the same number of SUPERVISION steps (A1 takes two per optimiser step), training metrics every 50 optimiser steps
(losses, gradient norms of trunk and encoder, A1's gradient reaching across loops), and at each probe the full loop analysis
(scripts/lrsi_v2_loop_analysis.py) on the fixed 64 + 64 items: per-loop predictions and exactness, hidden-state change, Q-head
calibration, confidence and consistency, and corrections vs regressions after loop 2. Guards against A0 at the same probe.
The final probe adds live weights and the pairing controls.

  python scripts/lrsi_v2_loop_pilot.py --arms A0,A1,A2 --sup-steps 1500 --probe-at 750,1500 --cap-s <approved>
"""
import argparse
import copy
import json
import math
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_loop_analysis as LA  # noqa: E402
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402

BASE_CKPT = ROOT / "runs_lrsi/v2/v1/last.pt"
OUT = ROOT / "runs_lrsi/v2/loop_pilot"
ARMS = {"A0": "base", "A1": "two_loop", "A2": "late_weight"}


def mcnemar(g, l):
    n = g + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(g, l) + 1)) / 2 ** n)


def corrections(items):
    """Against loop 2 (index 1): wrong at loop 2 and right at the halting step / loop 16 (corrections), and the reverse."""
    out = {}
    for name, key in (("halt", None), ("loop16", 15)):
        c = r = 0
        for it in items:
            e = it["exact_per_loop"]; end = it["exact_at_halt"] if key is None else e[key]
            c += int((not e[1]) and end); r += int(e[1] and not end)
        out[name] = {"corrections": c, "regressions": r, "net": c - r, "p_mcnemar": round(mcnemar(c, r), 4)}
    return out


def paired_vs(items, ref):
    """Halting-step exact of this arm vs A0 on the same items: (arm right & A0 wrong, A0 right & arm wrong)."""
    a = {it["uid"] + str(i): it["exact_at_halt"] for i, it in enumerate(items)}
    b = {it["uid"] + str(i): it["exact_at_halt"] for i, it in enumerate(ref)}
    return {"gained": sum(1 for k in a if a[k] and not b[k]), "lost": sum(1 for k in a if b[k] and not a[k])}


def analyse(m, e, fam, hv):
    return {"familiar": LA.analyse(m, e, fam, 32, 9100), "heldout_familiar_rule": LA.analyse(m, e, hv, 32, 9200)}


def summary(an):
    s = {}
    for k, r in an.items():
        pl = r["per_loop"]
        s[k] = {"exact_loop": {str(i + 1): pl["exact"][i] for i in (0, 1, 3, 15)},
                "exact_at_halt": float(np.mean([it["exact_at_halt"] for it in r["items"]])),
                "valid_loop16": pl["valid"][15], "q_auroc_loop1": r["q_auroc_per_loop"][0], "q_auroc_loop16": r["q_auroc_per_loop"][15],
                "p_exact_q_pos": r["p_exact_given_q_pos"], "p_exact_q_nonpos": r["p_exact_given_q_nonpos"],
                "halt_hist": r["halt_loop_hist"], "relH_loop2_4_16": [pl["relH_prev"][i] for i in (1, 3, 15)],
                "cells_changed_loop2_4_16": [pl["changed_cells"][i] for i in (1, 3, 15)],
                "conf_loop1_16": [pl["conf"][0], pl["conf"][15]], "vote_exact_loop1_2_16": [pl["vote_exact"][i] for i in (0, 1, 15)],
                "categories": r["item_categories"], "corrections": corrections(r["items"])}
    both = {n: {kk: s["familiar"]["corrections"][n][kk] + s["heldout_familiar_rule"]["corrections"][n][kk]
                for kk in ("corrections", "regressions")} for n in ("halt", "loop16")}
    for n in both:
        both[n]["net"] = both[n]["corrections"] - both[n]["regressions"]; both[n]["p_mcnemar"] = round(mcnemar(both[n]["corrections"], both[n]["regressions"]), 4)
    s["combined_128"] = both
    return s


def live_copies(tr):
    m = copy.deepcopy(tr.model).eval(); e = copy.deepcopy(tr.enc).eval()
    return m, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A0,A1,A2")
    ap.add_argument("--sup-steps", type=int, default=1500)
    ap.add_argument("--probe-at", default="750,1500")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--timing-steps", type=int, default=20)
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--reserve-per-arm", type=float, default=2400.0)
    a = ap.parse_args()
    LA.DEV = a.device
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = V.load_arcmini(ARCMINI_ROOT, "base")
    base = {t.uid: t for t in tasks}; val = {t.uid: t for t in V.load_arcmini(ARCMINI_ROOT, "base_val")}
    pi = json.loads((ROOT / "runs_lrsi/v2/v1/probe_items.json").read_text())
    fam = [(base[u], j) for u, j in pi["familiar"]]; hv = [(val[u], j) for u, j in pi["heldout_familiar_rule"]]
    probe_at = [int(x) for x in a.probe_at.split(",")]
    st0 = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    a0_items = {}
    if (OUT / "A0" / "probes.json").exists():
        for p in json.loads((OUT / "A0" / "probes.json").read_text()):
            a0_items[p["sup_steps"]] = p["items_ema"]
    for arm in a.arms.split(","):
        d = OUT / arm; d.mkdir(exist_ok=True)
        if (d / "summary.json").exists():
            print(f"{arm}: done, skipping", flush=True); continue
        cfg = V.V2Config(**{**st0["cfg"], "batch31": a.batch, "max_batch": a.batch, "objective": ARMS[arm],
                            "micro": a.micro if ARMS[arm] == "two_loop" else 0})
        per_opt = 2 if ARMS[arm] == "two_loop" else 1
        with budget.guarded(f"loop_pilot_{arm}", budget.LEDGER.parent.parent / "v2" / "mac_ledger.jsonl", a.cap_s, a.reserve_per_arm,
                            power_check=True, objective=ARMS[arm]) as extra:
            tr = V.V2Trainer(cfg, tasks, d / "ckpt", device=a.device)
            tr.load(BASE_CKPT)
            tr.groups = {}                                         # fresh batch-64 slot groups, identical in every arm
            log, probes, t0, stopped = [], [], time.time(), None
            sup = 0
            timing_t = None
            while sup < a.sup_steps:
                if tr.step - st0["step"] == a.timing_steps:
                    timing_t = (time.time() - t0) / a.timing_steps
                    print(f"[{arm}] timing: {timing_t:.3f} s per optimiser step ({per_opt} supervision step(s) each)", flush=True)
                m = tr.train_step(); sup += per_opt
                if not all(math.isfinite(float(m[k])) for k in ("loss", "grad_norm_trunk", "grad_norm_encoder")):
                    stopped = f"non-finite at supervision step {sup}"; break
                if (tr.step - st0["step"]) % 50 == 0:
                    rec = {k: m[k] for k in ("step", "loss", "lm", "q_loss", "n_halted", "exact_halted", "steps_halted", "grad_norm_trunk",
                                             "grad_norm_encoder", "cross_loop_grad", "examples_drawn")}
                    rec["sup_steps"] = sup; log.append(rec)
                if sup in probe_at:
                    me, ee = V.ema_copies(tr)
                    an = analyse(me, ee, fam, hv)
                    items = an["familiar"]["items"] + an["heldout_familiar_rule"]["items"]
                    pr = {"sup_steps": sup, "opt_steps": tr.step - st0["step"], "elapsed_s": round(time.time() - t0, 1),
                          "ema": summary(an), "items_ema": items}
                    if arm != "A0" and sup in a0_items:
                        pv = paired_vs(items, a0_items[sup]); pr["vs_A0_halt"] = pv
                        if pv["lost"] - pv["gained"] > 5:
                            stopped = f"halting-step exact more than 5 items below A0 at supervision step {sup}"
                    probes.append(pr)
                    (d / "probes.json").write_text(json.dumps(probes, indent=1))
                    (d / ("analysis_ema_sup%d.json" % sup)).write_text(json.dumps(an))
                    c = pr["ema"]["combined_128"]["halt"]
                    print(f"[{arm}] probe sup {sup}: fam halt {pr['ema']['familiar']['exact_at_halt']:.3f} val halt "
                          f"{pr['ema']['heldout_familiar_rule']['exact_at_halt']:.3f} corrections/regressions (halt, 128) "
                          f"{c['corrections']}/{c['regressions']} p={c['p_mcnemar']} vs_A0 {pr.get('vs_A0_halt')}", flush=True)
                    if stopped:
                        break
            tr.save("last.pt")
            (d / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
            # final: live weights too, and the pairing controls (EMA)
            ml, el = live_copies(tr)
            an_live = analyse(ml, el, fam, hv)
            (d / "analysis_live_final.json").write_text(json.dumps(an_live))
            me, ee = V.ema_copies(tr)
            pair = {"familiar": V.probe(me, ee, fam, tasks, 16, a.device, ("correct", "shuffled_outputs", "other_task")),
                    "heldout_familiar_rule": V.probe(me, ee, hv, tasks, 16, a.device, ("correct", "shuffled_outputs", "other_task"))}
            res = {"arm": arm, "objective": ARMS[arm], "cfg": {k: getattr(cfg, k) for k in ("batch31", "objective", "micro", "lr", "n_max")},
                   "sup_steps": sup, "opt_steps": tr.step - st0["step"], "examples_drawn_in_pilot": tr.n_drawn - st0["n_drawn"],
                   "timing_s_per_opt_step": timing_t, "stopped": stopped, "wall_s": round(time.time() - t0, 1),
                   "final_ema": probes[-1]["ema"] if probes else None, "final_live": summary(an_live),
                   "pairing_gap_ema": {k: v.get("pairing_gap") for k, v in pair.items()},
                   "cross_loop_grad_mean": float(np.mean([r["cross_loop_grad"] for r in log])) if log else None,
                   "grad_norm_trunk_mean": float(np.mean([r["grad_norm_trunk"] for r in log])) if log else None}
            (d / "summary.json").write_text(json.dumps(res, indent=1))
            if arm == "A0":
                a0_items = {p["sup_steps"]: p["items_ema"] for p in probes}
            extra.update(sup_steps=sup, stopped=stopped)
            print(f"[{arm}] done: {json.dumps({k: res[k] for k in ('sup_steps', 'opt_steps', 'stopped', 'wall_s', 'cross_loop_grad_mean')})}", flush=True)


if __name__ == "__main__":
    main()
