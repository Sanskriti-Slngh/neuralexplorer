"""S1c Gate B (reports/LOOPED_RSI_S1_PLAN.md §4): is the base capable enough to test an improvement head on?

Arms, on exactly the same development tasks and with identical fixed augmentations, prediction protocol and scoring:
- A0 (frozen): prefix phi0, no adaptation;
- A1 (reset test-time training): per task, K prefix-only optimiser steps of the ACT carry loop (srsi_lrsi.act.adapt_act) on
  the task's learner-visible demonstrations, then predict; nothing carries over to the next task.

Protocols:
- primary "heldout": each task's last demonstration is split off at ingestion (sources.open_stream_arcagi1), exactly as in every
  S2 arm. A1 never sees it. The vault is discarded unopened: Gate B uses no verification.
- secondary "all": every demonstration.

Prediction: per test input, the vote of n_eval-step predictions over fixed augmentations (seed per task, shared by A0 and A1);
<= 2 attempts.
Scoring: predictions are stored first (gateb_predictions.jsonl, resumable). Scoring happens afterwards, in the evaluator process
(checkpoint receipts, tags A0 / A1), and only the report after close carries the scores.
Gate (D3): pass@2(A1) >= 0.08, AND A1 > A0 with the paired 95% bootstrap CI of the difference above 0. Reported with category
breakdowns.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from srsi_lrsi import evaluator as EV
from srsi_lrsi.act import adapt_act, solve_act
from srsi_lrsi.fast_state import augmentations, seed_of
from srsi_lrsi.sources import ARCAGI1_ROOT, TaskSource, open_stream_arcagi1

DEFAULT = dict(K=100, batch=32, lr=1e-2, n_aug_adapt=8, n_aug_vote=8, n_max=16, n_eval=16, bf16=False)
FLOOR = 0.08


def _enc(att):
    return [[None if g is None else np.asarray(g).tolist() for g in cands] for cands in att]


def _dec(att):
    return [[None if g is None else np.asarray(g, dtype=np.int8) for g in cands] for cands in att]


def _digest(task):
    return task.digest()


def categories(task, n_demos_file):
    grids = [g for x, y in task.demos for g in (x, y)] + list(task.test_inputs)
    side = max(max(g.shape) for g in grids)
    return {"same_size": all(x.shape == y.shape for x, y in task.demos),
            "side_bin": "<=10" if side <= 10 else ("11-20" if side <= 20 else "21-30"),
            "n_demos": n_demos_file}


class GateB:
    def __init__(self, model, out_dir, split, arcagi1_root=ARCAGI1_ROOT, cfg=None, device="cpu", protocol="heldout", uids=None,
                 solver=None):
        """solver: optional callable(task) -> (A0 attempts, A1 attempts, info) replacing the S1 prefix solver (used by the v2 base,
        srsi_lrsi.v2); tasks, held-out split, storage and scoring are unchanged."""
        self.model, self.out, self.device, self.protocol, self.solver = model, Path(out_dir), device, protocol, solver
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = {**DEFAULT, **(cfg or {})}
        sp = json.loads(Path(split).read_text())
        self.uids = sorted(uids if uids is not None else sp["dev"])
        if set(self.uids) & set(sp["confirm"]):
            raise PermissionError("confirmation tasks are sealed")
        self.root = Path(arcagi1_root)
        self.n_demos_file = {}
        with gzip.open(self.root / "visible" / "dev.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["uid"] in self.uids:
                    self.n_demos_file[r["uid"]] = len(r["demos"])
        if protocol == "heldout":
            self.src, vault = open_stream_arcagi1("dev", {u: "V" for u in self.uids}, root=self.root)
            del vault                                                    # Gate B uses no verification; reserved pairs dropped unopened
        elif protocol == "all":
            self.src = TaskSource.arcagi1("dev", root=self.root)
        else:
            raise ValueError(protocol)
        self.pred_path = self.out / f"gateb_predictions_{protocol}.jsonl"

    def _done(self):
        if not self.pred_path.exists():
            return {}
        return {json.loads(l)["uid"]: json.loads(l) for l in self.pred_path.read_text().splitlines() if l.strip()}

    def predict(self, log=print, deadline=None):
        """A0 and A1 predictions for every task not yet done. Resumable."""
        done = self._done()
        c, m, dev = self.cfg, self.model, self.device
        run_cfg = self.prediction_cfg()
        mixed = {u for u, r in done.items() if "cfg" in r and r["cfg"] != run_cfg}
        if mixed:                                                        # a resumed run must not mix prediction configurations
            raise RuntimeError(f"{len(mixed)} stored predictions were made with a different configuration than {run_cfg}")
        m.eval()
        for i, uid in enumerate(self.uids):
            if uid in done:
                continue
            if deadline is not None and time.time() > deadline:
                log("deadline reached"); break
            t = self.src.load(uid)
            vote = augmentations(c["n_aug_vote"], seed_of("gateb-vote", uid))
            t0 = time.perf_counter()
            if self.solver is not None:
                a0, a1, info = self.solver(t)
                t1 = t2 = t3 = time.perf_counter()
                alog, esha = {"lm": [float("nan"), float("nan")]}, info.get("e_sha256", "")
            else:
                phi0 = m.phi0.value.detach()
                a0 = solve_act(m, phi0, t.test_inputs, vote, c["n_eval"], dev, c["bf16"])
                t1 = time.perf_counter()
                e, alog = adapt_act(m, t.demos, augmentations(c["n_aug_adapt"], seed_of("gateb-adapt", uid)), c["K"], c["batch"], c["lr"],
                                    c["n_max"], seed_of("gateb-sampler", uid), dev, c["bf16"])
                t2 = time.perf_counter()
                a1 = solve_act(m, e, t.test_inputs, vote, c["n_eval"], dev, c["bf16"])
                t3 = time.perf_counter()
                esha = hashlib.sha256(e.cpu().numpy().tobytes()).hexdigest()
            rec = {"uid": uid, "protocol": self.protocol, "cfg": run_cfg, "task_digest": _digest(t), "n_demos_used": len(t.demos),
                   "categories": categories(t, self.n_demos_file[uid]), "A0": _enc(a0), "A1": _enc(a1),
                   "adapt_lm_first_last": [alog["lm"][0], alog["lm"][-1]], "e_sha256": esha,
                   "seconds": {"A0": t1 - t0, "adapt": t2 - t1, "A1_solve": t3 - t2}}
            with open(self.pred_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"[{i + 1}/{len(self.uids)} {uid}] demos used {len(t.demos)} adapt {alog['lm'][0]:.3f}->{alog['lm'][-1]:.3f} "
                f"({t2 - t1:.1f}s)")
        return self._done()

    def prediction_cfg(self):
        """The configuration predictions are made with (stored in every prediction record; the report takes its config from these)."""
        return {**self.cfg, "device": str(self.device), "torch": torch.__version__,
                "solver": getattr(self.solver, "name", None if self.solver is None else "custom")}

    def score(self, privileged=None, seed=20261231, n_boot=10000):
        """Score the stored predictions in the evaluator process; statistics and the gate decision."""
        recs = self._done()
        missing = [u for u in self.uids if u not in recs]
        if missing:
            raise RuntimeError(f"{len(missing)} tasks lack predictions")
        port, ctl = EV.start([("arcagi1", privileged or (self.root / "privileged" / "dev.jsonl.gz"))])
        for u in self.uids:
            port.checkpoint(f"A0|{self.protocol}", u, _dec(recs[u]["A0"]))
            port.checkpoint(f"A1|{self.protocol}", u, _dec(recs[u]["A1"]))
        ctl.close(); rep = ctl.report(); ctl.shutdown()
        cp = rep["checkpoints"]

        def task_pass(tag, u):
            return float(all(x["pass2"] for x in cp[tag][u]))               # every test input of the task correct (ARC pass@2)
        a0 = np.array([task_pass(f"A0|{self.protocol}", u) for u in self.uids])
        a1 = np.array([task_pass(f"A1|{self.protocol}", u) for u in self.uids])
        rng = np.random.default_rng(seed)
        idx = rng.integers(len(a0), size=(n_boot, len(a0)))
        diff = (a1 - a0)[idx].mean(1)
        # The config reported is the one the PREDICTIONS were made with (recorded per record), never this scoring process's own
        # (S1c erratum: the first report showed the scorer's default bf16=False although prediction ran with --bf16).
        cfgs = {json.dumps(recs[u].get("cfg"), sort_keys=True) for u in self.uids}
        if len(cfgs) > 1:
            raise RuntimeError("stored predictions were made with more than one configuration")
        pred_cfg = json.loads(cfgs.pop())
        out = {"protocol": self.protocol, "n_tasks": len(self.uids), "config": pred_cfg,
               "config_source": "prediction records" if pred_cfg is not None else "not recorded by the prediction run (pre-fix)",
               "pass2": {"A0": float(a0.mean()), "A1": float(a1.mean())},
               "A1_ci95": [float(np.quantile(a1[idx].mean(1), q)) for q in (0.025, 0.975)],
               "A1_minus_A0": float((a1 - a0).mean()), "A1_minus_A0_ci95": [float(np.quantile(diff, q)) for q in (0.025, 0.975)],
               "discordant": {"A1_only": int(((a1 == 1) & (a0 == 0)).sum()), "A0_only": int(((a0 == 1) & (a1 == 0)).sum())},
               "categories": {}}
        cats = {u: recs[u]["categories"] for u in self.uids}
        for key in ("same_size", "side_bin", "n_demos"):
            for val in sorted({str(c[key]) for c in cats.values()}):
                sel = np.array([str(cats[u][key]) == val for u in self.uids])
                if sel.sum() == 0:
                    continue
                b = rng.integers(sel.sum(), size=(n_boot, sel.sum()))
                out["categories"][f"{key}={val}"] = {"n": int(sel.sum()), "A0": float(a0[sel].mean()), "A1": float(a1[sel].mean()),
                                                     "A1_ci95": [float(np.quantile(a1[sel][b].mean(1), q)) for q in (0.025, 0.975)]}
        out["gate_pass"] = bool(out["pass2"]["A1"] >= FLOOR and out["A1_minus_A0_ci95"][0] > 0)
        out["per_task"] = {u: {"A0": int(x), "A1": int(y)} for u, x, y in zip(self.uids, a0, a1)}
        (self.out / f"gateb_report_{self.protocol}.json").write_text(json.dumps(out, indent=1))
        return out
