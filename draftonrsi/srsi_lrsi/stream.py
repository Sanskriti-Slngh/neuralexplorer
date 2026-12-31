"""Lifetime runner (design §6; S0 plan §3.3).

For each task, in preregistered order:
  1. load          LearnerTask from the source (the reserved demonstration was split off at ingestion, sources.open_stream)
  2. deploy        the provisional version if a probation is open, else the committed head
  3. observe       adapt on LearnerTask.demos; trajectories before and after; gradients            [learner side]
  4. solve         augmentation vote on the test inputs; submit (receipt only)                     [learner side]
  5. propose       head(obs, history) -> Delta theta, ledgered as a provisional child of the head  [learner side]
  6. evidence      role V: probation unit for an open provisional (V2), settled after k units
                   role E: head evaluation of the latest earlier proposal; J_dep head update at window 1, gate at window 2
  7. V1            for this task's own proposal: the buffer of PAST V tasks (never this task) -> provisional or reject
  8. buffer        role V tasks join the V1 buffer
  9. retention     every `retention_every` tasks, re-solve the first tasks: checkpoint receipts (P2)
 10. record

Learner-side code (steps 3-5) receives only the LearnerTask, the model, the head and the history. The vault and its
capabilities live only inside the Verifier and the HeadEvaluator; the Stream keeps no reference to the vault, only a plain copy
of the public role table. Verifier-derived information reaches the learner's inputs only as whitelisted discrete
`feedback.Feedback` events, encoded by `feedback.history_row`. `replay` (isolation test only) substitutes the verifier's decisions and the head-update parameters from an
earlier run. These are the two sanctioned channels from h(sigma) to later state; with them replayed, learner-side computation
must not change when h changes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from srsi_lrsi import fast_state as FS
from srsi_lrsi.feedback import Feedback, history_row
from srsi_lrsi.head import HIST_DIM, N_HIST, digest_inputs, flat_edit, observe
from srsi_lrsi.ledger import accept_binding, make_ledger
from srsi_lrsi.metatrain import surrogate_step
from srsi_lrsi.verifier import HeadEvaluator, Verifier

DEFAULTS = dict(K=16, batch=8, n_aug=8, buffer=4, k_prob=2, e_window=2, delta_r=0.02, head_lr=1e-3, retention_every=6,
                retention_tasks=2, swap_test=True, head_update=False, d_max=0.30)   # head_update: the J_dep parameter channel (stage S4 only)


def _h(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().contiguous().numpy()
        h.update(np.ascontiguousarray(a).tobytes()); h.update(str(getattr(a, "shape", "")).encode())
    return h.hexdigest()


def _att_digest(att):
    return _h(*[np.asarray(c) if c is not None else np.zeros(0) for cands in att for c in cands])


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, key):
        tm = self

        class _C:
            def __enter__(s):
                s.t0 = time.perf_counter()

            def __exit__(s, *a):
                tm.t[key] = tm.t.get(key, 0.0) + time.perf_counter() - s.t0
        return _C()


class Stream:
    def __init__(self, model, head, source, vault, uids, port, run_dir, cfg=None, device="cpu", replay=None, log=print):
        self.model, self.head, self.source, self.uids, self.port = model, head, source, list(uids), port
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.device, self.replay, self.log = device, replay, log
        self.dir = Path(run_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.ledger = make_ledger(model, self.dir / "ledger", d_max=self.cfg["d_max"])
        # the vault goes only to the evidence services; the Stream keeps a plain copy of the (public) role table
        self.verifier = Verifier(model, self.ledger, vault, vault.capability("V"), port, self.cfg, device)
        self.heval = HeadEvaluator(model, self.ledger, vault, vault.capability("E"), port, self.cfg, device)
        self.roles = vault.roles()
        self.opt = torch.optim.Adam(head.parameters(), lr=self.cfg["head_lr"])
        self.hist = torch.zeros(N_HIST, HIST_DIM, device=device)
        self.records, self.decisions, self.prob, self.timer = [], [], None, Timer()
        self.props = {}                                            # pos -> proposal stash (obs, vid) for J_dep and swap tests
        self.hstate = {"phase": "w1", "window": [], "w1": None, "psi_prev": None, "updates": []}
        self.edits = []                                            # flattened proposals (diversity)
        self.tasks = {}

    # ------------------------------------------------------------ helpers
    def deployed(self):
        return self.prob["vid"] if self.prob else self.ledger.head

    def _decide(self, key, computed):
        """Replay hook: the isolation test substitutes earlier decisions (a sanctioned channel from h)."""
        if self.replay is not None and key in self.replay.get("decisions", {}):
            return self.replay["decisions"][key]
        return computed

    def _push_hist(self, row):
        self.hist = torch.cat([self.hist[1:], torch.tensor([row], dtype=self.hist.dtype, device=self.device)], 0)

    # ------------------------------------------------------------ one task
    def step(self, pos):
        t_step = time.perf_counter()
        uid = self.uids[pos]
        with self.timer("load"):
            task = self.source.load(uid)
        self.tasks[uid] = task
        role = self.roles.get(uid)
        rec = {"pos": pos, "uid": uid, "role": role, "order": []}
        dep = self.deployed()
        with self.timer("ledger"):
            self.ledger.materialise(dep)
            rec.update(deployed_vid=dep, deployed_hash=self.ledger.weight_hash())

        # 3-4: learner side
        with self.timer("adaptation"):
            e_tau, alog, obs = observe(self.model, task, K=self.cfg["K"], seed=FS.seed_of("task", uid), device=self.device)
        with self.timer("reasoning"):
            att = FS.solve(self.model, e_tau, task.test_inputs, n_aug=self.cfg["n_aug"], seed=FS.seed_of("solve", uid), device=self.device)
            self.port.submit(uid, att)
        rec["order"].append("submitted")
        with self.timer("bookkeeping"):
            rec.update(adapt_loss=[alog["loss"][0], alog["loss"][-1]], e_digest=_h(e_tau), attempts_digest=_att_digest(att),
                       head_input_digest=digest_inputs(obs, self.hist))

        # 5: propose
        with self.timer("head"):
            self.head.set_weight_norms(self.model)
            with torch.no_grad():
                A, B, info = self.head(obs, self.hist)
        with self.timer("ledger"):
            vid = self.ledger.propose(A, B, step=pos, meta={"uid": uid, "pos": pos})
            self.ledger.materialise(dep)
        with self.timer("bookkeeping"):
            fe = flat_edit(A, B)
            self.edits.append(fe.cpu())
        rec["order"].append("proposed")
        rec.update(proposal_vid=vid, proposal_norm=float(fe.norm()), proposal_digest=_h(fe), cap_bound=sum(info["bound"]))
        self.props[pos] = {"obs": obs, "vid": vid, "uid": uid, "hist": self.hist.clone()}

        # 6: evidence from this task for earlier decisions
        with self.timer("verification"):
            if role == "V" and self.prob is not None:
                u = self.verifier.v2(task, self.prob["vid"], self.prob["uid"], self.prob["tag"])
                self.prob["units"].append(u)
                rec["v2_unit"] = u
                if len(self.prob["units"]) >= self.cfg["k_prob"]:
                    gains = [x["gain"] for x in self.prob["units"]]
                    lost = sum(x["exact_base"] and not x["exact_cand"] for x in self.prob["units"])
                    keep = self._decide(f"settle:{self.prob['tag']}", bool(np.mean(gains) >= 0 and lost == 0))
                    pv = self.prob["vid"]
                    if keep:
                        self.ledger.commit(pv, accept_binding(self.ledger, pv), step=pos)
                    else:
                        self.ledger.reject(pv, "V2 probation failed", step=pos)
                        self.ledger.materialise(self.ledger.head)
                    d = {"pos": pos, "kind": "settle", "vid": pv, "proposer": self.prob["uid"], "commit": keep,
                         "mean_gain": float(np.mean(gains)), "units": [x["uid"] for x in self.prob["units"]]}
                    self.decisions.append(d); rec["settle"] = d
                    self.prob = None
        with self.timer("head_eval"):
            if role == "E":
                prev = [p for p in sorted(self.props) if p < pos]
                if prev:
                    pp = prev[-1]
                    u = self.heval.evaluate(task, self.props[pp]["vid"], f"p{pp}")
                    self.hstate["window"].append((pp, task.uid, u["gain"]))
                    rec["e_unit"] = u
                    if len(self.hstate["window"]) >= self.cfg["e_window"]:
                        rec["head_window"] = self._close_head_window(pos)
                self.ledger.materialise(self.deployed())

        # 7: V1 for this task's own proposal
        with self.timer("verification"):
            if self.prob is None:
                tag = f"p{pos}"
                d = self.verifier.v1(vid, uid, tag)
                dec = self._decide(f"v1:{tag}", d["decision"])
                if dec == "provisional" and self.ledger.versions[vid]["status"] == "provisional":
                    self.prob = {"vid": vid, "uid": uid, "tag": tag, "units": [], "opened": pos}
                else:
                    if self.ledger.versions[vid]["status"] == "provisional":
                        self.ledger.reject(vid, d.get("reason") or "V1", step=pos)
                d["decision"] = dec
                self.decisions.append({"pos": pos, "kind": "v1", "vid": vid, **{k: v for k, v in d.items() if k != "units"},
                                       "units": [x["uid"] for x in d["units"]]})
                rec["v1"] = {k: v for k, v in d.items() if k != "units"}
                rec["v1_units"] = d["units"]
                if self.cfg["swap_test"] and d["units"] and pos - 1 in self.props:
                    rec["swap"] = self._swap_test(pos, obs, d["units"])
            else:
                if self.ledger.versions[vid]["status"] == "provisional":
                    self.ledger.reject(vid, "probation busy", step=pos)
                rec["v1"] = {"decision": "reject", "reason": "probation busy"}
            self.ledger.materialise(self.deployed())

        # 8-10
        t_book = time.perf_counter()
        if role == "V":
            self.verifier.add(task)
        # history: whitelisted discrete feedback only (srsi_lrsi.feedback); never gains, losses or other scores
        v1 = rec["v1"]
        v1_event = ("v1:busy" if v1.get("reason") == "probation busy" else
                    "v1:no_evidence" if v1.get("reason") == "no V evidence yet" else
                    "v1:provisional" if v1["decision"] == "provisional" else "v1:reject")
        events = [Feedback(pos, v1_event)] + ([Feedback(pos, "settle:commit" if rec["settle"]["commit"] else "settle:revert")] if "settle" in rec else [])
        rec["feedback"] = [e.event for e in events]
        self._push_hist(history_row(float(rec["proposal_norm"]), events, pos, len(self.uids)))
        self.timer.t["bookkeeping"] = self.timer.t.get("bookkeeping", 0.0) + time.perf_counter() - t_book
        if (pos + 1) % self.cfg["retention_every"] == 0:
            with self.timer("retention"):
                rec["retention"] = self._retention(pos)
        rec["ledger_head"] = self.ledger.head
        self.records.append(rec)
        self.timer.t["step_total"] = self.timer.t.get("step_total", 0.0) + time.perf_counter() - t_step
        rec["timing"] = dict(self.timer.t)
        return rec

    def _swap_test(self, pos, obs, units):
        """Support dependence: the proposal from the PREVIOUS task's inputs, scored on the same V1 buffer (base scores reused)."""
        with torch.no_grad():
            A2, B2, _ = self.head(self.props[pos - 1]["obs"], self.props[pos - 1]["hist"])
        v2 = self.ledger.propose(A2, B2, step=pos, meta={"swap_of": pos - 1, "at": pos})
        out = []
        for u in units:
            t = self.tasks[u["uid"]]
            l2, e2 = self.verifier.score(t, v2, f"swap:p{pos}")
            out.append({"uid": u["uid"], "gain_own": u["gain"], "gain_mismatched": u["loss_base"] - l2})
        if self.ledger.versions[v2]["status"] == "provisional":
            self.ledger.reject(v2, "swap-test control", step=pos)
        own = self.edits[-1]; mis = flat_edit(A2, B2).cpu()
        cos = float((own @ mis) / (own.norm() * mis.norm() + 1e-30))
        return {"units": out, "cos_own_mismatched": cos}

    def _close_head_window(self, pos):
        """Head evaluation on role-E evidence only. Window 1 -> one J_dep update; window 2 -> keep or revert it."""
        w = self.hstate["window"]; self.hstate["window"] = []
        mean = float(np.mean([g for _, _, g in w]))
        out = {"pos": pos, "units": [(p, u) for p, u, _ in w], "mean_gain": mean, "phase": self.hstate["phase"]}
        if self.hstate["phase"] == "w1":
            self.hstate["w1"] = mean
            if self.cfg["head_update"]:
                self.hstate["psi_prev"] = copy.deepcopy(self.head.state_dict())
                if self.replay is not None:
                    self.head.load_state_dict(self.replay["head_updates"][str(pos)])
                    out["update"] = "replayed"
                else:
                    stats = []
                    for p, u, _ in w:
                        cot = self.heval.cotangent(self.tasks[u], self.props[p]["vid"])
                        sv, gn = surrogate_step(self.head, self.opt, self.props[p]["obs"], self.props[p]["hist"], cot)
                        stats.append({"surrogate": sv, "grad_norm": gn})
                    out["update"] = stats
                self.hstate["updates"].append({str(pos): copy.deepcopy(self.head.state_dict())})
                self.hstate["phase"] = "w2"
            else:
                self.hstate["phase"] = "done"
        elif self.hstate["phase"] == "w2":
            keep = self._decide(f"head:{pos}", bool(mean >= self.hstate["w1"]))
            if not keep:
                self.head.load_state_dict(self.hstate["psi_prev"])
            out.update(keep_update=keep, w1=self.hstate["w1"])
            self.hstate["phase"] = "done"
        self.decisions.append({"kind": "head_window", **{k: v for k, v in out.items() if k != "update"}})
        return out

    def _retention(self, pos):
        """P2: re-solve the first tasks with the current deployed weights and a fresh fast state; checkpoint receipts only."""
        out = []
        for u in self.uids[: self.cfg["retention_tasks"]]:
            t = self.tasks[u]
            e, _ = FS.adapt(self.model, t.demos, K=self.cfg["K"], batch=self.cfg["batch"], seed=FS.seed_of("task", u), device=self.device)
            att = FS.solve(self.model, e, t.test_inputs, n_aug=self.cfg["n_aug"], seed=FS.seed_of("solve", u), device=self.device)
            self.port.checkpoint(f"P2|pos{pos}", u, att)
            out.append(u)
        return out

    # ------------------------------------------------------------ run, save, resume
    def run(self, start=0, stop=None, save_every=True):
        for pos in range(start, stop if stop is not None else len(self.uids)):
            r = self.step(pos)
            self.log(f"[{pos:2d} {r['role']} {r['uid']}] deployed {r['deployed_vid'][:9]} adapt {r['adapt_loss'][0]:.3f}->{r['adapt_loss'][1]:.3f} "
                     f"proposal {r['proposal_norm']:.2e} V1 {r['v1']['decision']}"
                     + (f" settle {'commit' if r['settle']['commit'] else 'revert'}" if 'settle' in r else "")
                     + (f" head-window {r['head_window']['phase']}" if 'head_window' in r else ""))
            if save_every:
                self.save(pos)
        return self.records

    def save(self, pos):
        self.ledger.save()
        torch.save({"pos": pos, "prob": self.prob, "hstate": self.hstate, "head": self.head.state_dict(), "opt": self.opt.state_dict(),
                    "hist": self.hist, "records": self.records, "decisions": self.decisions, "props": self.props,
                    "buffer": [t.uid for t in self.verifier.buffer], "edits": self.edits, "timer": self.timer.t}, self.dir / "state.pt")

    def resume(self):
        """Reload the state saved after task `pos`; returns the next position."""
        st = torch.load(self.dir / "state.pt", weights_only=False)
        from srsi_lrsi.ledger import LedgerStore, Space
        self.ledger.materialise("S0")
        self.ledger = LedgerStore.load(self.model, Space(self.model), self.dir / "ledger")
        for s in (self.verifier, self.heval):
            s.ledger = self.ledger
        for u in self.uids[: st["pos"] + 1]:
            self.tasks[u] = self.source.load(u)
        self.verifier.buffer = [self.tasks[u] for u in st["buffer"]]
        self.prob, self.hstate, self.hist = st["prob"], st["hstate"], st["hist"]
        self.head.load_state_dict(st["head"]); self.opt.load_state_dict(st["opt"])
        self.records, self.decisions, self.props, self.edits = st["records"], st["decisions"], st["props"], st["edits"]
        self.timer.t = st["timer"]
        self.ledger.materialise(self.deployed())
        return st["pos"] + 1

    def replay_log(self):
        """Decisions and head-update parameters of this run, for the isolation test's second run."""
        dec = {}
        for d in self.decisions:
            if d["kind"] == "v1":
                dec[f"v1:p{d['pos']}"] = d["decision"]
            elif d["kind"] == "settle":
                dec[f"settle:p{[r for r in self.records if r.get('proposal_vid') == d['vid']][0]['pos']}"] = d["commit"]
            elif d["kind"] == "head_window" and "keep_update" in d:
                dec[f"head:{d['pos']}"] = d["keep_update"]
        ups = {}
        for u in self.hstate["updates"]:
            ups.update(u)
        return {"decisions": dec, "head_updates": ups}
