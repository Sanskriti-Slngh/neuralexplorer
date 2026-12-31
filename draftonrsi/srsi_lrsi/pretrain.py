"""S1b base pretraining: TRM recipe on the D1-permitted training data (reports/LOOPED_RSI_S1_PLAN.md §3).

Data (training partitions only; reads their targets, which is permitted for pretraining):
- ARC-AGI-1 `training` (400 tasks): every demonstration pair plus every test pair;
- ARC-Mini v3 `base` (23 families): its 3 demonstrations plus the query pair.
Each (task, augmentation) gets its own prefix id (TRM puzzle id). Augmentations are D8 x colour permutation (colour 0 fixed), with
the identity first. TRM's random translation is not used (a stated deviation). Batches mix the two sources with probability
`p_arcagi1`.

Guard: no ARC-AGI-1 evaluation id (development or confirmation, from the committed split's id lists) may appear; the pipeline
refuses otherwise.

Optimisation (TRM cfg_pretrain + arch/trm):
- AdamW on the model (lr 1e-4 after a linear warm-up of 2,000 steps, then constant; betas 0.9/0.95; weight decay 0.1);
- the prefix table by sparse sign-SGD (lr 1e-2, decoupled weight decay 0.1), updating only the rows of the current slots;
- EMA 0.999 of the model;
- deep-supervision carry across steps (srsi_lrsi.act).

Checkpoints hold the model, EMA, optimiser, table, slots (carry), the sampler and RNG states, step and log, so resume is exact.
Export: EMA weights, with phi0 set to phi0 + the mean ARC-AGI-1-training prefix row (the start state for new tasks).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from srsi_lrsi.act import act_step, init_slots, refill, Slots
from srsi_lrsi.fast_state import apply_aug, augmentations, seed_of
from srsi_lrsi.sources import ARCAGI1_ROOT, ARCMINI_ROOT
from srsi_lrsi.trm_lite import TRMConfig, TRMLite, encode_grid

SPLIT = Path(__file__).resolve().parents[1] / "data" / "reference" / "arcagi1_eval_split.json"


class LeakError(RuntimeError):
    pass


def _read_jsonl(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


class PretrainData:
    """All pretraining examples, as (pid, x, y) int8 grids; pids are (task, augmentation)."""

    def __init__(self, arcagi1_root=ARCAGI1_ROOT, arcmini_root=ARCMINI_ROOT, split=SPLIT, aug_arcagi1=100, aug_arcmini=8,
                 max_arcmini=None, seed=20261231):
        split_ids = json.loads(Path(split).read_text())
        forbidden = set(split_ids["dev"]) | set(split_ids["confirm"])
        self.manifest = {"arcagi1_training": [], "arcmini_base": [], "aug_arcagi1": aug_arcagi1, "aug_arcmini": aug_arcmini,
                         "files": {}}
        self.examples = {"arcagi1": [], "arcmini": []}
        self.pid_source = []
        A, Pr = Path(arcagi1_root), Path(arcmini_root)
        vis = A / "visible" / "training.jsonl.gz"; priv = A / "privileged" / "training.jsonl.gz"
        outs = {r["uid"]: r["test_outputs"] for r in _read_jsonl(priv)}
        for r in _read_jsonl(vis):
            uid = r["uid"]
            if uid in forbidden:
                raise LeakError(f"ARC-AGI-1 evaluation task {uid} in the training store")
            pairs = [(np.asarray(a, np.int8), np.asarray(b, np.int8)) for a, b in r["demos"]]
            pairs += [(np.asarray(x, np.int8), np.asarray(y, np.int8)) for x, y in zip(r["test_inputs"], outs[uid])]
            self._add("arcagi1", uid, pairs, aug_arcagi1)
            self.manifest["arcagi1_training"].append(uid)
        mvis = _read_jsonl(Pr / "visible" / "base.jsonl.gz")
        mtg = {r["uid"]: r["target"] for r in _read_jsonl(Pr / "privileged" / "base.jsonl.gz")}
        if max_arcmini is not None:
            mvis = [mvis[i] for i in np.random.default_rng(seed).permutation(len(mvis))[:max_arcmini]]
        for r in mvis:
            pairs = [(np.asarray(a, np.int8), np.asarray(b, np.int8)) for a, b in r["demos"]]
            pairs.append((np.asarray(r["query"], np.int8), np.asarray(mtg[r["uid"]], np.int8)))
            self._add("arcmini", r["uid"], pairs, aug_arcmini)
            self.manifest["arcmini_base"].append(r["uid"])
        for p in (vis, priv, Pr / "visible" / "base.jsonl.gz", Pr / "privileged" / "base.jsonl.gz"):
            self.manifest["files"][str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        self.n_pids = len(self.pid_source)
        self.manifest["n_pids"] = self.n_pids
        self.manifest["n_examples"] = {k: len(v) for k, v in self.examples.items()}
        self.manifest["sha256"] = hashlib.sha256(json.dumps({k: v for k, v in self.manifest.items() if k != "files"}, sort_keys=True).encode()).hexdigest()

    def _add(self, src, uid, pairs, n_aug):
        for a in augmentations(n_aug, seed_of("pretrain", src, uid)):
            pid = len(self.pid_source)
            self.pid_source.append(src)
            for x, y in pairs:
                self.examples[src].append((pid, apply_aug(x, a), apply_aug(y, a)))


class Sampler:
    """Mixture sampler with a serialisable state."""

    def __init__(self, data, side, p_arcagi1=0.5, seed=0):
        self.data, self.side, self.p = data, side, p_arcagi1
        self.rng = np.random.default_rng(seed)

    def __call__(self, n):
        xs, ys, ps = [], [], []
        for _ in range(n):
            src = "arcagi1" if (self.rng.random() < self.p or not self.data.examples["arcmini"]) and self.data.examples["arcagi1"] else "arcmini"
            pid, x, y = self.data.examples[src][self.rng.integers(len(self.data.examples[src]))]
            xs.append(encode_grid(x, self.side)); ys.append(encode_grid(y, self.side)); ps.append(pid)
        return torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys)), torch.tensor(ps)

    def state(self):
        return self.rng.bit_generator.state

    def set_state(self, st):
        self.rng.bit_generator.state = st


class SignSGDTable:
    """TRM's sparse puzzle-embedding table. As in TRM (puzzle_emb_ndim = hidden_size, puzzle_emb_len = 16), each id has ONE
    d-dimensional vector, placed at prefix position 0 with zeros elsewhere. Rows are updated by sign-SGD with decoupled
    weight decay, only where used; zero-initialised (TRM init_std = 0)."""

    def __init__(self, n, emb_len, d, device, lr=1e-2, wd=0.1):
        self.W = torch.zeros(n, d, device=device)
        self.emb_len, self.d, self.lr, self.wd = emb_len, d, lr, wd

    def gather(self, pid):
        rows = self.W[pid].clone().requires_grad_(True)
        pad = torch.zeros(len(pid), self.emb_len - 1, self.d, device=rows.device, dtype=rows.dtype)
        return rows, torch.cat([rows[:, None, :], pad], 1)

    @torch.no_grad()
    def step(self, pid, rows):
        if rows.grad is None:
            return
        ids, inv = pid.unique(return_inverse=True)
        g = torch.zeros(len(ids), rows.shape[1], device=rows.device).scatter_add_(0, inv[:, None].expand(-1, rows.shape[1]), rows.grad)
        p = self.W[ids]
        p.mul_(1.0 - self.lr * self.wd).add_(torch.sign(g), alpha=-self.lr)
        self.W[ids] = p


def lr_at(step, base=1e-4, warmup=2000):
    return base * min(1.0, (step + 1) / warmup)


class Trainer:
    def __init__(self, cfg: TRMConfig, data: PretrainData, out, device="cpu", batch=64, n_max=16, bf16=False, seed=0,
                 lr=1e-4, warmup=2000, ema=0.999, p_arcagi1=0.5, explore=0.1):
        self.cfg, self.data, self.out, self.device = cfg, data, Path(out), device
        self.out.mkdir(parents=True, exist_ok=True)
        self.batch, self.n_max, self.bf16, self.lr, self.warmup, self.ema_rate, self.explore = batch, n_max, bf16, lr, warmup, ema, explore
        torch.manual_seed(seed)
        self.model = TRMLite(cfg, seed=seed).to(device)
        self.ema = {k: v.detach().clone().float() for k, v in self.model.state_dict().items()}
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
        self.table = SignSGDTable(data.n_pids, cfg.emb_len, cfg.d, device)
        self.sampler = Sampler(data, cfg.side, p_arcagi1, seed)
        self.slots = init_slots(self.model, batch, device)
        self.gen = torch.Generator().manual_seed(seed + 1)
        self.step, self.log, self.t_data, self.t_compute = 0, [], 0.0, 0.0

    def train_step(self):
        t0 = time.perf_counter()
        refill(self.model, self.slots, self.sampler)
        t1 = time.perf_counter()
        rows, emb = self.table.gather(self.slots.pid)
        prefix = self.model.phi0.value[None] + emb
        for gr in self.opt.param_groups:
            gr["lr"] = lr_at(self.step, self.lr, self.warmup)
        loss, m = act_step(self.model, self.slots, prefix, self.n_max, train=True, explore=self.explore, gen=self.gen, bf16=self.bf16)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.table.step(self.slots.pid, rows)
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                if v.dtype.is_floating_point:
                    self.ema[k].mul_(self.ema_rate).add_(v.float(), alpha=1 - self.ema_rate)
                else:
                    self.ema[k].copy_(v)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        self.t_data += t1 - t0; self.t_compute += t2 - t1
        self.step += 1
        m.update(step=self.step, loss=float(loss.detach()), lr=lr_at(self.step - 1, self.lr, self.warmup))
        return m

    # ------------------------------------------------------------ checkpoints
    def state(self):
        rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        return {"step": self.step, "model": self.model.state_dict(), "ema": self.ema, "opt": self.opt.state_dict(),
                "table": self.table.W.detach().cpu(), "slots": self.slots.state_dict(), "sampler": self.sampler.state(),
                "gen": self.gen.get_state(), "torch_rng": torch.get_rng_state(), "cuda_rng": rng_cuda, "log": self.log,
                "cfg": self.cfg.__dict__, "data_sha256": self.data.manifest["sha256"], "t_data": self.t_data, "t_compute": self.t_compute}

    def save(self, name="last.pt"):
        tmp = self.out / (name + ".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, self.out / name)

    def load(self, path):
        st = torch.load(path, weights_only=False, map_location=self.device)
        if st["data_sha256"] != self.data.manifest["sha256"]:
            raise RuntimeError("checkpoint was trained on a different data manifest")
        self.step = st["step"]; self.model.load_state_dict(st["model"]); self.ema = st["ema"]
        self.opt.load_state_dict(st["opt"]); self.table.W = st["table"].to(self.device)
        self.slots = Slots.from_state(st["slots"], self.device); self.sampler.set_state(st["sampler"])
        self.gen.set_state(st["gen"]); torch.set_rng_state(st["torch_rng"])
        if st["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        self.log, self.t_data, self.t_compute = st["log"], st["t_data"], st["t_compute"]

    def export(self, path):
        """EMA weights for evaluation; phi0 := phi0 + mean prefix row over ARC-AGI-1-training pids."""
        sd = {k: v.clone() for k, v in self.ema.items()}
        arc = [i for i, s in enumerate(self.data.pid_source) if s == "arcagi1"]
        sd["phi0.base.weight"] = sd["phi0.base.weight"].cpu().clone()
        if arc:
            sd["phi0.base.weight"][0] += self.table.W[arc].mean(0).cpu()
        torch.save({"cfg": self.cfg.__dict__, "state": {k: v.cpu() for k, v in sd.items()}, "step": self.step,
                    "data_sha256": self.data.manifest["sha256"]}, path)

    def run(self, steps, seconds=None, ckpt_every=2000, log_every=100, budget_charge=None, log=print):
        t0 = time.time()
        while self.step < steps:
            m = self.train_step()
            if self.step % log_every == 0:
                self.log.append(m); log(json.dumps(m))
            if self.step % ckpt_every == 0:
                self.save()
            if seconds is not None and time.time() - t0 > seconds:
                log(f"time cap reached at step {self.step}"); break
        self.save()
        return time.time() - t0


def load_base(path, device="cpu"):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    m = TRMLite(TRMConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    return m.to(device), ck
