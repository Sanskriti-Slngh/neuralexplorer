"""Isolation audit on the first ARC-AGI-1 development stream (required before S1).

- Stream: the first 6 development tasks in sorted id order, roles V V E V V E.
- Model: a tiny untrained TRM-lite on 31x31 grids, CPU.
- No training, no claims, no confirmation access.

Writes runs_lrsi/s0/arcagi1_dev_audit.json and charges the S0 Mac ledger.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import audit as AU  # noqa: E402
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import evaluator as EV  # noqa: E402
from srsi_lrsi.head import ImprovementHead  # noqa: E402
from srsi_lrsi.ingest_arcagi1 import DATA, verify  # noqa: E402
from srsi_lrsi.sources import TaskSource, open_stream_arcagi1  # noqa: E402
from srsi_lrsi.stream import Stream  # noqa: E402
from srsi_lrsi.trm_lite import TRMConfig, TRMLite  # noqa: E402

ROLES = ["V", "V", "E", "V", "V", "E"]


def build(run_dir):
    verify()                                                            # stores match the recorded split
    uids = sorted(TaskSource.arcagi1("dev").uids())[:6]
    roles = dict(zip(uids, ROLES))
    src, vault = open_stream_arcagi1("dev", roles)
    model = TRMLite(TRMConfig(side=31, d=32, heads=2, n_sup=2, H_cycles=1, L_cycles=1), seed=0)
    head = ImprovementHead(model, d_h=16, rank=2, seed=0)
    with torch.no_grad():
        head.s_B.fill_(1.0)                                             # audit only: non-zero proposals without training
    port, ctl = EV.start([("arcagi1", DATA / "privileged" / "dev.jsonl.gz")])
    cfg = dict(K=2, batch=4, n_aug=2, buffer=2, k_prob=2, e_window=1, retention_every=3, retention_tasks=1, head_update=True)
    S = Stream(model, head, src, vault, uids, port, run_dir, cfg=cfg, log=lambda *_: None)
    return S, vault, ctl, uids


def main():
    budget.check(300)
    t0 = time.time()
    torch.set_num_threads(2)
    d = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0" / "arcagi1_dev_audit"
    shutil.rmtree(d, ignore_errors=True)
    S, vault, ctl, uids = build(d)
    opened = AU.run_audited(S)
    ctl.close(); rep = ctl.report(); ctl.shutdown()
    res = AU.audit(S, vault, opened, AU.raw_counts_arcagi1("dev", set(uids), DATA))
    res.update(uids=uids, roles=ROLES, submitted=sorted(rep["primary"]), wall_s=round(time.time() - t0, 1),
               sealed_access_log_exists=(DATA / "sealed_access.log").exists(), note="tiny untrained model; audit only, no claims")
    (d.parent / "arcagi1_dev_audit.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(d, ignore_errors=True)
    budget.charge("arcagi1_dev_audit", time.time() - t0)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
