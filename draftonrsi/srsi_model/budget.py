"""One aggregate wall-clock watchdog across all GPU runs (Task 2B).

Every GPU process opens a GPUBudget on the same ledger file. Its alarm is set to the
budget remaining after all earlier runs; heartbeat() updates the run's entry, so even a
hard-killed run is counted up to its last heartbeat. On expiry the run is recorded and the
process exits with code 3.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path


class BudgetExhausted(RuntimeError):
    pass


class GPUBudget:
    def __init__(self, ledger, cap_s, name):
        self.path, self.cap, self.name = Path(ledger), float(cap_s), name
        self.t0 = None

    def _load(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {"cap_s": self.cap, "runs": []}

    def _save(self, L):
        tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(L, indent=1)); os.replace(tmp, self.path)

    def used(self, L=None):
        L = L or self._load()
        return sum(r["wall_s"] for r in L["runs"])

    def remaining(self):
        base = self.cap - self.used_before
        return base - (time.time() - self.t0)

    def _record(self, status):
        L = self._load()
        L["runs"][self.idx].update({"wall_s": round(time.time() - self.t0, 2), "status": status})
        L["used_s"] = round(self.used(L), 2)
        self._save(L)

    def heartbeat(self):
        self._record("running")

    def __enter__(self):
        L = self._load()
        if L.get("cap_s") != self.cap:
            raise ValueError("ledger cap mismatch")
        self.used_before = self.used(L)
        rem = self.cap - self.used_before
        if rem <= 1:
            raise BudgetExhausted(f"GPU budget exhausted ({self.used_before:.0f}/{self.cap:.0f} s)")
        self.t0 = time.time()
        L["runs"].append({"name": self.name, "start": self.t0, "wall_s": 0.0, "status": "running", "pid": os.getpid()})
        self.idx = len(L["runs"]) - 1
        self._save(L)

        def expire(*_):
            self._record("killed_by_aggregate_watchdog")
            os._exit(3)
        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, rem)
        return self

    def __exit__(self, et, ev, tb):
        signal.setitimer(signal.ITIMER_REAL, 0)
        self._record("ok" if et is None else f"error: {et.__name__}")
        return False
