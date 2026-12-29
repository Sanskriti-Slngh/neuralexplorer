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


class CPUBudget:
    """Aggregate CPU-time watchdog (Task 3). Records this process's user+system CPU (self and
    children) in a shared ledger; RLIMIT_CPU is set to the remaining budget, so the kernel stops
    the process (SIGXCPU) if the aggregate would be exceeded."""

    def __init__(self, ledger, cap_s, name):
        self.path, self.cap, self.name = Path(ledger), float(cap_s), name

    def _cpu(self):
        import resource
        s = resource.getrusage(resource.RUSAGE_SELF); c = resource.getrusage(resource.RUSAGE_CHILDREN)
        return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime

    def _load(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {"cap_s": self.cap, "runs": []}

    def _record(self, status):
        L = self._load()
        L["runs"][self.idx].update({"cpu_s": round(self._cpu() - self.c0, 2), "status": status})
        L["used_s"] = round(sum(r["cpu_s"] for r in L["runs"]), 2)
        tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(L, indent=1)); os.replace(tmp, self.path)

    def heartbeat(self):
        self._record("running")

    def __enter__(self):
        import resource
        L = self._load()
        used = sum(r["cpu_s"] for r in L["runs"])
        rem = self.cap - used
        if rem <= 1:
            raise BudgetExhausted(f"CPU budget exhausted ({used:.0f}/{self.cap:.0f} s)")
        self.c0 = self._cpu()
        L["runs"].append({"name": self.name, "cpu_s": 0.0, "status": "running", "pid": os.getpid()})
        self.idx = len(L["runs"]) - 1
        tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(L, indent=1)); os.replace(tmp, self.path)
        soft = int(self.c0 + rem) + 1
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))

        def xcpu(*_):
            self._record("killed_by_cpu_watchdog"); os._exit(4)
        signal.signal(signal.SIGXCPU, xcpu)
        return self

    def __exit__(self, et, ev, tb):
        self._record("ok" if et is None else f"error: {et.__name__}")
        return False
