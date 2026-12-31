"""Append-only GPU ledger with a hard cap, plus crash-safe jsonl results."""
import json
import os
import subprocess
import time


class OverBudget(RuntimeError):
    pass


class Ledger:
    def __init__(self, path, cap_s):
        self.path, self.cap = path, cap_s

    def spent(self):
        if not os.path.exists(self.path):
            return 0.0
        return sum(json.loads(l)["s"] for l in open(self.path))

    def check(self, need=0.0):
        s = self.spent()
        if s + need > self.cap:
            raise OverBudget(f"spent {s:.0f}s + {need:.0f}s > cap {self.cap}s")
        import sys
        if sys.platform == "darwin" and "AC Power" not in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout:
            raise RuntimeError("not on AC power")          # laptops only; a rented Linux GPU has no battery

    def charge(self, stage, seconds):
        append(self.path, {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "s": round(seconds, 1)})


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []
