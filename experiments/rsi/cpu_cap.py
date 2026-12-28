"""Hard CPU budget for Phase 13 preparation and profiling (user cap: 2 CPU-hours in total).

  cpu_cap.py LABEL -- CMD ...     run CMD under the remaining budget (serial: holds the lock); refuse if none is left
  cpu_cap.py LABEL --reserve S -- CMD ...   parallel: reserve S CPU-s (refused if used + reserved + S > cap), run with limit S
  cpu_cap.py status               print the ledger

Enforcement: runs are serialised with an exclusive lock on the ledger, so no two capped runs overlap. Each run gets
RLIMIT_CPU = remaining seconds (the kernel kills it with SIGXCPU/SIGKILL at the limit; the limit counts all threads of the
process). The CPU actually used (user + system of the child and its descendants, from wait4) is added to the ledger after the
run, also when the run fails or is killed. Ledger: results/rsi/p13/cpu_ledger.json, or CPU_CAP_LEDGER (a new ledger takes its cap from CPU_CAP_S).
"""
import fcntl
import json
import os
import resource
import subprocess
import sys
import time

CAP_S = int(os.environ.get("CPU_CAP_S", os.environ.get("CPU_CAP_TEST_S", 2 * 3600)))   # cap used only when a ledger is created
LEDGER = (os.environ.get("CPU_CAP_LEDGER") or os.environ.get("CPU_CAP_TEST_LEDGER")
          or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p13/cpu_ledger.json"))
# Stage ledgers: Phase 13 prep = cpu_ledger.json (2 CPU-h); M0 + I1 = cpu_ledger_m0i1.json (2 CPU-h, approved 2026-12-27)


def load():
    if os.path.exists(LEDGER):
        return json.load(open(LEDGER))
    return {"cap_s": CAP_S, "used_s": 0.0, "runs": []}


def main():
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    if sys.argv[1:2] == ["status"]:
        d = load()
        print(f"used {d['used_s']:.0f} of {d['cap_s']} CPU-s ({d['used_s'] / 3600:.3f} of {d['cap_s'] / 3600:.2f} CPU-h); {len(d['runs'])} runs")
        for r in d["runs"]:
            print(f"  {r['t']} {r['label']}: {r['cpu_s']:.0f} s rc {r['rc']}")
        return
    args = sys.argv[1:]
    label, reserve = args[0], None
    if len(args) > 2 and args[1] == "--reserve":                          # parallel mode: reserve a fixed limit for this run
        reserve, args = int(args[2]), [label] + args[3:]
    sep, cmd = args[1], args[2:]
    assert sep == "--" and cmd, __doc__
    lockf = open(LEDGER + ".lock", "w")
    fcntl.flock(lockf, fcntl.LOCK_EX)
    d = load()
    d.setdefault("reserved", {})
    free = int(d["cap_s"] - d["used_s"] - sum(d["reserved"].values()))
    if reserve is None:
        limit = free                                                     # serial mode: the lock is held for the whole run
    else:
        if reserve > free:
            print(f"CPU CAP: {label} needs {reserve} s, only {free} s free (used {d['used_s']:.0f}, reserved "
                  f"{sum(d['reserved'].values())}); refusing", file=sys.stderr)
            sys.exit(3)
        limit = reserve
        key = f"{label}#{os.getpid()}"
        d["reserved"][key] = reserve
        json.dump(d, open(LEDGER, "w"), indent=1)
        fcntl.flock(lockf, fcntl.LOCK_UN)                                # other reserved runs may start in parallel
    if limit <= 5:
        print(f"CPU CAP REACHED: used {d['used_s']:.0f} of {d['cap_s']} s; refusing {label}", file=sys.stderr)
        sys.exit(3)

    def lim():
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit + 5))

    p = subprocess.Popen(cmd, preexec_fn=lim)
    _, status, ru = os.wait4(p.pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    used = ru.ru_utime + ru.ru_stime
    if reserve is not None:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        d = load()
        d["reserved"].pop(key, None)
    d["used_s"] += used
    d["runs"].append(dict(t=time.strftime("%Y-%m-%d %H:%M"), label=label, cpu_s=round(used, 1), rc=rc, limit_s=limit))
    json.dump(d, open(LEDGER, "w"), indent=1)
    print(f"[cpu_cap] {label}: {used:.0f} CPU-s (rc {rc}); total {d['used_s']:.0f} of {d['cap_s']} s", file=sys.stderr)
    sys.exit(rc)


if __name__ == "__main__":
    main()
