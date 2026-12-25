"""Runs a list of commands with a limit on heat.

Usage: .venv/bin/python p2_run.py JOBLIST MAX_JOBS
Each line is "OUTPUT_THAT_MARKS_IT_DONE | script.py args". Finished lines are skipped.
Every 30 seconds the number of allowed jobs is set again. Extra jobs of ours are paused (SIGSTOP) and continued
later. Programs that are not ours are only looked at, never touched.
"""
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RSI_OUT") or os.path.normpath(os.path.join(HERE, "../../results/rsi/p2"))  # Phase 3 sets RSI_OUT
CHECK = 30


def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout


def allowed(most, mine):
    """(number of jobs, reason)"""
    cap = f"{OUT}/max_jobs"  # the user's own limit: a file holding a number; delete it to lift the limit
    if os.path.exists(cap):
        most = min(most, int(open(cap).read().strip() or most))
    therm = sh("pmset", "-g", "therm")
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
    if (m and int(m[1]) < 100) or re.search(r"(Thermal|Performance) Warning Level\s*[=:]\s*[1-9]", therm, re.I):
        return 1, "heat limit"
    batt = sh("pmset", "-g", "batt")
    p = re.search(r"(\d+)%", batt)
    if "Battery Power" in batt and p:
        return (0, "battery low") if int(p[1]) < 20 else (min(most, 2), "on battery")
    others, python = 0.0, []
    shared = os.environ.get("RSI_SHARED") == "1"   # opt-in: this project's own other queues are not "another experiment"
    for line in sh("ps", "-Ao", "pid=,ppid=,pcpu=,rss=,args=").splitlines():
        pid, ppid, cpu, rss, comm = line.split(None, 4)
        if int(pid) in mine or int(ppid) in mine or int(pid) == os.getpid():
            continue
        if shared and (HERE in comm or re.search(r"(^|\s|/)(p\d+\w*|test_p\d+\w*)\.py(\s|$)", comm)):
            continue
        others += float(cpu)
        if "python" in comm.lower() and (float(cpu) > 30 or int(rss) > 1_500_000):
            python.append(pid)
    f = re.search(r"free percentage:\s*(\d+)", sh("memory_pressure"))
    if f and int(f[1]) < 12:
        return min(most, 2), "memory is short"
    if others > 400:
        return min(most, 2), f"other programs use {others / 100:.1f} cores"
    if python:
        return min(most, 3), f"another experiment is running (pid {python[0]})"
    if others > 200:
        return min(most, 3), f"other programs use {others / 100:.1f} cores"
    return most, "clear"


def main():
    jobs = [[p.strip() for p in l.split("|")] for l in open(sys.argv[1]) if l.strip() and l[0] != "#"]
    most, queue = int(sys.argv[2]), []
    for mark, cmd, *rest in jobs:  # optional third field "after=a,b": start only once those outputs exist
        after = rest[0].removeprefix("after=").split(",") if rest else []
        print("have", mark, flush=True) if os.path.exists(f"{OUT}/{mark}") else queue.append((mark, cmd, after))
    os.makedirs(OUT + "/logs", exist_ok=True)
    live, stopped, failed, last, t0, n = {}, set(), 0, None, time.time(), most

    def quit_(*_):
        for p in live:
            p.terminate()
            p.send_signal(signal.SIGCONT)
        print("stopped by a signal", flush=True)
        sys.exit(1)

    signal.signal(signal.SIGTERM, quit_), signal.signal(signal.SIGINT, quit_)
    checked = 0
    while queue or live:
        if time.time() - checked > CHECK:
            n, why = allowed(most, {p.pid for p in live})
            checked = time.time()
            if (n, why.split("(")[0][:20]) != last:
                last = (n, why.split("(")[0][:20])
                print(time.strftime("%H:%M"), f"allowed jobs: {n} ({why})", flush=True)
            for i, p in enumerate(live):  # oldest first
                if i >= n and p not in stopped:
                    p.send_signal(signal.SIGSTOP), stopped.add(p)
                elif i < n and p in stopped:
                    p.send_signal(signal.SIGCONT), stopped.discard(p)
        for p in [p for p in live if p.poll() is not None]:
            mark, t, log = live.pop(p)
            stopped.discard(p)
            log.close()
            ok = p.returncode == 0 and os.path.exists(f"{OUT}/{mark}")
            failed += not ok
            print(time.strftime("%H:%M"), "ok" if ok else "FAILED", mark, f"{time.time() - t:.0f} s", flush=True)
        ready = lambda j: all(os.path.exists(f"{OUT}/{a}") for a in j[2])
        if queue and not live and not any(ready(j) for j in queue):
            print("blocked: no job can start, the outputs it waits for are missing", [j[0] for j in queue], flush=True)
            failed += len(queue)
            break
        while queue and len(live) < n and any(ready(j) for j in queue):
            mark, cmd, _ = queue.pop(next(i for i, j in enumerate(queue) if ready(j)))
            log = open(f"{OUT}/logs/{mark.replace('/', '_')}.log", "a")
            script, *args = cmd.replace("{P2}", OUT).split()
            p = subprocess.Popen(["nice", "-n", "5", sys.executable, f"{HERE}/{script}", *args], stdout=log, stderr=log,
                                 env={**os.environ, "OMP_NUM_THREADS": "1"}, cwd=HERE)
            live[p] = (mark, time.time(), log)
        time.sleep(2)
    print(f"finished list in {time.time() - t0:.0f} s, {failed} failed", flush=True)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
