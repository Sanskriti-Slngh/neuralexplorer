"""Tables for E2 and E3 from results/rsi. Usage: python3 report.py"""
import glob
import json
import os
from collections import defaultdict

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/")


def load(pattern):
    runs = defaultdict(list)
    for f in sorted(glob.glob(OUT + pattern)):
        r = json.load(open(f))
        if "arch" in r:
            r.setdefault("lr", 1e-3)  # the first runs used this rate without recording it
        runs[tuple(r[k] for k in ("method", "arch", "mode", "steps", "lr") if k in r)].append(r)
    return runs


def span(vals, d=2):
    """mean [lowest-highest] over seeds"""
    vals = list(vals)
    m = sum(vals) / len(vals)
    return f"{m:.{d}f}" + (f" [{min(vals):.{d}f}, {max(vals):.{d}f}]" if len(vals) > 1 else "")


def sine():
    for key, rs in load("sine_*.json").items():
        print(f"\n== sine {key}  seeds={[r['seed'] for r in rs]}  train {span((r['train_seconds'] for r in rs), 0)} s")
        for s in ("paper", "paper_mean", "tuned"):
            row = lambda f: span(f(r[s]) for r in rs)
            print(f"  {s:10s} error, no experience: 0 steps {row(lambda r: r['before'][0])}, 1 step "
                  f"{row(lambda r: r['before'][1])}, 10 steps {row(lambda r: r['before'][10])}")
            print(f"        after experience:     0 steps {row(lambda r: r['after'][0])}, 1 step "
                  f"{row(lambda r: r['after'][1])}, 10 steps {row(lambda r: r['after'][10])}")
            for t in ("fresh", "experienced"):
                p = "probe_" + t
                print(f"        same leftover error ({t} target), 10 steps: fresh editor "
                      f"{row(lambda r: r[p]['editor_fresh'][10])}, experienced editor "
                      f"{row(lambda r: r[p]['editor_experienced'][10])}; start {row(lambda r: r[p]['editor_fresh'][0])}")
        print("  tuned settings:", [r.get("settings") for r in rs])
        print("  paper's example task, 10/50/90% quantiles over draws:", rs[0].get("paper_example"))
        print("  best zero-example prediction: family unknown", round(rs[0]["ref"]["zero_shot_no_family"], 2),
              " family known", round(rs[0]["ref"]["zero_shot_family_known"], 2))


def forgetting():
    print("\n== two-task forgetting and longer streams. Error as a fraction of task size (1 = predicts zero)")
    print("   columns: first task right after it | first task after task 2 | newest task, 2 tasks seen |"
          " first task after 6 | newest after 6")
    for key, rs in load("icl_*.json").items():
        f = lambda s, i: span(r["forgetting"][s][i][0] for r in rs)
        print(f"{str(key):34s} {f(0, 0)} | {f(1, 0)} | {f(1, 1)} | {f(5, 0)} | {f(5, 5)}   "
              f"train {span((r['train_seconds'] for r in rs), 0)} s, seeds {[r['seed'] for r in rs]}")


def streams():
    for key, rs in {k: v for k, v in load("icl_*.json").items() if k[1] in ("stream", "sub")}.items():
        print(f"\n== streams {key} seeds={[r['seed'] for r in rs]} params={rs[0]['params']} "
              f"state={rs[0]['state_floats']}+{rs[0]['state_floats_per_example']}/example")
        for kind in ("mean", "subspace", "none"):
            g = lambda t, k: span(r["stream"][kind]["curve"][t]["mean"][k] for r in rs)
            print(f"  {kind:8s} error at 0/1/2/6 examples: task 1: " + " ".join(g(0, k) for k in (0, 1, 2, 6))
                  + "  ||  task 6: " + " ".join(g(5, k) for k in (0, 1, 2, 6)))
            for where in ("same", "new"):
                q = lambda n, k: span(r["stream"][kind][where][n]["mean"][k] for r in rs)
                line = f"     {where:4s} family, gain at 0/1/2/4: usual " + " ".join(q("usual", k) for k in (0, 1, 2, 4))
                line += " | probe " + " ".join(q("probe", k) for k in (0, 1, 2, 4))
                if "swap" in rs[0]["stream"][kind][where]:
                    line += " | swap " + " ".join(q("swap", k) for k in (0, 1, 2, 4))
                print(line)


if __name__ == "__main__":
    sine()
    forgetting()
    streams()
