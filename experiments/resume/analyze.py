"""Tables and the preregistered verdict (research/resume_plan.md). Usage: python analyze.py RESULTS_DIR"""
import glob, json, sys
from collections import defaultdict
ORDER = ['tf', 'loop', 'serial', 'serial_cs', 'gru', 'slots', 'oracle', 'scratch']
TARGETS, FIXES = ['tf', 'loop', 'serial', 'gru'], ['serial_cs', 'slots', 'scratch']
COLS = {'Interruptions: run length, 8 threads': ['run/16', 'run/8', 'run/4', 'run/2', 'run/1'], 'Concurrent threads, target timing fixed': ['K/1', 'K/2', 'K/4', 'K/8'],
        'Work between target steps': ['work/filler', 'work/easy', 'work/hard'], 'Gap of hard work (tokens)': [f'gap_hard/{g}' for g in (0, 14, 28, 56, 112)],
        'Gap of filler (tokens)': [f'gap_filler/{g}' for g in (0, 14, 28, 56, 112)], 'Extrapolation: 16 threads, length 256': ['extra_run/16', 'extra_run/1']}

def load(d):
    runs = defaultdict(dict)
    for f in sorted(glob.glob(f'{d}/*.json')):
        r = json.load(open(f)); a = r['args']
        if a['seed'] < 100 and not a['tag']: runs[(a['model'], a['m'], a['blocked'])][a['seed']] = r['final']
    return runs

def verdict(runs, seeds=3):
    info = {}
    for mod in TARGETS + FIXES + ['oracle']:
        s = runs.get((mod, 4, False), {})
        if len(s) < seeds: info[mod] = f'incomplete ({len(s)}/{seeds} seeds)'; continue
        drop = [100 * (r['run/16'] - r['run/1']) for r in s.values()]
        ok = all(r['gap_hard/0'] >= .95 for r in s.values())
        info[mod] = dict(competent=ok, drops=[round(x, 1) for x in drop], collapse=ok and min(drop) >= 20, solved=ok and max(drop) <= 2 and min(r['run/1'] for r in s.values()) >= .95)
    done = {k: v for k, v in info.items() if isinstance(v, dict)}
    if len(done) < len(info): return info, 'INCOMPLETE'
    col = [m for m in TARGETS if done[m]['collapse']]; fix = [m for m in FIXES if done[m]['solved']]
    return info, f"{'CONTINUE' if col and not fix else 'PIVOT'} (collapse: {col or 'none'}; solved by: {fix or 'none'})"

def show(runs):
    for (m, bl) in sorted({k[1:] for k in runs}, key=lambda x: (x[1], x[0] != 4, x[0])):
        print(f"\n# m = {m}, trained on {'uninterrupted threads only' if bl else 'mixed schedules'}: exact state after 15 operations, mean % [min-max over seeds]")
        for title, cols in COLS.items():
            print(f'\n{title}\n{"":11s}' + ''.join(f"{c.split('/')[1]:>16s}" for c in cols))
            for mod in ORDER:
                s = runs.get((mod, m, bl))
                if s:
                    cell = lambda v: f'{100*sum(v)/len(v):.1f}' + (f' [{100*min(v):.0f}-{100*max(v):.0f}]' if len(v) > 1 else '')
                    print(f'{mod:11s}' + ''.join(f'{cell([r[c] for r in s.values()]):>16s}' for c in cols))

if __name__ == '__main__':
    runs = load(sys.argv[1]); show(runs); info, v = verdict(runs); print('\n# Decision rule'); [print(f'{k:10s} {x}') for k, x in info.items()]; print('VERDICT:', v)
