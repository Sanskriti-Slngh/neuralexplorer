from analyze import verdict, TARGETS, FIXES
def mk(**over):
    base = {m: (1., 1., 1.) for m in TARGETS + FIXES + ['oracle']}; base.update(over)
    return {(m, 4, False): {s: {'gap_hard/0': g, 'run/16': a, 'run/1': b} for s in range(3)} for m, (g, a, b) in base.items()}
bad = {m: (1., 1., .5) for m in FIXES}
assert verdict(mk())[1].startswith('PIVOT')                                     # nothing collapses
assert verdict(mk(gru=(1., 1., .5)))[1].startswith('PIVOT')                     # collapse, but solved
assert verdict(mk(gru=(1., 1., .5), **bad))[1].startswith('CONTINUE')           # collapse, unsolved
assert verdict(mk(gru=(.5, .5, .1), **bad))[1].startswith('PIVOT')              # not competent, so no evidence of collapse
r = mk(gru=(1., 1., .5), **bad); r[('gru', 4, False)][1]['run/1'] = .9; assert verdict(r)[1].startswith('PIVOT')   # must hold in every seed
r = mk(); del r[('tf', 4, False)][2]; assert verdict(r)[1] == 'INCOMPLETE'
low = {m: (1., .003, .002) for m in FIXES}
assert verdict(mk(gru=(1., 1., .5), **low))[1].startswith('CONTINUE')           # failing on both schedules is not a solution
print('analysis ok')
