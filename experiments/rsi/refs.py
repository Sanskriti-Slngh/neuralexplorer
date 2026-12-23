"""Reference learners for the E3 streams: what is the best possible with and without knowing the family?

fresh  exact Bayesian learner that treats every task as new
known  exact Bayesian learner that is told the family (the limit of perfect cross-task learning)
Usage: .venv/bin/python refs.py OUT.json
"""
import json
import sys

import torch

from icl import D, K, R
from known import fit
from streams import KINDS, NOISE, SPREAD, Family, examples

B, out = 20000, {}
for kind in KINDS:
    g = torch.Generator().manual_seed(9)
    fam = Family(kind, B, D, R, g)
    w = fam.tasks(1)[:, 0]
    lam = torch.full((B,), NOISE**2)
    I = torch.eye(D).expand(B, D, D)
    known = {"mean": lambda: (fam.centre, SPREAD**2 * I, lam),
             "subspace": lambda: (torch.zeros(B, D), D / R * fam.U @ fam.U.mT, lam),
             "none": lambda: (torch.zeros(B, D), I, lam)}[kind]()
    x, y = examples(w, K, g)
    err = lambda s: [round(((fit(s, x[:, :k], y[:, :k]) if k else s[0]) - w).square().sum(1).mean().item() / D, 4)
                     for k in range(K + 1)]
    out[kind] = {"fresh": err((torch.zeros(B, D), I, lam)), "known": err(known)}
    print(kind, out[kind])
json.dump(out, open(sys.argv[1], "w"))
