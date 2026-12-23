"""Phase 5 validity checks (run before any Phase 5 evaluation is used). RSI_OUT=<p4 dir> .venv/bin/python test_p5.py
1. regression: the Phase 5 history code on the Phase 4 test set reproduces p4_eval's stored errors exactly (n = 0..12)
2. ids: Multi models give identical outputs whether task ids cycle over 23 ids or alternate between 2 (ids only mark boundaries)
3. Transformer window: with n <= 12 tasks the windowed evaluation is the full-context evaluation
4. 60-example p5 streams = Phase 4 streams in distribution: a trained model's loss per kind agrees within noise (p5_tasks.batch_long)
"""
import torch

import p2_train as P
import p4_tasks as T
import p5_tasks as Q
from p4_eval import learn
from p4_train import build
from p5_eval import states

P4 = "/Users/sanskritisingh/experiments/exp2/results/rsi/p4"
torch.set_num_threads(1)


def load(arch, path):
    m = build(arch).eval()
    m.load_state_dict(torch.load(path, weights_only=True))
    return m


@torch.no_grad()
def regression(arch, path, ev_path, kinds=("relu", "tree-deep"), n=250):
    m, ev, worst = load(arch, path), torch.load(ev_path, weights_only=False), 0.0
    for kind in kinds:
        t = {k: (v[:n] if torch.is_tensor(v) else v) for k, v in T.test_within(kind, 1000).items() if k != "S"}
        t["ids"] = torch.cat([t["ids"][:, :T.N_HIST], t["ids"][:, T.N_HIST:T.N_HIST + 1]], 1)
        pts = (0, 1, 2, 4, 8, 12)
        st = states(m, t, pts, [1.0] + [0.0] * 12, 1.0, None)
        err = torch.stack([learn(m, st[p], t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], float(p == 0), 1.0) for p in pts], 1)
        worst = max(worst, (err - ev[f"within:{kind}"]["err"][:n]).abs().max().item())
    return worst


@torch.no_grad()
def ids_equivalence(arch, path, n=100):
    m = load(arch, path)
    t = {k: (v[:n] if torch.is_tensor(v) else v) for k, v in Q.long_within("sine", n).items() if k != "S"}
    alt = t["ids"].clone()
    alt[:, :-1] = torch.where(torch.arange(Q.N_LONG) % 2 == 0, t["ids"][:, :1], t["ids"][:, 1:2])  # two ids, alternating
    alt[:, -1] = t["ids"][:, 2]
    out = []
    for ids in (t["ids"], alt):
        tt = dict(t, ids=ids)
        st = states(m, tt, (25, 50), [1.0] + [0.0] * Q.N_LONG, 1.0, None)
        out.append(torch.stack([learn(m, st[p], tt["xn"], tt["yn"], tt["xq"], tt["yq"], ids[:, -1], 0.0, 1.0) for p in (25, 50)], 1))
    return (out[0] - out[1]).abs().max().item()


@torch.no_grad()
def tf_window(path, n=100):
    m = load("tf", path)
    t = {k: (v[:n] if torch.is_tensor(v) else v) for k, v in Q.long_within("relu", n).items() if k != "S"}
    pts = (4, 12)
    a = states(m, t, pts, [1.0] + [0.0] * Q.N_LONG, 1.0, None)
    b = states(m, t, pts, [1.0] + [0.0] * Q.N_LONG, 1.0, 12)
    e = lambda st: torch.stack([learn(m, st[p], t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], 0.0, 1.0) for p in pts], 1)
    return (e(a) - e(b)).abs().max().item()


@torch.no_grad()
def stream_equivalence(arch, path, nb=8):
    m, rows = load(arch, path), []
    for kind in T.TRAIN:
        g = torch.Generator().manual_seed(11)
        a = [P.loss_of(m, T.batch(96, g, (kind,))).item() for _ in range(nb)]
        b = [P.loss_of(m, Q.batch_long(96, g, 60, None, (kind,))).item() for _ in range(nb)]
        sd = (torch.tensor(a).var() / nb + torch.tensor(b).var() / nb).sqrt().item()
        rows.append((kind, sum(a) / nb, sum(b) / nb, sd))
    return rows


if __name__ == "__main__":
    bank, tf = f"{P4}/main_p4-bank_0/step_020000.pt", f"{P4}/main_tf_0/step_020000.pt"
    print("1 regression bank (max abs diff)", regression("p4-bank-0", bank, f"{P4}/main_p4-bank_0/eval.pt"))
    print("1 regression bankfix", regression("p4-bankfix-0", f"{P4}/main_p4-bankfix_0/step_020000.pt", f"{P4}/main_p4-bankfix_0/eval.pt"))
    print("1 regression om", regression("p4-om-0", f"{P4}/main_p4-om_0/step_020000.pt", f"{P4}/main_p4-om_0/eval.pt"))
    print("1 regression tf", regression("tf", tf, f"{P4}/main_tf_0/eval.pt"))
    print("2 ids equivalence bank", ids_equivalence("p4-bank-0", bank))
    print("2 ids equivalence bankAI", ids_equivalence("p4-bankAI-0", f"{P4}/diag5k/main_p4-bankAI_0/step_005000.pt"))
    print("3 tf window = full at n <= 12", tf_window(tf))
    for r in stream_equivalence("p4-bankAI-0", f"{P4}/diag5k/main_p4-bankAI_0/step_005000.pt"):
        print("4 streams %-6s p4 %.4f p5 %.4f diff %.4f (se %.4f)" % (r[0], r[1], r[2], r[2] - r[1], r[3]))
