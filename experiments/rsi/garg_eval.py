"""E0: evaluate the released Garg et al. (2022) linear-regression Transformer. No training.

Usage: .venv/bin/python garg_eval.py CHECKPOINT_DIR OUT.json
CHECKPOINT_DIR holds state.pt and metrics.json from the official models.zip.
GPT-2 is re-implemented here so the old `transformers` pin is not needed; the authors'
saved metrics.json is the check that the port is right.
"""
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

D, N_HEAD, N_LAYER = 20, 8, 12


def gpt2(sd, emb):
    p = lambda k: sd["_backbone." + k]
    T, E = emb.shape[1], emb.shape[2]
    h = emb + p("wpe.weight")[:T]
    ln = lambda x, k: F.layer_norm(x, (E,), p(k + ".weight"), p(k + ".bias"), 1e-5)
    conv = lambda x, k: x @ p(k + ".weight") + p(k + ".bias")  # GPT-2 Conv1D
    split = lambda x: x.view(x.shape[0], T, N_HEAD, E // N_HEAD).transpose(1, 2)
    for i in range(N_LAYER):
        b = f"h.{i}."
        q, k, v = conv(ln(h, b + "ln_1"), b + "attn.c_attn").split(E, dim=2)
        a = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True)
        h = h + conv(a.transpose(1, 2).reshape(h.shape), b + "attn.c_proj")
        m = F.gelu(conv(ln(h, b + "ln_2"), b + "mlp.c_fc"), approximate="tanh")
        h = h + conv(m, b + "mlp.c_proj")
    return ln(h, "ln_f")


@torch.no_grad()
def transformer(sd, xs, ys):
    """Prediction of y_i from the i earlier pairs and x_i, for every i."""
    B, N, _ = xs.shape
    wide = torch.cat([ys[..., None], torch.zeros(B, N, D - 1)], 2)
    zs = torch.stack([xs, wide], 2).view(B, 2 * N, D)
    out = []
    for z in zs.split(128):
        h = gpt2(sd, z @ sd["_read_in.weight"].T + sd["_read_in.bias"])
        out.append((h @ sd["_read_out.weight"].T + sd["_read_out.bias"])[:, ::2, 0])
    return torch.cat(out)


def ridge(xs, ys, lam, start=0):
    """Prediction of y_i from pairs start..i-1. lam=0 gives minimum-norm least squares."""
    X, Y = xs.double(), ys.double()
    out = torch.zeros_like(Y)
    for i in range(start + 1, X.shape[1]):
        A, b = X[:, start:i], Y[:, start:i, None]
        if lam == 0:
            w = torch.linalg.pinv(A, rtol=1e-10) @ b
        else:
            w = A.mT @ torch.linalg.solve(A @ A.mT + lam * torch.eye(i - start).double(), b)
        out[:, i] = (X[:, i, None] @ w)[:, 0, 0]
    return out.float()


def skewed_scale():
    ev = 1 / (torch.arange(D) + 1.0)
    U = torch.linalg.svd(torch.randn(D, D))[0]
    return U @ torch.diag(ev) @ U.T * math.sqrt(D / (ev**2).sum())


def summary(err):
    n = err.shape[0]
    return {"mean": err.mean(0).tolist(), "se": (err.std(0) / math.sqrt(n)).tolist()}


def main():
    ckpt, out_path = sys.argv[1:3]
    torch.manual_seed(0)
    sd = torch.load(ckpt + "/state.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    official = json.load(open(ckpt + "/metrics.json"))
    name = next(k for k in official["standard"] if k.startswith("gpt2"))
    res, t0 = {}, time.time()
    n, N = 1280, 41  # as in the paper

    def record(cond, xs, ys, clean=None, extra=None, norm=D):
        """Errors are divided by `norm`; the authors divide by d=20 whatever the scale."""
        clean = ys if clean is None else clean
        sq = lambda p: summary((p - clean) ** 2 / norm)
        r = {"transformer": sq(transformer(sd, xs, ys)), "least_squares": sq(ridge(xs, ys, 0))}
        for k, p in (extra or {}).items():
            r[k] = sq(p)
        if cond in official:
            r["official"] = {"mean": [v / D for v in official[cond][name]["mean"]]}
        res[cond] = r

    for cond, sx, sy in [("standard", 1, 1), ("scale-x=0.333", 0.333, 1), ("scale-x=0.5", 0.5, 1),
                         ("scale-x=2", 2, 1), ("scale-x=3", 3, 1), ("scale-y=3", 1, 3)]:
        xs, w = torch.randn(n, N, D) * sx, torch.randn(n, D, 1)
        record(cond, xs, sy * (xs @ w)[..., 0])
    # The authors draw ONE random covariance for the whole condition; use 10 to average that out.
    xs = torch.cat([torch.randn(n // 10, N, D) @ skewed_scale() for _ in range(10)])
    record("skewed", xs, (xs @ torch.randn(n, D, 1))[..., 0])

    # Extension, not in the paper: the function changes after 20 examples, with no signal.
    xs, w1, w2 = torch.randn(n, N, D), torch.randn(n, D, 1), torch.randn(n, D, 1)
    ys = torch.cat([xs[:, :20] @ w1, xs[:, 20:] @ w2], 1)[..., 0]
    record("switch_at_20", xs, ys, extra={"least_squares_new_task_only": ridge(xs, ys, 0, start=20)})
    # Same length with no switch is the "standard" row.

    res["_meta"] = {"prompts": n, "seconds": time.time() - t0, "torch": torch.__version__}
    json.dump(res, open(out_path, "w"))
    print(f"{'condition':16s} {'k':>3s} {'ours':>9s} {'official':>9s} {'least sq':>9s}")
    for c, r in res.items():
        if c[0] == "_":
            continue
        for k in (10, 20, 30, 40):
            o = f"{r['official']['mean'][k]:9.4f}" if "official" in r else "        -"
            print(f"{c:16s} {k:3d} {r['transformer']['mean'][k]:9.4f} {o} {r['least_squares']['mean'][k]:9.4f}")
    k = "least_squares_new_task_only"
    print("switch, new-task-only least squares at 21/25/30/40:",
          [round(res["switch_at_20"][k]["mean"][i], 3) for i in (21, 25, 30, 40)])
    print("seconds", round(res["_meta"]["seconds"], 1))


if __name__ == "__main__":
    main()
