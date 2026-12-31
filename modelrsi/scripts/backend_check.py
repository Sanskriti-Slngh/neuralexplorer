"""MLX backend compatibility check (Mac Metal vs Linux CUDA). Same seeds, same inputs, same code paths as ModelRSI; writes outputs to
an .npz so the two backends can be compared exactly. No model download: a small random Qwen3 (the test fixture's config) is built
from its config, plus the real tokenizer when present.
    python scripts/backend_check.py out.npz
    python scripts/backend_check.py compare mac.npz cuda.npz"""
import sys
import time

import numpy as np


def run(out):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen3
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from mrsi.learner import Learner
    from mrsi.system import numeric_snapshot
    res, T = {}, {}
    mx.random.seed(0)
    a, b = mx.random.normal((512, 512)), mx.random.normal((512, 512))
    res["matmul"] = np.array(a @ b)
    res["softmax"] = np.array(mx.softmax(a, axis=-1))
    args = qwen3.ModelArgs(model_type="qwen3", hidden_size=256, num_hidden_layers=4, intermediate_size=512, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, vocab_size=4096, max_position_embeddings=2048,
                           rope_theta=1e6, tie_word_embeddings=True)
    mx.random.seed(1)
    m = qwen3.Model(args)
    mx.eval(m.parameters())
    m.freeze()
    linear_to_lora_layers(m, 4, {"rank": 8, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj"]})
    # deterministic LoRA init (numpy, so both backends start identically)
    rng = np.random.default_rng(2)
    m.update(__import__("mlx.utils", fromlist=["x"]).tree_unflatten(
        [(k, mx.array(rng.uniform(-0.05, 0.05, v.shape).astype(np.float32)) if k.endswith("lora_a") else mx.array(rng.normal(0, 0.01, v.shape).astype(np.float32)))
         for k, v in tree_flatten(m.trainable_parameters())]))
    x = mx.array(np.random.default_rng(3).integers(0, 4096, (4, 64)))
    res["logits"] = np.array(m(x).astype(mx.float32))

    def loss_fn(model):
        lg = model(x[:, :-1]).astype(mx.float32)
        return nn.losses.cross_entropy(lg, x[:, 1:]).mean()
    t = time.perf_counter()
    loss, g = nn.value_and_grad(m, loss_fn)(m)
    mx.eval(loss, g)
    T["grad_s"] = time.perf_counter() - t
    res["loss"] = np.array(loss)
    G = dict(tree_flatten(g))
    res["grad_norms"] = np.array([float(mx.sqrt((v * v).sum())) for k, v in sorted(G.items())])
    L = Learner(seed=0)
    L.begin_concept()
    params = m.trainable_parameters()
    for step in range(3):                                         # the learner's own Adam with clipping, 3 steps on the same gradient
        params, norm = L.update_weights(params, g, 1e-3)
    m.update(params)
    res["after_adam"] = np.array([float(mx.sqrt((v * v).sum())) for k, v in sorted(tree_flatten(params))])
    snap = numeric_snapshot(params, g, L.opt, 0, 0, 3)
    res["snapshot_stats"], res["snapshot_sketch"] = snap["stats"], snap["sketch"]
    q = qwen3.Model(args)
    mx.random.seed(1)
    q = qwen3.Model(args)
    mx.eval(q.parameters())
    nn.quantize(q, group_size=64, bits=8)
    res["quant8_logits"] = np.array(q(x).astype(mx.float32))
    np.savez(out, **res, **{f"time_{k}": np.array(v) for k, v in T.items()}, device=np.array(str(mx.default_device())))
    print("ok", str(mx.default_device()), {k: round(v, 4) for k, v in T.items()})


def compare(a, b):
    A, B = np.load(a), np.load(b)
    print("devices:", A["device"], "|", B["device"])
    worst = {}
    for k in A.files:
        if k.startswith("time_") or k == "device":
            continue
        x, y = A[k].astype(np.float64), B[k].astype(np.float64)
        rel = float(np.abs(x - y).max() / (np.abs(x).max() + 1e-12))
        worst[k] = rel
        print(f"{k:18s} max rel diff {rel:.2e}")
    return worst


if __name__ == "__main__":
    sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1])
