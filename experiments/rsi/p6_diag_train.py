"""Phase 6 diagnostic (evaluation only, no training; added after the pilot, not part of the pre-registered rules).
Question: does same-world experience help the world-trained networks on the TRAINING classes (in distribution)?
This separates "the networks never learned to use the world" from "they use it, but only through training-family priors
that do not fit held-out classes" (findings section 3.2). It runs the unchanged p6_cross / p6_refs code with the target
classes set to the training classes. Target streams are new draws (seed6("cross", kind, ...)) disjoint from training seeds.

usage: p6_diag_train.py refs OUT.pt [N]            hand-coded references (fresh / oracle / AGOP) on training classes
       p6_diag_train.py ARCH WEIGHTS OUT.pt [N]     network cross evaluation on training classes
"""
import os, sys, torch
import p6_tasks as W
W.HELD = W.TRAIN

if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "refs":
        import p6_refs as R
        out, N = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300
        res, lines = R.run(N)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save(res, out)
        open(out[:-3] + ".txt", "w").write("\n".join(lines) + "\n")
    else:
        import p6_cross as C
        arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
        N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
        m = C.build(arch).eval()
        m.load_state_dict(torch.load(weights, weights_only=True))
        res = C.evaluate(m, N)
        res["meta"] = dict(arch=arch, weights=weights, N=N, held=W.HELD, pmax=W.PMAX, diagnostic="training classes")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save(res, out + ".tmp")
        os.replace(out + ".tmp", out)
    print("done")
