"""Phase 9 X robustness (logged 02:28, after the primary and sensitivity results): the GP learner with each geometry in the AGOP
NATIVE convention, G = M / lambda_max(M) + EPS I (p6_refs.metric: inputs x -> x G^(1/2), i.e. the square root of M), against the
Q-convention used in the pre-registered analysis (inputs x -> Q_eps(M) x, linear in M). No tuning: p6_refs.EPS as in every earlier
AGOP reference. Test worlds cross-rep10. -> results/rsi/p9/cross/native.txt
"""
import torch

import p6_cross as C
import p6_refs as RF
import p6_report as P6
import p6_tasks as W
import p7_model as Q7
import p8b_eval as E

W.CROSS_TAG = "cross-rep10"
L = []
say = lambda *a: (print(*a, flush=True), L.append(" ".join(str(x) for x in a)))
torch.set_num_threads(4)
W7 = lambda s: f"{P6.R6}/../p7/pilot/Q7_0/step_005000.pt" if s == 0 else f"{P6.R6}/../p7/rep/Q7_{s}/step_005000.pt"
x13, x110 = (lambda e: e[:, 1:4].mean(1)), (lambda e: e[:, 1:11].mean(1))
say("Phase 9 X robustness: GP learner, NATIVE AGOP convention G = M / lambda_max + EPS I (EPS = %g, untuned), worlds cross-rep10, N = 300." % RF.EPS)
for s in (0, 1, 2):
    m = Q7.build(f"p7-Q7-{s}").eval(); m.load_state_dict(torch.load(W7(s), weights_only=True))
    res = {}
    with torch.no_grad():
        for cls in W.HELD:
            full = W.cross_streams(cls, 300)
            for i in range(0, 300, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                Bt = len(t["xn"]); t["marks"] = E.as_tensor_marks(t, Bt)
                fs = C.flush(m, E.history(m, t, "yp_same", 1.0, torch.zeros(Bt, E.NPOS, dtype=torch.bool)))
                for geo, M in (("Q7", fs["Macc"]), ("AGOP", RF.task_agop(t["xp"], t["yp_same"]).sum(1))):
                    res.setdefault(f"{cls}/{geo}", []).append(RF.probe_err(t["xn"], t["yn"], t["xq"], t["yq"], RF.metric(M)))
                res.setdefault(f"{cls}/oracle", []).append(RF.probe_err(t["xn"], t["yn"], t["xq"], t["yq"], W.proj(t["U"]) + 1e-4 * torch.eye(W.D)))
    X = lambda geo, met: torch.stack([met(torch.cat(res[f"{c}/{geo}"])) for c in W.HELD])
    g = torch.Generator().manual_seed(77 + s)
    for nm, met in (("examples 1-3", x13), ("examples 1-10", x110)):
        say(f"  seed {s} {nm}: GP + Q7 geometry {X('Q7', met).mean():.3f} | GP + AGOP geometry {X('AGOP', met).mean():.3f} | GP + oracle {X('oracle', met).mean():.3f}"
            f" | Q7 - AGOP {P6.f3(P6.boot(X('Q7', met) - X('AGOP', met), g))} | Q7 - oracle {P6.f3(P6.boot(X('Q7', met) - X('oracle', met), g))}")
open(f"{P6.R6}/../p9/cross/native.txt", "w").write("\n".join(L) + "\n")
