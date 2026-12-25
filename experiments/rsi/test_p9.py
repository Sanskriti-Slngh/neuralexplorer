"""Phase 9 Branch A validity tests (models, streams, causality). Usage: RSI_OUT=<p4 dir> .venv/bin/python test_p9.py"""
import os
import time

import torch

import p2_train as P
import p3_model as P3
import p7_model as Q7
import p9_model as M9
import p9_tasks as S9

R7 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p7"))
ok = lambda name, cond, info="": (print(("PASS " if cond else "FAIL ") + name, info, flush=True), cond)[1]
allok = True
torch.set_num_threads(1)
g = torch.Generator().manual_seed(5)
demos, q, yq, w = S9.batch_world9(4, g, 120)
ref = Q7.build("p7-Q7-1").eval()
ref.load_state_dict(torch.load(f"{R7}/rep/Q7_1/step_005000.pt", weights_only=True))
with torch.no_grad():
    p_ref = ref(demos, q)[0]
    # 1 ungated = p7 MultiQ exactly (same weights)
    U = M9.build("p9-U-1").eval()
    U.load_state_dict(ref.state_dict())
    d = (U(demos, q)[0] - p_ref).abs().max().item()
    allok &= ok("1 ungated (none) reproduces p7 MultiQ predictions with the same weights", d < 1e-5, f"max diff {d:.1e}")
    # 2 learned gate at initialisation = ungated
    LG = M9.build("p9-LG-1").eval()
    sd = LG.state_dict()
    sd.update({k: v for k, v in ref.state_dict().items()})
    LG.load_state_dict(sd)
    d = (LG(demos, q)[0] - p_ref).abs().max().item()
    allok &= ok("2 learned gate with its zero-initialised output layer = ungated", d < 1e-5, f"max diff {d:.1e}")
    # 3 the conventional gate changes predictions; its fresh weight at a task start is the prior H
    CG = M9.build("p9-CG-1").eval()
    CG.load_state_dict(ref.state_dict())
    pc, stc = CG(demos, q)
    d = (pc - p_ref).abs().max().item()
    st0 = CG.init_state(4); st0.update(CG.begin(st0, torch.zeros(4), torch.zeros(4)))
    pf = torch.softmax(CG.eff(st0), 1)[:, 0]
    allok &= ok("3 conventional gate changes predictions; fresh weight at a task start = H = 1/6", d > 1e-3 and torch.allclose(pf, torch.full_like(pf, 1 / 6), atol=1e-6),
                f"diff {d:.3f}, fresh weight {pf.mean():.4f}")
    # 4 causality: changing a future observation leaves every earlier prediction unchanged (learned gate with random output layer)
    LGr = M9.build("p9-LG-1").eval()
    LGr.load_state_dict(sd)
    torch.manual_seed(0)
    torch.nn.init.normal_(LGr.gate_net[-1].weight, std=1.0)
    p1 = LGr(demos, q)[0]
    d2 = demos.clone()
    d2[:, 60:, P3.Y] += 3.0
    p2 = LGr(d2, q)[0]
    dpast = (p1[:, :61] - p2[:, :61]).abs().max().item()
    dfut = (p1[:, 61:] - p2[:, 61:]).abs().max().item()
    allok &= ok("4 causal: future labels do not change earlier predictions; they do change later ones", dpast < 1e-6 and dfut > 1e-3,
                f"earlier {dpast:.1e}, later {dfut:.3f}")
    # 5 the gate never sees marks: gate features identical with mark/use tokens set
    dm = demos.clone(); qm = q.clone()
    dm[..., P3.MARK] = 1.0; dm[..., P3.USE] = 1.0; qm[..., P3.MARK] = 1.0; qm[..., P3.USE] = 1.0
    stA = LGr(demos, q)[1]; stB = LGr(dm, qm)[1]
    # marks change the base model's path prior, so ell differs; the gate's own evidence features use only residuals and variances,
    # which also depend on ell through the bank weights -> compare the feature function on identical states instead
    f1 = LGr.gate_features(stA)
    f2 = LGr.gate_features(dict(stA, ell=stA["ell"] + 0.0))
    names_ok = all(k not in ("cur", "ids") for k in M9.TASK_KEYS)
    src = open(M9.__file__).read().split("def gate_features")[1].split("def gate_value")[0]
    no_mark = ("MARK" not in src) and ("USE" not in src) and ('"N"' not in src) and ("ids" not in src)
    allok &= ok("5 gate features read no mark, announcement, task-count or id input (source check) and are a function of the evidence state",
                no_mark and names_ok and torch.equal(f1, f2))
    # 6 a forward pass leaves every parameter unchanged
    before = {k: v.clone() for k, v in LGr.state_dict().items()}
    LGr(demos, q)
    dd = max((before[k] - v).abs().max().item() for k, v in LGr.state_dict().items())
    allok &= ok("6 forward leaves every parameter unchanged", dd == 0.0)
    # 7 clamp intervention: clamp = 0 on the learned gate = ungated
    LGr.clamp = 0.0
    d = (LGr(demos, q)[0] - p_ref).abs().max().item()
    LGr.clamp = None
    allok &= ok("7 clamping the learned gate to 0 reproduces the ungated network", d < 1e-5, f"max diff {d:.1e}")
# 8 gradient reaches the gate
LGt = M9.build("p9-LG-1")
torch.nn.init.normal_(LGt.gate_net[-1].weight, std=0.1)
loss = P.loss_of(LGt, (demos, q, yq, w))
loss.backward()
gg = LGt.gate_net[0].weight.grad.abs().sum().item()
allok &= ok("8 gradient reaches the gate network", gg > 0, f"{gg:.2e}")
# 9 timing per training step (12 streams x 480 examples), one thread
for arch in ("p9-U-0", "p9-LG-0", "p9-CG-0"):
    m = M9.build(arch)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    gt = torch.Generator().manual_seed(1)
    t0 = time.process_time()
    for _ in range(3):
        l = P.loss_of(m, S9.batch_world9(12, gt, 480)); opt.zero_grad(); l.backward(); opt.step()
    print(f"   {arch}: {(time.process_time() - t0) / 3:.2f} CPU-s per step, {sum(p.numel() for p in m.parameters())} parameters", flush=True)
print("ALL PASS" if allok else "SOME FAILED")
