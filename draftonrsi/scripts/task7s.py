"""Task 7S-B preliminary: implementation checks, diagnostics and profiling for the speculative generator-verifier
(TASK7S_DESIGN.md; approval amendments in TASK7SB_REPORT.md). Preliminary budget: GPU <= 300 s, CPU <= 300 s.

    inspect    CPU  Diagnostic A: do latent offsets give distinct DENSE edit directions through H1's FROZEN heads?
                    (random offsets at several scales; free-offset optimisation towards the 7H-C specialist edits)
    measure    GPU  Diagnostic B data: for every episode, the 8 candidates {no-update, H1, C1, C1mix, E_R, E_SH, E_RM,
                    E_DN} measured on the check set, one check instance, the retention probe, the retention-label set and
                    the fresh queries. Episodes: verifier-TRAINING stream (index 400,000+; fresh) and VALIDATION
                    (val_in held-out half: reporting only; val_in selection half: unused here).
    verifier   CPU  train the verifier on the TRAINING measurements only (labels: fresh-query I, dA; retention-label dR)
    evaluate   CPU  policies on VALIDATION: H1 alone, exhaustive (8 checks), random-2, Taylor-2, one-instance-2,
                    verifier-2, verifier-only; oracle upper bound; discrimination of beneficial vs harmful edits
    profile    GPU  FLOPs and latency of every component and policy; WTA training step and outcome collection costs;
                    the measured budget of the proposed full run
Data roles (separate): generator training = runs7poc cache (index 300,000+; future WTA); verifier training = fresh
stream 400,000+; acceptance = each episode's check instances + retention probe (training-stream base distribution);
reporting = validation (val_in held-out half, val_ret). Validation outcomes are never used as verifier labels.
"""
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7b as T  # noqa: E402
from scripts import task7hb as HB  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from srsi_env import flood_families as FF  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta import hyperlora as HL  # noqa: E402
from srsi_meta import speculative as SP  # noqa: E402
from srsi_meta.adapt import Held  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7s"
GPU_CAP, CPU_CAP = 300, 300
P = {"n_adapt": 12, "n_check": 4, "n_retprobe": 16, "n_retlab": 32, "train_eps_per_family": 40, "offset": 400_000, "delta": 0.25, "m": 2, "tau": 0.1}
EXT = ["C1", "C1mix", "E_R", "E_SH", "E_RM", "E_DN"]
NAMES = ["no_update", "H1"] + EXT


def dev(cpu=False):
    return torch.device("cpu") if cpu or not torch.backends.mps.is_available() else torch.device("mps")


def wj(n, o):
    (OUT / n).write_text(json.dumps(o, indent=1))


def load_h1(sp):
    H = HL.HyperLoRA(sp, "full"); H.load_state_dict(torch.load(ROOT / "runs7hb" / "ckpt_slim" / "e2e_H1.pt", map_location="cpu", weights_only=False)["gen"]); H.to(sp.dev).eval()
    for p in H.parameters():
        p.requires_grad_(False)
    return H


def external_edits(d):
    ed = {"C1": torch.load(ROOT / "runs7poc" / "ckpt" / "C1.pt", map_location="cpu", weights_only=False)["edit"]}
    for a in EXT[1:]:
        ed[a] = torch.load(ROOT / "runs7hc" / "ckpt" / f"{a}.pt", map_location="cpu", weights_only=False)["edit"]
    return [{k: [x.to(d) for x in v] for k, v in ed[n].items()} for n in EXT]


# ---------------------------------------------------------------- Diagnostic A (CPU)
def stage_inspect():
    torch.set_num_threads(4); cpu = dev(True); m, sp = HB.base(cpu); H = load_h1(sp)
    D = PC.data(); eps, fams, sel, hold = HB.val_halves(D)
    sup = eps[hold[0]][0][:P["n_adapt"]]
    feats = HL.support_features(m, sp, sup, cpu)
    with torch.no_grad():
        Z = SP.h1_trunk(H, feats); h1 = SP.h1_decode(H, Z)
    flat = lambda st: torch.cat([x.reshape(-1) / w for x, w in zip(sp.dense(st), sp.wnorm)])
    h1f = flat(sp.project(h1, P["tau"])); res = {"latent_rms": float(Z.pow(2).mean().sqrt()), "random_offsets": {}, "reach": {}}
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, 0))
    g = torch.Generator().manual_seed(0)
    for s in (0.03, 0.1, 0.3, 1.0, 3.0):                                   # offset scale relative to latent RMS
        E = []
        with torch.no_grad():
            for k in range(6):
                dZ = torch.randn(Z.shape, generator=g) * s * float(Z.pow(2).mean().sqrt())
                E.append(flat(sp.project(SP.h1_decode(H, Z + dZ), P["tau"])))
        pc = [cos(a, b) for a, b in itertools.combinations(E, 2)]
        res["random_offsets"][str(s)] = {"pairwise_cos_mean": float(np.mean(pc)), "pairwise_cos_min": float(np.min(pc)),
                                         "cos_to_H1_mean": float(np.mean([cos(e, h1f) for e in E]))}
    tgt = external_edits(cpu)
    for name, st in zip(EXT, tgt):                                          # free latent offset optimised towards each edit
        t = flat(st); dZ = torch.zeros_like(Z, requires_grad=True); opt = torch.optim.Adam([dZ], lr=0.05)
        for it in range(300):
            e = flat(sp.project(SP.h1_decode(H, Z + dZ), P["tau"])); loss = 1 - torch.nn.functional.cosine_similarity(e, t, 0)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            e = flat(sp.project(SP.h1_decode(H, Z + dZ), P["tau"]))
        res["reach"][name] = {"cos_target_vs_H1": cos(t, h1f), "cos_reached": cos(e, t), "offset_rel_norm": float(dZ.norm() / Z.norm())}
    wj("inspect.json", res); print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- Diagnostic B measurements (GPU)
def episode_sets(D):
    ex = PC.excl(); tr = []
    for f in FF.TRAIN_FAMILIES:
        for i in range(P["train_eps_per_family"]):
            ep = FF.train_episode(f, P["offset"] + i, 16, 32, ex)
            tr.append({"support": ep.support, "query": ep.query, "family": f, "key": f"train/{f}/{i}"})
    eps, fams, sel, hold = HB.val_halves(D)
    va = [{"support": eps[i][0], "query": eps[i][1], "family": fams[i], "key": f"val_in/{i}"} for i in hold]
    return tr, va


def base_set(tag, k, n, ex):
    r = FF.rng("7s", tag, k)
    return [FF.base_instance(r, i % 5, exclude=ex)[:2] for i in range(n)]


def measure_episode(m, sp, H, ext, ep, d, ex, k):
    adapt, check = ep["support"][:P["n_adapt"]], ep["support"][P["n_adapt"]:P["n_adapt"] + P["n_check"]]
    feats = HL.support_features(m, sp, adapt, d)
    with torch.no_grad():
        cands, Z = SP.candidate_set(H, None, feats, sp, P["tau"], external=ext)
    probe, retlab = base_set("retprobe", k, P["n_retprobe"], ex), base_set("retlab", k, P["n_retlab"], ex)
    h1d = sp.dense(cands[1])
    out = {"key": ep["key"], "family": ep["family"], "W_check": [], "c8_check": [], "W_one": [], "c8_ret": [], "W_q": [], "acc8_q": [], "retlab_acc8": [], "taylor": [], "feat": []}
    sets = [check, probe, ep["query"], retlab]; cut = np.cumsum([0] + [len(x) for x in sets])
    allp = [x for st_ in sets for x in st_]
    for st in cands:                                                         # one batched pass per candidate, split after
        E, _ = FA.predict_matrix(m, [g for g, _ in allp], [y for _, y in allp], d, loops=FA.T_MAX, space=sp, st=st)
        Ec, Er, Eq, El = (E[cut[i]:cut[i + 1]] for i in range(4))
        out["W_check"].append(float(FA.wrong_loops(Ec).mean())); out["c8_check"].append(int(Ec[:, 7].sum()))
        out["W_one"].append(float(FA.wrong_loops(Ec[:1]).mean())); out["c8_ret"].append(int(Er[:, 7].sum()))
        out["W_q"].append(float(FA.wrong_loops(Eq).mean())); out["acc8_q"].append(float(Eq[:, 7].mean())); out["retlab_acc8"].append(float(El[:, 7].mean()))
        out["taylor"].append(float(SP.taylor(sp, feats["G"], st).sum()))
        out["feat"].append(SP.cand_features(sp, feats["G"], st, h1d).cpu().tolist())
    out["shared"] = SP.Verifier.shared_input(Z, feats["context"]).cpu().tolist()
    return out


def stage_measure():
    d = dev(); m, sp = HB.base(d); H = load_h1(sp); ext = external_edits(d); D = PC.data(); ex = PC.excl()
    tr, va = episode_sets(D); res = {"train": [], "val": []}
    t0 = time.time()
    for k, ep in enumerate(tr):
        res["train"].append(measure_episode(m, sp, H, ext, ep, d, ex, k))
    t_tr = time.time() - t0; t0 = time.time()
    for k, ep in enumerate(va):
        res["val"].append(measure_episode(m, sp, H, ext, ep, d, ex, 100_000 + k))
    t_va = time.time() - t0
    ret = D.episodes("val_ret")[0][1]; three = np.array([min(g.shape) == 3 for g, _ in ret])
    feats = HL.support_features(m, sp, va[0]["support"][:P["n_adapt"]], d)
    with torch.no_grad():
        cands, _ = SP.candidate_set(H, None, feats, sp, P["tau"], external=ext)
    res["val_ret"] = {}
    for name, st in zip(NAMES, cands):                                       # H1's edit varies by < 1% across supports (7H-C)
        E, _ = FA.predict_matrix(m, [g for g, _ in ret], [y for _, y in ret], d, loops=FA.T_MAX, space=sp, st=st)
        res["val_ret"][name] = {"acc8": float(E[:, 7].mean()), "acc8_three_sided": float(E[three, 7].mean())}
    res["timing_s"] = {"train_episodes": t_tr, "val_episodes": t_va, "n_train": len(tr), "n_val": len(va)}
    wj("measure.json", res); print(json.dumps(res["timing_s"]), json.dumps(res["val_ret"]))


# ---------------------------------------------------------------- verifier training (CPU; training measurements only)
def tensors(rows):
    S = torch.tensor([r["shared"] for r in rows]); C = torch.tensor([r["feat"] for r in rows])
    I = torch.tensor([[r["W_q"][0] - w for w in r["W_q"]] for r in rows])
    dA = torch.tensor([[a - r["acc8_q"][0] for a in r["acc8_q"]] for r in rows])
    dR = torch.tensor([[a - r["retlab_acc8"][0] for a in r["retlab_acc8"]] for r in rows])
    return S.float(), C.float(), torch.stack([I, dA, dR], -1).float()


def stage_verifier():
    torch.set_num_threads(4); torch.manual_seed(0)
    M = json.loads((OUT / "measure.json").read_text()); S, C, Y = tensors(M["train"])
    mu_c, sd_c = C.reshape(-1, C.shape[-1]).mean(0), C.reshape(-1, C.shape[-1]).std(0).clamp_min(1e-6)
    mu_s, sd_s = S.mean(0), S.std(0).clamp_min(1e-6)
    V = SP.Verifier(); opt = torch.optim.AdamW(V.parameters(), lr=2e-3, weight_decay=1e-4); n = len(S); log = []
    idx = torch.randperm(n); n_tr = int(0.8 * n); tr, ho = idx[:n_tr], idx[n_tr:]            # held-out TRAINING episodes for early check
    for it in range(1500):
        b = tr[torch.randint(0, n_tr, (32,))]
        mu, lv = V((S[b] - mu_s) / sd_s, (C[b] - mu_c) / sd_c); loss, parts = SP.verifier_loss(mu, lv, Y[b])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0 or it == 1499:
            with torch.no_grad():
                mh, lh = V((S[ho] - mu_s) / sd_s, (C[ho] - mu_c) / sd_c); lho, _ = SP.verifier_loss(mh, lh, Y[ho])
            log.append({"it": it, "train_loss": float(loss), "heldout_train_episode_loss": float(lho), **parts})
    torch.save({"V": V.state_dict(), "norm": {"mu_c": mu_c, "sd_c": sd_c, "mu_s": mu_s, "sd_s": sd_s}}, OUT / "verifier.pt")
    wj("verifier_train.json", {"log": log, "n_train_episodes": n_tr, "n_heldout_train_episodes": n - n_tr}); print(log[-1])


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else 0.0


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]; neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def stage_eval():
    torch.set_num_threads(4)
    M = json.loads((OUT / "measure.json").read_text()); ck = torch.load(OUT / "verifier.pt", weights_only=False)
    V = SP.Verifier(); V.load_state_dict(ck["V"]); V.eval(); nm = ck["norm"]
    S, C, Y = tensors(M["val"])
    with torch.no_grad():
        mu, lv = V((S - nm["mu_s"]) / nm["sd_s"], (C - nm["mu_c"]) / nm["sd_c"])
    sd = (0.5 * lv).exp(); rng = np.random.default_rng(0)
    pol = {}; sp_rho, sp_tay, sp_one = [], [], []; disc_s, disc_t, disc_o, disc_l = [], [], [], []
    for e, r in enumerate(M["val"]):
        I_true = [r["W_q"][0] - w for w in r["W_q"]]
        pred = {"I_mu": mu[e, :, 0].tolist(), "I_sd": sd[e, :, 0].tolist(), "dA_mu": mu[e, :, 1].tolist(), "dR_mu": mu[e, :, 2].tolist()}
        meas = {k: r[k] for k in ("W_check", "c8_check", "c8_ret", "W_one", "taylor")}
        P_ = SP.policies(meas, pred, rng, P["m"], P["delta"])
        oracle = int(np.argmax(I_true))
        for name, (k, nchk, none) in {**P_, "oracle_best_fresh_query (upper bound, not a policy)": (oracle, 0, 0)}.items():
            pol.setdefault(name, {"I": [], "dacc8": [], "checks": [], "one_checks": [], "picked": [], "accepted_nonzero": []})
            pol[name]["I"].append(I_true[k]); pol[name]["dacc8"].append(r["acc8_q"][k] - r["acc8_q"][0]); pol[name]["checks"].append(nchk)
            pol[name]["one_checks"].append(none); pol[name]["picked"].append(SP_NAMES[k]); pol[name]["accepted_nonzero"].append(k != 0)
        sp_rho.append(spearman(pred["I_mu"], I_true)); sp_tay.append(spearman([-t for t in r["taylor"]], I_true))
        sp_one.append(spearman([r["W_one"][0] - w for w in r["W_one"]], I_true))
        for k in range(1, len(I_true)):
            disc_l.append(I_true[k] > 0); disc_s.append(pred["I_mu"][k]); disc_t.append(-r["taylor"][k]); disc_o.append(r["W_one"][0] - r["W_one"][k])
    from srsi_meta.stats import hier_bootstrap, paired_difference
    summ = {}
    for name, v in pol.items():
        summ[name] = {"realised_I_mean": float(np.mean(v["I"])), "realised_I_ci": hier_bootstrap([v["I"]]), "dacc8_mean": float(np.mean(v["dacc8"])),
                      "full_checks_per_episode": float(np.mean(v["checks"])), "one_instance_checks_per_episode": float(np.mean(v["one_checks"])),
                      "accept_rate": float(np.mean(v["accepted_nonzero"])), "picked_counts": {n: v["picked"].count(n) for n in SP_NAMES}}
    orc = pol["oracle_best_fresh_query (upper bound, not a policy)"]["I"]
    for name, v in pol.items():
        summ[name]["regret_vs_oracle_mean"] = float(np.mean(np.array(orc) - np.array(v["I"])))
    cmp = {}
    for a, b in (("verifier_2", "random_2"), ("verifier_2", "taylor_2"), ("verifier_2", "one_instance_2"), ("verifier_2", "exhaustive"), ("verifier_2", "H1_alone"),
                 ("exhaustive", "H1_alone"), ("verifier_only", "H1_alone"), ("verifier_2", "no_update")):
        cmp[f"{a}_minus_{b}"] = paired_difference([pol[a]["I"]], [pol[b]["I"]])
    fam = sorted(set(r["family"] for r in M["val"]))
    matched = {f: {n: sum(1 for r, p in zip(M["val"], pol["verifier_2"]["picked"]) if r["family"] == f and p == n) for n in SP_NAMES} for f in fam}
    res = {"policies": summ, "paired_comparisons": cmp,
           "ranking_spearman_within_episode_median": {"verifier": float(np.median(sp_rho)), "taylor": float(np.median(sp_tay)), "one_instance": float(np.median(sp_one))},
           "beneficial_vs_harmful_auc (I_true > 0)": {"verifier": auc(disc_s, disc_l), "taylor": auc(disc_t, disc_l), "one_instance": auc(disc_o, disc_l)},
           "beneficial_share": float(np.mean(disc_l)), "verifier_2_picks_by_family": matched, "val_ret": M["val_ret"],
           "true_I_by_family_and_candidate": {f: {n: float(np.mean([r["W_q"][0] - r["W_q"][k] for r in M["val"] if r["family"] == f])) for k, n in enumerate(SP_NAMES)} for f in fam}}
    wj("eval.json", res)
    print(json.dumps({n: (round(v["realised_I_mean"], 3), v["full_checks_per_episode"], round(v["regret_vs_oracle_mean"], 3), round(v["accept_rate"], 2)) for n, v in summ.items()}, indent=1))
    print(json.dumps({k: res[k] for k in ("ranking_spearman_within_episode_median", "beneficial_vs_harmful_auc (I_true > 0)", "beneficial_share")}, indent=1))
    print(json.dumps({k: {x: round(v[x], 3) for x in ("mean", "lo", "hi")} for k, v in cmp.items()}, indent=1))


SP_NAMES = NAMES


# ---------------------------------------------------------------- profile (GPU)
def stage_profile():
    from torch.utils.flop_counter import FlopCounterMode
    d = dev(); m, sp = HB.base(d); H = load_h1(sp); ext = external_edits(d); D = PC.data(); res = {"device": str(d)}
    eps, fams, sel, hold = HB.val_halves(D); ep = eps[hold[0]]; adapt, check = ep[0][:12], ep[0][12:16]
    probe = base_set("retprobe", 0, P["n_retprobe"], PC.excl()); heads = SP.CandidateHeads(H)

    def timeit(fn, n=5, warm=2):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(n):
            if d.type == "mps":
                torch.mps.synchronize()
            t = time.time(); fn()
            if d.type == "mps":
                torch.mps.synchronize()
            ts.append(time.time() - t)
        return float(np.median(ts))
    feats = HL.support_features(m, sp, adapt, d)
    res["t_support_pass_12"] = timeit(lambda: HL.support_features(m, sp, adapt, d))
    with torch.no_grad():
        res["t_h1_trunk"] = timeit(lambda: SP.h1_trunk(H, feats)); Z = SP.h1_trunk(H, feats)
        res["t_decode_one_candidate"] = timeit(lambda: sp.project(SP.h1_decode(H, Z), 0.1))
        res["t_candidate_heads_6"] = timeit(lambda: [sp.project(SP.h1_decode(H, z), 0.1) for z in heads(Z)])
    st = sp.project(SP.h1_decode(H, Z), 0.1)
    res["t_check_4inst"] = timeit(lambda: FA.predict_matrix(m, [g for g, _ in check], [y for _, y in check], d, loops=8, space=sp, st=st))
    res["t_one_instance"] = timeit(lambda: FA.predict_matrix(m, [g for g, _ in check[:1]], [y for _, y in check[:1]], d, loops=8, space=sp, st=st))
    res["t_retprobe_16"] = timeit(lambda: FA.predict_matrix(m, [g for g, _ in probe], [y for _, y in probe], d, loops=8, space=sp, st=st))
    V = SP.Verifier().to(d); s_in = SP.Verifier.shared_input(Z, feats["context"]).float()[None]
    cf = torch.stack([SP.cand_features(sp, feats["G"], c, sp.dense(st)) for c in [None, st] + ext]).float()[None]
    res["t_verifier"] = timeit(lambda: V(s_in, cf)); res["t_cand_features_8"] = timeit(lambda: [SP.cand_features(sp, feats["G"], c, sp.dense(st)) for c in [None, st] + ext])
    cpu = torch.device("cpu"); mc, spc = HB.base(cpu); Hc = load_h1(spc); fc = HL.support_features(mc, spc, adapt, cpu)
    with FlopCounterMode(display=False) as f1:
        HL.support_features(mc, spc, adapt, cpu)
    with FlopCounterMode(display=False) as f2, torch.no_grad():
        Zc = SP.h1_trunk(Hc, fc)
    with FlopCounterMode(display=False) as f3, torch.no_grad():
        spc.project(SP.h1_decode(Hc, Zc), 0.1)
    stc = spc.project(SP.h1_decode(Hc, Zc), 0.1)
    with FlopCounterMode(display=False) as f4:
        FA.predict_matrix(mc, [g for g, _ in check], [y for _, y in check], cpu, loops=8, space=spc, st=stc)
    with FlopCounterMode(display=False) as f5:
        FA.predict_matrix(mc, [g for g, _ in probe], [y for _, y in probe], cpu, loops=8, space=spc, st=stc)
    Vc = SP.Verifier(); s_c = SP.Verifier.shared_input(Zc, fc["context"]).float()[None]
    cf_c = torch.stack([SP.cand_features(spc, fc["G"], c, spc.dense(stc)) for c in [None] + [stc] * 7]).float()[None]
    with FlopCounterMode(display=False) as f6, torch.no_grad():
        Vc(s_c, cf_c)
    fl = {"support_pass_12": f1.get_total_flops(), "h1_trunk": f2.get_total_flops(), "decode_one": f3.get_total_flops(), "check_4inst": f4.get_total_flops(),
          "retprobe_16": f5.get_total_flops(), "verifier_8": f6.get_total_flops()}
    fl["one_instance"] = fl["check_4inst"] / 4
    res["flops"] = {k: int(v) for k, v in fl.items()}
    base = fl["support_pass_12"] + fl["h1_trunk"] + 7 * fl["decode_one"]
    chk = fl["check_4inst"] + fl["retprobe_16"]
    t_base = res["t_support_pass_12"] + res["t_h1_trunk"] + 7 * res["t_decode_one_candidate"]; t_chk = res["t_check_4inst"] + res["t_retprobe_16"]
    pol = {"no_update": (0, 0, 0, False), "H1_alone": (fl["support_pass_12"] + fl["h1_trunk"] + fl["decode_one"], 0, 0, False),
           "exhaustive (8 checks)": (base, 8, 0, False), "random_2 (3 checks)": (base, 3, 0, False), "taylor_2 (3 checks)": (base, 3, 0, False),
           "one_instance_2 (8 one-instance + 3 checks)": (base, 3, 8, False), "verifier_2 (3 checks)": (base, 3, 0, True), "verifier_only (0 checks)": (base, 0, 0, True)}
    res["policy_total_adaptation"] = {}
    for n, (b, k, o, v) in pol.items():
        flops = b + k * chk + o * fl["one_instance"] + (fl["verifier_8"] if v else 0)
        lat = (0 if n == "no_update" else (res["t_support_pass_12"] + res["t_h1_trunk"] + (res["t_decode_one_candidate"] if n == "H1_alone" else 7 * res["t_decode_one_candidate"]))) \
            + k * t_chk + o * res["t_one_instance"] + (res["t_verifier"] + res["t_cand_features_8"] if v else 0)
        res["policy_total_adaptation"][n] = {"GFLOPs": flops / 1e9, "latency_s": lat}
    # proposed full run: WTA training step (trunk once + 4 candidates' outer objective through the backbone) and outcome collection
    opt = torch.optim.AdamW(heads.parameters(), lr=1e-4); rb = T.ret_base(m, d)
    stream = PC.stream(PC.excl()); eps4 = [stream(1, j) for j in range(4)]

    def wta_step():
        opt.zero_grad()
        for e in eps4:
            f_ = HL.support_features(m, sp, e["support"], d); Z_ = SP.h1_trunk(H, f_)
            Ls = []
            for z in heads(Z_)[:4]:
                obj, _ = FA.flood_objective(m, sp, sp.project(SP.h1_decode(H, z), 0.1), None, Held(e["query"]), Held(e["ret"]), rb(e["ret"]), d)
                Ls.append(obj)
            Ls = torch.stack(Ls); w = torch.full_like(Ls, 0.05 / 3); w[int(Ls.argmin())] = 0.95
            (w * Ls).sum().div(len(eps4)).backward()
        opt.step()
    res["t_wta_meta_step_mb4_4cands"] = timeit(wta_step, n=3, warm=1)
    res["t_outcome_episode_8cands"] = timeit(lambda: measure_episode(m, sp, H, ext, {"support": ep[0], "query": ep[1][:32], "family": "x", "key": "p"}, d, PC.excl(), 0), n=2, warm=1)
    if d.type == "mps":
        res["mps_driver_allocated_GB"] = torch.mps.driver_allocated_memory() / 1e9
    res["proposed_full_run_measured_budget"] = {
        "WTA_500_steps_s": 500 * res["t_wta_meta_step_mb4_4cands"], "outcomes_1500_episodes_s": 1500 * res["t_outcome_episode_8cands"],
        "evaluation_128_val_episodes_s": 128 * res["t_outcome_episode_8cands"] * 2}
    res["proposed_full_run_measured_budget"]["total_min"] = sum(res["proposed_full_run_measured_budget"].values()) / 60
    wj("profile.json", res); print(json.dumps(res, indent=1))


def power():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in b, b.strip().splitlines()[0] if b.strip() else ""


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); stage = sys.argv[1]
    cpu_stages = {"inspect": stage_inspect, "verifier": stage_verifier, "evaluate": stage_eval}
    gpu_stages = {"measure": stage_measure, "profile": stage_profile}
    if stage in cpu_stages:
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, f"task7s:{stage}"):
            cpu_stages[stage]()
    else:
        ac, line = power()
        if not ac:
            raise SystemExit(f"STOP: AC power required ({line})")
        with open(OUT / "power_log.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "power": line}) + "\n")
        with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task7s:{stage}"):
            gpu_stages[stage]()
