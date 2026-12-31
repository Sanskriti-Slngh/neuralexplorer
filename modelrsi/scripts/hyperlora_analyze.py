"""Stage 1 analysis (scripts/hyperlora_run.py outputs): equal-step and equal-compute comparisons, state-dependent vs constant edits,
loss vs accuracy. Usage: python scripts/hyperlora_analyze.py DIR  ->  DIR/analysis.json and a printed report.

Compute unit: learner forward+backward passes (lfb). A generator training pass = 2 lfb (its own batch + the lookahead at the post-edit
weights) plus the generator forward and meta-backward; a frozen generator pass = 1 lfb + generator forward; an AdamW pass = 1 lfb.
Seconds use the ISOLATED timing run (DIR/timing_gen), because the five arms shared the GPU concurrently and their own wall times are inflated.
Measurement-only work (the lookahead loss of non-generator arms, the input-dependence check, scoring) is excluded from training compute."""
import json
import os
import sys

import numpy as np

ARMS = ["gen", "const", "adamw", "adamw2x", "noedit", "const_crashed_c7", "persist", "reset", "adamw13", "normgrad"]


def load(d, arm):
    p = f"{d}/{arm}"
    if not os.path.exists(f"{p}/summary.json"):
        return None
    rows = [json.loads(l) for l in open(f"{p}/passes.jsonl")]
    return {"s": json.load(open(f"{p}/summary.json")), "meta": json.load(open(f"{p}/meta.json")), "rows": rows}


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    r = np.random.default_rng(seed)
    m = r.choice(x, (n, len(x))).mean(1)
    return [round(float(x.mean()), 4), round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]


def main(d):
    A = {a: load(d, a) for a in ARMS}
    A = {a: v for a, v in A.items() if v}
    iso = os.path.exists(f"{d}/timing_gen/summary.json")       # Stage 1: concurrent arms, so seconds come from the isolated timing run
    if iso:
        t = json.load(open(f"{d}/timing_gen/summary.json"))
        n_t = t["passes"]
        sec = {"lfb": t["timing"]["learner_grad"] / n_t, "gen_fwd": t["timing"]["gen_forward"] / n_t, "meta": t["timing"]["meta_backward"] / n_t}
        out = {"isolated_seconds_per_pass": {k: round(v, 4) for k, v in sec.items()}, "peak_memory_gb_isolated": t["peak_memory_gb"]}
    else:                                                     # Stage 2: sequential arms, each arm's own measured training compute (t_train)
        out = {"compute_source": "each arm's own measured t_train (sequential runs)"}

    def compute(a, phase):
        rows = [r for r in A[a]["rows"] if r["phase"] == phase]
        n = len(rows)
        if a == "noedit":
            return 0.0, 0.0
        gen_like = a in ("gen", "const", "persist", "reset")
        lfb = n * (2 if phase == "train" and gen_like else 1)
        if not iso:
            allr = A[a]["rows"]
            t_end_train = max((r["t_train"] for r in allr if r["phase"] == "train"), default=0.0)
            t_end = max((r["t_train"] for r in allr), default=0.0)
            return lfb, (t_end_train if phase == "train" else t_end - t_end_train)
        if gen_like:
            s_ = lfb * sec["lfb"] + n * sec["gen_fwd"] + (n * sec["meta"] if phase == "train" else 0)
        else:
            s_ = n * sec["lfb"]
        return lfb, s_

    per = {}
    for a in A:
        cs = A[a]["s"]["concepts"]
        tr, ev = [c for c in cs if c["phase"] == "train"], [c for c in cs if c["phase"] == "eval"]
        rows = A[a]["rows"]
        look = lambda ph: [np.mean([r["look_post"] for r in rows if r["phase"] == ph and r["ci"] == c["ci"]]) for c in (tr if ph == "train" else ev)]
        ctr, cev = compute(a, "train"), compute(a, "eval")
        per[a] = {
            "train_end_acc": [round((c["final_iid"] + c["final_ood"]) / 2, 3) for c in tr if c["final_iid"] is not None],
            "train_mean_end_acc": round(float(np.mean([(c["final_iid"] + c["final_ood"]) / 2 for c in tr if c["final_iid"] is not None])), 4)
                                  if any(c["final_iid"] is not None for c in tr) else None,
            "train_mean_look": round(float(np.mean(look("train"))), 4) if tr else None,
            "eval_aulc": [round((c["aulc_iid"] + c["aulc_ood"]) / 2, 4) for c in ev],
            "eval_final": [round((c["final_iid"] + c["final_ood"]) / 2, 4) for c in ev],
            "eval_final_iid": [round(c["final_iid"], 4) for c in ev], "eval_final_ood": [round(c["final_ood"], 4) for c in ev],
            "eval_retention_end": [round((c["end_iid"] + c["end_ood"]) / 2, 4) for c in ev if "end_iid" in c],
            "complete": not A[a]["s"].get("partial", False), "n_concepts": len(cs),
            "eval_mean_look": [round(float(x), 4) for x in look("eval")],
            "eval_concepts": [f"{c['family']}/{c['kind']}" for c in ev],
            "train_compute_lfb": ctr[0], "train_compute_s": round(ctr[1], 1), "eval_compute_lfb": cev[0], "eval_compute_s": round(cev[1], 1),
            "passes": len(rows), "wall_s_concurrent": A[a]["s"].get("wall_s"), "peak_memory_gb": A[a]["s"].get("peak_memory_gb"),
            "max_shadow_drift": max(c["shadow_drift"] for c in cs), "all_finite": all(c["finite"] for c in cs),
        }
        if a in ("gen", "const"):
            b = [r["bound_frac"] for r in rows if "bound_frac" in r]
            per[a]["cap_binding_frac"] = round(float(np.mean(b)), 4)
            per[a]["meta_steps"] = A[a]["s"]["meta_steps"]
            per[a]["apply_err_max"] = max((r["apply_err"] for r in rows if "apply_err" in r), default=None)
        # one-pass improvement on unseen training examples (lookahead loss before -> after the update), by phase
        for ph in ("train", "eval"):
            g = [r["look_pre"] - r["look_post"] for r in rows if r["phase"] == ph]
            per[a][f"{ph}_mean_onepass_gain"] = round(float(np.mean(g)), 5) if g else None
    out["arms"] = per

    # paired comparisons over the concepts both arms completed (equal steps: gen, const, adamw and noedit took the same passes on the
    # same batches; adamw2x took twice the updates, i.e. the generator's training-phase learner compute)
    byci = {x: {c["ci"]: c for c in A[x]["s"]["concepts"]} for x in A}
    looks = {x: {} for x in A}
    for x in A:
        for r in A[x]["rows"]:
            looks[x].setdefault(r["ci"], []).append(r["look_post"])
    def metric(x, ci, key):
        c = byci[x][ci]
        if key == "end_acc":
            return None if c["final_iid"] is None else (c["final_iid"] + c["final_ood"]) / 2
        if key in ("look_initial", "look_final"):
            return c.get(key)
        if key == "aulc":
            return (c["aulc_iid"] + c["aulc_ood"]) / 2
        if key == "look":
            return float(np.mean(looks[x][ci]))
    cmp = {}
    for a_, b_ in (("gen", "const"), ("gen", "adamw"), ("gen", "noedit"), ("const", "noedit"), ("adamw", "noedit"), ("gen", "adamw2x"), ("adamw2x", "adamw"), ("const", "adamw"),
                   ("persist", "reset"), ("persist", "adamw"), ("persist", "adamw13"), ("persist", "normgrad"), ("reset", "adamw"), ("reset", "normgrad"),
                   ("normgrad", "adamw"), ("adamw13", "adamw")):
        if a_ not in A or b_ not in A:
            continue
        for ph in ("train", "eval"):
            common = sorted(ci for ci in byci[a_] if ci in byci[b_] and byci[a_][ci]["phase"] == ph)
            if not common:
                continue
            keys = ("end_acc", "look", "look_initial", "look_final") + (("aulc",) if ph == "eval" else ())
            res = {"n": len(common)}
            for k in keys:
                pairs = [(metric(a_, ci, k), metric(b_, ci, k)) for ci in common]
                pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                if pairs:
                    res[k] = boot([x - y for x, y in pairs])
                    res[f"{k}_means"] = [round(float(np.mean([x for x, _ in pairs])), 4), round(float(np.mean([y for _, y in pairs])), 4), len(pairs)]
            cmp[f"{a_}-{b_}/{ph}"] = res
    out["paired"] = cmp

    # interference and recovery: lookahead loss at each new concept's start and end, and the chunk-start trajectory, per arm and phase
    out["interference"] = {}
    for x in A:
        for ph in ("train", "eval"):
            cs = [c for c in A[x]["s"]["concepts"] if c["phase"] == ph and "look_initial" in c]
            if cs:
                out["interference"][f"{x}/{ph}"] = {"initial": boot([c["look_initial"] for c in cs]), "final": boot([c["look_final"] for c in cs]),
                                                    "chunk_pre_mean": [round(float(np.mean([c["chunk_pre"][j] for c in cs])), 4) for j in range(len(cs[0]["chunk_pre"]))],
                                                    "initial_first_half_vs_second_half": [round(float(np.mean([c["look_initial"] for c in cs[:len(cs) // 2]])), 4),
                                                                                          round(float(np.mean([c["look_initial"] for c in cs[len(cs) // 2:]])), 4)]}
    # momentum-like behaviour: fit of each update on (-g, previous update), and the memory probes (eval phase)
    out["momentum"] = {}
    for x in A:
        for ph in ("train", "eval"):
            rs = [r for r in A[x]["rows"] if r["phase"] == ph and "fit_b" in r]
            if rs:
                out["momentum"][f"{x}/{ph}"] = {k: boot([r[k] for r in rs]) for k in ("fit_a", "fit_b", "fit_r2", "cos_prev", "cos_negg")}
                md = [r["mix_diag"] for r in rs if r.get("mix_diag")]
                if md:
                    out["momentum"][f"{x}/{ph}"]["mix_diag_mean"] = [round(float(v), 5) for v in np.mean(np.array(md), axis=0)]
        pr = [r for r in A[x]["rows"] if "look_noprev" in r]
        if pr:
            out["momentum"][f"{x}/memory_probes"] = {"n": len(pr),
                "noprev_minus_actual": boot([r["look_noprev"] - r["look_post"] for r in pr]),
                "resetstate_minus_actual": boot([r["look_resetstate"] - r["look_post"] for r in pr if "look_resetstate" in r]) if any("look_resetstate" in r for r in pr) else None}

    # state dependence: own edit vs an edit generated from an earlier concept's inputs, at the same learner state
    for g_ in [x for x in ("gen", "persist", "reset") if x in A]:
        m = [r for r in A[g_]["rows"] if "look_mismatched" in r]
        if not m:
            continue
        out[f"input_dependence_{g_}"] = {"n": len(m), "own_post_minus_mismatched": boot([r["look_post"] - r["look_mismatched"] for r in m]),
                                   "own_gain": boot([r["look_pre"] - r["look_post"] for r in m]),
                                   "mismatched_gain": boot([r["look_pre"] - r["look_mismatched"] for r in m]),
                                   "cosine_own_vs_mismatched": boot([r["cos_mismatched"] for r in m])}

    # loss vs accuracy: across (arm, eval concept), does lower lookahead loss go with higher final accuracy?
    xs, ys = [], []
    for a in per:
        xs += per[a]["eval_mean_look"]; ys += per[a]["eval_final"]
    if len(xs) > 2:
        rx, ry = np.argsort(np.argsort(xs)), np.argsort(np.argsort(ys))
        out["loss_vs_accuracy_spearman"] = round(float(np.corrcoef(rx, ry)[0, 1]), 3)
    # equal-compute: accuracy and loss at the end of the training phase vs cumulative training compute
    out["equal_compute"] = {a: {"train_lfb": per[a]["train_compute_lfb"], "train_s": per[a]["train_compute_s"],
                                "train_mean_end_acc": per[a]["train_mean_end_acc"], "train_mean_look": per[a]["train_mean_look"],
                                "eval_mean_final": round(float(np.mean(per[a]["eval_final"])), 4) if per[a]["eval_final"] else None,
                                "eval_mean_aulc": round(float(np.mean(per[a]["eval_aulc"])), 4) if per[a]["eval_aulc"] else None,
                                "total_lfb": per[a]["train_compute_lfb"] + per[a]["eval_compute_lfb"],
                                "total_s": round(per[a]["train_compute_s"] + per[a]["eval_compute_s"], 1)} for a in per}
    json.dump(out, open(f"{d}/analysis.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
