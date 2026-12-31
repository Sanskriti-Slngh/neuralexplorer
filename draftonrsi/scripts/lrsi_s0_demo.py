"""S0 end-to-end prototype run (S0 plan §6) on the preregistered 12-task ARC-Mini stream.

Writes runs_lrsi/s0/demo/:
- transcript.md   one block per problem, then the rollback and carry-over checks, metrics, compute
- results.json    records, decisions, the evaluator report after close, metrics
No accuracy claim: the base and the head are smoke-trained only.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget, metrics  # noqa: E402
from srsi_lrsi import evaluator as EV  # noqa: E402
from srsi_lrsi import fast_state as FS  # noqa: E402
from srsi_lrsi.head import ImprovementHead, observe  # noqa: E402
from srsi_lrsi.ledger import accept_binding  # noqa: E402
from srsi_lrsi.sources import ReservedVault, TaskSource  # noqa: E402
from srsi_lrsi.stream import Stream, _att_digest, _h  # noqa: E402
from srsi_lrsi.trm_lite import TRMConfig, TRMLite  # noqa: E402

R = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    budget.check(a.seconds)
    t0 = time.time()
    pre_bytes = (R / "stream_prereg.json").read_bytes()
    pre = json.loads(pre_bytes); pre_sha = hashlib.sha256(pre_bytes).hexdigest()
    ck = torch.load(R / "base_smoke.pt", weights_only=False)
    model = TRMLite(TRMConfig(**ck["config"])); model.load_state_dict(ck["state"]); model = model.to(a.device)
    hs = torch.load(R / "head_smoke.pt", weights_only=False)
    head = ImprovementHead(model, mode="traj"); head.load_state_dict(hs["traj"]["state"]); head = head.to(a.device)
    vault = ReservedVault(pre["roles"])
    src = TaskSource.arcmini("lifetime", vault)
    port, ctl = EV.start(EV.arcmini_spec("lifetime"))
    out = R / "demo"; shutil.rmtree(out, ignore_errors=True)
    lines = [f"# S0 prototype transcript ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Preregistration: runs_lrsi/s0/stream_prereg.json, sha256 {pre_sha}.", ""]
    S = Stream(model, head, src, pre["uids"], port, out, cfg=pre["config"], device=a.device, log=lambda s: (print(s, flush=True), lines.append("    " + s)))
    S.run()

    # ---------------- requirement 8: carry an accepted modification into a second, different problem
    fam = pre["families_experimenter_only"]
    carry = None
    acc = [d for d in S.decisions if d["kind"] == "v1" and d["decision"] == "provisional"]
    if acc:
        d = acc[0]; i = d["pos"]; j = i + 1
        rj = S.records[j]
        parent = S.ledger.versions[d["vid"]]["parent"]
        tj = S.tasks[pre["uids"][j]]
        S.ledger.materialise(parent)                                          # counterfactual: task j without the edit
        e_cf, _, _ = observe(model, tj, K=pre["config"]["K"], seed=FS.seed_of("task", tj.uid), device=a.device)
        att_cf = FS.solve(model, e_cf, tj.test_inputs, n_aug=pre["config"]["n_aug"], seed=FS.seed_of("solve", tj.uid), device=a.device)
        S.ledger.materialise(S.deployed())
        carry = {"natural": True, "edit_vid": d["vid"], "from_task": pre["uids"][i], "from_family": fam[pre["uids"][i]],
                 "to_task": tj.uid, "to_family": fam[tj.uid], "different_family": fam[pre["uids"][i]] != fam[tj.uid],
                 "deployed_at_j": rj["deployed_vid"], "hash_at_j": rj["deployed_hash"], "edit_hash": S.ledger.versions[d["vid"]]["hash"],
                 "hash_matches": rj["deployed_hash"] == S.ledger.versions[d["vid"]]["hash"],
                 "e_differs_from_counterfactual": rj["e_digest"] != _h(e_cf),
                 "answer_differs_from_counterfactual": rj["attempts_digest"] != _att_digest(att_cf),
                 "edit_provenance": S.ledger.versions[d["vid"]]["meta"], "j_submitted_before_j_proposal": rj["order"] == ["submitted", "proposed"]}
    else:
        carry = {"natural": False, "note": "no proposal passed V1 in this stream; the carry-over path is exercised by tests 6 and 8 with fixtures"}

    # ---------------- requirement 7: exact rollback
    x_fix = torch.tensor(np.stack([np.asarray(t, dtype=np.int64) for t in [_fixed_tokens(model)]]), device=a.device)
    rb = {}
    if S.prob is not None:                                                   # an open probation: settle conservatively first
        S.ledger.reject(S.prob["vid"], "stream ended during probation", step=len(pre["uids"]))
        S.prob = None; S.ledger.materialise(S.ledger.head)
    if S.ledger.head == "S0":
        vid = S.records[-1]["proposal_vid"]
        st = S.ledger.versions[vid]["status"]
        if st != "provisional":
            A, B, _ = head(S.props[len(pre["uids"]) - 1]["obs"], S.props[len(pre["uids"]) - 1]["hist"])
            vid = S.ledger.propose([t.detach() for t in A], [t.detach() for t in B], step=99, meta={"forced": "rollback demonstration"})
        S.ledger.commit(vid, accept_binding(S.ledger, vid), step=99)
        rb["forced_commit"] = vid
    head_vid = S.ledger.head; parent = S.ledger.versions[head_vid]["parent"]
    S.ledger.materialise(parent); out_parent = _outputs(model, x_fix); h_parent = S.ledger.weight_hash()
    S.ledger.materialise(head_vid); out_head = _outputs(model, x_fix)
    S.ledger.rollback("forced rollback (S0 requirement 7)", step=100)
    out_after = _outputs(model, x_fix)
    rb.update(rolled_back=head_vid, to=S.ledger.head, hash_after=S.ledger.weight_hash(), hash_parent=h_parent,
              hash_exact=S.ledger.weight_hash() == h_parent == S.ledger.versions[parent]["hash"],
              outputs_bitwise_equal_parent=bool(torch.equal(out_after, out_parent)), edit_changed_outputs=not bool(torch.equal(out_head, out_parent)))
    S.ledger.save()

    # ---------------- close the evaluator; metrics
    ctl.close(); rep = ctl.report(); ctl.shutdown()
    swap_units = [u for r in S.records for u in (r.get("swap") or {}).get("units", [])]
    div = metrics.diversity(S.edits)
    met = {"P1": metrics.p1(rep, pre["uids"]), "P2": metrics.p2(rep), "M1": metrics.m1(rep, S.records), "diversity": div,
           "collapse": metrics.collapse_flags(div, swap_units), "swap_cos": [r["swap"]["cos_own_mismatched"] for r in S.records if "swap" in r]}
    paths = {"V1_no_evidence": any(d["kind"] == "v1" and d.get("reason") == "no V evidence yet" for d in S.decisions),
             "V1_with_evidence": any(d["kind"] == "v1" and d["units"] for d in S.decisions),
             "V1_provisional": bool(acc), "probation_commit": any(d["kind"] == "settle" and d["commit"] for d in S.decisions),
             "probation_revert": any(d["kind"] == "settle" and not d["commit"] for d in S.decisions),
             "probation_busy": any(r["v1"].get("reason") == "probation busy" for r in S.records),
             "head_window_1_update": any(d["kind"] == "head_window" and d["phase"] == "w1" for d in S.decisions),
             "head_window_2_gate": any(d["kind"] == "head_window" and d["phase"] == "w2" for d in S.decisions),
             "retention_checkpoints": any("retention" in r for r in S.records), "forced_rollback": True}
    used = time.time() - t0
    comp = {k: round(v, 1) for k, v in S.timer.t.items()}
    res = {"prereg_sha256": pre_sha, "records": S.records, "decisions": S.decisions, "report": rep, "metrics": met, "paths": paths,
           "carry_over": carry, "rollback": rb, "compute_s": comp, "wall_s": round(used, 1),
           "vault_access": vault.access_log, "verifier_evidence": S.verifier.evidence, "head_eval_evidence": S.heval.evidence}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=_js))
    lines += ["", "## Paths exercised (natural)", "", *[f"- {k}: {v}" for k, v in paths.items()], "",
              "## Carry-over (requirement 8)", "", "```", json.dumps(carry, indent=1, default=_js), "```", "",
              "## Rollback (requirement 7)", "", "```", json.dumps(rb, indent=1, default=_js), "```", "",
              "## Metrics (evaluator report joined after close)", "", "```", json.dumps({k: met[k] for k in ("P1", "diversity", "collapse", "swap_cos")}, indent=1, default=_js), "```",
              "", f"M1 rows: {len(met['M1'])}; P2 checkpoints: {list(met['P2'])}", "",
              "## Compute (seconds by component)", "", "```", json.dumps(comp, indent=1), f"wall {used:.1f} s", "```"]
    (out / "transcript.md").write_text("\n".join(lines) + "\n")
    budget.charge("s0_demo", used)
    print(json.dumps({"paths": paths, "carry": carry, "rollback": rb, "wall_s": used}, indent=1, default=_js))


def _fixed_tokens(model):
    from srsi_lrsi.trm_lite import encode_grid
    return encode_grid(np.arange(25).reshape(5, 5) % 10, model.c.side)


@torch.no_grad()
def _outputs(model, x):
    return model.run(x, model.phi0.value)[-1].logits.detach().cpu()


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


if __name__ == "__main__":
    _t = time.time()
    try:
        main()
    except BaseException:
        budget.charge("s0_demo_failed", time.time() - _t)      # a failed attempt is charged too
        raise
