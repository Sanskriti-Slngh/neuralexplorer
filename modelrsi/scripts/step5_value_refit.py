"""Review fixes 1-2: refit the features-only value-model prior with state-conditioned, argument-aware features, on the D2 practice
outcomes (CPU; no model). Compared, leave-one-learner-out (within-learner Spearman on fully checked candidates):
  v2      the corrected features (state x candidate interactions, argument features)
  v1-like the same features with the interaction and argument blocks zeroed (what the pilot's value model could represent)
Writes results/modelrsi/step5_cuda/t_value_features_v2.json (the pilot's own t_value_features.json is not touched)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("STEP5_ROOT", os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5_cuda"))
import step5 as S  # noqa: E402
from mrsi.gen.state import N_FEATURES, build_state  # noqa: E402
from mrsi.gen.value import N_ARG, N_CAND, N_INTER, BayesRidge, candidate_features, features  # noqa: E402
from mrsi.ledger import rows  # noqa: E402
from mrsi.ops.builtin import default_registry  # noqa: E402


def main():
    R = default_registry()
    outs = [o for o in rows(f"{S.ROOT}/d2_outcomes.jsonl") if "full_change" in o]
    d1 = {r["learner"]: r for r in S._d1_rows()}
    states = {l: build_state([S.cached_record(d1[l], S.ROOT)], d1[l]["system"]) for l in {o["learner"] for o in outs}}
    lo, hi = 1 + N_FEATURES + N_CAND - N_ARG, 1 + N_FEATURES + N_CAND + N_INTER
    def X(o, v1):
        x = features(states[o["learner"]].features, candidate_features([tuple(c) for c in o["changes"]], R, d1[o["learner"]]["system"]))
        if v1:
            x[lo:hi] = 0.0                       # no argument hashing, no interactions
        return x
    y = np.array([o["full_change"] for o in outs])
    rep = {"rows": len(outs), "learners": len(states)}
    for kind, v1 in (("v2", False), ("v1-like", True)):
        sp = []
        for l in states:
            m = BayesRidge()
            for o, yy in zip(outs, y):
                if o["learner"] != l:
                    m.update(X(o, v1), yy)
            te = [(o, yy) for o, yy in zip(outs, y) if o["learner"] == l]
            sp.append(S._spearman([m.predict(X(o, v1))[0] for o, _ in te], [yy for _, yy in te]))
        ok = [v for v in sp if v is not None]
        rep[kind] = {"loo_spearman": sp, "mean": float(np.mean(ok)) if ok else None, "learners_scored": len(ok)}
        if kind == "v2":
            full = BayesRidge()
            for o, yy in zip(outs, y):
                full.update(X(o, False), yy)
            json.dump({"prior": full.state_dict(), "report": rep[kind], "features": "v2 (state-conditioned, argument-aware)"},
                      open(f"{S.ROOT}/t_value_features_v2.json", "w"))
    json.dump(rep, open(f"{S.ROOT}/t_value_refit.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
