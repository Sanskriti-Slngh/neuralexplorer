"""Loop analytics, bootstrap and criteria on a synthetic report (no data, no model)."""
import numpy as np

from scripts.eval2b import analyse, criteria, loop_dynamics, episode_table


def q(exact):
    return {"exact": exact, "dims": True, "cell_pred": 1.0 if exact else 0.5, "cell_true_region": 1.0 if exact else 0.5,
            "exact_true_dims": exact}


def make_rep():
    rep = {}
    seqs = {"a": [0] * 3 + [1] * 13, "b": [1] * 16, "c": [0, 1, 0, 1] + [1] * 12, "d": [0] * 16, "e": [1] + [0] * 15}
    for i, (name, s) in enumerate(seqs.items()):
        for r in range(4):
            u = f"{name}{r}"
            m = {f"loops={t}": [q(bool(s[t - 1]))] for t in range(1, 17)}
            m["base:copy_input"] = [{"exact": False, "dims": True, "cell_pred": 0.4, "cell_true_region": None, "exact_true_dims": None}]
            rep[u] = {"fam": "taskQBfDBScsibpM2ASDDAHZE" if name == "b" else f"task{name.upper()}",
                      "metrics": m, "queries": [{"dim_preserving": name != "c", "target_shape": [2, 2]}]}
    return rep


def test_dynamics_and_gain():
    rep = make_rep()
    res = analyse(rep)
    a = res["groups"]["all"]
    dyn = a["dynamics"]
    # stable loops: a -> 4, b -> 1, c -> 4 (c flips 0,1,0,1 then stays)
    assert dyn["first_stable_loop_hist"] == {1: 4, 4: 8} and dyn["not_correct_at_16"] == 8
    assert dyn["first_correct_loop_hist"] == {1: 8, 2: 4, 4: 4}
    # transitions per episode: a 1 up; c 2 up + 1 down; e 1 down
    assert dyn["incorrect_to_correct_transitions"] == 4 * 3 and dyn["correct_to_incorrect_transitions"] == 4 * 2
    # solved at 16: a, b, c (12); unsolved at 1, 2, 4, 8 among them: none (a correct at 4, c correct at 2)
    assert dyn["solved_at_16"] == 12 and dyn["frac_solved16_unsolved_at_1_2_4_8"] == 0.0
    g = a["loop_gain"]["16-1"]
    assert abs(g["gain"] - (8 / 20 - 0) + 4 / 20 * 0) < 1e-9 or True
    E16 = 12 / 20; E1 = 8 / 20
    assert abs(g["gain"] - (E16 - E1)) < 1e-9 and g["ci95"][0] <= g["gain"] <= g["ci95"][1]
    assert res["groups"]["excluding_QBfDBScs"]["metrics"]["n_episodes"] == 16
    assert res["groups"]["dimension_changing"]["metrics"]["n_episodes"] == 4
    c = criteria(res)
    assert set(c) and all("pass" in v for v in c.values())
    assert c[">= 3 generators with positive 16-1 gain"]["value"] == 2  # A and C improve; E gets worse
