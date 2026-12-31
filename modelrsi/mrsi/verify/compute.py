"""Equal-compute support for the verifier (experimenter side; nothing here is editable by the generator).

Compute is split as the evaluator measures it: training (MS_TRAIN x training tokens) and inference (MS_GEN x generated tokens,
charged for the system's own answers). A change is EQUAL-COMPUTE if its total ratio to the reference is at most `slack`.
Otherwise it is compared also against a compute-matched reference: the same reference given the extra inference compute as
majority voting (execution.samples), which is the cheapest generic way to spend inference compute."""
import copy
import math

SLACK = 1.05


def ratios(new_rows, old_rows):
    s = lambda rows, k: sum(r.get(k, 0.0) for r in rows)
    tot = s(new_rows, "cost") / s(old_rows, "cost")
    tr = s(new_rows, "cost_train") / s(old_rows, "cost_train") if s(old_rows, "cost_train") > 0 else None
    inf = s(new_rows, "cost_inference") / s(old_rows, "cost_inference") if s(old_rows, "cost_inference") > 0 else None
    return {"total": tot, "train": tr, "inference": inf, "equal_compute": tot <= SLACK}


def matched_reference(system, inference_ratio, max_samples=8):
    """The reference with its inference compute raised by voting to about `inference_ratio` times; None if no extra is needed."""
    k = int(min(max_samples, math.floor(inference_ratio + 1e-9)))
    if k <= 1:
        return None
    s = copy.deepcopy(system); s["execution"]["samples"] = k
    return s
