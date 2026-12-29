"""Frozen generator selection and split design for dataset srsi-arctgi-v2 (Task 1B).

ARC-Mini: base reasoning / adaptive computation, generator+verifier meta-training,
development validation. ARC-AGI-1: autonomous RSI lifetimes and intermediate transfer.
ARC-AGI-2 (ARC-2-only tasks): final transfer (sealed). No ARC-AGI-1 in any pre-/meta-
training partition.

Episode seeds reuse the v1 namespace, so a generator that was in v1 yields the same
episodes (same seed, same guards); uids, file order and streams use the v2 namespace.

Primitive tags are a human reading of the upstream rule text (research-only, never
model-visible). The first tag is the primary primitive and drives near/far transfer.
"""

DATASET_VERSION = "srsi-arctgi-v2"
MASTER_SEED = DATASET_VERSION
SEED_NAMESPACE = "srsi-arctgi-v1"   # episode seeds: identical to v1 for shared generators
UID_NAMESPACE = DATASET_VERSION

MAX_SIDE = {"ARC-Mini": 10, "ARC-AGI-1": 30, "ARC-AGI-2": 30}
GEN_CPU_CAP_S = 30.0  # per-generator CPU cap; a cap hit is reported as a shortfall

M = "ARC-Mini/task"
SPLITS = {
    "base": ("ARC-Mini", 1000, [
        # the 8 v1 foundational generators (data preserved)
        (M + "bNToUif2Y2QempJv3jPMba", ["geom", "recolour_map"]),
        (M + "TKboHv7Euxfcxf3HzF8JPB", ["scale"]),
        (M + "QBfDBScsibpM2ASDDAHZE", ["recolour_map"]),
        (M + "4odGuajvdxnCdJktv8MqgL", ["stamp"]),
        (M + "fGQvY4ECGiqPNkpCgwjFqj", ["ray", "diag"]),
        (M + "efuWq63Q4GHkkWrXtaWurn", ["frame", "fill_region"]),
        (M + "BmszN4FfYKKSiswJRzvBeQ", ["count", "crop"]),
        (M + "QyGcGH5Y2igBpVBj6GXZ99", ["count", "recolour_prop"]),
        # added
        (M + "BmszN4FfYKKSiswJRzvBeQ_1", ["diag", "crop"]),
        (M + "XzUjuEvzsofWzjW3Jy2vY2", ["count"]),
        (M + "A9KQWNurWPPwxye5H3bq5v", ["ray"]),
        (M + "EtNkMm8QHrBXgZSy343Tpz", ["stamp"]),
        (M + "NhQ2VK7K9bmD9sQ6LsBe7W", ["ray"]),
        (M + "NAcaAjFvaFB5bNtmqdCgR4", ["diag"]),
        (M + "daCbhyzckiZtpwEXJPCUa5", ["diag"]),
        (M + "9NqP9sGUmXHdA69KKT9gGF", ["diag", "ray"]),
        (M + "e5vP8V72jk8pw3xU7zUfMm", ["ray"]),
        (M + "WXFqRz6U2kgzcaugRKMaKn", ["ray"]),
        (M + "dTdkTfHesy2RQ8ixmnsjQf", ["ray"]),
        (M + "cLpAqHMFgGScEdjba3Qv84", ["fill_region"]),
        (M + "46doKrgAAegbVUKxffJdEx", ["count", "recolour_prop"]),
        (M + "cenVXPA4aNeA34ece59fra", ["diag", "stamp"]),
        (M + "QfFKb3t2kUaEQQBKerMhjt", ["diag"]),
        (M + "gVmQ7zacFDL7HzJtWpbPLH", ["diag"]),
    ]),
    "metatrain": ("ARC-Mini", 1000, [
        (M + "5PJUgdaxHdKx8X4YhscY9a", ["copy_rows"]),
        (M + "W8tGS5zKCegimNhtyiabHD", ["copy_rows", "tile"]),
        (M + "Ept4U7XM7kW2qULwGBFcaN", ["recolour_map"]),
        (M + "RCdwdHBGotnBYezKj6t6am", ["recolour_prop"]),
        (M + "VUoN2Euv3vJadQ35Fb3ery", ["recolour_map", "fill_region"]),
        (M + "YV6g77BS6pqWuEXS8MLqWE", ["recolour_prop"]),
        (M + "P497R3Hy2fJSuajmfPL8oU", ["move"]),
        (M + "Q27925pdC3wgd2ggZfQiXh", ["move"]),
        (M + "6gaAGVbchx3Ub78pE7Y8RJ", ["geom", "move"]),
        (M + "f6gsVEQtdb9ujWw6JS4ud2", ["scale"]),
        (M + "YP3iGGttPxFFL2qWyBArRr", ["tile"]),
        (M + "MCvs8GJdqaKcrG3QMPSdDp", ["stamp"]),
    ]),
    "devval": ("ARC-Mini", 250, [
        (M + "LXDLNHiRjHJRoBfb6pR5mY_1", ["symmetry"]),
        (M + "X6HCwSYD7eu8ZURWuN5EVg", ["frame"]),
        (M + "GfeLUUbTmLCbMRPjZPbaAR", ["copy_object"]),
        (M + "RUScYCCvhkYNDu6tAMZCU6", ["frame"]),
    ]),
    "rsi": ("ARC-AGI-1", 500, [
        ("ARC-AGI-1/Train/task0520fde7", ["boolean", "crop"]),
        ("ARC-AGI-1/Train/taskce4f8723", ["boolean", "crop"]),
        ("ARC-AGI-1/Train/task08ed6ac7", ["recolour_prop", "sort"]),
        ("ARC-AGI-1/Train/task7fe24cdd", ["geom", "tile"]),
        ("ARC-AGI-1/Train/taskd13f3404", ["ray", "diag"]),
        ("ARC-AGI-1/Train/task4093f84a", ["move"]),
        ("ARC-AGI-1/Train/taskf25fbde4", ["crop", "scale"]),
        ("ARC-AGI-1/Train/taskf9012d9b", ["periodic", "crop"]),
    ]),
    "inter_transfer": ("ARC-AGI-1", 250, [
        ("ARC-AGI-1/Train/task9dfd6313", ["geom"]),
        ("ARC-AGI-1/Train/taskd2abd087", ["recolour_prop", "count"]),
        ("ARC-AGI-1/Train/taske3497940", ["symmetry", "boolean"]),
        ("ARC-AGI-1/Train/taska61ba2ce", ["compose", "crop"]),
    ]),
    "final_transfer": ("ARC-AGI-2", 500, [
        ("ARC-AGI-2/Train/task17829a00", ["move"]),
        ("ARC-AGI-2/Train/task1190bc91", ["ray", "fill_region"]),
        ("ARC-AGI-2/Eval/task135a2760", ["periodic", "frame"]),
        ("ARC-AGI-2/Train/task11dc524f", ["move"]),
        ("ARC-AGI-2/Eval/task291dc1e1", ["sort", "crop"]),
        ("ARC-AGI-2/Train/task18447a8d", ["compose"]),
    ]),
}
# Dropped from v1: ARC-AGI-1/Eval/task2072aba6 (12 of the 13 v1 ARC-AGI-1 generators fill
# rsi + inter_transfer; 2072aba6 had the heaviest rejection, 910 query-in-demo repeats).

PRETRAIN_SPLITS = ("base", "metatrain")
PRETRAIN_PARTS = [("train", 875), ("heldout_instances", 100), ("lifetime_prefix", 25)]
LIFETIME_SPLITS = ("devval", "rsi", "inter_transfer", "final_transfer")
LIFETIME_SHAPE = {"adapt": 25, "update_val": 10, "eval": 15}  # per generator per lifetime
N_LIFETIMES = {"devval": 5, "rsi": 10, "inter_transfer": 5, "final_transfer": 10}
PREFIX_PER_LIFETIME = 40

TRAINABLE = {("base", "train"), ("metatrain", "train")}
SEALED_SPLITS = {"final_transfer"}
GEN_ORDER = ["final_transfer", "inter_transfer", "rsi", "devval", "metatrain", "base"]

# Oracle feedback per partition: 'targets' (score + target after prediction),
# 'score' (correctness only; usable by the learning mechanism to accept/reject updates),
# 'none' (receipt only; scores released by Oracle.report() after Oracle.close()).
FEEDBACK = {"lifetime_prefix": "targets", "adapt": "targets", "update_val": "score",
            "eval": "none", "heldout_instances": "none"}
DEFAULT_FEEDBACK = "none"

# Matched-grid-size evaluation bins (model-visible max side: demos + query inputs).
SIZE_BINS = [(1, 6), (7, 8), (9, 10), (11, 15), (16, 20), (21, 30)]
EVAL_PARTITIONS = ("heldout_instances", "eval")

TRANSFER_SPLITS = ("inter_transfer", "final_transfer")
STREAM_PROTOCOL = (
    "Each lifetime = prefix (familiar: held-back base/metatrain-family episodes, targets after "
    "prediction) -> adaptation (unfamiliar held-out families; target revealed only after each "
    "prediction) -> update-validation (same families, fresh instances; correctness only, for "
    "accepting/rejecting self-modifications) -> evaluation (fresh instances; no feedback, scores "
    "released only after the lifetime is closed). 'blocked' and 'interleaved' contain exactly the "
    "same adaptation episodes; they differ only in how families are interleaved (within-family "
    "order kept). Prefix, update-validation and evaluation are identical across the two orders.")


def all_selected():
    return [(role, cat, n, g, tags) for role, (cat, n, gens) in SPLITS.items() for g, tags in gens]


def tag_text(tags):
    return ", ".join(tags)
