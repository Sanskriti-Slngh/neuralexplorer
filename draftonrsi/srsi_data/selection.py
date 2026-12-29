"""Frozen generator selection and split design (dataset v1).

Selection was made from data/scan/{scan,deep_scan,scan_agi}.json and
data/reference/arc_task_ids.json. Primitive tags are a human reading of the
upstream rule text: research-only, never model-visible.
"""

DATASET_VERSION = "srsi-arctgi-v1"
MASTER_SEED = "srsi-arctgi-v1"

# Grid-size policy (per category). ARC-Mini is rejection-sampled to <= 10x10 (the
# pilot target); ARC-AGI-1/2 are kept at their native distribution (<= 30, ARC's own
# limit) because a size filter would truncate the difficulty variation we want to keep.
MAX_SIDE = {"ARC-Mini": 10, "ARC-AGI-1": 30, "ARC-AGI-2": 30}

# role -> (category, episodes per generator, [(generator id, primitive tags)])
SPLITS = {
    "foundational": ("ARC-Mini", 1000, [
        ("ARC-Mini/taskbNToUif2Y2QempJv3jPMba", "spatial: rotate grid 90deg + colour remap"),
        ("ARC-Mini/taskTKboHv7Euxfcxf3HzF8JPB", "spatial: downscale 2x2 blocks -> cells"),
        ("ARC-Mini/taskQBfDBScsibpM2ASDDAHZE", "object: recolour object by colour mapping"),
        ("ARC-Mini/task4odGuajvdxnCdJktv8MqgL", "object: expand each cell into a plus shape"),
        # replaced task6HgqM5w6nkwmrRdQBqWYMo: only ~666 distinct query pairs exist at <=10x10
        ("ARC-Mini/taskfGQvY4ECGiqPNkpCgwjFqj", "pattern: diagonal rays from cells until blocked"),
        ("ARC-Mini/taskefuWq63Q4GHkkWrXtaWurn", "pattern: fill interior with concentric squares"),
        ("ARC-Mini/taskBmszN4FfYKKSiswJRzvBeQ", "relational: per-row majority colour -> column"),
        ("ARC-Mini/taskQyGcGH5Y2igBpVBj6GXZ99", "relational: recolour row by count of filled cells"),
    ]),
    "advanced": ("ARC-AGI-1", 1000, [
        ("ARC-AGI-1/Eval/task2072aba6", "spatial: upscale x2 with checker pattern per cell"),
        ("ARC-AGI-1/Train/task0520fde7", "relational: cellwise AND of two panels split by divider"),
        ("ARC-AGI-1/Train/task08ed6ac7", "relational: rank bars by height -> recolour"),
        ("ARC-AGI-1/Train/task7fe24cdd", "spatial: rotational 2x2 tiling of the input"),
        ("ARC-AGI-1/Train/taska61ba2ce", "object: assemble four corner pieces into 4x4"),
        ("ARC-AGI-1/Train/taskd13f3404", "pattern: diagonal propagation in enlarged canvas"),
        ("ARC-AGI-1/Train/task4093f84a", "object: move cells toward a bar (gravity-like)"),
        ("ARC-AGI-1/Train/taskf25fbde4", "object: crop object and upscale x2"),
    ]),
    "validation": ("ARC-AGI-1", 200, [
        ("ARC-AGI-1/Train/task9dfd6313", "spatial: transpose about main diagonal"),
        ("ARC-AGI-1/Train/taskd2abd087", "object: recolour objects by size"),
    ]),
    "lifetime": ("ARC-AGI-1", 500, [
        ("ARC-AGI-1/Train/taskce4f8723", "relational: cellwise OR of two panels (related to 0520fde7)"),
        ("ARC-AGI-1/Train/taske3497940", "spatial: fold halves about centre column and overlay"),
        ("ARC-AGI-1/Train/taskf9012d9b", "pattern: periodic-pattern completion (fill hole)"),
        # replaced taska3df8b1e: only ~54 distinct episodes exist (2571/2625 attempts were duplicates)
    ]),
    "transfer": ("ARC-AGI-2", 500, [
        ("ARC-AGI-2/Train/task17829a00", "object: move objects until they touch the same-colour boundary row (ARC-2-only)"),
        ("ARC-AGI-2/Train/task1190bc91", "pattern+region: diagonal rays from a seed line, then flood-fill regions by border colour (ARC-2-only)"),
        ("ARC-AGI-2/Eval/task135a2760", "pattern: repair corrupted periodic patterns inside frames (ARC-2 public eval)"),
    ]),
}

# Within-generator partitions (counts per generator; must sum to the split's count).
PRETRAIN_PARTS = [("train", 875), ("heldout_instances", 100), ("lifetime_prefix", 25)]
LIFETIME_SHAPE = {"adapt": 30, "eval": 20}   # per generator per lifetime
N_LIFETIMES = {"validation": 4, "lifetime": 10, "transfer": 10}
PREFIX_PER_LIFETIME = 40                      # familiar episodes before unfamiliar families

# Which (split, partition) pairs may expose query targets to a training procedure.
TRAINABLE = {("foundational", "train"), ("advanced", "train")}
SEALED_SPLITS = {"transfer"}
# Generation order: sealed/eval splits first, so any cross-split duplicate is removed from
# the training side.
GEN_ORDER = ["transfer", "lifetime", "validation", "advanced", "foundational"]


def all_selected():
    return [(role, cat, n, g, tag) for role, (cat, n, gens) in SPLITS.items() for g, tag in gens]


# ---- v1 defaults for the version-generic code paths (added in Task 1B; no data change)
SEED_NAMESPACE = MASTER_SEED
UID_NAMESPACE = MASTER_SEED
GEN_CPU_CAP_S = None
PRETRAIN_SPLITS = ("foundational", "advanced")
LIFETIME_SPLITS = ("validation", "lifetime", "transfer")
FEEDBACK = {"lifetime_prefix": "targets", "adapt": "targets"}
DEFAULT_FEEDBACK = "score"
