"""Builders for weight operators (docs/UNIFIED_GENERATOR_DESIGN.md §4.4). The generator chooses the ARGUMENTS of the registered weight
operators (direction, scope, step size, extra updates); the tensors themselves are computed by the runner from the learner's own state,
except for `weights.init_from`, whose tensors are stored here from a PRACTICE run and referenced by path + sha256."""
import os
import shutil

from ..ops.builtin import ARTIFACT_ROOTS, file_sha256


def store_practice_adapter(adapter_file, practice_cache_dir, name):
    """Copy an adapter produced by the generator's practice evaluator (it must lie under practice_cache_dir) into the artifact
    directory; -> tensor_ref {"path", "sha256"} for weights.init_from@1. Refuses anything outside the practice cache."""
    src, cache = os.path.abspath(adapter_file), os.path.abspath(practice_cache_dir)
    if os.path.commonpath([src, cache]) != cache:
        raise ValueError("stored adapters may come only from the generator's practice cache")
    os.makedirs(ARTIFACT_ROOTS[0], exist_ok=True)
    sha = file_sha256(src)
    dst = os.path.join(ARTIFACT_ROOTS[0], f"{name}_{sha[:16]}.safetensors")
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)
    return {"path": dst, "sha256": sha}
