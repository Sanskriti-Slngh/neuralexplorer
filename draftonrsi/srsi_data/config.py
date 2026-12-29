"""Dataset-version registry. v1 (Task 1) stays reproducible from the same code."""
from importlib import import_module

VERSIONS = {"srsi-arctgi-v1": "srsi_data.selection", "srsi-arctgi-v2": "srsi_data.selection_v2",
            "srsi-env-p0-v1": "srsi_env.config_p0"}
SHORT = {"v1": "srsi-arctgi-v1", "v2": "srsi-arctgi-v2", "p0": "srsi-env-p0-v1"}


def load(version: str):
    return import_module(VERSIONS[SHORT.get(version, version)])
